#include "LevelSet/LevelSetInterfaceLifecycle.h"
#include "LevelSet/LevelSetCellEvaluator.h"
#include "LevelSet/LevelSetImplicitCutQuadratureBackend.h"

#include "Assembly/Assembler.h"
#include "Assembly/CutDomainAssembler.h"
#include "Assembly/CutIntegrationContext.h"
#include "Assembly/GlobalSystemView.h"
#include "Assembly/StandardAssembler.h"
#include "Basis/NodeOrderingConventions.h"
#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"
#include "Geometry/CutQuadratureMapping.h"
#include "Geometry/FrameGeometry.h"
#include "Geometry/MappingFactory.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "Interfaces/LevelSetInterfaceGeometryWriter.h"
#include "Spaces/SpaceFactory.h"
#include "Systems/FESystem.h"
#include "Systems/SystemSetup.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace FE = svmp::FE;
namespace level_set = svmp::FE::level_set;

class SingleTetraMeshAccess final : public FE::assembly::IMeshAccess {
public:
    SingleTetraMeshAccess()
        : SingleTetraMeshAccess({
              std::array<FE::Real, 3>{0.0, 0.0, 0.0},
              std::array<FE::Real, 3>{1.0, 0.0, 0.0},
              std::array<FE::Real, 3>{0.0, 1.0, 0.0},
              std::array<FE::Real, 3>{0.0, 0.0, 1.0},
          })
    {
    }

    explicit SingleTetraMeshAccess(std::vector<std::array<FE::Real, 3>> nodes)
        : nodes_(std::move(nodes))
    {
        cell_ = {0, 1, 2, 3};
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool revisionTrackingAvailable() const override { return true; }
    [[nodiscard]] std::uint64_t geometryRevision() const override { return 7; }
    [[nodiscard]] std::uint64_t topologyRevision() const override { return 11; }
    [[nodiscard]] std::uint64_t ownershipRevision() const override { return 13; }
    [[nodiscard]] std::uint64_t fieldLayoutRevision() const override { return 17; }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex /*cell_id*/) const override { return true; }

    [[nodiscard]] FE::ElementType getCellType(FE::GlobalIndex /*cell_id*/) const override
    {
        return FE::ElementType::Tetra4;
    }

    void getCellNodes(FE::GlobalIndex /*cell_id*/,
                      std::vector<FE::GlobalIndex>& nodes) const override
    {
        nodes.assign(cell_.begin(), cell_.end());
    }

    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(
        FE::GlobalIndex /*cell_id*/,
        std::vector<std::array<FE::Real, 3>>& coords) const override
    {
        coords = nodes_;
    }

    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex /*face_id*/,
        FE::GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(FE::GlobalIndex /*face_id*/) const override
    {
        return -1;
    }

    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachOwnedCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachBoundaryFace(
        int /*marker*/,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex, FE::GlobalIndex, FE::GlobalIndex)>
            /*callback*/) const override
    {
    }

private:
    std::vector<std::array<FE::Real, 3>> nodes_{};
    std::array<FE::GlobalIndex, 4> cell_{};
};

class SingleTetra10GeometryMeshAccess final : public FE::assembly::IMeshAccess {
public:
    explicit SingleTetra10GeometryMeshAccess(FE::Real curvature = 0)
        : nodes_{
              std::array<FE::Real, 3>{0.0, 0.0, 0.0},
              std::array<FE::Real, 3>{1.0, 0.0, 0.0},
              std::array<FE::Real, 3>{0.0, 1.0, 0.0},
              std::array<FE::Real, 3>{0.0, 0.0, 1.0},
              std::array<FE::Real, 3>{0.5, 0.0, 0.0},
              std::array<FE::Real, 3>{0.5, 0.5, 0.0},
              std::array<FE::Real, 3>{0.0, 0.5, 0.0},
              std::array<FE::Real, 3>{0.0, 0.0, 0.5},
              std::array<FE::Real, 3>{0.5, 0.0, 0.5},
              std::array<FE::Real, 3>{0.0, 0.5, 0.5},
          }
    {
        for (auto& node : nodes_) {
            for (auto& coordinate : node) {
                coordinate += curvature * coordinate * coordinate;
            }
        }
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numVertices() const override { return 4; }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool revisionTrackingAvailable() const override { return true; }
    [[nodiscard]] std::uint64_t geometryRevision() const override { return 7; }
    [[nodiscard]] std::uint64_t topologyRevision() const override { return 11; }
    [[nodiscard]] std::uint64_t ownershipRevision() const override { return 13; }
    [[nodiscard]] std::uint64_t fieldLayoutRevision() const override { return 17; }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex /*cell_id*/) const override { return true; }

    [[nodiscard]] FE::ElementType getCellType(FE::GlobalIndex /*cell_id*/) const override
    {
        return FE::ElementType::Tetra10;
    }

    void getCellNodes(FE::GlobalIndex /*cell_id*/,
                      std::vector<FE::GlobalIndex>& nodes) const override
    {
        nodes = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    }

    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(
        FE::GlobalIndex /*cell_id*/,
        std::vector<std::array<FE::Real, 3>>& coords) const override
    {
        coords.assign(nodes_.begin(), nodes_.end());
    }

    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex /*face_id*/,
        FE::GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(FE::GlobalIndex /*face_id*/) const override
    {
        return -1;
    }

    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachOwnedCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachBoundaryFace(
        int /*marker*/,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex, FE::GlobalIndex, FE::GlobalIndex)>
            /*callback*/) const override
    {
    }

private:
    std::array<std::array<FE::Real, 3>, 10> nodes_{};
};

class SingleQuadMeshAccess final : public FE::assembly::IMeshAccess {
public:
    explicit SingleQuadMeshAccess(FE::ElementType type = FE::ElementType::Quad4)
        : type_(type)
    {
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numVertices() const override { return 4; }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool revisionTrackingAvailable() const override { return true; }
    [[nodiscard]] std::uint64_t geometryRevision() const override { return 7; }
    [[nodiscard]] std::uint64_t topologyRevision() const override { return 11; }
    [[nodiscard]] std::uint64_t ownershipRevision() const override { return 13; }
    [[nodiscard]] std::uint64_t fieldLayoutRevision() const override { return 17; }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex /*cell_id*/) const override { return true; }

    [[nodiscard]] FE::ElementType getCellType(FE::GlobalIndex /*cell_id*/) const override
    {
        return type_;
    }

    void getCellNodes(FE::GlobalIndex /*cell_id*/,
                      std::vector<FE::GlobalIndex>& nodes) const override
    {
        if (type_ == FE::ElementType::Quad4) {
            nodes = {0, 1, 2, 3};
        } else if (type_ == FE::ElementType::Quad8) {
            nodes = {0, 1, 2, 3, 4, 5, 6, 7};
        } else {
            nodes = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        }
    }

    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(
        FE::GlobalIndex /*cell_id*/,
        std::vector<std::array<FE::Real, 3>>& coords) const override
    {
        if (type_ == FE::ElementType::Quad4) {
            coords.assign(nodes_.begin(), nodes_.begin() + 4);
        } else if (type_ == FE::ElementType::Quad8) {
            coords.assign(nodes_.begin(), nodes_.begin() + 8);
        } else {
            coords.assign(nodes_.begin(), nodes_.end());
        }
    }

    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex /*face_id*/,
        FE::GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(FE::GlobalIndex /*face_id*/) const override
    {
        return -1;
    }

    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachOwnedCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachBoundaryFace(
        int /*marker*/,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex, FE::GlobalIndex, FE::GlobalIndex)>
            /*callback*/) const override
    {
    }

private:
    FE::ElementType type_{FE::ElementType::Quad4};
    std::array<std::array<FE::Real, 3>, 9> nodes_{{
        {{-1.0, -1.0, 0.0}},
        {{1.0, -1.0, 0.0}},
        {{1.0, 1.0, 0.0}},
        {{-1.0, 1.0, 0.0}},
        {{0.0, -1.0, 0.0}},
        {{1.0, 0.0, 0.0}},
        {{0.0, 1.0, 0.0}},
        {{-1.0, 0.0, 0.0}},
        {{0.0, 0.0, 0.0}},
    }};
};

class SingleHexMeshAccess final : public FE::assembly::IMeshAccess {
public:
    explicit SingleHexMeshAccess(FE::ElementType type = FE::ElementType::Hex8)
        : type_(type)
    {
    }

    SingleHexMeshAccess(FE::ElementType type,
                        const std::array<FE::Real, 3>& origin,
                        const std::array<FE::Real, 3>& extents)
        : type_(type)
    {
        for (auto& node : nodes_) {
            for (std::size_t d = 0; d < 3u; ++d) {
                node[d] = origin[d] +
                          FE::Real{0.5} * (node[d] + FE::Real{1.0}) *
                              extents[d];
            }
        }
    }

    SingleHexMeshAccess(
        FE::ElementType type,
        const std::array<std::array<FE::Real, 3>, 8>& corner_coordinates)
        : type_(type)
    {
        if (type_ != FE::ElementType::Hex8) {
            throw std::invalid_argument(
                "explicit corner coordinates require a Hex8 cell");
        }
        std::copy(corner_coordinates.begin(),
                  corner_coordinates.end(),
                  nodes_.begin());
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numVertices() const override { return 8; }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool revisionTrackingAvailable() const override { return true; }
    [[nodiscard]] std::uint64_t geometryRevision() const override { return 7; }
    [[nodiscard]] std::uint64_t topologyRevision() const override { return 11; }
    [[nodiscard]] std::uint64_t ownershipRevision() const override { return 13; }
    [[nodiscard]] std::uint64_t fieldLayoutRevision() const override { return 17; }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex /*cell_id*/) const override { return true; }

    [[nodiscard]] FE::ElementType getCellType(FE::GlobalIndex /*cell_id*/) const override
    {
        return type_;
    }

    void getCellNodes(FE::GlobalIndex /*cell_id*/,
                      std::vector<FE::GlobalIndex>& nodes) const override
    {
        if (type_ == FE::ElementType::Hex8) {
            nodes = {0, 1, 2, 3, 4, 5, 6, 7};
        } else if (type_ == FE::ElementType::Hex20) {
            nodes.resize(20u);
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                nodes[i] = static_cast<FE::GlobalIndex>(i);
            }
        } else {
            nodes.resize(nodes_.size());
            for (std::size_t i = 0; i < nodes_.size(); ++i) {
                nodes[i] = static_cast<FE::GlobalIndex>(i);
            }
        }
    }

    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(
        FE::GlobalIndex /*cell_id*/,
        std::vector<std::array<FE::Real, 3>>& coords) const override
    {
        if (type_ == FE::ElementType::Hex8) {
            coords.assign(nodes_.begin(), nodes_.begin() + 8);
        } else if (type_ == FE::ElementType::Hex20) {
            coords.assign(nodes_.begin(), nodes_.begin() + 20);
        } else {
            coords.assign(nodes_.begin(), nodes_.end());
        }
    }

    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex /*face_id*/,
        FE::GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(FE::GlobalIndex /*face_id*/) const override
    {
        return -1;
    }

    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachOwnedCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachBoundaryFace(
        int /*marker*/,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex, FE::GlobalIndex, FE::GlobalIndex)>
            /*callback*/) const override
    {
    }

private:
    FE::ElementType type_{FE::ElementType::Hex8};
    std::array<std::array<FE::Real, 3>, 27> nodes_{{
        {{-1.0, -1.0, -1.0}},
        {{1.0, -1.0, -1.0}},
        {{1.0, 1.0, -1.0}},
        {{-1.0, 1.0, -1.0}},
        {{-1.0, -1.0, 1.0}},
        {{1.0, -1.0, 1.0}},
        {{1.0, 1.0, 1.0}},
        {{-1.0, 1.0, 1.0}},
        {{0.0, -1.0, -1.0}},
        {{1.0, 0.0, -1.0}},
        {{0.0, 1.0, -1.0}},
        {{-1.0, 0.0, -1.0}},
        {{0.0, -1.0, 1.0}},
        {{1.0, 0.0, 1.0}},
        {{0.0, 1.0, 1.0}},
        {{-1.0, 0.0, 1.0}},
        {{-1.0, -1.0, 0.0}},
        {{1.0, -1.0, 0.0}},
        {{1.0, 1.0, 0.0}},
        {{-1.0, 1.0, 0.0}},
        {{0.0, 0.0, -1.0}},
        {{0.0, 0.0, 1.0}},
        {{0.0, -1.0, 0.0}},
        {{1.0, 0.0, 0.0}},
        {{0.0, 1.0, 0.0}},
        {{-1.0, 0.0, 0.0}},
        {{0.0, 0.0, 0.0}},
    }};
};

class SingleUnsupportedMixedCellMeshAccess final : public FE::assembly::IMeshAccess {
public:
    explicit SingleUnsupportedMixedCellMeshAccess(FE::ElementType type)
        : type_(type)
    {
        if (type_ == FE::ElementType::Wedge6) {
            nodes_ = {
                std::array<FE::Real, 3>{0.0, 0.0, 0.0},
                std::array<FE::Real, 3>{1.0, 0.0, 0.0},
                std::array<FE::Real, 3>{0.0, 1.0, 0.0},
                std::array<FE::Real, 3>{0.0, 0.0, 1.0},
                std::array<FE::Real, 3>{1.0, 0.0, 1.0},
                std::array<FE::Real, 3>{0.0, 1.0, 1.0},
            };
        } else {
            nodes_ = {
                std::array<FE::Real, 3>{-1.0, -1.0, 0.0},
                std::array<FE::Real, 3>{1.0, -1.0, 0.0},
                std::array<FE::Real, 3>{1.0, 1.0, 0.0},
                std::array<FE::Real, 3>{-1.0, 1.0, 0.0},
                std::array<FE::Real, 3>{0.0, 0.0, 1.0},
            };
        }
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numVertices() const override
    {
        return static_cast<FE::GlobalIndex>(nodes_.size());
    }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool revisionTrackingAvailable() const override { return true; }
    [[nodiscard]] std::uint64_t geometryRevision() const override { return 7; }
    [[nodiscard]] std::uint64_t topologyRevision() const override { return 11; }
    [[nodiscard]] std::uint64_t ownershipRevision() const override { return 13; }
    [[nodiscard]] std::uint64_t fieldLayoutRevision() const override { return 17; }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex /*cell_id*/) const override { return true; }

    [[nodiscard]] FE::ElementType getCellType(FE::GlobalIndex /*cell_id*/) const override
    {
        return type_;
    }

    void getCellNodes(FE::GlobalIndex /*cell_id*/,
                      std::vector<FE::GlobalIndex>& nodes) const override
    {
        nodes.resize(nodes_.size());
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
            nodes[i] = static_cast<FE::GlobalIndex>(i);
        }
    }

    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(
        FE::GlobalIndex /*cell_id*/,
        std::vector<std::array<FE::Real, 3>>& coords) const override
    {
        coords = nodes_;
    }

    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex /*face_id*/,
        FE::GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(FE::GlobalIndex /*face_id*/) const override
    {
        return -1;
    }

    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachOwnedCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachBoundaryFace(
        int /*marker*/,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex, FE::GlobalIndex, FE::GlobalIndex)>
            /*callback*/) const override
    {
    }

private:
    FE::ElementType type_{FE::ElementType::Wedge6};
    std::vector<std::array<FE::Real, 3>> nodes_{};
};

class SingleTriangleMeshAccess final : public FE::assembly::IMeshAccess {
public:
    explicit SingleTriangleMeshAccess(
        FE::ElementType type = FE::ElementType::Triangle3)
        : type_(type)
    {
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numVertices() const override { return 3; }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool revisionTrackingAvailable() const override { return true; }
    [[nodiscard]] std::uint64_t geometryRevision() const override { return 7; }
    [[nodiscard]] std::uint64_t topologyRevision() const override { return 11; }
    [[nodiscard]] std::uint64_t ownershipRevision() const override { return 13; }
    [[nodiscard]] std::uint64_t fieldLayoutRevision() const override { return 17; }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex /*cell_id*/) const override { return true; }

    [[nodiscard]] FE::ElementType getCellType(FE::GlobalIndex /*cell_id*/) const override
    {
        return type_;
    }

    void getCellNodes(FE::GlobalIndex /*cell_id*/,
                      std::vector<FE::GlobalIndex>& nodes) const override
    {
        if (type_ == FE::ElementType::Triangle3) {
            nodes = {0, 1, 2};
        } else {
            nodes = {0, 1, 2, 3, 4, 5};
        }
    }

    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(
        FE::GlobalIndex /*cell_id*/,
        std::vector<std::array<FE::Real, 3>>& coords) const override
    {
        if (type_ == FE::ElementType::Triangle3) {
            coords.assign(nodes_.begin(), nodes_.begin() + 3);
        } else {
            coords.assign(nodes_.begin(), nodes_.end());
        }
    }

    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex /*face_id*/,
        FE::GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(FE::GlobalIndex /*face_id*/) const override
    {
        return -1;
    }

    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachOwnedCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachBoundaryFace(
        int /*marker*/,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex, FE::GlobalIndex, FE::GlobalIndex)>
            /*callback*/) const override
    {
    }

private:
    FE::ElementType type_{FE::ElementType::Triangle3};
    std::array<std::array<FE::Real, 3>, 6> nodes_{{
        {{0.0, 0.0, 0.0}},
        {{1.0, 0.0, 0.0}},
        {{0.0, 1.0, 0.0}},
        {{0.5, 0.0, 0.0}},
        {{0.5, 0.5, 0.0}},
        {{0.0, 0.5, 0.0}},
    }};
};

class MixedQuadTriangleMeshAccess final : public FE::assembly::IMeshAccess {
public:
    explicit MixedQuadTriangleMeshAccess(bool reverse_cell_iteration = false)
        : reverse_cell_iteration_(reverse_cell_iteration)
    {
    }

    void setFieldLayoutRevision(std::uint64_t revision)
    {
        field_layout_revision_ = revision;
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override { return 2; }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override { return 2; }
    [[nodiscard]] FE::GlobalIndex numVertices() const override { return 7; }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool revisionTrackingAvailable() const override { return true; }
    [[nodiscard]] std::uint64_t geometryRevision() const override { return 7; }
    [[nodiscard]] std::uint64_t topologyRevision() const override { return 11; }
    [[nodiscard]] std::uint64_t ownershipRevision() const override { return 13; }
    [[nodiscard]] std::uint64_t fieldLayoutRevision() const override
    {
        return field_layout_revision_;
    }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex /*cell_id*/) const override { return true; }

    [[nodiscard]] FE::ElementType getCellType(FE::GlobalIndex cell_id) const override
    {
        return cell_id == 0 ? FE::ElementType::Quad4 : FE::ElementType::Triangle3;
    }

    void getCellNodes(FE::GlobalIndex cell_id,
                      std::vector<FE::GlobalIndex>& nodes) const override
    {
        if (cell_id == 0) {
            nodes = {0, 1, 2, 3};
        } else {
            nodes = {4, 5, 6};
        }
    }

    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(
        FE::GlobalIndex cell_id,
        std::vector<std::array<FE::Real, 3>>& coords) const override
    {
        std::vector<FE::GlobalIndex> nodes;
        getCellNodes(cell_id, nodes);
        coords.clear();
        coords.reserve(nodes.size());
        for (const auto node : nodes) {
            coords.push_back(getNodeCoordinates(node));
        }
    }

    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex /*face_id*/,
        FE::GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(FE::GlobalIndex /*face_id*/) const override
    {
        return -1;
    }

    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        if (reverse_cell_iteration_) {
            callback(1);
            callback(0);
        } else {
            callback(0);
            callback(1);
        }
    }

    void forEachOwnedCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        forEachCell(std::move(callback));
    }

    void forEachBoundaryFace(
        int /*marker*/,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex, FE::GlobalIndex, FE::GlobalIndex)>
            /*callback*/) const override
    {
    }

private:
    bool reverse_cell_iteration_{false};
    std::uint64_t field_layout_revision_{17};
    std::array<std::array<FE::Real, 3>, 7> nodes_{{
        {{-1.0, -1.0, 0.0}},
        {{1.0, -1.0, 0.0}},
        {{1.0, 1.0, 0.0}},
        {{-1.0, 1.0, 0.0}},
        {{2.0, 0.0, 0.0}},
        {{3.0, 0.0, 0.0}},
        {{2.0, 1.0, 0.0}},
    }};
};

class MixedQuadTriangleLinearH1Space final : public FE::spaces::FunctionSpace {
public:
    MixedQuadTriangleLinearH1Space()
        : quad_(makeElement(FE::ElementType::Quad4))
        , triangle_(makeElement(FE::ElementType::Triangle3))
    {
    }

    [[nodiscard]] FE::spaces::SpaceType space_type() const noexcept override
    {
        return FE::spaces::SpaceType::H1;
    }
    [[nodiscard]] FE::FieldType field_type() const noexcept override
    {
        return FE::FieldType::Scalar;
    }
    [[nodiscard]] FE::Continuity continuity() const noexcept override
    {
        return FE::Continuity::C0;
    }
    [[nodiscard]] int value_dimension() const noexcept override { return 1; }
    [[nodiscard]] int topological_dimension() const noexcept override { return 2; }
    [[nodiscard]] int polynomial_order() const noexcept override { return 1; }
    [[nodiscard]] int polynomial_order(FE::GlobalIndex /*cell_id*/) const noexcept override
    {
        return 1;
    }
    [[nodiscard]] bool is_variable_order() const noexcept override { return true; }
    [[nodiscard]] FE::ElementType element_type() const noexcept override
    {
        return FE::ElementType::Unknown;
    }
    [[nodiscard]] const FE::elements::Element& element() const noexcept override
    {
        return *quad_;
    }
    [[nodiscard]] const FE::elements::Element& getElement(
        FE::ElementType cell_type,
        FE::GlobalIndex /*cell_id*/) const noexcept override
    {
        return cell_type == FE::ElementType::Triangle3 ? *triangle_ : *quad_;
    }
    [[nodiscard]] std::shared_ptr<const FE::elements::Element> element_ptr()
        const noexcept override
    {
        return quad_;
    }
    [[nodiscard]] std::size_t dofs_per_element() const noexcept override
    {
        return quad_->num_dofs();
    }
    [[nodiscard]] std::size_t dofs_per_element(FE::GlobalIndex cell_id)
        const noexcept override
    {
        return cell_id == 1 ? triangle_->num_dofs() : quad_->num_dofs();
    }

    [[nodiscard]] Value evaluate(const Value& xi,
                                 const std::vector<FE::Real>& coefficients)
        const override
    {
        const auto& elem = elementForCoefficients(coefficients.size());
        std::vector<FE::Real> values(elem.num_dofs(), FE::Real{0});
        elem.basis().evaluate_values(xi, values);

        Value result{};
        for (std::size_t i = 0; i < values.size(); ++i) {
            result[0] += values[i] * coefficients[i];
        }
        return result;
    }

    [[nodiscard]] Gradient evaluate_gradient(
        const Value& xi,
        const std::vector<FE::Real>& coefficients) const override
    {
        const auto& elem = elementForCoefficients(coefficients.size());
        std::vector<FE::basis::Gradient> gradients(elem.num_dofs());
        elem.basis().evaluate_gradients(xi, gradients);

        Gradient result{};
        for (std::size_t i = 0; i < gradients.size(); ++i) {
            for (std::size_t d = 0; d < 3; ++d) {
                result[d] += gradients[i][d] * coefficients[i];
            }
        }
        return result;
    }

private:
    [[nodiscard]] static std::shared_ptr<FE::elements::Element> makeElement(
        FE::ElementType element_type)
    {
        FE::elements::ElementRequest request;
        request.element_type = element_type;
        request.field_type = FE::FieldType::Scalar;
        request.continuity = FE::Continuity::C0;
        request.basis_type = FE::BasisType::Lagrange;
        request.order = 1;
        return FE::elements::ElementFactory::create(request);
    }

    [[nodiscard]] const FE::elements::Element& elementForCoefficients(
        std::size_t coefficient_count) const
    {
        if (coefficient_count == quad_->num_dofs()) {
            return *quad_;
        }
        if (coefficient_count == triangle_->num_dofs()) {
            return *triangle_;
        }
        throw std::invalid_argument(
            "MixedQuadTriangleLinearH1Space: unexpected coefficient count");
    }

    std::shared_ptr<FE::elements::Element> quad_{};
    std::shared_ptr<FE::elements::Element> triangle_{};
};

class ThreeQuadStripMeshAccess final : public FE::assembly::IMeshAccess {
public:
    [[nodiscard]] FE::GlobalIndex numCells() const override { return 3; }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override { return 3; }
    [[nodiscard]] FE::GlobalIndex numVertices() const override { return 8; }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool revisionTrackingAvailable() const override { return true; }
    [[nodiscard]] std::uint64_t geometryRevision() const override { return 7; }
    [[nodiscard]] std::uint64_t topologyRevision() const override { return 11; }
    [[nodiscard]] std::uint64_t ownershipRevision() const override { return 13; }
    [[nodiscard]] std::uint64_t fieldLayoutRevision() const override { return 17; }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex /*cell_id*/) const override
    {
        return true;
    }

    [[nodiscard]] FE::ElementType getCellType(
        FE::GlobalIndex /*cell_id*/) const override
    {
        return FE::ElementType::Quad4;
    }

    void getCellNodes(FE::GlobalIndex cell_id,
                      std::vector<FE::GlobalIndex>& nodes) const override
    {
        if (cell_id == 0) {
            nodes = {0, 1, 5, 4};
        } else if (cell_id == 1) {
            nodes = {1, 2, 6, 5};
        } else {
            nodes = {2, 3, 7, 6};
        }
    }

    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(
        FE::GlobalIndex cell_id,
        std::vector<std::array<FE::Real, 3>>& coords) const override
    {
        std::vector<FE::GlobalIndex> nodes;
        getCellNodes(cell_id, nodes);
        coords.clear();
        coords.reserve(nodes.size());
        for (const auto node : nodes) {
            coords.push_back(getNodeCoordinates(node));
        }
    }

    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex /*face_id*/,
        FE::GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(
        FE::GlobalIndex /*face_id*/) const override
    {
        return -1;
    }

    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
        callback(1);
        callback(2);
    }

    void forEachOwnedCell(
        std::function<void(FE::GlobalIndex)> callback) const override
    {
        forEachCell(std::move(callback));
    }

    void forEachBoundaryFace(
        int /*marker*/,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex, FE::GlobalIndex, FE::GlobalIndex)>
            /*callback*/) const override
    {
    }

private:
    std::array<std::array<FE::Real, 3>, 8> nodes_{{
        {{0.0, 0.0, 0.0}},
        {{1.0, 0.0, 0.0}},
        {{2.0, 0.0, 0.0}},
        {{3.0, 0.0, 0.0}},
        {{0.0, 1.0, 0.0}},
        {{1.0, 1.0, 0.0}},
        {{2.0, 1.0, 0.0}},
        {{3.0, 1.0, 0.0}},
    }};
};

class MixedHexTetraMeshAccess final : public FE::assembly::IMeshAccess {
public:
    explicit MixedHexTetraMeshAccess(bool reverse_cell_iteration = false)
        : reverse_cell_iteration_(reverse_cell_iteration)
    {
    }

    [[nodiscard]] FE::GlobalIndex numCells() const override { return 2; }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override { return 2; }
    [[nodiscard]] FE::GlobalIndex numVertices() const override { return 12; }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool revisionTrackingAvailable() const override { return true; }
    [[nodiscard]] std::uint64_t geometryRevision() const override { return 7; }
    [[nodiscard]] std::uint64_t topologyRevision() const override { return 11; }
    [[nodiscard]] std::uint64_t ownershipRevision() const override { return 13; }
    [[nodiscard]] std::uint64_t fieldLayoutRevision() const override { return 17; }
    [[nodiscard]] bool isOwnedCell(FE::GlobalIndex /*cell_id*/) const override { return true; }

    [[nodiscard]] FE::ElementType getCellType(FE::GlobalIndex cell_id) const override
    {
        return cell_id == 0 ? FE::ElementType::Hex8 : FE::ElementType::Tetra4;
    }

    void getCellNodes(FE::GlobalIndex cell_id,
                      std::vector<FE::GlobalIndex>& nodes) const override
    {
        if (cell_id == 0) {
            nodes = {0, 1, 2, 3, 4, 5, 6, 7};
        } else {
            nodes = {8, 9, 10, 11};
        }
    }

    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(
        FE::GlobalIndex cell_id,
        std::vector<std::array<FE::Real, 3>>& coords) const override
    {
        std::vector<FE::GlobalIndex> nodes;
        getCellNodes(cell_id, nodes);
        coords.clear();
        coords.reserve(nodes.size());
        for (const auto node : nodes) {
            coords.push_back(getNodeCoordinates(node));
        }
    }

    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex /*face_id*/,
        FE::GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(FE::GlobalIndex /*face_id*/) const override
    {
        return -1;
    }

    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        if (reverse_cell_iteration_) {
            callback(1);
            callback(0);
        } else {
            callback(0);
            callback(1);
        }
    }

    void forEachOwnedCell(std::function<void(FE::GlobalIndex)> callback) const override
    {
        forEachCell(std::move(callback));
    }

    void forEachBoundaryFace(
        int /*marker*/,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex, FE::GlobalIndex, FE::GlobalIndex)>
            /*callback*/) const override
    {
    }

private:
    bool reverse_cell_iteration_{false};
    std::array<std::array<FE::Real, 3>, 12> nodes_{{
        {{-1.0, -1.0, -1.0}},
        {{1.0, -1.0, -1.0}},
        {{1.0, 1.0, -1.0}},
        {{-1.0, 1.0, -1.0}},
        {{-1.0, -1.0, 1.0}},
        {{1.0, -1.0, 1.0}},
        {{1.0, 1.0, 1.0}},
        {{-1.0, 1.0, 1.0}},
        {{2.0, 0.0, 0.0}},
        {{3.0, 0.0, 0.0}},
        {{2.0, 1.0, 0.0}},
        {{2.0, 0.0, 1.0}},
    }};
};

class MixedHexTetraLinearH1Space final : public FE::spaces::FunctionSpace {
public:
    MixedHexTetraLinearH1Space()
        : hex_(makeElement(FE::ElementType::Hex8))
        , tetra_(makeElement(FE::ElementType::Tetra4))
    {
    }

    [[nodiscard]] FE::spaces::SpaceType space_type() const noexcept override
    {
        return FE::spaces::SpaceType::H1;
    }
    [[nodiscard]] FE::FieldType field_type() const noexcept override
    {
        return FE::FieldType::Scalar;
    }
    [[nodiscard]] FE::Continuity continuity() const noexcept override
    {
        return FE::Continuity::C0;
    }
    [[nodiscard]] int value_dimension() const noexcept override { return 1; }
    [[nodiscard]] int topological_dimension() const noexcept override { return 3; }
    [[nodiscard]] int polynomial_order() const noexcept override { return 1; }
    [[nodiscard]] int polynomial_order(FE::GlobalIndex /*cell_id*/) const noexcept override
    {
        return 1;
    }
    [[nodiscard]] bool is_variable_order() const noexcept override { return true; }
    [[nodiscard]] FE::ElementType element_type() const noexcept override
    {
        return FE::ElementType::Unknown;
    }
    [[nodiscard]] const FE::elements::Element& element() const noexcept override
    {
        return *hex_;
    }
    [[nodiscard]] const FE::elements::Element& getElement(
        FE::ElementType cell_type,
        FE::GlobalIndex /*cell_id*/) const noexcept override
    {
        return cell_type == FE::ElementType::Tetra4 ? *tetra_ : *hex_;
    }
    [[nodiscard]] std::shared_ptr<const FE::elements::Element> element_ptr()
        const noexcept override
    {
        return hex_;
    }
    [[nodiscard]] std::size_t dofs_per_element() const noexcept override
    {
        return hex_->num_dofs();
    }
    [[nodiscard]] std::size_t dofs_per_element(FE::GlobalIndex cell_id)
        const noexcept override
    {
        return cell_id == 1 ? tetra_->num_dofs() : hex_->num_dofs();
    }

    [[nodiscard]] Value evaluate(const Value& xi,
                                 const std::vector<FE::Real>& coefficients)
        const override
    {
        const auto& elem = elementForCoefficients(coefficients.size());
        std::vector<FE::Real> values(elem.num_dofs(), FE::Real{0});
        elem.basis().evaluate_values(xi, values);

        Value result{};
        for (std::size_t i = 0; i < values.size(); ++i) {
            result[0] += values[i] * coefficients[i];
        }
        return result;
    }

    [[nodiscard]] Gradient evaluate_gradient(
        const Value& xi,
        const std::vector<FE::Real>& coefficients) const override
    {
        const auto& elem = elementForCoefficients(coefficients.size());
        std::vector<FE::basis::Gradient> gradients(elem.num_dofs());
        elem.basis().evaluate_gradients(xi, gradients);

        Gradient result{};
        for (std::size_t i = 0; i < gradients.size(); ++i) {
            for (std::size_t d = 0; d < 3; ++d) {
                result[d] += gradients[i][d] * coefficients[i];
            }
        }
        return result;
    }

private:
    [[nodiscard]] static std::shared_ptr<FE::elements::Element> makeElement(
        FE::ElementType element_type)
    {
        FE::elements::ElementRequest request;
        request.element_type = element_type;
        request.field_type = FE::FieldType::Scalar;
        request.continuity = FE::Continuity::C0;
        request.basis_type = FE::BasisType::Lagrange;
        request.order = 1;
        return FE::elements::ElementFactory::create(request);
    }

    [[nodiscard]] const FE::elements::Element& elementForCoefficients(
        std::size_t coefficient_count) const
    {
        if (coefficient_count == hex_->num_dofs()) {
            return *hex_;
        }
        if (coefficient_count == tetra_->num_dofs()) {
            return *tetra_;
        }
        throw std::invalid_argument(
            "MixedHexTetraLinearH1Space: unexpected coefficient count");
    }

    std::shared_ptr<FE::elements::Element> hex_{};
    std::shared_ptr<FE::elements::Element> tetra_{};
};

[[nodiscard]] FE::systems::SetupInputs makeSingleTetraSetupInputs()
{
    FE::dofs::MeshTopologyInfo topo;
    topo.n_cells = 1;
    topo.n_vertices = 4;
    topo.n_edges = 0;
    topo.n_faces = 0;
    topo.dim = 3;

    topo.cell2vertex_offsets = {0, 4};
    topo.cell2vertex_data = {0, 1, 2, 3};
    topo.vertex_gids = {0, 1, 2, 3};
    topo.cell_gids = {0};
    topo.cell_owner_ranks = {0};

    FE::systems::SetupInputs inputs;
    inputs.topology_override = std::move(topo);
    return inputs;
}

[[nodiscard]] FE::systems::SetupInputs makeSingleQuadSetupInputs()
{
    FE::dofs::MeshTopologyInfo topo;
    topo.n_cells = 1;
    topo.n_vertices = 4;
    topo.n_edges = 0;
    topo.n_faces = 0;
    topo.dim = 2;

    topo.cell2vertex_offsets = {0, 4};
    topo.cell2vertex_data = {0, 1, 2, 3};
    topo.vertex_gids = {0, 1, 2, 3};
    topo.cell_gids = {0};
    topo.cell_owner_ranks = {0};

    FE::systems::SetupInputs inputs;
    inputs.topology_override = std::move(topo);
    return inputs;
}

[[nodiscard]] FE::systems::SetupInputs makeThreeQuadStripSetupInputs()
{
    FE::dofs::MeshTopologyInfo topo;
    topo.n_cells = 3;
    topo.n_vertices = 8;
    topo.n_edges = 0;
    topo.n_faces = 0;
    topo.dim = 2;

    topo.cell2vertex_offsets = {0, 4, 8, 12};
    topo.cell2vertex_data = {0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6};
    topo.vertex_gids = {0, 1, 2, 3, 4, 5, 6, 7};
    topo.cell_gids = {0, 1, 2};
    topo.cell_owner_ranks = {0, 0, 0};

    FE::systems::SetupInputs inputs;
    inputs.topology_override = std::move(topo);
    return inputs;
}

[[nodiscard]] FE::systems::SetupInputs makeSingleHexSetupInputs()
{
    FE::dofs::MeshTopologyInfo topo;
    topo.n_cells = 1;
    topo.n_vertices = 8;
    topo.n_edges = 0;
    topo.n_faces = 0;
    topo.dim = 3;

    topo.cell2vertex_offsets = {0, 8};
    topo.cell2vertex_data = {0, 1, 2, 3, 4, 5, 6, 7};
    topo.vertex_gids = {0, 1, 2, 3, 4, 5, 6, 7};
    topo.cell_gids = {0};
    topo.cell_owner_ranks = {0};

    FE::systems::SetupInputs inputs;
    inputs.topology_override = std::move(topo);
    return inputs;
}

[[nodiscard]] FE::systems::SetupInputs makeSingleTriangleSetupInputs()
{
    FE::dofs::MeshTopologyInfo topo;
    topo.n_cells = 1;
    topo.n_vertices = 3;
    topo.n_edges = 0;
    topo.n_faces = 0;
    topo.dim = 2;

    topo.cell2vertex_offsets = {0, 3};
    topo.cell2vertex_data = {0, 1, 2};
    topo.vertex_gids = {0, 1, 2};
    topo.cell_gids = {0};
    topo.cell_owner_ranks = {0};

    FE::systems::SetupInputs inputs;
    inputs.topology_override = std::move(topo);
    return inputs;
}

[[nodiscard]] FE::systems::SetupInputs makeMixedQuadTriangleSetupInputs()
{
    FE::dofs::MeshTopologyInfo topo;
    topo.n_cells = 2;
    topo.n_vertices = 7;
    topo.n_edges = 7;
    topo.n_faces = 0;
    topo.dim = 2;

    topo.cell2vertex_offsets = {0, 4, 7};
    topo.cell2vertex_data = {0, 1, 2, 3, 4, 5, 6};
    topo.cell2edge_offsets = {0, 4, 7};
    topo.cell2edge_data = {0, 1, 2, 3, 4, 5, 6};
    topo.edge2vertex_data = {
        0, 1,
        1, 2,
        2, 3,
        3, 0,
        4, 5,
        5, 6,
        6, 4,
    };
    topo.vertex_gids = {0, 1, 2, 3, 4, 5, 6};
    topo.edge_gids = {0, 1, 2, 3, 4, 5, 6};
    topo.cell_gids = {0, 1};
    topo.cell_owner_ranks = {0, 0};

    FE::systems::SetupInputs inputs;
    inputs.topology_override = std::move(topo);
    return inputs;
}

[[nodiscard]] FE::systems::SetupInputs makeSingleUnsupportedMixedCellSetupInputs(
    FE::ElementType type)
{
    const FE::GlobalIndex vertex_count =
        type == FE::ElementType::Wedge6 ? 6 : 5;

    FE::dofs::MeshTopologyInfo topo;
    topo.n_cells = 1;
    topo.n_vertices = vertex_count;
    topo.n_edges = 0;
    topo.n_faces = 0;
    topo.dim = 3;

    topo.cell2vertex_offsets = {0, vertex_count};
    topo.cell2vertex_data.reserve(static_cast<std::size_t>(vertex_count));
    topo.vertex_gids.reserve(static_cast<std::size_t>(vertex_count));
    for (FE::GlobalIndex vertex = 0; vertex < vertex_count; ++vertex) {
        topo.cell2vertex_data.push_back(vertex);
        topo.vertex_gids.push_back(vertex);
    }
    topo.cell_gids = {0};
    topo.cell_owner_ranks = {0};

    FE::systems::SetupInputs inputs;
    inputs.topology_override = std::move(topo);
    return inputs;
}

[[nodiscard]] FE::systems::SetupInputs makeMixedHexTetraSetupInputs()
{
    FE::dofs::MeshTopologyInfo topo;
    topo.n_cells = 2;
    topo.n_vertices = 12;
    topo.n_edges = 18;
    topo.n_faces = 10;
    topo.dim = 3;

    topo.cell2vertex_offsets = {0, 8, 12};
    topo.cell2vertex_data = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    topo.cell2edge_offsets = {0, 12, 18};
    topo.cell2edge_data = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
        12, 13, 14, 15, 16, 17,
    };
    topo.edge2vertex_data = {
        0, 1,
        1, 2,
        2, 3,
        3, 0,
        4, 5,
        5, 6,
        6, 7,
        7, 4,
        0, 4,
        1, 5,
        2, 6,
        3, 7,
        8, 9,
        9, 10,
        10, 8,
        8, 11,
        9, 11,
        10, 11,
    };
    topo.cell2face_offsets = {0, 6, 10};
    topo.cell2face_data = {
        0, 1, 2, 3, 4, 5,
        6, 7, 8, 9,
    };
    topo.face2vertex_offsets = {0, 4, 8, 12, 16, 20, 24, 27, 30, 33, 36};
    topo.face2vertex_data = {
        0, 1, 2, 3,
        4, 5, 6, 7,
        0, 1, 5, 4,
        1, 2, 6, 5,
        2, 3, 7, 6,
        3, 0, 4, 7,
        8, 9, 10,
        8, 9, 11,
        9, 10, 11,
        10, 8, 11,
    };
    topo.vertex_gids = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    topo.edge_gids = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                      10, 11, 12, 13, 14, 15, 16, 17};
    topo.face_gids = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    topo.cell_gids = {0, 1};
    topo.cell_owner_ranks = {0, 0};

    FE::systems::SetupInputs inputs;
    inputs.topology_override = std::move(topo);
    return inputs;
}

void setFieldComponentValue(std::vector<FE::Real>& solution,
                            const FE::systems::FESystem& system,
                            FE::FieldId field,
                            FE::GlobalIndex vertex,
                            FE::Real value)
{
    const auto& handler = system.fieldDofHandler(field);
    const auto offset = system.fieldDofOffset(field);
    const auto* entity_map = handler.getEntityDofMap();
    if (entity_map == nullptr) {
        throw std::runtime_error("setFieldComponentValue: field has no entity DOF map");
    }
    const auto dofs = entity_map->getVertexDofs(vertex);
    if (dofs.empty()) {
        throw std::runtime_error("setFieldComponentValue: missing vertex DOF");
    }
    const auto index = static_cast<std::size_t>(dofs.front() + offset);
    if (index >= solution.size()) {
        throw std::runtime_error("setFieldComponentValue: DOF index is out of range");
    }
    solution[index] = value;
}

std::vector<std::string> ruleSignatures(
    const std::vector<FE::geometry::CutQuadratureRule>& rules)
{
    std::vector<std::string> signatures;
    signatures.reserve(rules.size());
    for (const auto& rule : rules) {
        const auto& provenance = rule.provenance;
        signatures.push_back(
            std::to_string(provenance.parent_entity) + "|" +
            std::to_string(static_cast<int>(rule.side)) + "|" +
            provenance.implicit_quadrature_backend + "|" +
            provenance.selected_implicit_quadrature_backend + "|" +
            provenance.cut_topology_id + "|" +
            std::to_string(provenance.cut_topology_revision) + "|" +
            std::to_string(provenance.requested_quadrature_order) + "|" +
            std::to_string(provenance.achieved_quadrature_order) + "|" +
            std::to_string(rule.points.size()));
    }
    return signatures;
}

level_set::LevelSetGeneratedInterfaceResult buildMixedQuadTriangleResult(
    bool reverse_cell_iteration,
    level_set::ImplicitCutQuadratureBackend backend,
    level_set::ImplicitCutFallbackPolicy fallback_policy =
        level_set::ImplicitCutFallbackPolicy::Fail)
{
    const auto mesh =
        std::make_shared<MixedQuadTriangleMeshAccess>(reverse_cell_iteration);
    auto scalar_space = std::make_shared<MixedQuadTriangleLinearH1Space>();

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    system.setup({}, makeMixedQuadTriangleSetupInputs());

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < mesh->numVertices(); ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        const FE::Real value =
            vertex < 4 ? x[0] : x[0] - FE::Real{2.5};
        setFieldComponentValue(solution, system, phi, vertex, value);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = 902;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        backend;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 1;
    options.implicit_cut_fallback_policy = fallback_policy;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    return lifecycle.build(system, options, solution);
}

level_set::LevelSetGeneratedInterfaceResult buildMixedQuadTriangleAutoResult(
    bool reverse_cell_iteration)
{
    return buildMixedQuadTriangleResult(
        reverse_cell_iteration,
        level_set::ImplicitCutQuadratureBackend::Auto);
}

level_set::LevelSetGeneratedInterfaceResult buildMixedHexTetraAutoResult(
    bool reverse_cell_iteration)
{
    const auto mesh =
        std::make_shared<MixedHexTetraMeshAccess>(reverse_cell_iteration);
    auto scalar_space = std::make_shared<MixedHexTetraLinearH1Space>();

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    system.setup({}, makeMixedHexTetraSetupInputs());

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < mesh->numVertices(); ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        const FE::Real value =
            vertex < 8 ? x[0] : x[0] - FE::Real{2.5};
        setFieldComponentValue(solution, system, phi, vertex, value);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = 903;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::Auto;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    return lifecycle.build(system, options, solution);
}

FE::Real integrateVolumeMoment(
    const FE::interfaces::LevelSetInterfaceDomain& domain,
    FE::geometry::CutIntegrationSide side,
    const std::function<FE::Real(const std::array<FE::Real, 3>&)>& moment)
{
    FE::Real value = 0.0;
    for (const auto& rule : domain.volumeQuadratureRules()) {
        if (rule.side != side) {
            continue;
        }
        for (const auto& point : rule.points) {
            value += moment(point.point) * point.weight;
        }
    }
    return value;
}

FE::Real integrateInterfaceMoment(
    const FE::interfaces::LevelSetInterfaceDomain& domain,
    const std::function<FE::Real(const std::array<FE::Real, 3>&)>& moment)
{
    FE::Real value = 0.0;
    for (const auto& rule : domain.interfaceQuadratureRules()) {
        for (const auto& point : rule.points) {
            value += moment(point.point) * point.weight;
        }
    }
    return value;
}

FE::Real vectorNorm(const std::array<FE::Real, 3>& vector)
{
    return std::sqrt(vector[0] * vector[0] +
                     vector[1] * vector[1] +
                     vector[2] * vector[2]);
}

FE::Real vectorDot(const std::array<FE::Real, 3>& a,
                   const std::array<FE::Real, 3>& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

void expectInterfaceNormalsAlignWithGradient(
    const FE::interfaces::LevelSetInterfaceDomain& domain,
    const std::function<std::array<FE::Real, 3>(
        const std::array<FE::Real, 3>&)>& gradient,
    FE::Real minimum_alignment)
{
    const auto interface_rules = domain.interfaceQuadratureRules();
    ASSERT_FALSE(interface_rules.empty());

    std::size_t checked_points = 0u;
    for (const auto& rule : interface_rules) {
        EXPECT_TRUE(rule.curved_geometry);
        for (const auto& point : rule.points) {
            const auto grad_phi = gradient(point.point);
            const FE::Real grad_norm = vectorNorm(grad_phi);
            const FE::Real normal_norm = vectorNorm(point.normal);
            ASSERT_GT(grad_norm, 1.0e-12);
            ASSERT_GT(normal_norm, 1.0e-12);
            EXPECT_NEAR(normal_norm, 1.0, 1.0e-12);
            EXPECT_NEAR(point.gradient_norm, grad_norm, 1.0e-10);
            const FE::Real alignment =
                vectorDot(point.normal, grad_phi) / (normal_norm * grad_norm);
            EXPECT_GE(alignment, minimum_alignment)
                << "point=(" << point.point[0] << ", " << point.point[1]
                << ", " << point.point[2] << ")";
            ++checked_points;
        }
    }
    EXPECT_GT(checked_points, 0u);
}

void expectSingleParentVolumeRulesPartitionMeasure(
    const FE::interfaces::LevelSetInterfaceDomain& domain,
    FE::Real tolerance)
{
    const auto rules = domain.volumeQuadratureRules();
    ASSERT_FALSE(rules.empty());

    const auto parent_cell = rules.front().provenance.parent_entity;
    FE::Real parent_measure = 0.0;
    FE::Real total_measure = 0.0;
    for (const auto& rule : rules) {
        EXPECT_EQ(rule.provenance.parent_entity, parent_cell);
        EXPECT_TRUE(std::isfinite(rule.measure));
        EXPECT_TRUE(std::isfinite(rule.parent_measure));
        EXPECT_GE(rule.measure, 0.0);
        EXPECT_GE(rule.parent_measure, 0.0);
        parent_measure = std::max(parent_measure, rule.parent_measure);
        total_measure += rule.measure;
    }

    EXPECT_GT(parent_measure, 0.0);
    EXPECT_NEAR(total_measure, parent_measure, tolerance);
}

void expectAffineXCutNormalOrientationAndSideConvention(
    const FE::interfaces::LevelSetInterfaceDomain& domain,
    FE::Real cut_coordinate)
{
    constexpr FE::Real normal_tol = 1.0e-12;
    constexpr FE::Real point_tol = 1.0e-11;
    const std::array<FE::Real, 3> grad_phi{{1.0, 0.0, 0.0}};

    std::size_t interface_points = 0u;
    for (const auto& rule : domain.interfaceQuadratureRules()) {
        EXPECT_EQ(rule.kind, FE::geometry::CutQuadratureKind::Interface);
        EXPECT_EQ(rule.side, FE::geometry::CutIntegrationSide::Interface);
        for (const auto& point : rule.points) {
            EXPECT_NEAR(vectorNorm(point.normal), 1.0, normal_tol);
            EXPECT_NEAR(vectorDot(point.normal, grad_phi), 1.0, normal_tol);
            EXPECT_NEAR(point.point[0], cut_coordinate, point_tol);
            EXPECT_LE(std::abs(point.level_set_residual), point_tol);
            ++interface_points;
        }
    }
    EXPECT_GT(interface_points, 0u);

    std::size_t negative_points = 0u;
    std::size_t positive_points = 0u;
    for (const auto& rule : domain.volumeQuadratureRules()) {
        EXPECT_EQ(rule.kind, FE::geometry::CutQuadratureKind::Volume);
        ASSERT_TRUE(rule.side == FE::geometry::CutIntegrationSide::Negative ||
                    rule.side == FE::geometry::CutIntegrationSide::Positive);
        for (const auto& point : rule.points) {
            EXPECT_NEAR(vectorNorm(point.normal), 1.0, normal_tol);
            if (rule.side == FE::geometry::CutIntegrationSide::Negative) {
                EXPECT_NEAR(vectorDot(point.normal, grad_phi), 1.0, normal_tol);
                EXPECT_LE(point.point[0], cut_coordinate + point_tol);
                ++negative_points;
            } else {
                EXPECT_NEAR(vectorDot(point.normal, grad_phi), -1.0, normal_tol);
                EXPECT_GE(point.point[0], cut_coordinate - point_tol);
                ++positive_points;
            }
        }
    }
    EXPECT_GT(negative_points, 0u);
    EXPECT_GT(positive_points, 0u);
}

void expectGeneratedCutRulesAreFinite(
    const FE::interfaces::LevelSetInterfaceDomain& domain)
{
    const auto check_rule =
        [](const FE::geometry::CutQuadratureRule& rule) {
            EXPECT_TRUE(std::isfinite(rule.measure));
            EXPECT_TRUE(std::isfinite(rule.parent_measure));
            EXPECT_TRUE(std::isfinite(rule.volume_fraction));
            EXPECT_GE(rule.measure, 0.0);
            EXPECT_GE(rule.volume_fraction, 0.0);
            EXPECT_LE(rule.volume_fraction, 1.0);
            ASSERT_FALSE(rule.points.empty());
            for (const auto& point : rule.points) {
                EXPECT_TRUE(std::isfinite(point.weight));
                EXPECT_GT(point.weight, 0.0);
                for (int d = 0; d < 3; ++d) {
                    EXPECT_TRUE(std::isfinite(point.point[static_cast<std::size_t>(d)]));
                    EXPECT_TRUE(std::isfinite(point.normal[static_cast<std::size_t>(d)]));
                }
            }
        };

    const auto volume_rules = domain.volumeQuadratureRules();
    ASSERT_FALSE(volume_rules.empty());
    for (const auto& rule : volume_rules) {
        check_rule(rule);
    }

    const auto interface_rules = domain.interfaceQuadratureRules();
    ASSERT_FALSE(interface_rules.empty());
    for (const auto& rule : interface_rules) {
        check_rule(rule);
    }
}

FE::geometry::Matrix3x3 toGeometryMatrix(
    const FE::math::Matrix<FE::Real, 3, 3>& matrix)
{
    FE::geometry::Matrix3x3 out{};
    for (std::size_t i = 0; i < 3u; ++i) {
        for (std::size_t j = 0; j < 3u; ++j) {
            out[i][j] = matrix(i, j);
        }
    }
    return out;
}

FE::math::Vector<FE::Real, 3> toMathPoint(
    const std::array<FE::Real, 3>& point)
{
    FE::math::Vector<FE::Real, 3> out{};
    out[0] = point[0];
    out[1] = point[1];
    out[2] = point[2];
    return out;
}

FE::math::Vector<FE::Real, 3> curvedHexPhysicalPoint(
    const FE::math::Vector<FE::Real, 3>& xi)
{
    constexpr FE::Real sx = 1.25;
    constexpr FE::Real sy = 0.75;
    constexpr FE::Real sz = 1.5;
    constexpr FE::Real bend = 0.35;
    FE::math::Vector<FE::Real, 3> out{};
    out[0] = sx * xi[0];
    out[1] = sy * xi[1];
    out[2] = sz * xi[2] + bend * xi[0] * xi[1];
    return out;
}

std::shared_ptr<FE::geometry::GeometryMapping> makeCurvedHex27Mapping()
{
    std::vector<FE::math::Vector<FE::Real, 3>> nodes;
    nodes.reserve(FE::basis::ReferenceNodeLayout::num_nodes(FE::ElementType::Hex27));
    for (std::size_t i = 0;
         i < FE::basis::ReferenceNodeLayout::num_nodes(FE::ElementType::Hex27);
         ++i) {
        nodes.push_back(curvedHexPhysicalPoint(
            FE::basis::ReferenceNodeLayout::get_node_coords(FE::ElementType::Hex27, i)));
    }

    FE::geometry::MappingRequest request{};
    request.element_type = FE::ElementType::Hex27;
    request.geometry_order = 2;
    request.use_affine = false;
    return FE::geometry::MappingFactory::create(request, nodes);
}

FE::Real mappedVolumeMeasure(
    const FE::geometry::CutQuadratureRule& rule,
    const FE::geometry::GeometryMapping& mapping)
{
    FE::Real measure = 0.0;
    for (const auto& point : rule.points) {
        measure += point.weight *
                   std::abs(mapping.jacobian_determinant(toMathPoint(point.point)));
    }
    return measure;
}

FE::Real mappedInterfaceMeasure(
    const FE::geometry::CutQuadratureRule& rule,
    const FE::geometry::GeometryMapping& mapping)
{
    FE::Real measure = 0.0;
    for (const auto& point : rule.points) {
        const auto xi = toMathPoint(point.point);
        const auto transform =
            FE::geometry::surfaceTransformFromJacobianInverse(
                point.normal,
                point.weight,
                toGeometryMatrix(mapping.jacobian_inverse(xi)),
                mapping.jacobian_determinant(xi));
        measure += transform.measure;
    }
    return measure;
}

FE::Real mappedInterfaceMoment(
    const FE::geometry::CutQuadratureRule& rule,
    const FE::geometry::GeometryMapping& mapping,
    const std::function<FE::Real(
        const FE::math::Vector<FE::Real, 3>&)>& integrand)
{
    FE::Real moment = 0.0;
    for (const auto& point : rule.points) {
        const auto xi = toMathPoint(point.point);
        const auto transform =
            FE::geometry::surfaceTransformFromJacobianInverse(
                point.normal,
                point.weight,
                toGeometryMatrix(mapping.jacobian_inverse(xi)),
                mapping.jacobian_determinant(xi));
        moment += transform.measure * integrand(mapping.map_to_physical(xi));
    }
    return moment;
}

constexpr std::array<FE::Real, 8> reference_gauss_points{{
    -0.9602898564975363,
    -0.7966664774136267,
    -0.5255324099163290,
    -0.1834346424956498,
    0.1834346424956498,
    0.5255324099163290,
    0.7966664774136267,
    0.9602898564975363,
}};

constexpr std::array<FE::Real, 8> reference_gauss_weights{{
    0.1012285362903763,
    0.2223810344533745,
    0.3137066458778873,
    0.3626837833783620,
    0.3626837833783620,
    0.3137066458778873,
    0.2223810344533745,
    0.1012285362903763,
}};

FE::math::Vector<FE::Real, 3> curvedHexQ3PhysicalPoint(
    const FE::math::Vector<FE::Real, 3>& xi)
{
    FE::math::Vector<FE::Real, 3> point{};
    point[0] = FE::Real{1.1} * xi[0] +
               FE::Real{0.05} * xi[0] * xi[0] * xi[0];
    point[1] = FE::Real{0.9} * xi[1];
    point[2] = FE::Real{1.2} * xi[2] + FE::Real{0.15} * xi[0] * xi[1];
    return point;
}

std::shared_ptr<FE::geometry::GeometryMapping> makeCurvedHexQ3Mapping()
{
    const auto reference_nodes =
        FE::basis::ReferenceNodeLayout::get_lagrange_node_coords(
            FE::ElementType::Hex8, 3);
    std::vector<FE::math::Vector<FE::Real, 3>> physical_nodes;
    physical_nodes.reserve(reference_nodes.size());
    for (const auto& xi : reference_nodes) {
        physical_nodes.push_back(curvedHexQ3PhysicalPoint(xi));
    }
    FE::geometry::MappingRequest request{};
    request.element_type = FE::ElementType::Hex8;
    request.geometry_order = 3;
    request.use_affine = false;
    return FE::geometry::MappingFactory::create(request, physical_nodes);
}

FE::Real expectedCurvedHexMidplaneArea()
{
    constexpr FE::Real sx = 1.25;
    constexpr FE::Real sy = 0.75;
    constexpr FE::Real bend = 0.35;
    constexpr std::array<FE::Real, 5> points{{
        -0.9061798459386640,
        -0.5384693101056831,
        0.0,
        0.5384693101056831,
        0.9061798459386640,
    }};
    constexpr std::array<FE::Real, 5> weights{{
        0.2369268850561891,
        0.4786286704993665,
        0.5688888888888889,
        0.4786286704993665,
        0.2369268850561891,
    }};

    FE::Real area = 0.0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        for (std::size_t j = 0; j < points.size(); ++j) {
            const FE::Real xi = points[i];
            const FE::Real eta = points[j];
            const FE::Real density =
                std::sqrt((sx * sy) * (sx * sy) +
                          (bend * sy * eta) * (bend * sy * eta) +
                          (bend * sx * xi) * (bend * sx * xi));
            area += weights[i] * weights[j] * density;
        }
    }
    return area;
}

FE::Real ellipsePerimeterReference(FE::Real semi_major, FE::Real semi_minor)
{
    constexpr int intervals = 4096;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const FE::Real h = 2.0 * pi / static_cast<FE::Real>(intervals);
    const auto density = [semi_major, semi_minor](FE::Real theta) {
        const FE::Real s = std::sin(theta);
        const FE::Real c = std::cos(theta);
        return std::sqrt(semi_major * semi_major * s * s +
                         semi_minor * semi_minor * c * c);
    };

    FE::Real sum = density(0.0) + density(2.0 * pi);
    for (int i = 1; i < intervals; ++i) {
        sum += (i % 2 == 0 ? 2.0 : 4.0) * density(h * static_cast<FE::Real>(i));
    }
    return h * sum / 3.0;
}

FE::Real prolateSpheroidSurfaceArea(FE::Real axis_x, FE::Real axis_y)
{
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const FE::Real eccentricity =
        std::sqrt(FE::Real{1.0} - (axis_y * axis_y) / (axis_x * axis_x));
    if (eccentricity < FE::Real{1.0e-14}) {
        return FE::Real{4.0} * pi * axis_x * axis_x;
    }
    return FE::Real{2.0} * pi * axis_y * axis_y *
           (FE::Real{1.0} +
            axis_x * std::asin(eccentricity) / (axis_y * eccentricity));
}

level_set::LevelSetGeneratedInterfaceResult buildSingleQuadCircleCut(
    FE::ElementType element_type,
    int level_set_order,
    int subdivision_depth,
    int interface_order,
    int volume_order,
    int interface_marker,
    FE::Real radius = 0.5,
    level_set::ImplicitCutFallbackPolicy fallback_policy =
        level_set::ImplicitCutFallbackPolicy::Fail)
{
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(element_type);
    auto scalar_space = FE::spaces::Space(FE::spaces::SpaceType::H1,
                                          mesh,
                                          level_set_order,
                                          /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    system.setup({}, makeSingleQuadSetupInputs());

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            x[0] * x[0] + x[1] * x[1] - radius * radius;
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_max_subdivision_depth = subdivision_depth;
    options.interface_quadrature_order = interface_order;
    options.volume_quadrature_order = volume_order;
    options.implicit_cut_fallback_policy = fallback_policy;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    return lifecycle.build(system, options, solution);
}

level_set::LevelSetGeneratedInterfaceResult buildSingleQuadEllipseCut(
    FE::Real semi_major,
    FE::Real semi_minor,
    int subdivision_depth,
    int interface_order,
    int volume_order,
    int interface_marker,
    bool require_production_qualified_backend = false,
    FE::Real constant_shift = 0.0,
    FE::Real* represented_tangent_value = nullptr)
{
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad9);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    system.setup({}, makeSingleQuadSetupInputs());

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            x[0] * x[0] / (semi_major * semi_major) +
            x[1] * x[1] / (semi_minor * semi_minor) - 1.0 +
            constant_shift;
    }
    if (represented_tangent_value != nullptr) {
        const auto evaluator =
            level_set::makeLevelSetCellEvaluator(system, phi, solution);
        *represented_tangent_value =
            evaluator.evaluate(0, {{0.0, -semi_minor, 0.0}}).value;
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_max_subdivision_depth = subdivision_depth;
    options.interface_quadrature_order = interface_order;
    options.volume_quadrature_order = volume_order;
    options.require_production_qualified_implicit_cut_backend =
        require_production_qualified_backend;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    return lifecycle.build(system, options, solution);
}

level_set::LevelSetGeneratedInterfaceResult buildSingleQuadSayeCut(
    const std::function<FE::Real(const std::array<FE::Real, 3>&)>& level_set_function,
    int subdivision_depth,
    int interface_order,
    int volume_order,
    int interface_marker,
    level_set::ImplicitCutFallbackPolicy fallback_policy =
        level_set::ImplicitCutFallbackPolicy::Fail,
    bool require_production_qualified = false,
    FE::geometry::CutIntegrationSide aligned_parent_side = FE::geometry::CutIntegrationSide::Interface)
{
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad9);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    system.setup({}, makeSingleQuadSetupInputs());

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            level_set_function(x);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.require_production_qualified_implicit_cut_backend = require_production_qualified;
    options.aligned_zero_interface_parent_side = aligned_parent_side;
    options.implicit_cut_max_subdivision_depth = subdivision_depth;
    options.interface_quadrature_order = interface_order;
    options.volume_quadrature_order = volume_order;
    options.implicit_cut_fallback_policy = fallback_policy;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    return lifecycle.build(system, options, solution);
}

level_set::LevelSetGeneratedInterfaceResult
buildSingleQuad9LinearCornerEvaluatorNormalFlipCut()
{
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad9);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    system.setup({}, makeSingleQuadSetupInputs());

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        FE::Real value = x[1];
        if (std::abs(x[0]) < FE::Real{1.0e-14} &&
            std::abs(x[1] + FE::Real{1.0}) < FE::Real{1.0e-14}) {
            value = FE::Real{3.0};
        } else if (std::abs(x[0]) < FE::Real{1.0e-14} &&
                   std::abs(x[1] - FE::Real{1.0}) < FE::Real{1.0e-14}) {
            value = FE::Real{-3.0};
        }
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] = value;
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = 980;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::LinearCorner;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::LinearCorner;
    options.interface_quadrature_order = 0;
    options.volume_quadrature_order = 1;
    options.allow_corner_linearized_geometry = true;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    return lifecycle.build(system, options, solution);
}

level_set::LevelSetGeneratedInterfaceResult buildSingleHexSayeCut(
    const std::function<FE::Real(const std::array<FE::Real, 3>&)>& level_set_function,
    int subdivision_depth,
    int interface_order,
    int volume_order,
    int interface_marker,
    level_set::ImplicitCutFallbackPolicy fallback_policy =
        level_set::ImplicitCutFallbackPolicy::LinearCorner)
{
    const auto mesh = std::make_shared<SingleHexMeshAccess>(FE::ElementType::Hex27);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    system.setup({}, makeSingleHexSetupInputs());

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            level_set_function(x);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_max_subdivision_depth = subdivision_depth;
    options.interface_quadrature_order = interface_order;
    options.volume_quadrature_order = volume_order;
    options.implicit_cut_fallback_policy = fallback_policy;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    return lifecycle.build(system, options, solution);
}

level_set::LevelSetGeneratedInterfaceResult buildSingleTriangleHighOrderSubcellCut(
    const std::function<FE::Real(const std::array<FE::Real, 3>&)>& level_set_function,
    int interface_marker,
    int subdivision_depth = 3,
    int interface_order = 1,
    int volume_order = 2,
    FE::ElementType element_type = FE::ElementType::Triangle6,
    int level_set_order = 2,
    FE::Real isovalue = 0.0)
{
    const auto mesh =
        std::make_shared<SingleTriangleMeshAccess>(element_type);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1,
                          mesh,
                          level_set_order,
                          /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    system.setup({}, makeSingleTriangleSetupInputs());

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            level_set_function(x);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.isovalue = isovalue;
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::HighOrderSubcell;
    options.implicit_cut_max_subdivision_depth = subdivision_depth;
    options.interface_quadrature_order = interface_order;
    options.volume_quadrature_order = volume_order;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    return lifecycle.build(system, options, solution);
}

level_set::LevelSetGeneratedInterfaceResult buildSingleTetraHighOrderSubcellCut(
    const std::function<FE::Real(const std::array<FE::Real, 3>&)>& level_set_function,
    int interface_marker,
    int subdivision_depth,
    int interface_order,
    int volume_order)
{
    const auto mesh = std::make_shared<SingleTetra10GeometryMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    system.setup({}, makeSingleTetraSetupInputs());

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            level_set_function(x);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::HighOrderSubcell;
    options.implicit_cut_max_subdivision_depth = subdivision_depth;
    options.interface_quadrature_order = interface_order;
    options.volume_quadrature_order = volume_order;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    return lifecycle.build(system, options, solution);
}

int affineFixtureLevelSetOrder(FE::ElementType element_type)
{
    switch (element_type) {
    case FE::ElementType::Quad8:
    case FE::ElementType::Quad9:
    case FE::ElementType::Triangle6:
    case FE::ElementType::Tetra10:
    case FE::ElementType::Hex20:
    case FE::ElementType::Hex27:
        return 2;
    default:
        return 1;
    }
}

std::shared_ptr<FE::spaces::FunctionSpace> makeAffineFixtureScalarSpace(
    FE::ElementType element_type,
    const std::shared_ptr<FE::assembly::IMeshAccess>& mesh)
{
    if (element_type == FE::ElementType::Quad8 ||
        element_type == FE::ElementType::Hex20) {
        FE::spaces::SpaceRequest request{};
        request.space_type = FE::spaces::SpaceType::H1;
        request.element.element_type = element_type;
        request.element.basis_type = FE::BasisType::Serendipity;
        request.element.field_type = FE::FieldType::Scalar;
        request.element.continuity = FE::Continuity::C0;
        request.element.order = affineFixtureLevelSetOrder(element_type);
        return FE::spaces::Space(request);
    }

    return FE::spaces::Space(FE::spaces::SpaceType::H1,
                             mesh,
                             affineFixtureLevelSetOrder(element_type),
                             /*components=*/1);
}

level_set::LevelSetGeneratedInterfaceResult buildSayeAffineHyperrectangleCut(
    FE::ElementType element_type,
    int interface_marker,
    FE::Real cut_coordinate,
    int subdivision_depth = 3,
    int interface_order = 1,
    int volume_order = 2,
    bool require_production_qualified_backend = false,
    FE::Real phase_sign = FE::Real{1.0})
{
    const bool is_2d = element_type == FE::ElementType::Quad4 ||
                       element_type == FE::ElementType::Quad8 ||
                       element_type == FE::ElementType::Quad9;
    std::shared_ptr<FE::assembly::IMeshAccess> mesh =
        is_2d ? std::static_pointer_cast<FE::assembly::IMeshAccess>(
                    std::make_shared<SingleQuadMeshAccess>(element_type))
              : std::static_pointer_cast<FE::assembly::IMeshAccess>(
                    std::make_shared<SingleHexMeshAccess>(element_type));
    auto scalar_space = makeAffineFixtureScalarSpace(element_type, mesh);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    system.setup({}, is_2d ? makeSingleQuadSetupInputs()
                           : makeSingleHexSetupInputs());

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            phase_sign * (x[0] - cut_coordinate);
    }
    const FE::GlobalIndex vertex_count = is_2d ? 4 : 8;
    for (FE::GlobalIndex vertex = 0; vertex < vertex_count; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               phase_sign * (x[0] - cut_coordinate));
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_max_subdivision_depth = subdivision_depth;
    options.interface_quadrature_order = interface_order;
    options.volume_quadrature_order = volume_order;
    options.require_production_qualified_implicit_cut_backend =
        require_production_qualified_backend;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    return lifecycle.build(system, options, solution);
}

level_set::LevelSetGeneratedInterfaceResult buildHighOrderSubcellAffineSimplexCut(
    FE::ElementType element_type,
    int interface_marker,
    FE::Real cut_coordinate,
    int subdivision_depth = 3,
    int interface_order = 1,
    int volume_order = 2,
    bool require_production_qualified_backend = false)
{
    const bool is_2d = element_type == FE::ElementType::Triangle3 ||
                       element_type == FE::ElementType::Triangle6;
    std::shared_ptr<FE::assembly::IMeshAccess> mesh;
    if (element_type == FE::ElementType::Triangle3 ||
        element_type == FE::ElementType::Triangle6) {
        mesh = std::make_shared<SingleTriangleMeshAccess>(element_type);
    } else if (element_type == FE::ElementType::Tetra10) {
        mesh = std::make_shared<SingleTetra10GeometryMeshAccess>();
    } else {
        mesh = std::make_shared<SingleTetraMeshAccess>();
    }

    auto scalar_space = makeAffineFixtureScalarSpace(element_type, mesh);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    system.setup({}, is_2d ? makeSingleTriangleSetupInputs()
                           : makeSingleTetraSetupInputs());

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            x[0] - cut_coordinate;
    }
    const FE::GlobalIndex vertex_count = is_2d ? 3 : 4;
    for (FE::GlobalIndex vertex = 0; vertex < vertex_count; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] - cut_coordinate);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::HighOrderSubcell;
    options.implicit_cut_max_subdivision_depth = subdivision_depth;
    options.interface_quadrature_order = interface_order;
    options.volume_quadrature_order = volume_order;
    options.require_production_qualified_implicit_cut_backend =
        require_production_qualified_backend;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    return lifecycle.build(system, options, solution);
}

class CutMeasureAssemblyKernel final : public FE::assembly::AssemblyKernel {
public:
    [[nodiscard]] FE::assembly::RequiredData getRequiredData() const override
    {
        return FE::assembly::RequiredData::IntegrationWeights;
    }

    void computeCell(const FE::assembly::AssemblyContext& ctx,
                     FE::assembly::KernelOutput& output) override
    {
        integrate(ctx, output);
    }

    void computeBoundaryFace(const FE::assembly::AssemblyContext& ctx,
                             int /*boundary_marker*/,
                             FE::assembly::KernelOutput& output) override
    {
        integrate(ctx, output);
    }

    [[nodiscard]] bool hasBoundaryFace() const noexcept override { return true; }

private:
    static void integrate(const FE::assembly::AssemblyContext& ctx,
                          FE::assembly::KernelOutput& output)
    {
        output.reserve(/*n_test=*/1, /*n_trial=*/0, /*need_matrix=*/false,
                       /*need_vector=*/true);
        for (FE::LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
            output.vectorEntry(0) += ctx.integrationWeight(q);
        }
    }
};

/** Integrate one against a nodal test basis.  Summing the assembled vector
 * uses partition of unity and therefore reports the physical cut volume after
 * StandardAssembler has mapped a reference-frame generated rule. */
class PhysicalCutVolumeMeasureKernel final
    : public FE::assembly::AssemblyKernel {
public:
    [[nodiscard]] FE::assembly::RequiredData getRequiredData() const override
    {
        return FE::assembly::RequiredData::BasisValues |
               FE::assembly::RequiredData::IntegrationWeights;
    }

    void computeCell(const FE::assembly::AssemblyContext& ctx,
                     FE::assembly::KernelOutput& output) override
    {
        const auto n_test = ctx.numTestDofs();
        output.reserve(n_test,
                       ctx.numTrialDofs(),
                       /*need_matrix=*/false,
                       /*need_vector=*/true);
        for (FE::LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
            const auto weight = ctx.integrationWeight(q);
            for (FE::LocalIndex i = 0; i < n_test; ++i) {
                output.vectorEntry(i) += weight * ctx.basisValue(i, q);
            }
        }
    }
};

void populateMeasureAssemblyContext(
    const FE::geometry::CutQuadratureRule& rule,
    FE::assembly::AssemblyContext& ctx)
{
    std::vector<std::array<FE::Real, 3>> points;
    std::vector<std::array<FE::Real, 3>> normals;
    std::vector<FE::Real> weights;
    points.reserve(rule.points.size());
    normals.reserve(rule.points.size());
    weights.reserve(rule.points.size());
    for (const auto& point : rule.points) {
        points.push_back(point.point);
        normals.push_back(point.normal);
        weights.push_back(point.weight);
    }
    ctx.setQuadratureData(points, weights);
    ctx.setPhysicalPoints(points);
    ctx.setIntegrationWeights(weights);
    ctx.setNormals(normals);
}

} // namespace

class LevelSetInterfaceLifecycleCoefficientPolicy
    : public ::testing::TestWithParam<FE::ElementType> {
protected:
    using Policy = FE::interfaces::LevelSetCoefficientClassificationPolicy;

    void SetUp() override
    {
        if (GetParam() == FE::ElementType::Triangle3) {
            mesh_ = std::make_shared<SingleTriangleMeshAccess>();
        } else {
            mesh_ = std::make_shared<SingleTetraMeshAccess>();
        }
        auto space = FE::spaces::Space(
            FE::spaces::SpaceType::H1, mesh_, /*order=*/1, /*components=*/1);
        system_ = std::make_unique<FE::systems::FESystem>(mesh_);
        phi_ = system_->addField(FE::systems::FieldSpec{
            .name = "phi", .space = space, .components = 1});
        system_->setup({}, mesh_->dimension() == 2
                               ? makeSingleTriangleSetupInputs()
                               : makeSingleTetraSetupInputs());
        solution_.resize(
            static_cast<std::size_t>(system_->dofHandler().getNumDofs()));
        options_.level_set_field_name = "phi";
        options_.domain_id = "coefficient-policy";
        options_.requested_interface_marker = 876;
        options_.interface_quadrature_order = 2;
        options_.volume_quadrature_order = 2;
    }

    void setCut(FE::Real scale)
    {
        for (FE::GlobalIndex vertex = 0; vertex < mesh_->numVertices(); ++vertex) {
            const auto x = mesh_->getNodeCoordinates(vertex);
            setFieldComponentValue(solution_, *system_, phi_, vertex,
                                   scale * (x[0] + x[1] + x[2] - 0.5));
        }
    }

    void setFullCell(FE::Real value)
    {
        for (FE::GlobalIndex vertex = 0; vertex < mesh_->numVertices(); ++vertex) {
            setFieldComponentValue(solution_, *system_, phi_, vertex, value);
        }
    }

    void expectMetadata(const level_set::LevelSetGeneratedInterfaceResult& result,
                        Policy policy) const
    {
        const auto band = policy == Policy::ExactRepresentedZero
                              ? FE::Real{0.0} : options_.tolerance;
        const auto& request = result.domain.request();
        EXPECT_EQ(request.coefficient_classification_policy, policy);
        EXPECT_DOUBLE_EQ(request.resolvedCoefficientClassificationBand(), band);
        EXPECT_DOUBLE_EQ(request.tolerance, options_.tolerance);
        const auto check_rules = [&](const auto& rules) {
            for (const auto& rule : rules) {
                EXPECT_EQ(rule.provenance.coefficient_classification_policy, policy);
                EXPECT_DOUBLE_EQ(rule.provenance.coefficient_classification_band, band);
                EXPECT_EQ(rule.provenance.predicate_policy_key,
                          request.quadrature_policy_key);
                EXPECT_EQ(rule.provenance.source_value_revision,
                          result.value_revision);
            }
        };
        check_rules(result.domain.interfaceQuadratureRules());
        check_rules(result.domain.volumeQuadratureRules());
    }

    void expectFullZeroCell(const level_set::LevelSetGeneratedInterfaceResult& result) const
    {
        ASSERT_TRUE(result.success) << result.diagnostic;
        EXPECT_EQ(result.summary.active_fragment_count, 0u);
        EXPECT_TRUE(result.domain.interfaceQuadratureRules().empty());
        EXPECT_DOUBLE_EQ(result.summary.measure, 0.0);
        EXPECT_EQ(result.summary.active_volume_region_count, 1u);
        ASSERT_EQ(result.domain.volumeRegions().size(), 1u);
        const auto& region = result.domain.volumeRegions().front();
        EXPECT_TRUE(region.full_cell_equivalent);
        EXPECT_EQ(region.side, FE::geometry::CutIntegrationSide::Negative);
        const FE::Real full_measure = mesh_->dimension() == 2 ? 0.5 : 1.0 / 6.0;
        EXPECT_NEAR(result.summary.negative_volume_measure, full_measure, 1.0e-14);
        EXPECT_DOUBLE_EQ(result.summary.positive_volume_measure, 0.0);
    }

    void expectCut(const level_set::LevelSetGeneratedInterfaceResult& result) const
    {
        ASSERT_TRUE(result.success) << result.diagnostic;
        const bool triangle = mesh_->dimension() == 2;
        EXPECT_NEAR(result.summary.measure,
                    triangle ? std::sqrt(0.5) : std::sqrt(3.0) / 8.0, 1.0e-12);
        EXPECT_NEAR(result.summary.negative_volume_measure,
                    triangle ? 0.125 : 1.0 / 48.0, 1.0e-12);
        EXPECT_NEAR(result.summary.positive_volume_measure,
                    triangle ? 0.375 : 7.0 / 48.0, 1.0e-12);
        EXPECT_EQ(result.summary.active_fragment_count, 1u);
        EXPECT_EQ(result.summary.active_volume_region_count, 2u);
        ASSERT_EQ(result.domain.fragments().size(), 1u);
        const auto& fragment = result.domain.fragments().front();
        std::vector<std::array<FE::Real, 3>> expected{
            {{0.5, 0.0, 0.0}}, {{0.0, 0.5, 0.0}}};
        if (!triangle) {
            expected.push_back({{0.0, 0.0, 0.5}});
        }
        std::vector<std::array<FE::Real, 3>> support;
        for (const auto& vertex : fragment.vertices) {
            support.push_back(vertex.point);
            for (std::size_t d = 0; d < 3u; ++d) {
                EXPECT_NEAR(vertex.parent_coordinate[d], vertex.point[d], 1.0e-12);
            }
        }
        std::sort(support.begin(), support.end());
        std::sort(expected.begin(), expected.end());
        ASSERT_EQ(support.size(), expected.size());
        for (std::size_t i = 0; i < support.size(); ++i) {
            for (std::size_t d = 0; d < 3u; ++d) {
                EXPECT_NEAR(support[i][d], expected[i][d], 1.0e-12);
            }
        }
    }

    std::shared_ptr<FE::assembly::IMeshAccess> mesh_;
    std::unique_ptr<FE::systems::FESystem> system_;
    FE::FieldId phi_{FE::INVALID_FIELD_ID};
    std::vector<FE::Real> solution_;
    level_set::LevelSetGeneratedInterfaceOptions options_;
};

TEST_P(LevelSetInterfaceLifecycleCoefficientPolicy, ExactCutsAreScaleInvariant)
{
    options_.coefficient_classification_policy = Policy::ExactRepresentedZero;
    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    std::uint64_t policy_key = 0u;
    for (const auto scale : {1.0e-14, 1.0, 1.0e14}) {
        SCOPED_TRACE(scale);
        setCut(scale);
        const auto result = lifecycle.build(*system_, options_, solution_);
        expectCut(result);
        expectMetadata(result, Policy::ExactRepresentedZero);
        EXPECT_EQ(result.cell_cache_misses, 1u);
        if (policy_key != 0u) {
            EXPECT_EQ(result.domain.request().quadrature_policy_key, policy_key);
        }
        policy_key = result.domain.request().quadrature_policy_key;
    }
}

TEST_P(LevelSetInterfaceLifecycleCoefficientPolicy, LegacyDefaultRetainsAbsoluteBand)
{
    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    for (const auto scale : {1.0e-14, 1.0, 1.0e14}) {
        SCOPED_TRACE(scale);
        setCut(scale);
        const auto result = lifecycle.build(*system_, options_, solution_);
        expectMetadata(result, Policy::LegacyAbsoluteBand);
        if (scale == 1.0e-14) {
            expectFullZeroCell(result);
        } else {
            expectCut(result);
        }
        auto explicit_legacy = options_;
        explicit_legacy.coefficient_classification_policy = Policy::LegacyAbsoluteBand;
        const auto repeated = lifecycle.build(*system_, explicit_legacy, solution_);
        EXPECT_EQ(repeated.domain_cache_hits, 1u);
        EXPECT_EQ(repeated.domain.request().quadrature_policy_key,
                  result.domain.request().quadrature_policy_key);
        EXPECT_DOUBLE_EQ(repeated.summary.measure, result.summary.measure);
    }
}

TEST_P(LevelSetInterfaceLifecycleCoefficientPolicy,
       ExactFullCellsReuseAcrossCoefficientScales)
{
    options_.coefficient_classification_policy = Policy::ExactRepresentedZero;
    for (const auto sign : {-1.0, 1.0}) {
        level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
        for (const auto scale : {1.0e-14, 1.0, 1.0e14}) {
            SCOPED_TRACE(sign * scale);
            setFullCell(sign * scale);
            const auto result = lifecycle.build(*system_, options_, solution_);
            ASSERT_TRUE(result.success) << result.diagnostic;
            expectMetadata(result, Policy::ExactRepresentedZero);
            EXPECT_EQ(result.linear_full_cell_fast_path_count, 1u);
            EXPECT_EQ(result.summary.active_fragment_count, 0u);
            EXPECT_EQ(result.summary.active_volume_region_count, 1u);
            const FE::Real full_measure = mesh_->dimension() == 2 ? 0.5 : 1.0 / 6.0;
            EXPECT_NEAR(result.summary.negative_volume_measure,
                        sign < 0.0 ? full_measure : 0.0, 1.0e-12);
            EXPECT_NEAR(result.summary.positive_volume_measure,
                        sign > 0.0 ? full_measure : 0.0, 1.0e-12);
            EXPECT_EQ(result.domain_cache_hits, scale == 1.0e-14 ? 0u : 1u);
            EXPECT_EQ(result.cell_cache_misses, scale == 1.0e-14 ? 1u : 0u);
            ASSERT_EQ(result.domain.volumeRegions().size(), 1u);
            EXPECT_DOUBLE_EQ(result.domain.volumeRegions().front().min_level_set_value,
                             sign * scale);
            EXPECT_DOUBLE_EQ(result.domain.volumeRegions().front().max_level_set_value,
                             sign * scale);
        }
    }
}

TEST_P(LevelSetInterfaceLifecycleCoefficientPolicy, PolicyTransitionsInvalidateDomainCache)
{
    setCut(1.0e-14);
    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    std::uint64_t exact_key = 0u;
    for (const auto policy : {Policy::ExactRepresentedZero,
                              Policy::LegacyAbsoluteBand,
                              Policy::ExactRepresentedZero}) {
        SCOPED_TRACE(static_cast<int>(policy));
        options_.coefficient_classification_policy = policy;
        const auto result = lifecycle.build(*system_, options_, solution_);
        expectMetadata(result, policy);
        EXPECT_EQ(result.domain_cache_hits, 0u);
        EXPECT_EQ(result.cell_cache_hits, 0u);
        EXPECT_EQ(result.cell_cache_misses, 1u);
        if (policy == Policy::ExactRepresentedZero) {
            expectCut(result);
            if (exact_key != 0u) {
                EXPECT_EQ(result.domain.request().quadrature_policy_key, exact_key);
            }
            exact_key = result.domain.request().quadrature_policy_key;
        } else {
            expectFullZeroCell(result);
            EXPECT_NE(result.domain.request().quadrature_policy_key, exact_key);
        }
        const auto repeated = lifecycle.build(*system_, options_, solution_);
        EXPECT_EQ(repeated.domain_cache_hits, 1u);
        EXPECT_EQ(repeated.cell_cache_misses, 0u);
        expectMetadata(repeated, policy);
    }
}

TEST_P(LevelSetInterfaceLifecycleCoefficientPolicy,
       ExactUnchangedAndSideOnlyRequestsReuseDomain)
{
    setCut(1.0e-14);
    options_.coefficient_classification_policy = Policy::ExactRepresentedZero;
    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto initial = lifecycle.build(*system_, options_, solution_);
    expectCut(initial);
    for (const auto side : {FE::geometry::CutIntegrationSide::Negative,
                            FE::geometry::CutIntegrationSide::Positive}) {
        const auto repeated = lifecycle.build(*system_, options_, solution_);
        expectCut(repeated);
        expectMetadata(repeated, Policy::ExactRepresentedZero);
        EXPECT_EQ(repeated.domain_cache_hits, 1u);
        EXPECT_EQ(repeated.cell_cache_misses, 0u);
        EXPECT_EQ(repeated.cell_refresh_candidate_count, 0u);
        EXPECT_DOUBLE_EQ(repeated.backend_elapsed_seconds, 0.0);
        EXPECT_EQ(repeated.domain.request().quadrature_policy_key,
                  initial.domain.request().quadrature_policy_key);
        FE::assembly::CutIntegrationContext context;
        context.addGeneratedInterfaceDomain(repeated.domain, side);
        EXPECT_FALSE(context.generatedVolumeRulesForMarkerAndSide(
            options_.requested_interface_marker, side).empty());
        const auto other_side = side == FE::geometry::CutIntegrationSide::Negative
                                    ? FE::geometry::CutIntegrationSide::Positive
                                    : FE::geometry::CutIntegrationSide::Negative;
        EXPECT_TRUE(context.generatedVolumeRulesForMarkerAndSide(
            options_.requested_interface_marker, other_side).empty());
    }
}

TEST_P(LevelSetInterfaceLifecycleCoefficientPolicy, RejectsInvalidAndUnsupportedPolicy)
{
    setFullCell(1.0);
    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto initial = lifecycle.build(*system_, options_, solution_);
    ASSERT_TRUE(initial.success) << initial.diagnostic;
    options_.coefficient_classification_policy = static_cast<Policy>(255);
    EXPECT_THROW((void)lifecycle.build(*system_, options_, solution_),
                 std::invalid_argument);
    EXPECT_EQ(lifecycle.valueRevision(), initial.value_revision);

    for (const auto backend : {level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
                               level_set::ImplicitCutQuadratureBackend::Auto}) {
        for (const auto fallback : {level_set::ImplicitCutFallbackPolicy::Fail,
                                    level_set::ImplicitCutFallbackPolicy::LinearCorner}) {
            options_.geometry_mode =
                level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
            options_.implicit_cut_quadrature_backend = backend;
            options_.implicit_cut_fallback_policy = fallback;
            options_.coefficient_classification_policy = Policy::LegacyAbsoluteBand;
            const auto legacy = lifecycle.build(*system_, options_, solution_);
            ASSERT_TRUE(legacy.success) << legacy.diagnostic;
            options_.coefficient_classification_policy = Policy::ExactRepresentedZero;
            EXPECT_THROW((void)lifecycle.build(*system_, options_, solution_),
                         std::invalid_argument);
            EXPECT_EQ(lifecycle.valueRevision(), legacy.value_revision);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    SimplexCells, LevelSetInterfaceLifecycleCoefficientPolicy,
    ::testing::Values(FE::ElementType::Triangle3, FE::ElementType::Tetra4),
    [](const ::testing::TestParamInfo<FE::ElementType>& info) {
        return info.param == FE::ElementType::Triangle3 ? "Triangle3" : "Tetra4";
    });

TEST(LevelSetInterfaceLifecycle, BuildsDomainFromScalarField)
{
    constexpr int interface_marker = 73;
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2] - FE::Real(0.5));
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.tolerance = 1.0e-12;
    options.interface_quadrature_order = 0;
    options.volume_quadrature_order = 1;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.interface_marker, interface_marker);
    EXPECT_EQ(result.value_revision, 1u);
    EXPECT_EQ(lifecycle.valueRevision(), 1u);
    EXPECT_EQ(result.cell_count, 1u);
    EXPECT_EQ(result.cell_cache_hits, 0u);
    EXPECT_EQ(result.cell_cache_misses, 1u);
    EXPECT_EQ(result.corner_linearized_cell_count, 0u);
    EXPECT_EQ(result.max_cell_node_count, 4u);
    EXPECT_EQ(result.max_corner_node_count, 4u);
    EXPECT_EQ(result.domain.marker(), interface_marker);
    EXPECT_EQ(result.domain.request().source.field_id, phi);
    EXPECT_EQ(
        result.domain.request().generated_domain_id,
        options.domain_id);
    EXPECT_EQ(result.domain.request().source.layout_revision,
              system.fieldDofHandler(phi).getDofStateRevision());
    EXPECT_EQ(result.domain.request().source.value_revision, result.value_revision);
    EXPECT_EQ(result.domain.request().mesh_geometry_revision, 7u);
    EXPECT_EQ(result.domain.request().mesh_topology_revision, 11u);
    EXPECT_EQ(result.domain.request().ownership_revision, 13u);
    EXPECT_NE(result.domain.request().quadrature_policy_key, 0u);
    EXPECT_EQ(result.domain.request().implicit_geometry_mode, "LinearCorner");
    EXPECT_EQ(result.domain.request().implicit_quadrature_backend, "LinearCorner");
    EXPECT_EQ(result.domain.request().implicit_fallback_policy, "Fail");
    EXPECT_EQ(result.domain.request().implicit_fallback_status, "None");
    EXPECT_EQ(result.domain.request().geometry_tangent_policy,
              "RefreshedFrozenQuadrature");
    EXPECT_DOUBLE_EQ(result.domain.request().implicit_cut_root_coordinate_tolerance,
                     1.0e-12);
    EXPECT_EQ(result.domain.request().implicit_cut_root_max_iterations, 48);
    EXPECT_EQ(result.geometry_tangent_policy,
              level_set::GeometryTangentPolicy::RefreshedFrozenQuadrature);
    EXPECT_EQ(result.domain.request().resolvedInterfaceQuadratureOrder(), 0);
    EXPECT_EQ(result.domain.request().resolvedVolumeQuadratureOrder(), 1);
    EXPECT_EQ(result.summary.interface_marker, interface_marker);
    EXPECT_EQ(result.summary.active_fragment_count, 1u);
    EXPECT_EQ(result.summary.active_volume_region_count, 2u);
    EXPECT_EQ(result.summary.quadrature_point_count, 1u);
    EXPECT_GT(result.summary.volume_quadrature_point_count, 0u);
    EXPECT_EQ(result.summary.total_quadrature_point_count,
              result.summary.quadrature_point_count +
                  result.summary.volume_quadrature_point_count);
    EXPECT_GT(result.summary.measure, 0.0);
    EXPECT_GT(result.summary.negative_volume_measure, 0.0);
    EXPECT_GT(result.summary.positive_volume_measure, 0.0);
    ASSERT_EQ(result.domain.fragments().size(), 1u);
    EXPECT_EQ(result.domain.fragments().front().interface_marker, interface_marker);
    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_EQ(interface_rules.size(), 1u);
    EXPECT_EQ(interface_rules.front().exact_polynomial_order, 0);
    EXPECT_EQ(interface_rules.front().provenance.predicate_policy_key,
              result.domain.request().quadrature_policy_key);
    EXPECT_EQ(interface_rules.front().provenance.implicit_quadrature_backend,
              "LinearCorner");
    EXPECT_EQ(interface_rules.front().provenance.implicit_fallback_status,
              "None");
    EXPECT_EQ(interface_rules.front().provenance.implicit_cut_root_tolerance,
              result.domain.request().implicit_cut_root_tolerance);
    EXPECT_EQ(interface_rules.front().provenance.implicit_cut_root_coordinate_tolerance,
              result.domain.request().implicit_cut_root_coordinate_tolerance);
    EXPECT_EQ(interface_rules.front().provenance.implicit_cut_root_max_iterations,
              result.domain.request().implicit_cut_root_max_iterations);
    EXPECT_EQ(interface_rules.front().provenance.geometry_tangent_policy,
              "RefreshedFrozenQuadrature");
    EXPECT_EQ(interface_rules.front().provenance.requested_quadrature_order, 0);
    EXPECT_EQ(interface_rules.front().provenance.achieved_quadrature_order, 0);
    ASSERT_EQ(result.domain.volumeRegions().size(), 2u);
    EXPECT_EQ(result.domain.volumeRegions().front().interface_marker, interface_marker);
    const auto volume_rules = result.domain.volumeQuadratureRules();
    ASSERT_EQ(volume_rules.size(), 2u);
    std::size_t exported_volume_quadrature_points = 0u;
    for (const auto& rule : volume_rules) {
        exported_volume_quadrature_points += rule.points.size();
    }
    EXPECT_EQ(result.summary.volume_quadrature_point_count,
              exported_volume_quadrature_points);
    EXPECT_EQ(volume_rules.front().exact_polynomial_order, 1);
    EXPECT_EQ(volume_rules.front().provenance.predicate_policy_key,
              result.domain.request().quadrature_policy_key);
    EXPECT_EQ(volume_rules.front().provenance.implicit_geometry_mode,
              "LinearCorner");
    EXPECT_EQ(volume_rules.front().provenance.geometry_tangent_policy,
              "RefreshedFrozenQuadrature");
    EXPECT_EQ(volume_rules.front().provenance.implicit_fallback_status,
              "None");
    EXPECT_EQ(volume_rules.front().provenance.implicit_cut_root_tolerance,
              result.domain.request().implicit_cut_root_tolerance);
    EXPECT_EQ(volume_rules.front().provenance.implicit_cut_root_coordinate_tolerance,
              result.domain.request().implicit_cut_root_coordinate_tolerance);
    EXPECT_EQ(volume_rules.front().provenance.implicit_cut_root_max_iterations,
              result.domain.request().implicit_cut_root_max_iterations);
    EXPECT_EQ(volume_rules.front().provenance.requested_quadrature_order, 1);
    EXPECT_EQ(volume_rules.front().provenance.achieved_quadrature_order, 1);
}

TEST(LevelSetInterfaceLifecycle, SideOnlyActiveVolumeFilteringReusesGeneratedDomain)
{
    constexpr int interface_marker = 782;
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2] - FE::Real(0.5));
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.interface_quadrature_order = 0;
    options.volume_quadrature_order = 1;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto initial = lifecycle.build(system, options, solution);
    ASSERT_TRUE(initial.success) << initial.diagnostic;
    ASSERT_GT(initial.summary.negative_volume_measure, 0.0);
    ASSERT_GT(initial.summary.positive_volume_measure, 0.0);
    EXPECT_EQ(initial.domain_cache_hits, 0u);

    FE::assembly::CutIntegrationContext negative_context;
    negative_context.addGeneratedInterfaceDomain(
        initial.domain,
        FE::geometry::CutIntegrationSide::Negative);
    EXPECT_FALSE(negative_context.generatedVolumeRulesForMarkerAndSide(
        interface_marker,
        FE::geometry::CutIntegrationSide::Negative).empty());
    EXPECT_TRUE(negative_context.generatedVolumeRulesForMarkerAndSide(
        interface_marker,
        FE::geometry::CutIntegrationSide::Positive).empty());

    const auto side_only_rebuild = lifecycle.build(system, options, solution);
    ASSERT_TRUE(side_only_rebuild.success) << side_only_rebuild.diagnostic;
    EXPECT_EQ(side_only_rebuild.domain_cache_hits, 1u);
    EXPECT_EQ(side_only_rebuild.cell_cache_misses, 0u);
    EXPECT_EQ(side_only_rebuild.backend_elapsed_seconds, 0.0);
    EXPECT_NEAR(side_only_rebuild.summary.negative_volume_measure,
                initial.summary.negative_volume_measure,
                1.0e-12);
    EXPECT_NEAR(side_only_rebuild.summary.positive_volume_measure,
                initial.summary.positive_volume_measure,
                1.0e-12);

    FE::assembly::CutIntegrationContext positive_context;
    positive_context.addGeneratedInterfaceDomain(
        side_only_rebuild.domain,
        FE::geometry::CutIntegrationSide::Positive);
    EXPECT_TRUE(positive_context.generatedVolumeRulesForMarkerAndSide(
        interface_marker,
        FE::geometry::CutIntegrationSide::Negative).empty());
    EXPECT_FALSE(positive_context.generatedVolumeRulesForMarkerAndSide(
        interface_marker,
        FE::geometry::CutIntegrationSide::Positive).empty());
}

TEST(LevelSetInterfaceLifecycle, ReusesUnchangedGeneratedInterfaceCells)
{
    constexpr int interface_marker = 874;
    const auto mesh = std::make_shared<MixedQuadTriangleMeshAccess>();
    auto scalar_space = std::make_shared<MixedQuadTriangleLinearH1Space>();

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeMixedQuadTriangleSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < mesh->numVertices(); ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        const FE::Real value =
            vertex < 4 ? x[0] : x[0] - FE::Real{2.5};
        setFieldComponentValue(solution, system, phi, vertex, value);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::Auto;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 1;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto initial = lifecycle.build(system, options, solution);
    ASSERT_TRUE(initial.success) << initial.diagnostic;
    EXPECT_EQ(initial.cell_count, 2u);
    EXPECT_EQ(initial.cell_cache_hits, 0u);
    EXPECT_EQ(initial.cell_cache_misses, 2u);
    EXPECT_EQ(initial.cell_refresh_candidate_count, 2u);
    EXPECT_EQ(initial.domain_cache_hits, 0u);
    EXPECT_GT(initial.backend_elapsed_seconds, 0.0);

    const auto repeated = lifecycle.build(system, options, solution);
    ASSERT_TRUE(repeated.success) << repeated.diagnostic;
    EXPECT_EQ(repeated.value_revision, initial.value_revision + 1u);
    EXPECT_EQ(repeated.cell_count, 2u);
    EXPECT_EQ(repeated.cell_cache_hits, 2u);
    EXPECT_EQ(repeated.cell_cache_misses, 0u);
    EXPECT_EQ(repeated.cell_cache_unchanged_dof_hits, 0u);
    EXPECT_EQ(repeated.cell_refresh_candidate_count, 0u);
    EXPECT_EQ(repeated.domain_cache_hits, 1u);
    EXPECT_EQ(repeated.backend_elapsed_seconds, 0.0);
    EXPECT_NEAR(repeated.summary.negative_volume_measure,
                initial.summary.negative_volume_measure,
                1.0e-12);
    const auto repeated_rules = repeated.domain.volumeQuadratureRules();
    ASSERT_FALSE(repeated_rules.empty());
    EXPECT_EQ(repeated_rules.front().provenance.source_value_revision,
              repeated.value_revision);

    setFieldComponentValue(solution, system, phi, 0, FE::Real{-0.75});
    const auto updated = lifecycle.build(system, options, solution);
    ASSERT_TRUE(updated.success) << updated.diagnostic;
    EXPECT_EQ(updated.value_revision, repeated.value_revision + 1u);
    EXPECT_EQ(updated.cell_count, 2u);
    EXPECT_EQ(updated.cell_cache_hits, 1u);
    EXPECT_EQ(updated.cell_cache_misses, 1u);
    EXPECT_EQ(updated.cell_cache_unchanged_dof_hits, 1u);
    EXPECT_EQ(updated.cell_refresh_candidate_count, 1u);
    EXPECT_EQ(updated.domain_cache_hits, 0u);
    EXPECT_GT(updated.backend_elapsed_seconds, 0.0);
    EXPECT_GT(std::abs(updated.summary.negative_volume_measure -
                       repeated.summary.negative_volume_measure),
              1.0e-4);

    level_set::LevelSetGeneratedInterfaceLifecycle fresh_lifecycle;
    const auto fresh_updated = fresh_lifecycle.build(system, options, solution);
    ASSERT_TRUE(fresh_updated.success) << fresh_updated.diagnostic;
    EXPECT_NEAR(updated.summary.negative_volume_measure,
                fresh_updated.summary.negative_volume_measure,
                1.0e-12);
    EXPECT_EQ(updated.domain.fragments().size(),
              fresh_updated.domain.fragments().size());
    EXPECT_EQ(updated.domain.volumeRegions().size(),
              fresh_updated.domain.volumeRegions().size());
}

TEST(LevelSetInterfaceLifecycle,
     TransactionRollbackRestoresRevisionAndGeneratedDomainCache)
{
    constexpr int interface_marker = 875;
    const auto mesh = std::make_shared<MixedQuadTriangleMeshAccess>();
    auto scalar_space = std::make_shared<MixedQuadTriangleLinearH1Space>();

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeMixedQuadTriangleSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < mesh->numVertices(); ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(
            solution,
            system,
            phi,
            vertex,
            vertex < 4 ? x[0] : x[0] - FE::Real{2.5});
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "transaction-interface";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::Auto;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 1;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto initial = lifecycle.build(system, options, solution);
    ASSERT_TRUE(initial.success) << initial.diagnostic;
    ASSERT_EQ(lifecycle.valueRevision(), initial.value_revision);

    auto candidate = solution;
    setFieldComponentValue(
        candidate, system, phi, 0, FE::Real{-0.75});
    ASSERT_NO_THROW(lifecycle.beginTransaction());
    EXPECT_TRUE(lifecycle.transactionActive());
    EXPECT_THROW(lifecycle.beginTransaction(), std::logic_error);
    const auto candidate_result = lifecycle.build(system, options, candidate);
    ASSERT_TRUE(candidate_result.success) << candidate_result.diagnostic;
    EXPECT_EQ(candidate_result.value_revision, initial.value_revision + 1u);
    EXPECT_EQ(candidate_result.domain_cache_hits, 0u);

    ASSERT_NO_THROW(lifecycle.rollbackTransaction());
    EXPECT_FALSE(lifecycle.transactionActive());
    EXPECT_EQ(lifecycle.valueRevision(), initial.value_revision);
    EXPECT_THROW(lifecycle.rollbackTransaction(), std::logic_error);

    const auto rebuilt = lifecycle.build(system, options, solution);
    ASSERT_TRUE(rebuilt.success) << rebuilt.diagnostic;
    EXPECT_EQ(rebuilt.value_revision, initial.value_revision + 1u);
    EXPECT_EQ(rebuilt.domain_cache_hits, 1u);
    EXPECT_EQ(rebuilt.cell_cache_hits, rebuilt.cell_count);
    EXPECT_EQ(rebuilt.cell_cache_misses, 0u);
    EXPECT_NEAR(rebuilt.summary.negative_volume_measure,
                initial.summary.negative_volume_measure,
                1.0e-12);
    EXPECT_NEAR(rebuilt.summary.positive_volume_measure,
                initial.summary.positive_volume_measure,
                1.0e-12);
}

TEST(LevelSetInterfaceLifecycle, ReusesCellsAcrossUnrelatedMeshFieldLayoutChanges)
{
    constexpr int interface_marker = 878;
    const auto mesh = std::make_shared<MixedQuadTriangleMeshAccess>();
    auto scalar_space = std::make_shared<MixedQuadTriangleLinearH1Space>();

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeMixedQuadTriangleSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < mesh->numVertices(); ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex, x[0]);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::Auto;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 1;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto initial = lifecycle.build(system, options, solution);
    ASSERT_TRUE(initial.success) << initial.diagnostic;
    EXPECT_EQ(initial.cell_cache_hits, 0u);
    EXPECT_EQ(initial.cell_cache_misses, 2u);
    EXPECT_EQ(initial.cell_refresh_candidate_count, 2u);
    EXPECT_EQ(initial.domain_cache_hits, 0u);

    mesh->setFieldLayoutRevision(99u);
    const auto repeated = lifecycle.build(system, options, solution);
    ASSERT_TRUE(repeated.success) << repeated.diagnostic;
    EXPECT_EQ(repeated.cell_cache_hits, 2u);
    EXPECT_EQ(repeated.cell_cache_misses, 0u);
    EXPECT_EQ(repeated.cell_refresh_candidate_count, 0u);
    EXPECT_EQ(repeated.domain_cache_hits, 1u);
    EXPECT_EQ(repeated.backend_elapsed_seconds, 0.0);
}

TEST(LevelSetInterfaceLifecycle, TracksAffectedCellNeighborhoodForIncrementalRefresh)
{
    constexpr int interface_marker = 876;
    const auto mesh = std::make_shared<ThreeQuadStripMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeThreeQuadStripSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < mesh->numVertices(); ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex, x[0] - FE::Real{0.5});
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.tolerance = 1.0e-12;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 1;
    options.affected_cell_neighborhood_layers = 1;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto initial = lifecycle.build(system, options, solution);
    ASSERT_TRUE(initial.success) << initial.diagnostic;
    EXPECT_EQ(initial.cell_count, 3u);
    EXPECT_EQ(initial.cell_cache_hits, 0u);
    EXPECT_EQ(initial.cell_cache_misses, 3u);
    EXPECT_EQ(initial.cell_refresh_candidate_count, 3u);
    EXPECT_EQ(initial.affected_cell_neighborhood_layers, 1);

    setFieldComponentValue(solution, system, phi, 0, FE::Real{-0.75});
    const auto updated = lifecycle.build(system, options, solution);
    ASSERT_TRUE(updated.success) << updated.diagnostic;
    EXPECT_EQ(updated.value_revision, initial.value_revision + 1u);
    EXPECT_EQ(updated.cell_count, 3u);
    EXPECT_EQ(updated.cell_cache_hits, 2u);
    EXPECT_EQ(updated.cell_cache_misses, 1u);
    EXPECT_EQ(updated.cell_cache_unchanged_dof_hits, 2u);
    EXPECT_EQ(updated.cell_refresh_candidate_count, 1u);
    EXPECT_EQ(updated.affected_cell_neighborhood_layers, 1);
    EXPECT_EQ(updated.directly_affected_cell_count, 1u);
    EXPECT_EQ(updated.affected_cell_neighborhood_count, 2u);
    EXPECT_EQ(updated.domain_cache_hits, 0u);

    level_set::LevelSetGeneratedInterfaceLifecycle fresh_lifecycle;
    const auto fresh_updated = fresh_lifecycle.build(system, options, solution);
    ASSERT_TRUE(fresh_updated.success) << fresh_updated.diagnostic;
    EXPECT_NEAR(updated.summary.negative_volume_measure,
                fresh_updated.summary.negative_volume_measure,
                1.0e-12);
    EXPECT_EQ(updated.domain.fragments().size(),
              fresh_updated.domain.fragments().size());
    EXPECT_EQ(updated.domain.volumeRegions().size(),
              fresh_updated.domain.volumeRegions().size());
}

TEST(LevelSetInterfaceLifecycle, ReusesLinearFullCellsAcrossMagnitudeChanges)
{
    constexpr int interface_marker = 875;
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        setFieldComponentValue(solution, system, phi, vertex, FE::Real{1.0});
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.tolerance = 1.0e-12;
    options.interface_quadrature_order = 0;
    options.volume_quadrature_order = 1;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto initial = lifecycle.build(system, options, solution);
    ASSERT_TRUE(initial.success) << initial.diagnostic;
    EXPECT_EQ(initial.cell_cache_hits, 0u);
    EXPECT_EQ(initial.cell_cache_misses, 1u);
    EXPECT_EQ(initial.cell_refresh_candidate_count, 1u);
    EXPECT_EQ(initial.linear_full_cell_fast_path_count, 1u);
    EXPECT_EQ(initial.backend_elapsed_seconds, 0.0);
    EXPECT_NEAR(initial.summary.negative_volume_measure, 0.0, 1.0e-12);
    EXPECT_GT(initial.summary.positive_volume_measure, 0.0);

    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        setFieldComponentValue(solution, system, phi, vertex, FE::Real{2.0});
    }
    const auto shifted = lifecycle.build(system, options, solution);
    ASSERT_TRUE(shifted.success) << shifted.diagnostic;
    EXPECT_EQ(shifted.cell_cache_hits, 1u);
    EXPECT_EQ(shifted.cell_cache_misses, 0u);
    EXPECT_EQ(shifted.cell_cache_unchanged_dof_hits, 0u);
    EXPECT_EQ(shifted.cell_refresh_candidate_count, 0u);
    EXPECT_EQ(shifted.domain_cache_hits, 1u);
    EXPECT_EQ(shifted.linear_full_cell_fast_path_count, 1u);
    EXPECT_EQ(shifted.backend_elapsed_seconds, 0.0);
    EXPECT_NEAR(shifted.summary.negative_volume_measure, 0.0, 1.0e-12);
    EXPECT_NEAR(shifted.summary.positive_volume_measure,
                initial.summary.positive_volume_measure,
                1.0e-12);
    ASSERT_EQ(shifted.domain.volumeRegions().size(), 1u);
    EXPECT_DOUBLE_EQ(shifted.domain.volumeRegions().front().min_level_set_value,
                     2.0);
    EXPECT_DOUBLE_EQ(shifted.domain.volumeRegions().front().max_level_set_value,
                     2.0);
}

TEST(LevelSetInterfaceLifecycle, ReusedCellsCarryTheSignedExtremaOfAFreshCut)
{
    // At the isovalue 2 a full cell cut afresh records the extrema of
    // phi - 2.  The same cell reused from the cache recorded raw phi.
    constexpr int interface_marker = 877;
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);
    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));
    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto set_all = [&](FE::Real value) {
        for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
            setFieldComponentValue(solution, system, phi, vertex, value);
        }
    };
    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.isovalue = 2.0;
    options.tolerance = 1.0e-12;
    options.interface_quadrature_order = 0;
    options.volume_quadrature_order = 1;

    set_all(1.5);
    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto fresh = lifecycle.build(system, options, solution);
    ASSERT_TRUE(fresh.success) << fresh.diagnostic;
    EXPECT_EQ(fresh.cell_cache_misses, 1u);
    ASSERT_EQ(fresh.domain.volumeRegions().size(), 1u);
    EXPECT_DOUBLE_EQ(fresh.domain.volumeRegions().front().min_level_set_value, -0.5);
    EXPECT_DOUBLE_EQ(fresh.domain.volumeRegions().front().max_level_set_value, -0.5);

    set_all(1.0);
    const auto reused = lifecycle.build(system, options, solution);
    ASSERT_TRUE(reused.success) << reused.diagnostic;
    EXPECT_EQ(reused.cell_cache_hits, 1u);
    ASSERT_EQ(reused.domain.volumeRegions().size(), 1u);
    EXPECT_DOUBLE_EQ(reused.domain.volumeRegions().front().min_level_set_value, -1.0);
    EXPECT_DOUBLE_EQ(reused.domain.volumeRegions().front().max_level_set_value, -1.0);
}

TEST(LevelSetInterfaceLifecycle, HighOrderImplicitBypassesBackendForLinearFullCells)
{
    constexpr int interface_marker = 879;
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad4);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        setFieldComponentValue(solution, system, phi, vertex, FE::Real{-1.0});
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);
    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.cell_count, 1u);
    EXPECT_EQ(result.cell_cache_hits, 0u);
    EXPECT_EQ(result.cell_cache_misses, 1u);
    EXPECT_EQ(result.linear_full_cell_fast_path_count, 1u);
    EXPECT_EQ(result.backend_elapsed_seconds, 0.0);
    EXPECT_EQ(result.summary.active_fragment_count, 0u);
    EXPECT_EQ(result.summary.active_volume_region_count, 1u);
    EXPECT_NEAR(result.summary.negative_volume_measure, 4.0, 1.0e-12);
    EXPECT_NEAR(result.summary.positive_volume_measure, 0.0, 1.0e-12);

    ASSERT_EQ(result.domain.volumeRegions().size(), 1u);
    EXPECT_TRUE(result.domain.volumeRegions().front().full_cell_equivalent);
    const auto rules = result.domain.volumeQuadratureRules();
    ASSERT_EQ(rules.size(), 1u);
    EXPECT_TRUE(rules.front().full_cell_equivalent);
    EXPECT_EQ(rules.front().provenance.implicit_quadrature_backend,
              "SayeHyperrectangle");
    EXPECT_EQ(rules.front().provenance.implicit_fallback_status, "None");
}

TEST(LevelSetInterfaceLifecycle,
     ProductionQualifiedHighOrderDiscoversSameSignCornerInteriorIsland)
{
    constexpr int interface_marker = 880;
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad9);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 9u);
    const auto offset = system.fieldDofOffset(phi);
    constexpr FE::Real radius = FE::Real{0.05};
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            x[0] * x[0] + x[1] * x[1] - radius * radius;
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_fallback_policy =
        level_set::ImplicitCutFallbackPolicy::Fail;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;
    options.implicit_cut_max_subdivision_depth = 0;
    options.require_production_qualified_implicit_cut_backend = true;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.interface_marker, interface_marker);
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u);
    EXPECT_GT(result.summary.active_fragment_count, 0u);
    EXPECT_GT(result.summary.negative_volume_measure, 0.0);
    EXPECT_GT(result.summary.positive_volume_measure, 0.0);
    EXPECT_EQ(result.diagnostic.find("same-sign-corner"), std::string::npos)
        << result.diagnostic;
}

TEST(LevelSetInterfaceLifecycle,
     ProductionQualifiedQ3CertifiedRangeDiscoversUnsampledInteriorInterval)
{
    constexpr int interface_marker = 881;
    const auto mesh =
        std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad4);
    auto scalar_space = FE::spaces::Space(
        FE::spaces::SpaceType::H1, mesh, /*order=*/3, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    const auto polynomial = [](FE::Real x) {
        return -(x - FE::Real{0.05}) * (x - FE::Real{0.25}) *
               (x - FE::Real{2.0});
    };
    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto dof_coordinates =
        FE::basis::ReferenceNodeLayout::get_lagrange_node_coords(
            FE::ElementType::Quad4, 3);
    ASSERT_EQ(cell_dofs.size(), dof_coordinates.size());
    const auto offset = system.fieldDofOffset(phi);
    FE::Real minimum_nodal_value = std::numeric_limits<FE::Real>::infinity();
    for (std::size_t i = 0u; i < cell_dofs.size(); ++i) {
        const FE::Real value = polynomial(dof_coordinates[i][0]);
        minimum_nodal_value = std::min(minimum_nodal_value, value);
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] = value;
    }
    ASSERT_GT(minimum_nodal_value, 0.0);

    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);
    constexpr std::array<FE::Real, 5> existing_probe_x{{
        FE::Real{-1.0},
        FE::Real{-1.0} / FE::Real{3.0},
        FE::Real{0.0},
        FE::Real{1.0} / FE::Real{3.0},
        FE::Real{1.0},
    }};
    FE::Real minimum_probe_value =
        std::numeric_limits<FE::Real>::infinity();
    for (const FE::Real x : existing_probe_x) {
        const auto value = evaluator.evaluate(0, {{x, 0.0, 0.0}}).value;
        minimum_probe_value = std::min(minimum_probe_value, value);
        ASSERT_GT(value, 0.0);
    }
    const FE::Real hidden_interval_value =
        evaluator.evaluate(0, {{0.15, 0.0, 0.0}}).value;
    ASSERT_LT(hidden_interval_value, 0.0);

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_fallback_policy =
        level_set::ImplicitCutFallbackPolicy::Fail;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;
    options.implicit_cut_max_subdivision_depth = 0;
    options.require_production_qualified_implicit_cut_backend = true;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.interface_marker, interface_marker);
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u);
    EXPECT_GT(result.summary.active_fragment_count, 0u);
    EXPECT_GT(result.summary.negative_volume_measure, 0.1);
    EXPECT_LT(result.summary.negative_volume_measure, 1.0);
    EXPECT_GT(result.summary.positive_volume_measure, 0.0);
    EXPECT_NE(result.diagnostic.find("certified_tensor_range_available=1"),
              std::string::npos)
        << result.diagnostic;
    EXPECT_EQ(result.diagnostic.find("certified_same_sign_refinements=0"),
              std::string::npos)
        << result.diagnostic;
    EXPECT_NE(result.diagnostic.find("certified_range_fail_closed=0"),
              std::string::npos)
        << result.diagnostic;

    const auto diagnostic_count = [&](const std::string& name) {
        const auto begin = result.diagnostic.find(name + "=");
        if (begin == std::string::npos) {
            return std::size_t{0};
        }
        const auto value_begin = begin + name.size() + 1u;
        const auto value_end = result.diagnostic.find(';', value_begin);
        return static_cast<std::size_t>(std::stoull(
            result.diagnostic.substr(value_begin, value_end - value_begin)));
    };
    const auto range_queries = diagnostic_count("certified_range_queries");
    const auto same_sign_refinements =
        diagnostic_count("certified_same_sign_refinements");
    EXPECT_GT(range_queries, 0u);
    EXPECT_GT(same_sign_refinements, 0u);

    RecordProperty("certified_q3_hidden_interval_minimum_nodal_value",
                   ::testing::PrintToString(minimum_nodal_value));
    RecordProperty("certified_q3_hidden_interval_minimum_probe_value",
                   ::testing::PrintToString(minimum_probe_value));
    RecordProperty("certified_q3_hidden_interval_interior_value",
                   ::testing::PrintToString(hidden_interval_value));
    RecordProperty("certified_q3_hidden_interval_negative_volume",
                   ::testing::PrintToString(
                       result.summary.negative_volume_measure));
    RecordProperty("certified_q3_hidden_interval_fragment_count",
                   static_cast<int>(result.summary.active_fragment_count));
    RecordProperty("certified_q3_hidden_interval_range_query_count",
                   static_cast<int>(range_queries));
    RecordProperty("certified_q3_hidden_interval_refinement_count",
                   static_cast<int>(same_sign_refinements));
}

TEST(LevelSetInterfaceLifecycle,
     ProductionQualifiedQ2RegularGraphCapturesDoubleBoundaryEntry)
{
    constexpr int interface_marker = 887;
    const auto mesh =
        std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad4);
    auto scalar_space = FE::spaces::Space(
        FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto dof_coordinates =
        FE::basis::ReferenceNodeLayout::get_lagrange_node_coords(
            FE::ElementType::Quad4, 2);
    ASSERT_EQ(cell_dofs.size(), dof_coordinates.size());
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0u; i < cell_dofs.size(); ++i) {
        const FE::Real x = dof_coordinates[i][0];
        const FE::Real y = dof_coordinates[i][1];
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            x + y * y + FE::Real{0.1};
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_fallback_policy =
        level_set::ImplicitCutFallbackPolicy::Fail;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;
    options.implicit_cut_max_subdivision_depth = 0;
    options.require_production_qualified_implicit_cut_backend = true;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    const FE::Real expected_negative_volume =
        FE::Real{4.0} / FE::Real{3.0} *
        std::pow(FE::Real{0.9}, FE::Real{1.5});
    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_GT(result.summary.active_fragment_count, 0u);
    EXPECT_NEAR(result.summary.negative_volume_measure,
                expected_negative_volume,
                3.0e-2);
    EXPECT_NEAR(result.summary.negative_volume_measure +
                    result.summary.positive_volume_measure,
                4.0,
                1.0e-10);

    const auto diagnostic_count = [&](const std::string& name) {
        const auto begin = result.diagnostic.find(name + "=");
        if (begin == std::string::npos) {
            return std::size_t{0};
        }
        const auto value_begin = begin + name.size() + 1u;
        const auto value_end = result.diagnostic.find(';', value_begin);
        return static_cast<std::size_t>(std::stoull(
            result.diagnostic.substr(value_begin, value_end - value_begin)));
    };
    const auto topology_refinements =
        diagnostic_count("certified_topology_refinements");
    const auto regular_graph_leaves =
        diagnostic_count("certified_regular_graph_leaves");
    EXPECT_GT(topology_refinements, 0u);
    EXPECT_GT(regular_graph_leaves, 0u);

    RecordProperty("certified_q2_double_boundary_entry_negative_volume",
                   ::testing::PrintToString(
                       result.summary.negative_volume_measure));
    RecordProperty("certified_q2_double_boundary_entry_volume_error",
                   ::testing::PrintToString(std::abs(
                       result.summary.negative_volume_measure -
                       expected_negative_volume)));
    RecordProperty("certified_q2_double_boundary_entry_fragment_count",
                   static_cast<int>(result.summary.active_fragment_count));
    RecordProperty("certified_q2_double_boundary_entry_topology_refinements",
                   static_cast<int>(topology_refinements));
    RecordProperty("certified_q2_double_boundary_entry_regular_graph_leaves",
                   static_cast<int>(regular_graph_leaves));
}

TEST(LevelSetInterfaceLifecycle,
     FlatQuadraticBranchUsesItsPolishedRootsForVolumeAndFlux)
{
    constexpr int interface_marker = 888;
    const auto mesh =
        std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad4);
    auto scalar_space = FE::spaces::Space(
        FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto dof_coordinates =
        FE::basis::ReferenceNodeLayout::get_lagrange_node_coords(
            FE::ElementType::Quad4, 2);
    ASSERT_EQ(cell_dofs.size(), dof_coordinates.size());
    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "cut";
    options.isovalue = 0.375;
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_fallback_policy =
        level_set::ImplicitCutFallbackPolicy::Fail;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;
    options.implicit_cut_max_subdivision_depth = 0;
    options.require_production_qualified_implicit_cut_backend = true;

    // The positive factor changes corner interpolation of the zero without
    // changing the liquid boundary x=1/3+s*y on the square [-1,1]^2.
    constexpr FE::Real intercept = 1.0 / 3.0;
    for (const FE::Real slope : {0.0, 0.25}) {
        SCOPED_TRACE(slope);
        for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
            const auto x = dof_coordinates[i][0];
            const auto y = dof_coordinates[i][1];
            solution.at(static_cast<std::size_t>(cell_dofs[i])) =
                options.isovalue + (x - intercept - slope * y) * (x + 13.0 / 4.0);
        }
        level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
        const auto cut = lifecycle.build(system, options, solution);
        ASSERT_TRUE(cut.success) << cut.diagnostic;
        FE::Real flux = 0;
        for (const auto& fragment : cut.domain.fragments()) {
            for (const auto& q : fragment.quadrature_points) {
                flux += (q.parent_coordinate[0] + 1.0) * q.normal[0] * q.weight;
            }
        }
        FE::Real first_moment = 0;
        for (const auto& rule : cut.domain.volumeQuadratureRules()) {
            if (rule.side == FE::geometry::CutIntegrationSide::Negative) {
                for (const auto& q : rule.points) {
                    first_moment += q.parent_coordinate[0] * q.weight;
                }
            }
        }
        const FE::Real area = 2.0 * (1.0 + intercept);
        EXPECT_NEAR(first_moment, intercept * intercept + slope * slope / 3.0 - 1.0, 2.0e-11);
        EXPECT_NEAR(flux, area, 2.0e-11);
        EXPECT_NEAR(cut.summary.negative_volume_measure, flux, 2.0e-11);
        EXPECT_NEAR(cut.summary.positive_volume_measure, 4.0 - area, 2.0e-11);
    }
}

TEST(LevelSetInterfaceLifecycle, QualifiedAlignedFacetDoesNotHideASecondRoot)
{
    // The touch-only parent facet at x=1 also bounds a parent cut at x=0.
    const auto cut = buildSingleQuadSayeCut(
        [](const auto& x) { return x[0] * (x[0] - 1.0); },
        0, 2, 2, 926, level_set::ImplicitCutFallbackPolicy::Fail, true);
    ASSERT_TRUE(cut.success) << cut.diagnostic;
    EXPECT_NEAR(cut.summary.measure, 2.0, 1.0e-12);
    EXPECT_NEAR(cut.summary.negative_volume_measure, 2.0, 1.0e-12);
    EXPECT_NEAR(cut.summary.positive_volume_measure, 2.0, 1.0e-12);
    for (const auto& rule : cut.domain.interfaceQuadratureRules()) {
        for (const auto& point : rule.points) {
            EXPECT_NEAR(point.parent_coordinate[0], 0.0, 1.0e-12);
        }
    }
}

TEST(LevelSetInterfaceLifecycle, StrictlyPositiveParentDoesNotPublishANearbyZeroFacet)
{
    const auto cut = buildSingleQuadSayeCut(
        [](const auto& x) { return (x[0] + 1.0) * (x[0] + 3.0) + 1.0e-15; },
        0, 2, 2, 927, level_set::ImplicitCutFallbackPolicy::Fail, true,
        FE::geometry::CutIntegrationSide::Positive);
    ASSERT_TRUE(cut.success) << cut.diagnostic;
    EXPECT_DOUBLE_EQ(cut.summary.measure, 0.0);
    EXPECT_DOUBLE_EQ(cut.summary.negative_volume_measure, 0.0);
    EXPECT_NEAR(cut.summary.positive_volume_measure, 4.0, 1.0e-12);
}

TEST(LevelSetInterfaceLifecycle,
     ProductionQualifiedQ2AlignedGraphHasSingleInterfaceOwnership)
{
    constexpr int interface_marker = 888;
    const auto mesh =
        std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad4);
    auto scalar_space = FE::spaces::Space(
        FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto dof_coordinates =
        FE::basis::ReferenceNodeLayout::get_lagrange_node_coords(
            FE::ElementType::Quad4, 2);
    ASSERT_EQ(cell_dofs.size(), dof_coordinates.size());
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0u; i < cell_dofs.size(); ++i) {
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            dof_coordinates[i][0];
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_fallback_policy =
        level_set::ImplicitCutFallbackPolicy::Fail;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;
    options.implicit_cut_max_subdivision_depth = 3;
    options.require_production_qualified_implicit_cut_backend = true;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_GT(result.summary.active_fragment_count, 0u);
    EXPECT_NEAR(result.summary.measure, 2.0, 1.0e-10);
    EXPECT_NEAR(result.summary.negative_volume_measure, 2.0, 1.0e-10);
    EXPECT_NEAR(result.summary.positive_volume_measure, 2.0, 1.0e-10);

    const FE::Real volume_closure = std::abs(
        result.summary.negative_volume_measure +
        result.summary.positive_volume_measure - FE::Real{4.0});
    RecordProperty("certified_q2_aligned_graph_interface_measure",
                   ::testing::PrintToString(result.summary.measure));
    RecordProperty("certified_q2_aligned_graph_volume_closure",
                   ::testing::PrintToString(volume_closure));
    RecordProperty("certified_q2_aligned_graph_fragment_count",
                   static_cast<int>(result.summary.active_fragment_count));
}

TEST(LevelSetInterfaceLifecycle,
     ProductionQualifiedQ3FailsClosedForVisibleLineAndHiddenCircle)
{
    constexpr int interface_marker = 886;
    const auto mesh =
        std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad4);
    auto scalar_space = FE::spaces::Space(
        FE::spaces::SpaceType::H1, mesh, /*order=*/3, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    const auto polynomial = [](FE::Real x, FE::Real y) {
        return (x - FE::Real{0.07}) *
               ((x - FE::Real{0.25}) * (x - FE::Real{0.25}) +
                (y - FE::Real{0.07}) * (y - FE::Real{0.07}) -
                FE::Real{1.0e-8});
    };
    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto dof_coordinates =
        FE::basis::ReferenceNodeLayout::get_lagrange_node_coords(
            FE::ElementType::Quad4, 3);
    ASSERT_EQ(cell_dofs.size(), dof_coordinates.size());
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0u; i < cell_dofs.size(); ++i) {
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            polynomial(dof_coordinates[i][0], dof_coordinates[i][1]);
    }

    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);
    const FE::Real visible_line_value =
        evaluator.evaluate(0, {{0.07, -0.5, 0.0}}).value;
    const FE::Real hidden_circle_center_value =
        evaluator.evaluate(0, {{0.25, 0.07, 0.0}}).value;
    const FE::Real hidden_circle_outside_value =
        evaluator.evaluate(0, {{0.25, 0.071, 0.0}}).value;
    EXPECT_NEAR(visible_line_value, 0.0, 1.0e-12);
    EXPECT_LT(hidden_circle_center_value, -1.0e-10);
    EXPECT_GT(hidden_circle_outside_value, 1.0e-10);

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_fallback_policy =
        level_set::ImplicitCutFallbackPolicy::Fail;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;
    options.implicit_cut_max_subdivision_depth = 0;
    options.require_production_qualified_implicit_cut_backend = true;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    int fail_closed_count = 0;
    try {
        (void)lifecycle.build(system, options, solution);
        FAIL() << "Expected unresolved hidden topology to fail closed";
    } catch (const std::invalid_argument& ex) {
        ++fail_closed_count;
        const std::string message = ex.what();
        EXPECT_NE(message.find("regular graph topology"), std::string::npos)
            << message;
        EXPECT_NE(message.find("bounded topology-refinement depth"),
                  std::string::npos)
            << message;
    }

    EXPECT_EQ(fail_closed_count, 1);
    RecordProperty("certified_q3_hidden_component_visible_line_residual",
                   ::testing::PrintToString(std::abs(visible_line_value)));
    RecordProperty("certified_q3_hidden_component_center_value",
                   ::testing::PrintToString(hidden_circle_center_value));
    RecordProperty("certified_q3_hidden_component_outside_value",
                   ::testing::PrintToString(hidden_circle_outside_value));
    RecordProperty("certified_q3_hidden_component_fail_closed_count",
                   fail_closed_count);
}

TEST(LevelSetInterfaceLifecycle,
     ProductionQualifiedQ2SerendipityCertifiedRangeDiscoversUnsampledInteriorInterval)
{
    constexpr int interface_marker = 885;
    const auto mesh =
        std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad8);
    auto scalar_space =
        makeAffineFixtureScalarSpace(FE::ElementType::Quad8, mesh);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    const auto polynomial = [](FE::Real x) {
        return (x - FE::Real{0.1}) * (x - FE::Real{0.2});
    };
    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_EQ(cell_dofs.size(), 8u);
    const auto offset = system.fieldDofOffset(phi);
    FE::Real minimum_nodal_value = std::numeric_limits<FE::Real>::infinity();
    for (std::size_t i = 0u; i < cell_dofs.size(); ++i) {
        const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
            FE::ElementType::Quad8, i);
        const FE::Real value = polynomial(xi[0]);
        minimum_nodal_value = std::min(minimum_nodal_value, value);
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] = value;
    }
    ASSERT_GT(minimum_nodal_value, 0.0);

    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);
    const FE::Real center_probe_value =
        evaluator.evaluate(0, {{0.0, 0.0, 0.0}}).value;
    const FE::Real hidden_interval_value =
        evaluator.evaluate(0, {{0.15, 0.0, 0.0}}).value;
    ASSERT_GT(center_probe_value, 0.0);
    ASSERT_LT(hidden_interval_value, 0.0);

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_fallback_policy =
        level_set::ImplicitCutFallbackPolicy::Fail;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;
    options.implicit_cut_max_subdivision_depth = 0;
    options.require_production_qualified_implicit_cut_backend = true;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.interface_marker, interface_marker);
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u);
    EXPECT_GT(result.summary.active_fragment_count, 0u);
    EXPECT_GT(result.summary.negative_volume_measure, 0.02);
    EXPECT_LT(result.summary.negative_volume_measure, 0.5);
    EXPECT_GT(result.summary.positive_volume_measure, 0.0);
    EXPECT_NE(result.diagnostic.find("certified_tensor_range_available=1"),
              std::string::npos)
        << result.diagnostic;
    EXPECT_EQ(result.diagnostic.find("certified_same_sign_refinements=0"),
              std::string::npos)
        << result.diagnostic;
    EXPECT_NE(result.diagnostic.find("certified_range_fail_closed=0"),
              std::string::npos)
        << result.diagnostic;

    const auto diagnostic_count = [&](const std::string& name) {
        const auto begin = result.diagnostic.find(name + "=");
        if (begin == std::string::npos) {
            return std::size_t{0};
        }
        const auto value_begin = begin + name.size() + 1u;
        const auto value_end = result.diagnostic.find(';', value_begin);
        return static_cast<std::size_t>(std::stoull(
            result.diagnostic.substr(value_begin, value_end - value_begin)));
    };
    const auto range_queries = diagnostic_count("certified_range_queries");
    const auto same_sign_refinements =
        diagnostic_count("certified_same_sign_refinements");
    EXPECT_GT(range_queries, 0u);
    EXPECT_GT(same_sign_refinements, 0u);

    RecordProperty("certified_q2_serendipity_hidden_interval_minimum_nodal_value",
                   ::testing::PrintToString(minimum_nodal_value));
    RecordProperty("certified_q2_serendipity_hidden_interval_center_probe_value",
                   ::testing::PrintToString(center_probe_value));
    RecordProperty("certified_q2_serendipity_hidden_interval_interior_value",
                   ::testing::PrintToString(hidden_interval_value));
    RecordProperty("certified_q2_serendipity_hidden_interval_negative_volume",
                   ::testing::PrintToString(
                       result.summary.negative_volume_measure));
    RecordProperty("certified_q2_serendipity_hidden_interval_fragment_count",
                   static_cast<int>(result.summary.active_fragment_count));
    RecordProperty("certified_q2_serendipity_hidden_interval_range_query_count",
                   static_cast<int>(range_queries));
    RecordProperty("certified_q2_serendipity_hidden_interval_refinement_count",
                   static_cast<int>(same_sign_refinements));
}

TEST(LevelSetInterfaceLifecycle,
     ProductionQualifiedSayeRejectsUncertifiedCompleteQ4TensorField)
{
    constexpr int interface_marker = 883;
    const auto mesh =
        std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad4);
    auto scalar_space = FE::spaces::Space(
        FE::spaces::SpaceType::H1, mesh, /*order=*/4, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_EQ(cell_dofs.size(), 25u);
    const auto offset = system.fieldDofOffset(phi);
    for (const auto dof : cell_dofs) {
        solution[static_cast<std::size_t>(offset + dof)] = 1.0;
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_fallback_policy =
        level_set::ImplicitCutFallbackPolicy::Fail;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;
    options.require_production_qualified_implicit_cut_backend = true;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    try {
        (void)lifecycle.build(system, options, solution);
        FAIL() << "Expected the uncertified complete Q4 tensor range to be rejected";
    } catch (const std::invalid_argument& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("range certification is limited to Q2 and Q3"),
                  std::string::npos)
            << message;
        EXPECT_NE(message.find("higher orders require a certified range"),
                  std::string::npos)
            << message;
    }
    RecordProperty("production_q4_uncertified_rejection_count", 1);
}

TEST(LevelSetInterfaceLifecycle,
     ProductionQualifiedHighOrderDiscoversSerendipityInteriorProbeIsland)
{
    constexpr int interface_marker = 882;
    const auto mesh =
        std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad8);
    auto scalar_space =
        makeAffineFixtureScalarSpace(FE::ElementType::Quad8, mesh);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_EQ(cell_dofs.size(), 8u);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
        const FE::Real value = i < 4u ? FE::Real{1.0} : FE::Real{0.1};
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] = value;
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_fallback_policy =
        level_set::ImplicitCutFallbackPolicy::Fail;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;
    options.implicit_cut_max_subdivision_depth = 0;
    options.require_production_qualified_implicit_cut_backend = true;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.interface_marker, interface_marker);
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u);
    EXPECT_GT(result.summary.active_fragment_count, 0u);
    EXPECT_GT(result.summary.negative_volume_measure, 0.0);
    EXPECT_GT(result.summary.positive_volume_measure, 0.0);
    EXPECT_EQ(result.diagnostic.find("same-sign-corner"), std::string::npos)
        << result.diagnostic;
}

TEST(LevelSetInterfaceLifecycle,
     Saye3DTerminalBoxUsesInteriorHintToSplitSameSignCorners)
{
    constexpr int interface_marker = 884;
    constexpr FE::Real radius = FE::Real{0.15};
    const auto result = buildSingleHexSayeCut(
        [radius](const std::array<FE::Real, 3>& x) {
            return x[0] * x[0] + x[1] * x[1] + x[2] * x[2] -
                   radius * radius;
        },
        /*subdivision_depth=*/0,
        /*interface_order=*/2,
        /*volume_order=*/2,
        interface_marker);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.interface_marker, interface_marker);
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 1u);
    EXPECT_NE(result.diagnostic.find("high_order_downgrade=true"),
              std::string::npos)
        << result.diagnostic;
    EXPECT_GT(result.summary.active_fragment_count, 0u);
    EXPECT_GT(result.summary.negative_volume_measure, 0.0);
    EXPECT_GT(result.summary.positive_volume_measure, 0.0);
}

TEST(LevelSetInterfaceLifecycle, LinearCorner2DSegmentSupportsHigherInterfaceQuadrature)
{
    constexpr int interface_marker = 74;
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad4);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] - FE::Real(0.5));
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.tolerance = 1.0e-12;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.achieved_interface_quadrature_order, 2);
    EXPECT_EQ(result.domain.request().resolvedInterfaceQuadratureOrder(), 2);
    EXPECT_EQ(result.summary.quadrature_point_count, 2u);

    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_EQ(interface_rules.size(), 1u);
    EXPECT_TRUE(interface_rules.front().linear_corner_surface.has_value());
    EXPECT_EQ(interface_rules.front().exact_polynomial_order, 2);
    EXPECT_EQ(interface_rules.front().policy.name,
              "gauss-segment-level-set-interface");
    EXPECT_EQ(interface_rules.front().points.size(), 2u);
    EXPECT_EQ(interface_rules.front().provenance.requested_quadrature_order, 2);
    EXPECT_EQ(interface_rules.front().provenance.achieved_quadrature_order, 2);
}

TEST(LevelSetInterfaceLifecycle, QuadraturePolicyKeyChangesWithBackendOptions)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2] - FE::Real(0.5));
    }

    level_set::LevelSetGeneratedInterfaceOptions base_options{};
    base_options.level_set_field_name = "phi";
    base_options.requested_interface_marker = 74;
    base_options.domain_id = "water-air";
    base_options.interface_quadrature_order = 0;
    base_options.volume_quadrature_order = 1;

    const auto build_policy_key =
        [&](const level_set::LevelSetGeneratedInterfaceOptions& options)
            -> std::uint64_t {
        level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
        const auto result = lifecycle.build(system, options, solution);
        EXPECT_TRUE(result.success) << result.diagnostic;
        return result.domain.request().quadrature_policy_key;
    };

    const auto base_key = build_policy_key(base_options);
    ASSERT_NE(base_key, 0u);

    auto changed_tolerance = base_options;
    changed_tolerance.implicit_cut_root_tolerance = 1.0e-8;
    EXPECT_NE(base_key, build_policy_key(changed_tolerance));

    auto changed_coordinate_tolerance = base_options;
    changed_coordinate_tolerance.implicit_cut_root_coordinate_tolerance = 5.0e-11;
    EXPECT_NE(base_key, build_policy_key(changed_coordinate_tolerance));

    auto changed_root_iterations = base_options;
    changed_root_iterations.implicit_cut_root_max_iterations = 32;
    EXPECT_NE(base_key, build_policy_key(changed_root_iterations));

    auto changed_depth = base_options;
    changed_depth.implicit_cut_max_subdivision_depth = 5;
    EXPECT_NE(base_key, build_policy_key(changed_depth));

    auto changed_fallback = base_options;
    changed_fallback.implicit_cut_fallback_policy =
        level_set::ImplicitCutFallbackPolicy::LinearCorner;
    EXPECT_NE(base_key, build_policy_key(changed_fallback));

    auto changed_interface_order = base_options;
    changed_interface_order.interface_quadrature_order = 1;
    EXPECT_NE(base_key, build_policy_key(changed_interface_order));

    auto changed_volume_order = base_options;
    changed_volume_order.volume_quadrature_order = 2;
    EXPECT_NE(base_key, build_policy_key(changed_volume_order));

    auto changed_degenerate_policy = base_options;
    changed_degenerate_policy.keep_degenerate_fragments = true;
    EXPECT_NE(base_key, build_policy_key(changed_degenerate_policy));

    auto changed_aligned_parent = base_options;
    changed_aligned_parent.aligned_zero_interface_parent_side =
        FE::geometry::CutIntegrationSide::Negative;
    EXPECT_NE(base_key, build_policy_key(changed_aligned_parent));

    auto changed_corner_policy = base_options;
    changed_corner_policy.allow_corner_linearized_geometry = true;
    EXPECT_NE(base_key, build_policy_key(changed_corner_policy));
}

TEST(LevelSetInterfaceLifecycle,
     AcceptsDifferentiatedQuadratureForLinearCornerTangentPolicy)
{
    constexpr int interface_marker = 94;
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2] - FE::Real(0.5));
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "linear_differentiated";
    options.geometry_tangent_policy =
        level_set::GeometryTangentPolicy::DifferentiatedQuadrature;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);
    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.geometry_tangent_policy,
              level_set::GeometryTangentPolicy::DifferentiatedQuadrature);
    EXPECT_EQ(result.domain.request().geometry_tangent_policy,
              "DifferentiatedQuadrature");
    ASSERT_FALSE(result.domain.interfaceQuadratureRules().empty());
    EXPECT_EQ(result.domain.interfaceQuadratureRules().front()
	                  .provenance.geometry_tangent_policy,
	              "DifferentiatedQuadrature");
}

TEST(LevelSetInterfaceLifecycle,
     GeneratedInterfaceTwoSidedBindingsExposeParentCellSides)
{
    constexpr int interface_marker = 914;
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2] - FE::Real(0.5));
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "two_sided_binding";

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);
    ASSERT_TRUE(result.success) << result.diagnostic;

    const auto bindings = result.domain.twoSidedParentCellBindings();
    ASSERT_EQ(bindings.size(), result.domain.summary().active_fragment_count);
    ASSERT_FALSE(bindings.empty());

    std::set<std::uint64_t> negative_region_ids;
    std::set<std::uint64_t> positive_region_ids;
    for (const auto& region : result.domain.volumeRegions()) {
        if (!region.active()) {
            continue;
        }
        if (region.side == FE::geometry::CutIntegrationSide::Negative) {
            negative_region_ids.insert(region.stable_id);
        } else if (region.side == FE::geometry::CutIntegrationSide::Positive) {
            positive_region_ids.insert(region.stable_id);
        }
    }
    ASSERT_FALSE(negative_region_ids.empty());
    ASSERT_FALSE(positive_region_ids.empty());

    for (const auto& binding : bindings) {
        EXPECT_TRUE(binding.complete());
        EXPECT_EQ(binding.interface_marker, interface_marker);
        EXPECT_EQ(binding.parent_cell, 0);
        EXPECT_EQ(binding.minus_side,
                  FE::interfaces::CutInterfaceSideTag::Negative);
        EXPECT_EQ(binding.plus_side,
                  FE::interfaces::CutInterfaceSideTag::Positive);
        EXPECT_GT(binding.interface_stable_id, 0u);
        EXPECT_FALSE(binding.interface_topology_id.empty());
        EXPECT_FALSE(binding.negative_volume_region_stable_ids.empty());
        EXPECT_FALSE(binding.positive_volume_region_stable_ids.empty());
        for (const auto stable_id : binding.negative_volume_region_stable_ids) {
            EXPECT_NE(negative_region_ids.find(stable_id),
                      negative_region_ids.end());
        }
        for (const auto stable_id : binding.positive_volume_region_stable_ids) {
            EXPECT_NE(positive_region_ids.find(stable_id),
                      positive_region_ids.end());
        }
    }
}

TEST(LevelSetInterfaceLifecycle,
     RejectsHighOrderDifferentiatedQuadratureTangentPolicyUntilSensitivitiesExist)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2] - FE::Real(0.5));
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.geometry_mode = level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::HighOrderSubcell;
    options.geometry_tangent_policy =
        level_set::GeometryTangentPolicy::DifferentiatedQuadrature;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    try {
        (void)lifecycle.build(system, options, solution);
        FAIL() << "Expected high-order differentiated quadrature tangent policy rejection";
    } catch (const std::invalid_argument& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("DifferentiatedQuadrature"), std::string::npos);
        EXPECT_NE(message.find("LinearCorner"), std::string::npos);
        EXPECT_NE(message.find("regenerated-rule"), std::string::npos);
        EXPECT_NE(message.find("curvature"), std::string::npos);
        EXPECT_NE(message.find("topology"), std::string::npos);
    }
}

TEST(LevelSetInterfaceLifecycle, RejectsInvalidImplicitRootPolishingControls)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    FE::systems::FESystem system(mesh);
    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    level_set::LevelSetGeneratedInterfaceOptions options{};

    auto bad_coordinate_tolerance = options;
    bad_coordinate_tolerance.implicit_cut_root_coordinate_tolerance = 0.0;
    try {
        (void)lifecycle.build(system,
                              bad_coordinate_tolerance,
                              std::span<const FE::Real>{});
        FAIL() << "Expected invalid root coordinate tolerance to be rejected";
    } catch (const std::invalid_argument& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("implicit_cut_root_coordinate_tolerance"),
                  std::string::npos);
        EXPECT_NE(message.find("positive"), std::string::npos);
    }

    auto bad_max_iterations = options;
    bad_max_iterations.implicit_cut_root_max_iterations = 0;
    try {
        (void)lifecycle.build(system,
                              bad_max_iterations,
                              std::span<const FE::Real>{});
        FAIL() << "Expected invalid root max iterations to be rejected";
    } catch (const std::invalid_argument& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("implicit_cut_root_max_iterations"),
                  std::string::npos);
        EXPECT_NE(message.find("positive"), std::string::npos);
    }
}

TEST(LevelSetInterfaceLifecycle, ReportsQuadratureSensitivityCapabilityStub)
{
    const auto refreshed =
        level_set::geometryQuadratureSensitivitySupport(
            level_set::GeometryTangentPolicy::RefreshedFrozenQuadrature);
    EXPECT_EQ(refreshed.policy,
              level_set::GeometryTangentPolicy::RefreshedFrozenQuadrature);
    EXPECT_FALSE(refreshed.complete());
    EXPECT_TRUE(refreshed.point_location_sensitivity_available);
    EXPECT_FALSE(refreshed.quadrature_weight_sensitivity_available);
    EXPECT_TRUE(refreshed.measure_sensitivity_available);
    EXPECT_TRUE(refreshed.normal_sensitivity_available);
    EXPECT_FALSE(refreshed.topology_transition_sensitivity_available);
    EXPECT_NE(refreshed.diagnostic.find("fixed during tangent assembly"),
              std::string::npos);
    EXPECT_NE(refreshed.diagnostic.find("point-location"),
              std::string::npos);
    EXPECT_NE(refreshed.diagnostic.find("interface-measure"),
              std::string::npos);
    EXPECT_NE(refreshed.diagnostic.find("normal"),
              std::string::npos);

    const auto differentiated =
        level_set::geometryQuadratureSensitivitySupport(
            level_set::GeometryTangentPolicy::DifferentiatedQuadrature);
    EXPECT_EQ(differentiated.policy,
              level_set::GeometryTangentPolicy::DifferentiatedQuadrature);
    EXPECT_FALSE(differentiated.complete());
    EXPECT_TRUE(differentiated.point_location_sensitivity_available);
    EXPECT_TRUE(differentiated.quadrature_weight_sensitivity_available);
    EXPECT_TRUE(differentiated.measure_sensitivity_available);
    EXPECT_TRUE(differentiated.normal_sensitivity_available);
    EXPECT_FALSE(differentiated.topology_transition_sensitivity_available);
    EXPECT_NE(differentiated.diagnostic.find("LinearCorner"),
              std::string::npos);
    EXPECT_NE(differentiated.diagnostic.find("exact first-order"),
              std::string::npos);
    EXPECT_NE(differentiated.diagnostic.find("regenerated-rule"),
              std::string::npos);
    EXPECT_NE(differentiated.diagnostic.find("curvature"),
              std::string::npos);
    EXPECT_NE(differentiated.diagnostic.find("topology"), std::string::npos);
}

TEST(LevelSetCellEvaluator, P1ReproducesCornerValuesAndReferenceGradient)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2] - FE::Real(0.5));
    }

    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);

    const auto at_origin = evaluator.evaluate(0, {{0.0, 0.0, 0.0}});
    EXPECT_EQ(at_origin.interpolation_order, 1);
    EXPECT_EQ(at_origin.implicit_geometry_order, 1);
    EXPECT_NEAR(at_origin.value, -0.5, 1.0e-12);
    EXPECT_NEAR(at_origin.reference_gradient[0], 1.0, 1.0e-12);
    EXPECT_NEAR(at_origin.reference_gradient[1], 1.0, 1.0e-12);
    EXPECT_NEAR(at_origin.reference_gradient[2], 1.0, 1.0e-12);

    const auto at_vertex_one = evaluator.evaluate(0, {{1.0, 0.0, 0.0}});
    EXPECT_NEAR(at_vertex_one.value, 0.5, 1.0e-12);
}

TEST(LevelSetCellEvaluator, P2RespondsToEdgeDofsAtInteriorNodes)
{
    const auto mesh = std::make_shared<SingleTetra10GeometryMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 10u);

    const auto offset = system.fieldDofOffset(phi);
    solution[static_cast<std::size_t>(offset + cell_dofs[4])] = 2.0;

    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);

    const auto at_edge_node = evaluator.evaluate(0, {{0.5, 0.0, 0.0}});
    EXPECT_EQ(at_edge_node.interpolation_order, 2);
    EXPECT_EQ(at_edge_node.implicit_geometry_order, 2);
    EXPECT_NEAR(at_edge_node.value, 2.0, 1.0e-12);

    const auto linear_corner =
        evaluator.evaluateLinearCorner(0, {{0.5, 0.0, 0.0}});
    EXPECT_EQ(linear_corner.interpolation_order, 2);
    EXPECT_EQ(linear_corner.implicit_geometry_order, 1);
    EXPECT_NEAR(linear_corner.value, 0.0, 1.0e-12);
    EXPECT_NEAR(linear_corner.reference_gradient[0], 0.0, 1.0e-12);
    EXPECT_NEAR(linear_corner.reference_gradient[1], 0.0, 1.0e-12);
    EXPECT_NEAR(linear_corner.reference_gradient[2], 0.0, 1.0e-12);

    const auto at_vertex = evaluator.evaluate(0, {{0.0, 0.0, 0.0}});
    EXPECT_NEAR(at_vertex.value, 0.0, 1.0e-12);
}

TEST(LevelSetCellEvaluator, P3RespondsToInteriorDofsWhereAvailable)
{
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad4);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/3, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_EQ(cell_dofs.size(), 16u);

    const auto offset = system.fieldDofOffset(phi);
    constexpr std::size_t first_cell_interior_dof = 12u;
    solution[static_cast<std::size_t>(
        offset + cell_dofs[first_cell_interior_dof])] = 7.0;

    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);

    const auto at_interior = evaluator.evaluate(
        0, {{FE::Real(-1.0) / FE::Real(3.0),
             FE::Real(-1.0) / FE::Real(3.0),
             0.0}});
    EXPECT_EQ(at_interior.interpolation_order, 3);
    EXPECT_EQ(at_interior.implicit_geometry_order, 3);
    EXPECT_NEAR(at_interior.value, 7.0, 1.0e-12);

    const auto at_corner = evaluator.evaluate(0, {{-1.0, -1.0, 0.0}});
    EXPECT_NEAR(at_corner.value, 0.0, 1.0e-12);
}

TEST(LevelSetCellEvaluator, ReferenceGradientMatchesFiniteDifference)
{
    const auto mesh = std::make_shared<SingleTetra10GeometryMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 10u);

    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            FE::Real(0.1) * static_cast<FE::Real>(i + 1u);
    }

    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);

    const std::array<FE::Real, 3> xi{{0.2, 0.2, 0.2}};
    const auto evaluation = evaluator.evaluate(0, xi);
    constexpr FE::Real eps = 1.0e-6;
    for (std::size_t d = 0; d < 3u; ++d) {
        auto plus = xi;
        auto minus = xi;
        plus[d] += eps;
        minus[d] -= eps;
        const auto value_plus = evaluator.evaluate(0, plus).value;
        const auto value_minus = evaluator.evaluate(0, minus).value;
        const auto finite_difference =
            (value_plus - value_minus) / (FE::Real{2.0} * eps);
        EXPECT_NEAR(evaluation.reference_gradient[d],
                    finite_difference,
                    1.0e-8);
    }
}

TEST(LevelSetCellEvaluator, UsesFieldOffsetInFullStateVector)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto velocity_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/3);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    (void)system.addField(FE::systems::FieldSpec{
        .name = "Velocity",
        .space = velocity_space,
        .components = 3,
    });
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 1000.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2] - FE::Real(0.5));
    }

    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);
    const auto at_origin = evaluator.evaluate(0, {{0.0, 0.0, 0.0}});
    EXPECT_NEAR(at_origin.value, -0.5, 1.0e-12);
    EXPECT_NEAR(at_origin.reference_gradient[0], 1.0, 1.0e-12);
    EXPECT_NEAR(at_origin.reference_gradient[1], 1.0, 1.0e-12);
    EXPECT_NEAR(at_origin.reference_gradient[2], 1.0, 1.0e-12);
}

TEST(LevelSetCellEvaluator, ReportsCellEvaluationFailure)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);

    try {
        (void)evaluator.evaluate(99, {{0.0, 0.0, 0.0}});
        FAIL() << "Expected invalid cell evaluation to fail";
    } catch (const std::invalid_argument& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("could not evaluate cell 99"), std::string::npos);
    }
}

TEST(LevelSetInterfaceLifecycle, RejectsHighOrderImplicitModeOnUnsupportedTetra)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2] - FE::Real(0.5));
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    try {
        (void)lifecycle.build(system, options, solution);
        FAIL() << "Expected unsupported high-order tetrahedron backend to be rejected";
    } catch (const std::invalid_argument& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("global high-order backend validation"),
                  std::string::npos);
        EXPECT_NE(message.find("backend=SayeHyperrectangle"), std::string::npos);
        EXPECT_NE(message.find("element_type=Tetra4"), std::string::npos);
        EXPECT_NE(message.find("possible_interface_order=-1"),
                  std::string::npos);
        EXPECT_NE(message.find("implicit_cut_quadrature_backend=Auto"),
                  std::string::npos);
    }
}

TEST(LevelSetInterfaceLifecycle, MixedElementUnsupportedBackendReportsCellAndElement)
{
    const auto mesh = std::make_shared<MixedQuadTriangleMeshAccess>();
    FE::interfaces::CutInterfaceDomainRequest request{};
    request.source = FE::interfaces::LevelSetInterfaceSource::fromField(
        /*field_id=*/42,
        /*layout_revision=*/1,
        /*value_revision=*/2);
    request.interface_marker = 901;
    request.quadrature_order = 1;
    request.interface_quadrature_order = 1;
    request.volume_quadrature_order = 1;
    request.implicit_geometry_mode = "LinearCorner";
    request.implicit_quadrature_backend = "LinearCorner";
    request.implicit_fallback_policy = "Fail";

    FE::interfaces::LevelSetInterfaceDomain domain(request);
    std::vector<std::array<FE::Real, 3>> quad_coordinates;
    mesh->getCellCoordinates(/*cell_id=*/0, quad_coordinates);
    FE::interfaces::appendLinearLevelSetCellCut2D(
        domain,
        FE::interfaces::LevelSetCellCutInput{
            .parent_cell = 0,
            .element_type = FE::ElementType::Quad4,
            .node_coordinates = quad_coordinates,
            .level_set_values = {-1.0, 1.0, 1.0, -1.0}});

    std::vector<std::array<FE::Real, 3>> triangle_coordinates;
    mesh->getCellCoordinates(/*cell_id=*/1, triangle_coordinates);
    FE::interfaces::appendLinearLevelSetCellCut2D(
        domain,
        FE::interfaces::LevelSetCellCutInput{
            .parent_cell = 1,
            .element_type = FE::ElementType::Triangle3,
            .node_coordinates = triangle_coordinates,
            .level_set_values = {-0.5, 0.5, -0.5}});

    const auto interface_rules =
        domain.interfaceQuadratureRules();
    ASSERT_EQ(interface_rules.size(), 2u);
    EXPECT_EQ(interface_rules[0].provenance.parent_entity, 0);
    EXPECT_EQ(interface_rules[1].provenance.parent_entity, 1);
    EXPECT_EQ(interface_rules[0].provenance.implicit_quadrature_backend,
              "LinearCorner");
    EXPECT_EQ(interface_rules[1].provenance.implicit_quadrature_backend,
              "LinearCorner");

    const auto volume_rules = domain.volumeQuadratureRules();
    ASSERT_EQ(volume_rules.size(), 4u);
    EXPECT_EQ(volume_rules[0].provenance.parent_entity, 0);
    EXPECT_EQ(volume_rules[1].provenance.parent_entity, 0);
    EXPECT_EQ(volume_rules[2].provenance.parent_entity, 1);
    EXPECT_EQ(volume_rules[3].provenance.parent_entity, 1);
    EXPECT_EQ(volume_rules[0].side, FE::geometry::CutIntegrationSide::Negative);
    EXPECT_EQ(volume_rules[1].side, FE::geometry::CutIntegrationSide::Positive);
    EXPECT_EQ(volume_rules[2].side, FE::geometry::CutIntegrationSide::Negative);
    EXPECT_EQ(volume_rules[3].side, FE::geometry::CutIntegrationSide::Positive);

    level_set::ImplicitCutQuadratureBackendCellInput backend_input{};
    backend_input.linearized_input.parent_cell = 1;
    backend_input.linearized_input.element_type = FE::ElementType::Triangle3;
    backend_input.linearized_input.node_coordinates = triangle_coordinates;
    backend_input.linearized_input.level_set_values = {-0.5, 0.5, -0.5};
    const auto& saye_backend =
        level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    const auto saye_result = saye_backend.cut(/*mesh_dimension=*/2,
                                             request,
                                             backend_input);
    ASSERT_FALSE(saye_result.cut.supported);
    const std::string saye_message =
        level_set::levelSetImplicitCutBackendCellDiagnostic(
            level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
            /*cell_id=*/1,
            FE::ElementType::Triangle3,
            saye_result.cut.diagnostic);
    EXPECT_NE(saye_message.find("backend=SayeHyperrectangle"), std::string::npos);
    EXPECT_NE(saye_message.find("cell=1"), std::string::npos);
    EXPECT_NE(saye_message.find("element_type=Triangle3"), std::string::npos);
    EXPECT_NE(saye_message.find("quadrilateral"), std::string::npos);

    backend_input.linearized_input.parent_cell = 0;
    backend_input.linearized_input.element_type = FE::ElementType::Quad4;
    backend_input.linearized_input.node_coordinates = quad_coordinates;
    backend_input.linearized_input.level_set_values = {-1.0, 1.0, 1.0, -1.0};
    const auto& subcell_backend =
        level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    const auto subcell_result = subcell_backend.cut(/*mesh_dimension=*/2,
                                                   request,
                                                   backend_input);
    ASSERT_FALSE(subcell_result.cut.supported);
    const std::string subcell_message =
        level_set::levelSetImplicitCutBackendCellDiagnostic(
            level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
            /*cell_id=*/0,
            FE::ElementType::Quad4,
            subcell_result.cut.diagnostic);
    EXPECT_NE(subcell_message.find("backend=HighOrderSubcell"), std::string::npos);
    EXPECT_NE(subcell_message.find("cell=0"), std::string::npos);
    EXPECT_NE(subcell_message.find("element_type=Quad4"), std::string::npos);
    EXPECT_NE(subcell_message.find("triangular"), std::string::npos);
}

TEST(LevelSetInterfaceLifecycle, AutoBackendDispatchesMixedQuadTriangleCells)
{
    const auto mesh = std::make_shared<MixedQuadTriangleMeshAccess>();
    auto scalar_space = std::make_shared<MixedQuadTriangleLinearH1Space>();

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeMixedQuadTriangleSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < mesh->numVertices(); ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        const FE::Real value =
            vertex < 4 ? x[0] : x[0] - FE::Real{2.5};
        setFieldComponentValue(solution, system, phi, vertex, value);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = 902;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::Auto;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 1;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::Auto);
    EXPECT_EQ(result.domain.request().implicit_quadrature_backend, "Auto");
    EXPECT_EQ(result.corner_linearized_cell_count, 0u);

    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_EQ(interface_rules.size(), 2u);
    EXPECT_EQ(interface_rules[0].provenance.parent_entity, 0);
    EXPECT_EQ(interface_rules[0].provenance.implicit_quadrature_backend,
              "SayeHyperrectangle");
    EXPECT_EQ(interface_rules[0].provenance.selected_implicit_quadrature_backend,
              "SayeHyperrectangle");
    EXPECT_EQ(interface_rules[1].provenance.parent_entity, 1);
    EXPECT_EQ(interface_rules[1].provenance.implicit_quadrature_backend,
              "HighOrderSubcell");
    EXPECT_EQ(interface_rules[1].provenance.selected_implicit_quadrature_backend,
              "HighOrderSubcell");

    const auto volume_rules = result.domain.volumeQuadratureRules();
    ASSERT_EQ(volume_rules.size(), 4u);
    for (const auto& rule : volume_rules) {
        if (rule.provenance.parent_entity == 0) {
            EXPECT_EQ(rule.provenance.implicit_quadrature_backend,
                      "SayeHyperrectangle");
            EXPECT_EQ(rule.provenance.selected_implicit_quadrature_backend,
                      "SayeHyperrectangle");
        } else {
            EXPECT_EQ(rule.provenance.parent_entity, 1);
            EXPECT_EQ(rule.provenance.implicit_quadrature_backend,
                      "HighOrderSubcell");
            EXPECT_EQ(rule.provenance.selected_implicit_quadrature_backend,
                      "HighOrderSubcell");
        }
    }
}

TEST(LevelSetInterfaceLifecycle,
     ProductionQualificationRequirementAcceptsQualifiedSayeQuad)
{
    const auto result = buildSingleQuadEllipseCut(
        /*semi_major=*/0.75,
        /*semi_minor=*/0.50,
        /*subdivision_depth=*/5,
        /*interface_order=*/2,
        /*volume_order=*/2,
        /*interface_marker=*/914,
        /*require_production_qualified_backend=*/true);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.domain.request().required_implicit_cut_backend_qualification,
              "ProductionQualified");
    EXPECT_EQ(result.domain.request().implicit_quadrature_backend,
              "SayeHyperrectangle");
    EXPECT_EQ(result.selected_implicit_cut_quadrature_backend_counts[
                  static_cast<std::size_t>(
                      level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle)],
              1u);

    FE::Real represented_negative_crossing = 0.0;
    try {
        (void)buildSingleQuadEllipseCut(
            /*semi_major=*/0.75,
            /*semi_minor=*/0.50,
            /*subdivision_depth=*/5,
            /*interface_order=*/2,
            /*volume_order=*/2,
            /*interface_marker=*/915,
            /*require_production_qualified_backend=*/true,
            /*constant_shift=*/-1.0e-12,
            &represented_negative_crossing);
        FAIL() << "Expected the represented negative crossing to fail closed";
    } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("regular graph topology"), std::string::npos)
            << message;
    }
    EXPECT_LT(represented_negative_crossing, 0.0);
    EXPECT_GT(std::abs(represented_negative_crossing),
              128.0 * std::numeric_limits<FE::Real>::epsilon());
    EXPECT_LT(std::abs(represented_negative_crossing), 1.0e-10);
}

TEST(LevelSetInterfaceLifecycle,
     ProductionQualificationRequirementRejectsExperimentalAutoCell)
{
    const auto mesh = std::make_shared<MixedQuadTriangleMeshAccess>();
    auto scalar_space = std::make_shared<MixedQuadTriangleLinearH1Space>();

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeMixedQuadTriangleSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < mesh->numVertices(); ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        const FE::Real value =
            vertex < 4 ? x[0] : x[0] - FE::Real{2.5};
        setFieldComponentValue(solution, system, phi, vertex, value);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = 915;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::Auto;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 1;
    options.require_production_qualified_implicit_cut_backend = true;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    try {
        (void)lifecycle.build(system, options, solution);
        FAIL() << "expected production qualification guard to reject Auto on mixed quad/triangle cells";
    } catch (const std::invalid_argument& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("required=ProductionQualified"),
                  std::string::npos);
        EXPECT_NE(message.find("capability_state=Experimental"),
                  std::string::npos);
        EXPECT_NE(message.find("element_type=Triangle3"),
                  std::string::npos);
    }
}

TEST(LevelSetInterfaceLifecycle,
     ProductionQualificationRequirementCoversFamilyMatrix)
{
    constexpr FE::Real cut = 0.37;

    struct PromotedCase {
        FE::ElementType element_type{FE::ElementType::Unknown};
        const char* element_name{""};
    };
    const std::array<PromotedCase, 3> promoted{{
        {FE::ElementType::Quad4, "Quad4"},
        {FE::ElementType::Quad8, "Quad8"},
        {FE::ElementType::Quad9, "Quad9"},
    }};

    int marker = 916;
    for (const auto& test_case : promoted) {
        SCOPED_TRACE(test_case.element_name);
        const auto result =
            buildSayeAffineHyperrectangleCut(
                test_case.element_type,
                marker++,
                cut,
                /*subdivision_depth=*/3,
                /*interface_order=*/1,
                /*volume_order=*/2,
                /*require_production_qualified_backend=*/true);
        ASSERT_TRUE(result.success) << result.diagnostic;
        EXPECT_EQ(result.domain.request().required_implicit_cut_backend_qualification,
                  "ProductionQualified");
        EXPECT_EQ(result.implicit_cut_quadrature_backend,
                  level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
        EXPECT_EQ(result.corner_linearized_cell_count, 0u);
        EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u)
            << result.diagnostic;
    }

    struct RejectedCase {
        FE::ElementType element_type{FE::ElementType::Unknown};
        level_set::ImplicitCutQuadratureBackend backend{
            level_set::ImplicitCutQuadratureBackend::Auto};
        const char* element_name{""};
    };
    const std::array<RejectedCase, 7> rejected{{
        {FE::ElementType::Triangle3,
         level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
         "Triangle3"},
        {FE::ElementType::Triangle6,
         level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
         "Triangle6"},
        {FE::ElementType::Tetra4,
         level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
         "Tetra4"},
        {FE::ElementType::Tetra10,
         level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
         "Tetra10"},
        {FE::ElementType::Hex8,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         "Hex8"},
        {FE::ElementType::Hex20,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         "Hex20"},
        {FE::ElementType::Hex27,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         "Hex27"},
    }};

    for (const auto& test_case : rejected) {
        SCOPED_TRACE(test_case.element_name);
        try {
            if (test_case.backend ==
                level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle) {
                (void)buildSayeAffineHyperrectangleCut(
                    test_case.element_type,
                    marker++,
                    cut,
                    /*subdivision_depth=*/3,
                    /*interface_order=*/1,
                    /*volume_order=*/2,
                    /*require_production_qualified_backend=*/true);
            } else {
                (void)buildHighOrderSubcellAffineSimplexCut(
                    test_case.element_type,
                    marker++,
                    cut,
                    /*subdivision_depth=*/3,
                    /*interface_order=*/1,
                    /*volume_order=*/2,
                    /*require_production_qualified_backend=*/true);
            }
            FAIL() << "Expected production qualification to reject "
                   << test_case.element_name;
        } catch (const std::invalid_argument& ex) {
            const std::string message = ex.what();
            EXPECT_NE(message.find("required=ProductionQualified"),
                      std::string::npos);
            EXPECT_NE(message.find("capability_state=Experimental"),
                      std::string::npos);
            EXPECT_NE(message.find(std::string("element_type=") +
                                   test_case.element_name),
                      std::string::npos);
        }
    }

    for (const auto type : {FE::ElementType::Wedge6,
                            FE::ElementType::Pyramid5}) {
        const char* element_name =
            type == FE::ElementType::Wedge6 ? "Wedge6" : "Pyramid5";
        SCOPED_TRACE(element_name);
        const auto mesh =
            std::make_shared<SingleUnsupportedMixedCellMeshAccess>(type);
        auto scalar_space =
            FE::spaces::Space(FE::spaces::SpaceType::H1,
                              mesh,
                              /*order=*/1,
                              /*components=*/1);

        FE::systems::FESystem system(mesh);
        const auto phi = system.addField(FE::systems::FieldSpec{
            .name = "phi",
            .space = scalar_space,
            .components = 1,
        });
        ASSERT_NO_THROW(
            system.setup({}, makeSingleUnsupportedMixedCellSetupInputs(type)));

        std::vector<FE::Real> solution(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
        for (FE::GlobalIndex vertex = 0; vertex < mesh->numVertices(); ++vertex) {
            const auto x = mesh->getNodeCoordinates(vertex);
            setFieldComponentValue(solution, system, phi, vertex, x[0]);
        }

        level_set::LevelSetGeneratedInterfaceOptions options{};
        options.level_set_field_name = "phi";
        options.requested_interface_marker = marker++;
        options.domain_id = "water-air";
        options.geometry_mode =
            level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
        options.implicit_cut_quadrature_backend =
            level_set::ImplicitCutQuadratureBackend::Auto;
        options.interface_quadrature_order = 1;
        options.volume_quadrature_order = 1;
        options.require_production_qualified_implicit_cut_backend = true;

        level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
        try {
            (void)lifecycle.build(system, options, solution);
            FAIL() << "Expected production qualification to fail closed for "
                   << element_name;
        } catch (const std::invalid_argument& ex) {
            const std::string message = ex.what();
            EXPECT_NE(message.find("backend=Auto"), std::string::npos);
            EXPECT_NE(message.find(std::string("element_type=") + element_name),
                      std::string::npos);
            EXPECT_NE(message.find("required=ProductionQualified"),
                      std::string::npos);
        }
    }
}

TEST(LevelSetInterfaceLifecycle,
     GlobalBackendValidationRejectsUnsupportedMixedCellsWithoutFallback)
{
    struct Case {
        level_set::ImplicitCutQuadratureBackend backend;
        const char* backend_name;
        const char* cell;
        const char* element_type;
    };

    for (const auto& test_case :
         {Case{level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
               "backend=SayeHyperrectangle",
               "cell=1",
               "element_type=Triangle3"},
          Case{level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
               "backend=HighOrderSubcell",
               "cell=0",
               "element_type=Quad4"}}) {
        try {
            (void)buildMixedQuadTriangleResult(
                /*reverse_cell_iteration=*/false,
                test_case.backend);
            FAIL() << "Expected unsupported global backend to fail validation";
        } catch (const std::invalid_argument& ex) {
            const std::string message = ex.what();
            EXPECT_NE(message.find("global high-order backend validation"),
                      std::string::npos);
            EXPECT_NE(message.find(test_case.backend_name), std::string::npos);
            EXPECT_NE(message.find(test_case.cell), std::string::npos);
            EXPECT_NE(message.find(test_case.element_type), std::string::npos);
            EXPECT_NE(message.find("fallback_policy=Fail"), std::string::npos);
            EXPECT_NE(message.find("linear_corner_fallback_supported=false"),
                      std::string::npos);
            EXPECT_NE(message.find("possible_interface_order=-1"),
                      std::string::npos);
            EXPECT_NE(message.find("possible_volume_order=-1"),
                      std::string::npos);
            EXPECT_NE(message.find("implicit_cut_quadrature_backend=Auto"),
                      std::string::npos);
            EXPECT_NE(message.find("Implicit_cut_fallback_policy=LinearCorner"),
                      std::string::npos);
        }
    }
}

TEST(LevelSetInterfaceLifecycle,
     GlobalBackendUsesExplicitLinearCornerFallbackForUnsupportedMixedCells)
{
    const auto result =
        buildMixedQuadTriangleResult(
            /*reverse_cell_iteration=*/false,
            level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
            level_set::ImplicitCutFallbackPolicy::LinearCorner);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    EXPECT_EQ(result.domain.request().implicit_quadrature_backend,
              "SayeHyperrectangle");
    EXPECT_EQ(result.domain.request().implicit_fallback_policy,
              "LinearCorner");
    EXPECT_EQ(result.domain.request().implicit_fallback_status, "Used");
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 1u);

    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_EQ(interface_rules.size(), 2u);
    for (const auto& rule : interface_rules) {
        if (rule.provenance.parent_entity == 0) {
            EXPECT_EQ(rule.provenance.implicit_quadrature_backend,
                      "SayeHyperrectangle");
            EXPECT_EQ(rule.provenance.selected_implicit_quadrature_backend,
                      "SayeHyperrectangle");
            EXPECT_EQ(rule.provenance.implicit_fallback_status, "None");
        } else {
            EXPECT_EQ(rule.provenance.parent_entity, 1);
            EXPECT_EQ(rule.provenance.implicit_quadrature_backend,
                      "LinearCorner");
            EXPECT_EQ(rule.provenance.selected_implicit_quadrature_backend,
                      "LinearCorner");
            EXPECT_EQ(rule.provenance.implicit_fallback_status, "Used");
        }
    }

    const auto volume_rules = result.domain.volumeQuadratureRules();
    ASSERT_FALSE(volume_rules.empty());
    std::size_t fallback_volume_rules = 0u;
    for (const auto& rule : volume_rules) {
        if (rule.provenance.parent_entity == 1) {
            ++fallback_volume_rules;
            EXPECT_EQ(rule.provenance.implicit_quadrature_backend,
                      "LinearCorner");
            EXPECT_EQ(rule.provenance.selected_implicit_quadrature_backend,
                      "LinearCorner");
            EXPECT_EQ(rule.provenance.implicit_fallback_status, "Used");
        }
    }
    EXPECT_GT(fallback_volume_rules, 0u);
}

TEST(LevelSetInterfaceLifecycle, AutoBackendDispatchesMixedHexTetraCells)
{
    const auto mesh = std::make_shared<MixedHexTetraMeshAccess>();
    auto scalar_space = std::make_shared<MixedHexTetraLinearH1Space>();

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeMixedHexTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < mesh->numVertices(); ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        const FE::Real value =
            vertex < 8 ? x[0] : x[0] - FE::Real{2.5};
        setFieldComponentValue(solution, system, phi, vertex, value);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = 903;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::Auto;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::Auto);
    EXPECT_EQ(result.domain.request().implicit_quadrature_backend, "Auto");
    EXPECT_EQ(result.domain.request().implicit_fallback_status, "None");
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u);
    EXPECT_EQ(result.corner_linearized_cell_count, 0u);

    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_FALSE(interface_rules.empty());
    std::size_t hex_interface_rules = 0u;
    std::size_t tetra_interface_rules = 0u;
    for (const auto& rule : interface_rules) {
        EXPECT_EQ(rule.provenance.implicit_fallback_status, "None");
        if (rule.provenance.parent_entity == 0) {
            ++hex_interface_rules;
            EXPECT_EQ(rule.provenance.implicit_quadrature_backend,
                      "SayeHyperrectangle");
            EXPECT_EQ(rule.provenance.selected_implicit_quadrature_backend,
                      "SayeHyperrectangle");
        } else {
            EXPECT_EQ(rule.provenance.parent_entity, 1);
            ++tetra_interface_rules;
            EXPECT_EQ(rule.provenance.implicit_quadrature_backend,
                      "HighOrderSubcell");
            EXPECT_EQ(rule.provenance.selected_implicit_quadrature_backend,
                      "HighOrderSubcell");
        }
    }
    EXPECT_GT(hex_interface_rules, 0u);
    EXPECT_GT(tetra_interface_rules, 0u);

    const auto volume_rules = result.domain.volumeQuadratureRules();
    ASSERT_FALSE(volume_rules.empty());
    std::size_t hex_volume_rules = 0u;
    std::size_t tetra_volume_rules = 0u;
    for (const auto& rule : volume_rules) {
        EXPECT_EQ(rule.provenance.implicit_fallback_status, "None");
        if (rule.provenance.parent_entity == 0) {
            ++hex_volume_rules;
            EXPECT_EQ(rule.provenance.implicit_quadrature_backend,
                      "SayeHyperrectangle");
            EXPECT_EQ(rule.provenance.selected_implicit_quadrature_backend,
                      "SayeHyperrectangle");
        } else {
            EXPECT_EQ(rule.provenance.parent_entity, 1);
            ++tetra_volume_rules;
            EXPECT_EQ(rule.provenance.implicit_quadrature_backend,
                      "HighOrderSubcell");
            EXPECT_EQ(rule.provenance.selected_implicit_quadrature_backend,
                      "HighOrderSubcell");
        }
    }
    EXPECT_GT(hex_volume_rules, 0u);
    EXPECT_GT(tetra_volume_rules, 0u);
}

TEST(LevelSetInterfaceLifecycle,
     AutoBackendMixedQuadTriangleRuleOrderIndependentOfCellIteration)
{
    const auto forward = buildMixedQuadTriangleAutoResult(
        /*reverse_cell_iteration=*/false);
    const auto reverse = buildMixedQuadTriangleAutoResult(
        /*reverse_cell_iteration=*/true);

    ASSERT_TRUE(forward.success) << forward.diagnostic;
    ASSERT_TRUE(reverse.success) << reverse.diagnostic;
    EXPECT_EQ(ruleSignatures(forward.domain.interfaceQuadratureRules()),
              ruleSignatures(reverse.domain.interfaceQuadratureRules()));
    EXPECT_EQ(ruleSignatures(forward.domain.volumeQuadratureRules()),
              ruleSignatures(reverse.domain.volumeQuadratureRules()));
    EXPECT_EQ(forward.summary.active_fragment_count,
              reverse.summary.active_fragment_count);
    EXPECT_EQ(forward.summary.active_volume_region_count,
              reverse.summary.active_volume_region_count);
}

TEST(LevelSetInterfaceLifecycle,
     AutoBackendMixedHexTetraRuleOrderIndependentOfCellIteration)
{
    const auto forward = buildMixedHexTetraAutoResult(
        /*reverse_cell_iteration=*/false);
    const auto reverse = buildMixedHexTetraAutoResult(
        /*reverse_cell_iteration=*/true);

    ASSERT_TRUE(forward.success) << forward.diagnostic;
    ASSERT_TRUE(reverse.success) << reverse.diagnostic;
    EXPECT_EQ(ruleSignatures(forward.domain.interfaceQuadratureRules()),
              ruleSignatures(reverse.domain.interfaceQuadratureRules()));
    EXPECT_EQ(ruleSignatures(forward.domain.volumeQuadratureRules()),
              ruleSignatures(reverse.domain.volumeQuadratureRules()));
    EXPECT_EQ(forward.summary.active_fragment_count,
              reverse.summary.active_fragment_count);
    EXPECT_EQ(forward.summary.active_volume_region_count,
              reverse.summary.active_volume_region_count);
}

TEST(LevelSetInterfaceLifecycle, AutoBackendFailsClosedForWedgeAndPyramidCells)
{
    for (const auto type : {FE::ElementType::Wedge6,
                            FE::ElementType::Pyramid5}) {
        const auto mesh = std::make_shared<SingleUnsupportedMixedCellMeshAccess>(type);
        auto scalar_space =
            FE::spaces::Space(FE::spaces::SpaceType::H1,
                              mesh,
                              /*order=*/1,
                              /*components=*/1);

        FE::systems::FESystem system(mesh);
        const auto phi = system.addField(FE::systems::FieldSpec{
            .name = "phi",
            .space = scalar_space,
            .components = 1,
        });
        ASSERT_NO_THROW(
            system.setup({}, makeSingleUnsupportedMixedCellSetupInputs(type)));

        std::vector<FE::Real> solution(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
        for (FE::GlobalIndex vertex = 0; vertex < mesh->numVertices(); ++vertex) {
            const auto x = mesh->getNodeCoordinates(vertex);
            setFieldComponentValue(solution, system, phi, vertex, x[0]);
        }

        level_set::LevelSetGeneratedInterfaceOptions options{};
        options.level_set_field_name = "phi";
        options.requested_interface_marker = 904;
        options.domain_id = "water-air";
        options.geometry_mode =
            level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
        options.implicit_cut_quadrature_backend =
            level_set::ImplicitCutQuadratureBackend::Auto;
        options.interface_quadrature_order = 1;
        options.volume_quadrature_order = 1;

        level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
        try {
            (void)lifecycle.build(system, options, solution);
            FAIL() << "Expected Auto backend to reject unsupported mixed cell";
        } catch (const std::invalid_argument& ex) {
            const std::string message = ex.what();
            EXPECT_NE(message.find("backend=Auto"), std::string::npos);
            EXPECT_NE(message.find("cell=0"), std::string::npos);
            EXPECT_NE(message.find(type == FE::ElementType::Wedge6
                                       ? "element_type=Wedge6"
                                       : "element_type=Pyramid5"),
                      std::string::npos);
            EXPECT_NE(message.find("cannot select"), std::string::npos);
            EXPECT_NE(message.find("possible_interface_order=-1"),
                      std::string::npos);
            EXPECT_NE(message.find("possible_volume_order=-1"),
                      std::string::npos);
        }
    }
}

TEST(LevelSetInterfaceLifecycle, HighOrderImplicitDoesNotSilentlyUseLinearFallback)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    FE::systems::FESystem system(mesh);

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::LinearCorner;
    options.implicit_cut_fallback_policy =
        level_set::ImplicitCutFallbackPolicy::LinearCorner;
    options.allow_corner_linearized_geometry = true;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    try {
        (void)lifecycle.build(system, options, std::span<const FE::Real>{});
        FAIL() << "Expected high-order implicit geometry to reject linear fallback";
    } catch (const std::invalid_argument& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("high-order implicit"), std::string::npos);
    }
}

TEST(LevelSetInterfaceLifecycle, RejectsNonlinearBackendForLinearCornerMode)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    FE::systems::FESystem system(mesh);

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::LinearCorner;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    try {
        (void)lifecycle.build(system, options, std::span<const FE::Real>{});
        FAIL() << "Expected nonlinear backend to be rejected for linear geometry";
    } catch (const std::invalid_argument& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("LinearCorner"), std::string::npos);
    }
}

TEST(LevelSetInterfaceLifecycle, LinearBackendDriverReportsSupportAndOrders)
{
    const auto& backend =
        level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::LinearCorner);
    EXPECT_EQ(backend.kind(),
              level_set::ImplicitCutQuadratureBackend::LinearCorner);
    EXPECT_STREQ(backend.name(), "LinearCorner");
    EXPECT_TRUE(backend.supports(2, FE::ElementType::Quad4));
    EXPECT_TRUE(backend.supports(3, FE::ElementType::Tetra4));
    EXPECT_FALSE(backend.supports(3, FE::ElementType::Hex8));

    FE::interfaces::CutInterfaceDomainRequest request{};
    request.source = FE::interfaces::LevelSetInterfaceSource::fromEvaluator(
        "test-level-set", 0, 1);
    request.interface_marker = 10;
    request.quadrature_order = 3;
    request.interface_quadrature_order = 2;
    request.volume_quadrature_order = 3;

    EXPECT_EQ(backend.achievedInterfaceQuadratureOrder(
                  2, FE::ElementType::Quad4, request),
              2);
    EXPECT_EQ(backend.achievedVolumeQuadratureOrder(
                  2, FE::ElementType::Quad4, request),
              3);
    EXPECT_EQ(backend.achievedInterfaceQuadratureOrder(
                  3, FE::ElementType::Tetra4, request),
              2);
    // The tetrahedral cutter integrates its simplices at the requested degree.
    EXPECT_EQ(backend.achievedVolumeQuadratureOrder(
                  3, FE::ElementType::Tetra4, request),
              3);
    EXPECT_EQ(backend.achievedInterfaceQuadratureOrder(
                  3, FE::ElementType::Hex8, request),
              -1);

    level_set::ImplicitCutQuadratureBackendCellInput backend_input{};
    backend_input.linearized_input.parent_cell = 0;
    backend_input.linearized_input.element_type = FE::ElementType::Quad4;
    backend_input.linearized_input.node_coordinates = {
        std::array<FE::Real, 3>{0.0, 0.0, 0.0},
        std::array<FE::Real, 3>{1.0, 0.0, 0.0},
        std::array<FE::Real, 3>{1.0, 1.0, 0.0},
        std::array<FE::Real, 3>{0.0, 1.0, 0.0},
    };
    backend_input.linearized_input.level_set_values = {-0.5, 0.5, 1.5, 0.5};

    const auto result = backend.cut(/*mesh_dimension=*/2, request, backend_input);
    ASSERT_TRUE(result.cut.supported) << result.cut.diagnostic;
    EXPECT_EQ(result.requested_interface_quadrature_order, 2);
    EXPECT_EQ(result.requested_volume_quadrature_order, 3);
    EXPECT_EQ(result.possible_interface_quadrature_order, 2);
    EXPECT_EQ(result.possible_volume_quadrature_order, 3);
    EXPECT_EQ(result.achieved_interface_quadrature_order, 2);
    EXPECT_EQ(result.achieved_volume_quadrature_order, 3);
    EXPECT_EQ(result.verified_interface_quadrature_order, 2);
    EXPECT_EQ(result.verified_volume_quadrature_order, 3);
    EXPECT_GT(result.volume_quadrature_point_count, 0u);
    EXPECT_GT(result.interface_quadrature_point_count, 0u);
    EXPECT_GE(result.backend_elapsed_seconds, 0.0);

    backend_input.linearized_input.element_type = FE::ElementType::Tetra4;
    backend_input.linearized_input.node_coordinates = {
        std::array<FE::Real, 3>{0.0, 0.0, 0.0},
        std::array<FE::Real, 3>{1.0, 0.0, 0.0},
        std::array<FE::Real, 3>{0.0, 1.0, 0.0},
        std::array<FE::Real, 3>{0.0, 0.0, 1.0},
    };
    backend_input.linearized_input.level_set_values = {-1.0, -1.0, 1.0, 1.0};

    const auto tetra_result =
        backend.cut(/*mesh_dimension=*/3, request, backend_input);
    ASSERT_TRUE(tetra_result.cut.supported) << tetra_result.cut.diagnostic;
    EXPECT_EQ(tetra_result.requested_interface_quadrature_order, 2);
    EXPECT_EQ(tetra_result.possible_interface_quadrature_order, 2);
    EXPECT_EQ(tetra_result.achieved_interface_quadrature_order, 2);
    EXPECT_EQ(tetra_result.verified_interface_quadrature_order, 2);
    EXPECT_EQ(tetra_result.interface_quadrature_point_count, 6u);
    ASSERT_EQ(tetra_result.cut.fragments.size(), 1u);
    const auto tetra_rule =
        tetra_result.cut.fragments.front().toCutQuadratureRule(request);
    EXPECT_EQ(tetra_rule.exact_polynomial_order, 2);
    EXPECT_EQ(tetra_rule.policy.polynomial_order, 2);
    EXPECT_EQ(tetra_rule.policy.name,
              "quadratic-planar-polygon-level-set-interface");
    EXPECT_EQ(tetra_rule.policy.kind,
              FE::geometry::CutQuadratureConstructionKind::TopologySubdivision);
    EXPECT_EQ(tetra_rule.provenance.construction,
              FE::geometry::CutQuadratureConstructionKind::TopologySubdivision);
    EXPECT_EQ(tetra_rule.provenance.requested_quadrature_order, 2);
    EXPECT_EQ(tetra_rule.provenance.achieved_quadrature_order, 2);
    EXPECT_EQ(tetra_rule.points.size(), 6u);
}

TEST(LevelSetInterfaceLifecycle, AutoBackendDriverReportsDispatchSupport)
{
    const auto& backend =
        level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::Auto);
    EXPECT_EQ(backend.kind(),
              level_set::ImplicitCutQuadratureBackend::Auto);
    EXPECT_STREQ(backend.name(), "Auto");
    EXPECT_TRUE(backend.supports(2, FE::ElementType::Quad4));
    EXPECT_TRUE(backend.supports(2, FE::ElementType::Triangle3));
    EXPECT_TRUE(backend.supports(3, FE::ElementType::Hex8));
    EXPECT_TRUE(backend.supports(3, FE::ElementType::Tetra4));
    EXPECT_FALSE(backend.supports(3, FE::ElementType::Wedge6));
    EXPECT_FALSE(backend.supports(3, FE::ElementType::Pyramid5));

    FE::interfaces::CutInterfaceDomainRequest request{};
    request.source = FE::interfaces::LevelSetInterfaceSource::fromEvaluator(
        "auto-level-set", 0, 1);
    request.interface_marker = 11;
    request.interface_quadrature_order = 3;
    request.volume_quadrature_order = 3;

    level_set::ImplicitCutQuadratureBackendCellInput input{};
    input.linearized_input.parent_cell = 0;
    input.linearized_input.element_type = FE::ElementType::Wedge6;
    const auto result = backend.cut(/*mesh_dimension=*/3, request, input);
    EXPECT_FALSE(result.cut.supported);
    EXPECT_EQ(result.selected_backend, level_set::ImplicitCutQuadratureBackend::Auto);
    EXPECT_EQ(result.requested_interface_quadrature_order, 3);
    EXPECT_EQ(result.requested_volume_quadrature_order, 3);
    EXPECT_EQ(result.possible_interface_quadrature_order, -1);
    EXPECT_EQ(result.possible_volume_quadrature_order, -1);
    EXPECT_EQ(result.achieved_interface_quadrature_order, -1);
    EXPECT_EQ(result.achieved_volume_quadrature_order, -1);
    EXPECT_EQ(result.verified_interface_quadrature_order, -1);
    EXPECT_EQ(result.verified_volume_quadrature_order, -1);
    EXPECT_EQ(result.volume_quadrature_point_count, 0u);
    EXPECT_EQ(result.interface_quadrature_point_count, 0u);
    EXPECT_GE(result.backend_elapsed_seconds, 0.0);
    EXPECT_NE(result.cut.diagnostic.find("possible_interface_order=-1"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("volume_quadrature_points=0"),
              std::string::npos);
}

TEST(LevelSetInterfaceLifecycle, BackendCapabilityReportsMilestoneContract)
{
    const auto linear_quad =
        level_set::implicitCutQuadratureBackendCapability(
            level_set::ImplicitCutQuadratureBackend::LinearCorner,
            2,
            FE::ElementType::Quad4);
    EXPECT_TRUE(linear_quad.implemented);
    EXPECT_TRUE(linear_quad.supports_element_type);
    EXPECT_FALSE(linear_quad.supports_high_order_geometry);
    EXPECT_TRUE(linear_quad.requires_scalar_h1_c0_level_set);
    EXPECT_EQ(linear_quad.minimum_level_set_order, 1);
    EXPECT_EQ(linear_quad.validation_level_set_order, 1);
    EXPECT_EQ(linear_quad.maximum_reported_interface_order, 5);
    // The linear cutters integrate their simplices at the requested degree.
    EXPECT_EQ(linear_quad.maximum_reported_volume_order,
              FE::interfaces::kMaximumSimplexSubdivisionCutVolumeOrder);
    EXPECT_TRUE(linear_quad.returns_reference_frame_rules);
    EXPECT_TRUE(linear_quad.requires_positive_volume_weights);
    EXPECT_TRUE(linear_quad.requires_deterministic_rule_order);
    EXPECT_TRUE(linear_quad.prunes_tiny_slivers_in_context);
    EXPECT_TRUE(linear_quad.near_tangent_requires_diagnostic);
    EXPECT_GT(linear_quad.tiny_sliver_volume_fraction, 0.0);

    const auto linear_tet =
        level_set::implicitCutQuadratureBackendCapability(
            level_set::ImplicitCutQuadratureBackend::LinearCorner,
            3,
            FE::ElementType::Tetra4);
    EXPECT_TRUE(linear_tet.supports_element_type);
    EXPECT_EQ(linear_tet.maximum_reported_interface_order,
              FE::interfaces::kMaximumPlanarPolygonInterfaceOrder);
    EXPECT_EQ(linear_tet.maximum_reported_volume_order,
              FE::interfaces::kMaximumSimplexSubdivisionCutVolumeOrder);

    const auto linear_hex =
        level_set::implicitCutQuadratureBackendCapability(
            level_set::ImplicitCutQuadratureBackend::LinearCorner,
            3,
            FE::ElementType::Hex8);
    EXPECT_FALSE(linear_hex.supports_element_type);
    EXPECT_EQ(linear_hex.maximum_reported_interface_order, -1);
    EXPECT_EQ(linear_hex.maximum_reported_volume_order, -1);

    const auto saye_quad =
        level_set::implicitCutQuadratureBackendCapability(
            level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
            2,
            FE::ElementType::Quad9);
    EXPECT_TRUE(saye_quad.implemented);
    EXPECT_TRUE(saye_quad.supports_element_type);
    EXPECT_TRUE(saye_quad.supports_high_order_geometry);
    EXPECT_EQ(saye_quad.minimum_level_set_order, 1);
    EXPECT_EQ(saye_quad.validation_level_set_order, 3);
    EXPECT_EQ(saye_quad.qualification,
              level_set::ImplicitCutQuadratureBackendQualification::ProductionQualified);
    EXPECT_NE(saye_quad.qualification_diagnostic.find("2D quadrilateral"),
              std::string::npos);
    EXPECT_EQ(saye_quad.maximum_reported_interface_order, 5);
    EXPECT_EQ(saye_quad.maximum_reported_volume_order, 5);
    EXPECT_TRUE(saye_quad.requires_scalar_h1_c0_level_set);
    EXPECT_TRUE(saye_quad.prunes_tiny_slivers_in_context);
    EXPECT_GT(saye_quad.tiny_sliver_volume_fraction, 0.0);

    const auto saye_tri =
        level_set::implicitCutQuadratureBackendCapability(
            level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
            2,
            FE::ElementType::Triangle6);
    EXPECT_FALSE(saye_tri.supports_element_type);
    EXPECT_EQ(saye_tri.maximum_reported_interface_order, -1);
    EXPECT_EQ(saye_tri.maximum_reported_volume_order, -1);

    const auto subcell_tri =
        level_set::implicitCutQuadratureBackendCapability(
            level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
            2,
            FE::ElementType::Triangle6);
    EXPECT_TRUE(subcell_tri.implemented);
    EXPECT_TRUE(subcell_tri.supports_element_type);
    EXPECT_TRUE(subcell_tri.supports_high_order_geometry);
    EXPECT_EQ(subcell_tri.minimum_level_set_order, 1);
    EXPECT_EQ(subcell_tri.validation_level_set_order, 3);
    EXPECT_EQ(subcell_tri.maximum_reported_interface_order, 5);
    EXPECT_EQ(subcell_tri.maximum_reported_volume_order, 5);
    EXPECT_TRUE(subcell_tri.requires_scalar_h1_c0_level_set);
    EXPECT_TRUE(subcell_tri.prunes_tiny_slivers_in_context);
    EXPECT_GT(subcell_tri.tiny_sliver_volume_fraction, 0.0);

    const auto subcell_tet =
        level_set::implicitCutQuadratureBackendCapability(
            level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
            3,
            FE::ElementType::Tetra10);
    EXPECT_TRUE(subcell_tet.implemented);
    EXPECT_TRUE(subcell_tet.supports_element_type);
    EXPECT_TRUE(subcell_tet.supports_high_order_geometry);
    EXPECT_EQ(subcell_tet.minimum_level_set_order, 1);
    EXPECT_EQ(subcell_tet.validation_level_set_order, 3);
    EXPECT_EQ(subcell_tet.maximum_reported_interface_order, 2);
    EXPECT_EQ(subcell_tet.maximum_reported_volume_order, 2);
    EXPECT_TRUE(subcell_tet.requires_scalar_h1_c0_level_set);
    EXPECT_TRUE(subcell_tet.prunes_tiny_slivers_in_context);
    EXPECT_GT(subcell_tet.tiny_sliver_volume_fraction, 0.0);

    const auto subcell_quad =
        level_set::implicitCutQuadratureBackendCapability(
            level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
            2,
            FE::ElementType::Quad9);
    EXPECT_FALSE(subcell_quad.supports_element_type);
    EXPECT_EQ(subcell_quad.maximum_reported_interface_order, -1);
    EXPECT_EQ(subcell_quad.maximum_reported_volume_order, -1);

    const auto saye_hex =
        level_set::implicitCutQuadratureBackendCapability(
            level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
            3,
            FE::ElementType::Hex27);
    EXPECT_TRUE(saye_hex.implemented);
    EXPECT_TRUE(saye_hex.supports_element_type);
    EXPECT_TRUE(saye_hex.supports_high_order_geometry);
    EXPECT_EQ(saye_hex.qualification,
              level_set::ImplicitCutQuadratureBackendQualification::Experimental);
    EXPECT_EQ(saye_hex.maximum_reported_interface_order, 1);
    EXPECT_EQ(saye_hex.maximum_reported_volume_order, 2);
    EXPECT_TRUE(saye_hex.prunes_tiny_slivers_in_context);
    EXPECT_GT(saye_hex.tiny_sliver_volume_fraction, 0.0);

    const auto auto_quad =
        level_set::implicitCutQuadratureBackendCapability(
            level_set::ImplicitCutQuadratureBackend::Auto,
            2,
            FE::ElementType::Quad9);
    EXPECT_TRUE(auto_quad.implemented);
    EXPECT_TRUE(auto_quad.supports_element_type);
    EXPECT_TRUE(auto_quad.supports_high_order_geometry);
    EXPECT_EQ(auto_quad.qualification,
              level_set::ImplicitCutQuadratureBackendQualification::ProductionQualified);
    EXPECT_EQ(auto_quad.maximum_reported_interface_order, 5);
    EXPECT_EQ(auto_quad.maximum_reported_volume_order, 5);

    const auto auto_tri =
        level_set::implicitCutQuadratureBackendCapability(
            level_set::ImplicitCutQuadratureBackend::Auto,
            2,
            FE::ElementType::Triangle6);
    EXPECT_TRUE(auto_tri.implemented);
    EXPECT_TRUE(auto_tri.supports_element_type);
    EXPECT_TRUE(auto_tri.supports_high_order_geometry);
    EXPECT_EQ(auto_tri.qualification,
              level_set::ImplicitCutQuadratureBackendQualification::Experimental);

    const auto auto_wedge =
        level_set::implicitCutQuadratureBackendCapability(
            level_set::ImplicitCutQuadratureBackend::Auto,
            3,
            FE::ElementType::Wedge6);
    EXPECT_TRUE(auto_wedge.implemented);
    EXPECT_FALSE(auto_wedge.supports_element_type);
    EXPECT_EQ(auto_wedge.maximum_reported_interface_order, -1);
    EXPECT_EQ(auto_wedge.maximum_reported_volume_order, -1);

    const auto moment_fit =
        level_set::implicitCutQuadratureBackendCapability(
            level_set::ImplicitCutQuadratureBackend::MomentFit,
            2,
            FE::ElementType::Quad9);
    EXPECT_FALSE(moment_fit.implemented);
    EXPECT_FALSE(moment_fit.supports_element_type);
    EXPECT_TRUE(moment_fit.supports_high_order_geometry);
    EXPECT_EQ(moment_fit.qualification,
              level_set::ImplicitCutQuadratureBackendQualification::Unavailable);
    EXPECT_NE(moment_fit.qualification_diagnostic.find("MomentFit"),
              std::string::npos);
    EXPECT_NE(moment_fit.qualification_diagnostic.find("unavailable"),
              std::string::npos);

    FE::interfaces::CutInterfaceDomainRequest high_order_request{};
    high_order_request.source =
        FE::interfaces::LevelSetInterfaceSource::fromEvaluator(
            "capability-order-level-set", 0, 1);
    high_order_request.interface_marker = 907;
    high_order_request.interface_quadrature_order = 5;
    high_order_request.volume_quadrature_order = 5;

    const auto& saye_backend =
        level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    EXPECT_EQ(saye_backend.achievedInterfaceQuadratureOrder(
                  2, FE::ElementType::Quad9, high_order_request),
              saye_quad.maximum_reported_interface_order);
    EXPECT_EQ(saye_backend.achievedVolumeQuadratureOrder(
                  2, FE::ElementType::Quad9, high_order_request),
              saye_quad.maximum_reported_volume_order);
    EXPECT_EQ(saye_backend.achievedInterfaceQuadratureOrder(
                  2, FE::ElementType::Triangle6, high_order_request),
              -1);

    const auto& subcell_backend =
        level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(subcell_backend.achievedInterfaceQuadratureOrder(
                  3, FE::ElementType::Tetra10, high_order_request),
              subcell_tet.maximum_reported_interface_order);
    EXPECT_EQ(subcell_backend.achievedVolumeQuadratureOrder(
                  3, FE::ElementType::Tetra10, high_order_request),
              subcell_tet.maximum_reported_volume_order);

    const auto& auto_backend =
        level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::Auto);
    EXPECT_EQ(auto_backend.achievedInterfaceQuadratureOrder(
                  2, FE::ElementType::Quad9, high_order_request),
              auto_quad.maximum_reported_interface_order);
    EXPECT_EQ(auto_backend.achievedVolumeQuadratureOrder(
                  2, FE::ElementType::Quad9, high_order_request),
              auto_quad.maximum_reported_volume_order);
    EXPECT_EQ(auto_backend.achievedInterfaceQuadratureOrder(
                  3, FE::ElementType::Wedge6, high_order_request),
              -1);
}

TEST(LevelSetInterfaceLifecycle, BackendCapabilityCoversAllElementFamilies)
{
    struct Expectation {
        FE::ElementType type{FE::ElementType::Unknown};
        bool linear_2d{false};
        bool linear_3d{false};
        bool saye_2d{false};
        bool saye_3d{false};
        bool subcell_2d{false};
        bool subcell_3d{false};
    };

    const std::array<Expectation, 20> expectations{{
        {FE::ElementType::Line2},
        {FE::ElementType::Triangle3, true, false, false, false, true, false},
        {FE::ElementType::Quad4, true, false, true, false, false, false},
        {FE::ElementType::Tetra4, false, true, false, false, false, true},
        {FE::ElementType::Hex8, false, false, false, true, false, false},
        {FE::ElementType::Wedge6},
        {FE::ElementType::Pyramid5},
        {FE::ElementType::Line3},
        {FE::ElementType::Triangle6, true, false, false, false, true, false},
        {FE::ElementType::Quad9, true, false, true, false, false, false},
        {FE::ElementType::Quad8, true, false, true, false, false, false},
        {FE::ElementType::Tetra10, false, true, false, false, false, true},
        {FE::ElementType::Hex27, false, false, false, true, false, false},
        {FE::ElementType::Hex20, false, false, false, true, false, false},
        {FE::ElementType::Wedge15},
        {FE::ElementType::Wedge18},
        {FE::ElementType::Pyramid13},
        {FE::ElementType::Pyramid14},
        {FE::ElementType::Point1},
        {FE::ElementType::Unknown},
    }};

    FE::interfaces::CutInterfaceDomainRequest request{};
    request.source =
        FE::interfaces::LevelSetInterfaceSource::fromEvaluator(
            "full-capability-matrix-level-set", 0, 1);
    request.interface_marker = 912;
    request.interface_quadrature_order = 5;
    request.volume_quadrature_order = 5;

    const auto check_backend =
        [&](level_set::ImplicitCutQuadratureBackend backend,
            int mesh_dimension,
            FE::ElementType type,
            bool supported,
            int max_interface_order,
            int max_volume_order) {
            SCOPED_TRACE(static_cast<int>(backend));
            SCOPED_TRACE(mesh_dimension);
            SCOPED_TRACE(static_cast<int>(type));
            const auto capability =
                level_set::implicitCutQuadratureBackendCapability(
                    backend, mesh_dimension, type);
            const auto& driver =
                level_set::implicitCutQuadratureBackendDriver(backend);
            EXPECT_EQ(driver.supports(mesh_dimension, type), supported);
            EXPECT_EQ(capability.supports_element_type, supported);
            EXPECT_EQ(capability.supports_refreshed_frozen_quadrature,
                      supported &&
                          backend !=
                              level_set::ImplicitCutQuadratureBackend::MomentFit);
            EXPECT_EQ(capability.supports_differentiated_quadrature,
                      supported &&
                          backend ==
                              level_set::ImplicitCutQuadratureBackend::LinearCorner);
            EXPECT_EQ(capability.maximum_reported_interface_order,
                      supported ? max_interface_order : -1);
            EXPECT_EQ(capability.maximum_reported_volume_order,
                      supported ? max_volume_order : -1);
            EXPECT_EQ(driver.achievedInterfaceQuadratureOrder(
                          mesh_dimension, type, request),
                      supported ? std::min(max_interface_order, request.interface_quadrature_order) : -1);
            EXPECT_EQ(driver.achievedVolumeQuadratureOrder(
                          mesh_dimension, type, request),
                      supported ? std::min(max_volume_order, request.volume_quadrature_order) : -1);
        };

    for (const auto& expected : expectations) {
        check_backend(level_set::ImplicitCutQuadratureBackend::LinearCorner,
                      2,
                      expected.type,
                      expected.linear_2d,
                      5,
                      FE::interfaces::kMaximumSimplexSubdivisionCutVolumeOrder);
        check_backend(level_set::ImplicitCutQuadratureBackend::LinearCorner,
                      3,
                      expected.type,
                      expected.linear_3d,
                      FE::interfaces::kMaximumPlanarPolygonInterfaceOrder,
                      FE::interfaces::kMaximumSimplexSubdivisionCutVolumeOrder);
        check_backend(level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
                      2,
                      expected.type,
                      expected.saye_2d,
                      5,
                      5);
        check_backend(level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
                      3,
                      expected.type,
                      expected.saye_3d,
                      1,
                      2);
        check_backend(level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
                      2,
                      expected.type,
                      expected.subcell_2d,
                      5,
                      5);
        check_backend(level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
                      3,
                      expected.type,
                      expected.subcell_3d,
                      2,
                      2);

        const bool auto_2d = expected.saye_2d || expected.subcell_2d;
        const bool auto_3d = expected.saye_3d || expected.subcell_3d;
        check_backend(level_set::ImplicitCutQuadratureBackend::Auto,
                      2,
                      expected.type,
                      auto_2d,
                      5,
                      5);
        check_backend(level_set::ImplicitCutQuadratureBackend::Auto,
                      3,
                      expected.type,
                      auto_3d,
                      expected.saye_3d ? 1 : 2,
                      2);

        check_backend(level_set::ImplicitCutQuadratureBackend::MomentFit,
                      2,
                      expected.type,
                      false,
                      -1,
                      -1);
        check_backend(level_set::ImplicitCutQuadratureBackend::MomentFit,
                      3,
                      expected.type,
                      false,
                      -1,
                      -1);
    }
}

TEST(LevelSetInterfaceLifecycle, BackendDiagnosticStatusNamesAreStable)
{
    EXPECT_STREQ(
        level_set::implicitCutQuadratureDiagnosticStatusName(
            level_set::ImplicitCutQuadratureDiagnosticStatus::ExactNoCut),
        "ExactNoCut");
    EXPECT_STREQ(
        level_set::implicitCutQuadratureDiagnosticStatusName(
            level_set::ImplicitCutQuadratureDiagnosticStatus::Cut),
        "Cut");
    EXPECT_STREQ(
        level_set::implicitCutQuadratureDiagnosticStatusName(
            level_set::ImplicitCutQuadratureDiagnosticStatus::Tangent),
        "Tangent");
    EXPECT_STREQ(
        level_set::implicitCutQuadratureDiagnosticStatusName(
            level_set::ImplicitCutQuadratureDiagnosticStatus::Degenerate),
        "Degenerate");
    EXPECT_STREQ(
        level_set::implicitCutQuadratureDiagnosticStatusName(
            level_set::ImplicitCutQuadratureDiagnosticStatus::Fallback),
        "Fallback");
    EXPECT_STREQ(
        level_set::implicitCutQuadratureDiagnosticStatusName(
            level_set::ImplicitCutQuadratureDiagnosticStatus::Unsupported),
        "Unsupported");
    EXPECT_STREQ(
        level_set::implicitCutQuadratureDiagnosticStatusName(
            level_set::ImplicitCutQuadratureDiagnosticStatus::Failed),
        "Failed");
}

TEST(LevelSetInterfaceLifecycle, BackendDiagnosticIdentifiesFallbackCell)
{
    const std::string diagnostic =
        level_set::levelSetImplicitCutBackendCellDiagnostic(
            level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
            /*cell_id=*/42,
            FE::ElementType::Quad9,
            "fallback_used=true; status=Fallback; max_depth_reached=7");

    EXPECT_NE(diagnostic.find("backend=SayeHyperrectangle"), std::string::npos);
    EXPECT_NE(diagnostic.find("cell=42"), std::string::npos);
    EXPECT_NE(diagnostic.find("element_type=Quad9"), std::string::npos);
    EXPECT_NE(diagnostic.find("fallback_used=true"), std::string::npos);
    EXPECT_NE(diagnostic.find("status=Fallback"), std::string::npos);
}

TEST(LevelSetInterfaceLifecycle, RecursiveBackendReportsStructuredMilestoneCounters)
{
    constexpr FE::Real radius = 0.5;
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad9);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 9u);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < 9u; ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            x[0] * x[0] + x[1] * x[1] - radius * radius;
    }
    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);

    FE::interfaces::CutInterfaceDomainRequest request{};
    request.source = FE::interfaces::LevelSetInterfaceSource::fromEvaluator(
        "diagnostic-level-set", 0, 1);
    request.interface_marker = 904;
    request.quadrature_order = 3;
    request.interface_quadrature_order = 3;
    request.volume_quadrature_order = 6;
    request.implicit_cut_root_coordinate_tolerance = 5.0e-13;
    request.implicit_cut_root_max_iterations = 64;
    request.implicit_cut_max_subdivision_depth = 2;

    level_set::ImplicitCutQuadratureBackendCellInput backend_input{};
    backend_input.linearized_input.parent_cell = 0;
    backend_input.linearized_input.element_type = FE::ElementType::Quad9;
    backend_input.linearized_input.node_coordinates = {
        mesh->getNodeCoordinates(0),
        mesh->getNodeCoordinates(1),
        mesh->getNodeCoordinates(2),
        mesh->getNodeCoordinates(3),
    };
    for (const auto& x : backend_input.linearized_input.node_coordinates) {
        backend_input.linearized_input.level_set_values.push_back(
            x[0] * x[0] + x[1] * x[1] - radius * radius);
    }
    backend_input.evaluator = &evaluator;
    backend_input.reference_min = {{-1.0, -1.0, 0.0}};
    backend_input.reference_max = {{1.0, 1.0, 0.0}};

    const auto& backend =
        level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    const auto result = backend.cut(/*mesh_dimension=*/2, request, backend_input);

    ASSERT_TRUE(result.cut.supported) << result.cut.diagnostic;
    EXPECT_EQ(result.selected_backend,
              level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    EXPECT_EQ(result.requested_interface_quadrature_order, 3);
    EXPECT_EQ(result.requested_volume_quadrature_order, 6);
    EXPECT_EQ(result.possible_interface_quadrature_order, 3);
    EXPECT_EQ(result.possible_volume_quadrature_order, 5);
    EXPECT_EQ(result.achieved_interface_quadrature_order, 3);
    EXPECT_EQ(result.achieved_volume_quadrature_order, 5);
    EXPECT_EQ(result.verified_interface_quadrature_order, 3);
    EXPECT_EQ(result.verified_volume_quadrature_order, 5);
    EXPECT_TRUE(result.fallback_used);
    EXPECT_TRUE(result.requested_high_order_downgrade);
    EXPECT_EQ(result.diagnostic_status,
              level_set::ImplicitCutQuadratureDiagnosticStatus::Fallback);
    EXPECT_GT(result.subdivision_count, 0);
    EXPECT_GT(result.max_subdivision_depth_reached, 0);
    EXPECT_GT(result.linearized_leaf_count, 0);
    EXPECT_GT(result.interface_fragment_count, 0);
    EXPECT_GT(result.root_branch_count, 0);
    EXPECT_GT(result.root_finder_iteration_count, 0);
    EXPECT_GT(result.curved_fragment_count, 0);
    EXPECT_GT(result.volume_quadrature_point_count, 0u);
    EXPECT_GT(result.interface_quadrature_point_count, 0u);
    EXPECT_GE(result.backend_elapsed_seconds, 0.0);
    EXPECT_NE(result.fallback_reason.find("downgraded"), std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("root_branches="), std::string::npos);
    EXPECT_EQ(result.cut.diagnostic.find("root_branches=0"), std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("root_finder_iterations="),
              std::string::npos);
    EXPECT_EQ(result.cut.diagnostic.find("root_finder_iterations=0"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("root_coordinate_tolerance="),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("root_max_iterations=64"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("curved_fragments="),
              std::string::npos);
    EXPECT_EQ(result.cut.diagnostic.find("curved_fragments=0"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("requested_interface_order=3"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("requested_volume_order=6"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("possible_interface_order=3"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("possible_volume_order=5"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("verified_interface_order=3"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("verified_volume_order=5"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("fallback_used=true"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("high_order_downgrade=true"),
              std::string::npos);
    EXPECT_EQ(result.cut.diagnostic.find("root_polishing=not_performed"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("status=Fallback"), std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("fallback_reason="), std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("volume_quadrature_points="),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("interface_quadrature_points="),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("backend_elapsed_seconds="),
              std::string::npos);
}

TEST(LevelSetInterfaceLifecycle, RecursiveBackendsHonorConfiguredDepthAboveEight)
{
    constexpr int requested_depth = 9;

    FE::interfaces::CutInterfaceDomainRequest request{};
    request.source =
        FE::interfaces::LevelSetInterfaceSource::fromEvaluator("depth-level-set", 0, 1);
    request.interface_marker = 905;
    request.quadrature_order = 2;
    request.interface_quadrature_order = 2;
    request.volume_quadrature_order = 2;
    request.implicit_cut_max_subdivision_depth = requested_depth;

    {
        const auto mesh =
            std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad9);
        auto scalar_space = FE::spaces::Space(
            FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

        FE::systems::FESystem system(mesh);
        const auto phi = system.addField(FE::systems::FieldSpec{
            .name = "phi",
            .space = scalar_space,
            .components = 1,
        });
        ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

        std::vector<FE::Real> solution(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()), 1.0);
        const auto evaluator =
            level_set::makeLevelSetCellEvaluator(system, phi, solution);

        level_set::ImplicitCutQuadratureBackendCellInput backend_input{};
        backend_input.linearized_input.parent_cell = 0;
        backend_input.linearized_input.element_type = FE::ElementType::Quad9;
        backend_input.linearized_input.node_coordinates = {
            mesh->getNodeCoordinates(0),
            mesh->getNodeCoordinates(1),
            mesh->getNodeCoordinates(2),
            mesh->getNodeCoordinates(3),
        };
        backend_input.linearized_input.level_set_values.assign(4u, 1.0);
        backend_input.evaluator = &evaluator;
        backend_input.reference_min = {{-1.0, -1.0, 0.0}};
        backend_input.reference_max = {{1.0, 1.0, 0.0}};

        const auto& backend =
            level_set::implicitCutQuadratureBackendDriver(
                level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
        const auto result = backend.cut(/*mesh_dimension=*/2, request, backend_input);

        ASSERT_TRUE(result.cut.supported) << result.cut.diagnostic;
        EXPECT_EQ(result.selected_backend,
                  level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
        EXPECT_NE(result.cut.diagnostic.find("max_depth_limit=9"),
                  std::string::npos);
        EXPECT_NE(result.cut.diagnostic.find("selected_backend=SayeHyperrectangle"),
                  std::string::npos);
        EXPECT_NE(result.cut.diagnostic.find("fallback_used=false"),
                  std::string::npos);
    }

    {
        const auto mesh =
            std::make_shared<SingleTriangleMeshAccess>(FE::ElementType::Triangle6);
        auto scalar_space = FE::spaces::Space(
            FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

        FE::systems::FESystem system(mesh);
        const auto phi = system.addField(FE::systems::FieldSpec{
            .name = "phi",
            .space = scalar_space,
            .components = 1,
        });
        ASSERT_NO_THROW(system.setup({}, makeSingleTriangleSetupInputs()));

        std::vector<FE::Real> solution(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()), 1.0);
        const auto evaluator =
            level_set::makeLevelSetCellEvaluator(system, phi, solution);

        level_set::ImplicitCutQuadratureBackendCellInput backend_input{};
        backend_input.linearized_input.parent_cell = 0;
        backend_input.linearized_input.element_type = FE::ElementType::Triangle6;
        backend_input.linearized_input.node_coordinates = {
            mesh->getNodeCoordinates(0),
            mesh->getNodeCoordinates(1),
            mesh->getNodeCoordinates(2),
        };
        backend_input.linearized_input.level_set_values.assign(3u, 1.0);
        backend_input.evaluator = &evaluator;

        const auto& backend =
            level_set::implicitCutQuadratureBackendDriver(
                level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
        const auto result = backend.cut(/*mesh_dimension=*/2, request, backend_input);

        ASSERT_TRUE(result.cut.supported) << result.cut.diagnostic;
        EXPECT_EQ(result.selected_backend,
                  level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
        EXPECT_NE(result.cut.diagnostic.find("max_depth_limit=9"),
                  std::string::npos);
        EXPECT_NE(result.cut.diagnostic.find("selected_backend=HighOrderSubcell"),
                  std::string::npos);
        EXPECT_NE(result.cut.diagnostic.find("fallback_used=false"),
                  std::string::npos);
    }
}

TEST(LevelSetInterfaceLifecycle, HighOrderImplicitFallbackPolicyFailsClosed)
{
    try {
        (void)buildSingleQuadCircleCut(FE::ElementType::Quad9,
                                       /*level_set_order=*/2,
                                       /*subdivision_depth=*/2,
                                       /*interface_order=*/3,
                                       /*volume_order=*/6,
                                       /*interface_marker=*/1896);
        FAIL() << "Expected fallback policy Fail to reject downgraded high-order cut";
    } catch (const std::invalid_argument& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("fallback policy Fail"), std::string::npos);
        EXPECT_NE(message.find("fallback_reason="), std::string::npos);
        EXPECT_NE(message.find("downgraded"), std::string::npos);
        EXPECT_NE(message.find("high_order_downgrade=true"), std::string::npos);
    }
}

TEST(LevelSetInterfaceLifecycle, HighOrderImplicitExplicitFallbackPolicyCountsCell)
{
    const auto result =
        buildSingleQuadCircleCut(FE::ElementType::Quad9,
                                 /*level_set_order=*/2,
                                 /*subdivision_depth=*/2,
                                 /*interface_order=*/3,
                                 /*volume_order=*/6,
                                 /*interface_marker=*/1897,
                                 /*radius=*/0.5,
                                 level_set::ImplicitCutFallbackPolicy::LinearCorner);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 1u);
    EXPECT_EQ(result.achieved_interface_quadrature_order, 3);
    EXPECT_NE(result.diagnostic.find("high_order_downgrade=true"),
              std::string::npos);
    EXPECT_EQ(result.achieved_volume_quadrature_order, 5);
    EXPECT_EQ(result.domain.request().implicit_fallback_policy, "LinearCorner");
    EXPECT_EQ(result.domain.request().implicit_fallback_status, "Used");
    EXPECT_NE(result.diagnostic.find("fallback_used=true"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("status=Fallback"), std::string::npos);
    EXPECT_GT(result.backend_volume_quadrature_point_count, 0u);
    EXPECT_GT(result.backend_interface_quadrature_point_count, 0u);
    EXPECT_GE(result.backend_elapsed_seconds, 0.0);
    EXPECT_NE(result.diagnostic.find("volume_quadrature_points="),
              std::string::npos);
    EXPECT_NE(result.diagnostic.find("backend_elapsed_seconds="),
              std::string::npos);

    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_FALSE(interface_rules.empty());
    EXPECT_EQ(interface_rules.front().provenance.implicit_fallback_status,
              "Used");
    EXPECT_EQ(interface_rules.front().provenance.implicit_cut_root_tolerance,
              result.domain.request().implicit_cut_root_tolerance);
    EXPECT_EQ(interface_rules.front().provenance.implicit_cut_root_coordinate_tolerance,
              result.domain.request().implicit_cut_root_coordinate_tolerance);
    EXPECT_EQ(interface_rules.front().provenance.implicit_cut_root_max_iterations,
              result.domain.request().implicit_cut_root_max_iterations);
}

TEST(LevelSetInterfaceLifecycle,
     HighOrderFullCellEquivalentVolumeRulesAreCompact)
{
    const auto result =
        buildSingleTetraHighOrderSubcellCut(
            [](const std::array<FE::Real, 3>&) { return FE::Real{-1.0}; },
            /*interface_marker=*/1898,
            /*subdivision_depth=*/3,
            /*interface_order=*/1,
            /*volume_order=*/2);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.summary.active_fragment_count, 0u);
    EXPECT_EQ(result.summary.active_volume_region_count, 1u);
    EXPECT_EQ(result.backend_volume_quadrature_point_count, 1u);
    ASSERT_EQ(result.domain.volumeRegions().size(), 1u);
    const auto& region = result.domain.volumeRegions().front();
    EXPECT_TRUE(region.full_cell_equivalent);
    EXPECT_TRUE(region.quadrature_points.empty());
    EXPECT_EQ(region.achieved_quadrature_order, 2);

    const auto rules = result.domain.volumeQuadratureRules();
    ASSERT_EQ(rules.size(), 1u);
    EXPECT_TRUE(rules.front().full_cell_equivalent);
    EXPECT_EQ(rules.front().exact_polynomial_order, 2);
    ASSERT_EQ(rules.front().points.size(), 1u);
    EXPECT_NEAR(rules.front().points.front().weight,
                rules.front().measure,
                FE::Real{1.0e-14});
}

TEST(LevelSetInterfaceLifecycle, LinearBackendOutputPassesCommonValidation)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);
    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));
    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);

    FE::interfaces::CutInterfaceDomainRequest request{};
    request.source = FE::interfaces::LevelSetInterfaceSource::fromEvaluator(
        "validation-level-set", 0, 1);
    request.interface_marker = 99;
    request.tolerance = 1.0e-12;
    request.quadrature_order = 2;
    request.interface_quadrature_order = 1;
    request.volume_quadrature_order = 2;

    FE::interfaces::LevelSetCellCutInput input{};
    input.parent_cell = 0;
    input.element_type = FE::ElementType::Tetra4;
    input.node_coordinates = {
        std::array<FE::Real, 3>{0.0, 0.0, 0.0},
        std::array<FE::Real, 3>{1.0, 0.0, 0.0},
        std::array<FE::Real, 3>{0.0, 1.0, 0.0},
        std::array<FE::Real, 3>{0.0, 0.0, 1.0},
    };
    input.level_set_values = {-0.25, 0.75, 0.75, 0.75};

    level_set::ImplicitCutQuadratureBackendCellInput backend_input{};
    backend_input.linearized_input = input;
    backend_input.evaluator = &evaluator;
    backend_input.isovalue = request.isovalue;
    backend_input.reference_min = {{0.0, 0.0, 0.0}};
    backend_input.reference_max = {{1.0, 1.0, 1.0}};

    const auto& backend =
        level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::LinearCorner);
    const auto result = backend.cut(3, request, backend_input);
    const auto validation =
        level_set::validateImplicitCutQuadratureBackendCellResult(
            request, backend_input, result);
    EXPECT_TRUE(validation.ok) << validation.diagnostic;
    EXPECT_EQ(validation.status,
              level_set::ImplicitCutQuadratureDiagnosticStatus::Cut);

    FE::Real parent_measure = 0.0;
    FE::Real side_measure = 0.0;
    for (const auto& region : result.cut.volume_regions) {
        parent_measure = std::max(parent_measure, region.parent_measure);
        side_measure += region.measure;
        ASSERT_FALSE(region.reference_subcells.empty());
        for (const auto& subcell : region.reference_subcells) {
            EXPECT_TRUE(subcell.has_represented_signed_values);
            for (std::size_t i = 0u; i < subcell.vertex_count; ++i) {
                EXPECT_TRUE(std::isfinite(
                    subcell.represented_signed_values[i]));
            }
        }
    }
    EXPECT_NEAR(side_measure, parent_measure, 1.0e-12);

    auto malformed_result = result;
    ASSERT_FALSE(malformed_result.cut.volume_regions.empty());
    ASSERT_FALSE(malformed_result.cut.volume_regions.front()
                     .reference_subcells.empty());
    malformed_result.cut.volume_regions.front()
        .reference_subcells.front()
        .measure_scale *= 2.0;
    const auto malformed_validation =
        level_set::validateImplicitCutQuadratureBackendCellResult(
            request, backend_input, malformed_result);
    EXPECT_FALSE(malformed_validation.ok);
    EXPECT_NE(malformed_validation.diagnostic.find(
                  "reference-simplex decomposition does not match"),
              std::string::npos);
}

TEST(LevelSetInterfaceLifecycle, InvalidBackendOutputIsRejected)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);
    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));
    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);

    FE::interfaces::CutInterfaceDomainRequest request{};
    request.source = FE::interfaces::LevelSetInterfaceSource::fromEvaluator(
        "validation-level-set", 0, 1);
    request.interface_marker = 12;
    request.tolerance = 1.0e-12;

    FE::interfaces::LevelSetCellCutInput input{};
    input.parent_cell = 2;
    input.element_type = FE::ElementType::Tetra4;
    level_set::ImplicitCutQuadratureBackendCellInput backend_input{};
    backend_input.linearized_input = input;
    backend_input.evaluator = &evaluator;

    level_set::ImplicitCutQuadratureBackendCellResult result{};
    result.cut.supported = true;
    result.achieved_interface_quadrature_order = 1;
    result.achieved_volume_quadrature_order = 1;
    result.diagnostic_status =
        level_set::ImplicitCutQuadratureDiagnosticStatus::Cut;

    FE::interfaces::CutInterfaceVolumeRegion bad_region{};
    bad_region.interface_marker = request.interface_marker;
    bad_region.parent_cell = input.parent_cell;
    bad_region.side = FE::geometry::CutIntegrationSide::Negative;
    bad_region.parent_measure = 1.0;
    bad_region.measure = std::numeric_limits<FE::Real>::quiet_NaN();
    bad_region.volume_fraction = 0.5;
    result.cut.volume_regions.push_back(bad_region);

    const auto validation =
        level_set::validateImplicitCutQuadratureBackendCellResult(
            request, backend_input, result);
    EXPECT_FALSE(validation.ok);
    EXPECT_NE(validation.diagnostic.find("invalid volume region"),
              std::string::npos);
}

TEST(LevelSetInterfaceLifecycle, BackendValidationRejectsInconsistentInterfaceNormals)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);
    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));
    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2]);
    }
    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);

    FE::interfaces::CutInterfaceDomainRequest request{};
    request.source = FE::interfaces::LevelSetInterfaceSource::fromEvaluator(
        "validation-level-set", 0, 1);
    request.interface_marker = 13;
    request.tolerance = 1.0e-12;

    FE::interfaces::LevelSetCellCutInput input{};
    input.parent_cell = 0;
    input.element_type = FE::ElementType::Tetra4;
    level_set::ImplicitCutQuadratureBackendCellInput backend_input{};
    backend_input.linearized_input = input;
    backend_input.evaluator = &evaluator;

    level_set::ImplicitCutQuadratureBackendCellResult result{};
    result.cut.supported = true;
    result.achieved_interface_quadrature_order = 1;
    result.achieved_volume_quadrature_order = 1;
    result.diagnostic_status =
        level_set::ImplicitCutQuadratureDiagnosticStatus::Cut;

    FE::interfaces::CutInterfaceFragment fragment{};
    fragment.interface_marker = request.interface_marker;
    fragment.parent_cell = input.parent_cell;
    fragment.measure = 1.0;
    fragment.quadrature_points.push_back(
        FE::interfaces::CutInterfaceQuadraturePoint{
            .point = {{0.25, 0.25, 0.25}},
            .parent_coordinate = {{0.25, 0.25, 0.25}},
            .normal = {{-1.0, -1.0, -1.0}},
            .weight = 1.0});
    result.cut.fragments.push_back(fragment);

    const auto validation =
        level_set::validateImplicitCutQuadratureBackendCellResult(
            request, backend_input, result);
    EXPECT_FALSE(validation.ok);
    EXPECT_NE(validation.diagnostic.find("inconsistent interface quadrature normal"),
              std::string::npos);
}

TEST(LevelSetInterfaceLifecycle, BackendValidationRejectsInconsistentQuadratureWeights)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);
    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));
    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2]);
    }
    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);

    FE::interfaces::CutInterfaceDomainRequest request{};
    request.source = FE::interfaces::LevelSetInterfaceSource::fromEvaluator(
        "validation-level-set", 0, 1);
    request.interface_marker = 14;
    request.tolerance = 1.0e-12;

    FE::interfaces::LevelSetCellCutInput input{};
    input.parent_cell = 0;
    input.element_type = FE::ElementType::Tetra4;
    level_set::ImplicitCutQuadratureBackendCellInput backend_input{};
    backend_input.linearized_input = input;
    backend_input.evaluator = &evaluator;

    level_set::ImplicitCutQuadratureBackendCellResult interface_result{};
    interface_result.cut.supported = true;
    interface_result.achieved_interface_quadrature_order = 2;
    interface_result.achieved_volume_quadrature_order = 2;
    interface_result.diagnostic_status =
        level_set::ImplicitCutQuadratureDiagnosticStatus::Cut;

    FE::interfaces::CutInterfaceFragment fragment{};
    fragment.interface_marker = request.interface_marker;
    fragment.parent_cell = input.parent_cell;
    fragment.kind = FE::interfaces::CutInterfaceFragmentKind::CurvedPatch;
    fragment.measure = 1.0;
    fragment.quadrature_points.push_back(
        FE::interfaces::CutInterfaceQuadraturePoint{
            .point = {{0.25, 0.25, 0.25}},
            .parent_coordinate = {{0.25, 0.25, 0.25}},
            .normal = {{1.0, 1.0, 1.0}},
            .weight = 0.25,
            .reference_measure_factor = 0.25,
            .level_set_residual = 0.0,
            .gradient_norm = 1.0});
    interface_result.cut.fragments.push_back(fragment);

    const auto interface_validation =
        level_set::validateImplicitCutQuadratureBackendCellResult(
            request, backend_input, interface_result);
    EXPECT_FALSE(interface_validation.ok);
    EXPECT_NE(interface_validation.diagnostic.find(
                  "interface quadrature weights do not sum"),
              std::string::npos);

    level_set::ImplicitCutQuadratureBackendCellResult volume_result{};
    volume_result.cut.supported = true;
    volume_result.achieved_interface_quadrature_order = 2;
    volume_result.achieved_volume_quadrature_order = 2;
    volume_result.diagnostic_status =
        level_set::ImplicitCutQuadratureDiagnosticStatus::Cut;

    FE::interfaces::CutInterfaceVolumeRegion region{};
    region.interface_marker = request.interface_marker;
    region.parent_cell = input.parent_cell;
    region.side = FE::geometry::CutIntegrationSide::Negative;
    region.parent_measure = 2.0;
    region.measure = 1.0;
    region.volume_fraction = 0.5;
    region.quadrature_points.push_back(FE::geometry::CutQuadraturePoint{
        .point = {{0.25, 0.25, 0.25}},
        .normal = {{1.0, 0.0, 0.0}},
        .weight = 0.25,
        .parent_coordinate = {{0.25, 0.25, 0.25}},
        .reference_measure_factor = 0.25,
        .level_set_residual = 0.0,
        .gradient_norm = 1.0});
    volume_result.cut.volume_regions.push_back(region);

    const auto volume_validation =
        level_set::validateImplicitCutQuadratureBackendCellResult(
            request, backend_input, volume_result);
    EXPECT_FALSE(volume_validation.ok);
    EXPECT_NE(volume_validation.diagnostic.find(
                  "volume quadrature weights do not sum"),
              std::string::npos);
}

TEST(LevelSetInterfaceLifecycle, BackendValidationRejectsBadRootPolishMetadata)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);
    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));
    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2]);
    }
    const auto evaluator =
        level_set::makeLevelSetCellEvaluator(system, phi, solution);

    FE::interfaces::CutInterfaceDomainRequest request{};
    request.source = FE::interfaces::LevelSetInterfaceSource::fromEvaluator(
        "validation-level-set", 0, 1);
    request.interface_marker = 15;
    request.tolerance = 1.0e-12;
    request.implicit_cut_root_tolerance = 1.0e-10;

    FE::interfaces::LevelSetCellCutInput input{};
    input.parent_cell = 0;
    input.element_type = FE::ElementType::Tetra4;
    level_set::ImplicitCutQuadratureBackendCellInput backend_input{};
    backend_input.linearized_input = input;
    backend_input.evaluator = &evaluator;

    level_set::ImplicitCutQuadratureBackendCellResult result{};
    result.cut.supported = true;
    result.achieved_interface_quadrature_order = 2;
    result.achieved_volume_quadrature_order = 2;
    result.diagnostic_status =
        level_set::ImplicitCutQuadratureDiagnosticStatus::Cut;

    FE::interfaces::CutInterfaceFragment fragment{};
    fragment.interface_marker = request.interface_marker;
    fragment.parent_cell = input.parent_cell;
    fragment.kind = FE::interfaces::CutInterfaceFragmentKind::CurvedPatch;
    fragment.measure = 1.0;
    fragment.root_polished = true;
    fragment.max_root_residual = 1.0e-5;
    fragment.min_gradient_norm = 1.0;
    fragment.quadrature_points.push_back(
        FE::interfaces::CutInterfaceQuadraturePoint{
            .point = {{0.25, 0.25, 0.25}},
            .parent_coordinate = {{0.25, 0.25, 0.25}},
            .normal = {{1.0, 1.0, 1.0}},
            .weight = 1.0,
            .reference_measure_factor = 1.0,
            .level_set_residual = 1.0e-5,
            .gradient_norm = 1.0});
    result.cut.fragments.push_back(fragment);

    const auto validation =
        level_set::validateImplicitCutQuadratureBackendCellResult(
            request, backend_input, result);
    EXPECT_FALSE(validation.ok);
    EXPECT_NE(validation.diagnostic.find("root-polished interface"),
              std::string::npos);
}

TEST(LevelSetInterfaceLifecycle, BackendMetadataReachesCutIntegrationContext)
{
    constexpr int interface_marker = 83;
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2] - FE::Real(0.5));
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.interface_quadrature_order = 0;
    options.volume_quadrature_order = 1;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);
    ASSERT_TRUE(result.success) << result.diagnostic;

    FE::assembly::CutIntegrationContext context;
    context.addGeneratedInterfaceDomain(result.domain);

    ASSERT_FALSE(context.volumeRules().empty());
    EXPECT_EQ(context.volumeRules().front().provenance.implicit_geometry_mode,
              "LinearCorner");
    EXPECT_EQ(context.volumeRules().front().provenance.implicit_quadrature_backend,
              "LinearCorner");
    EXPECT_EQ(context.volumeRules().front().provenance.geometry_tangent_policy,
              "RefreshedFrozenQuadrature");
    EXPECT_EQ(context.volumeRules().front().provenance.predicate_policy_key,
              result.domain.request().quadrature_policy_key);
    ASSERT_FALSE(context.interfaceRules().empty());
    EXPECT_EQ(context.interfaceRules().front().provenance.marker,
              interface_marker);
    EXPECT_EQ(context.interfaceRules().front().provenance.implicit_fallback_policy,
              "Fail");
    EXPECT_EQ(context.interfaceRules().front().provenance.geometry_tangent_policy,
              "RefreshedFrozenQuadrature");
}

TEST(LevelSetInterfaceLifecycle,
     LinearDifferentiatedQuadraturePublishesCutSensitivityMetadata)
{
    constexpr int interface_marker = 1843;
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto temperature = system.addField(FE::systems::FieldSpec{
        .name = "temperature",
        .space = scalar_space,
        .components = 1,
    });
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));
    ASSERT_GT(system.fieldDofOffset(phi), system.fieldDofOffset(temperature));

    const auto* phi_entity_map = system.fieldDofHandler(phi).getEntityDofMap();
    ASSERT_NE(phi_entity_map, nullptr);
    std::vector<FE::MeshIndex> expected_parent_dofs;
    expected_parent_dofs.reserve(4);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto dofs = phi_entity_map->getVertexDofs(vertex);
        ASSERT_EQ(dofs.size(), 1u);
        ASSERT_GE(dofs.front(), 0);
        expected_parent_dofs.push_back(static_cast<FE::MeshIndex>(
            system.fieldDofOffset(phi) + static_cast<std::size_t>(dofs.front())));
    }

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2] - FE::Real(0.5));
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 1;
    options.geometry_tangent_policy =
        level_set::GeometryTangentPolicy::DifferentiatedQuadrature;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);
    ASSERT_TRUE(result.success) << result.diagnostic;

    const auto expect_metadata =
        [&](const level_set::LevelSetGeneratedInterfaceResult& built) {
            FE::assembly::CutIntegrationContext context;
            ASSERT_NO_THROW(context.addGeneratedInterfaceDomain(built.domain));

            ASSERT_FALSE(context.sensitivityMetadata().empty());
            bool saw_interface_metadata = false;
            bool saw_volume_metadata = false;
            for (const auto& metadata : context.sensitivityMetadata()) {
                EXPECT_EQ(metadata.provenance_id, "field:" + std::to_string(phi));
                EXPECT_EQ(metadata.source_stable_id,
                          static_cast<std::uint64_t>(phi));
                EXPECT_EQ(metadata.quadrature_policy_key,
                          built.domain.request().quadrature_policy_key);
                EXPECT_TRUE(metadata.ad_compatible);
                EXPECT_TRUE(metadata.measure_sensitivity_available);
                EXPECT_TRUE(metadata.quadrature_weight_sensitivity_available);
                ASSERT_EQ(metadata.parent_geometry_dofs.size(), 4u);
                EXPECT_EQ(metadata.parent_geometry_dofs, expected_parent_dofs);
                ASSERT_FALSE(metadata.samples.empty());
                for (const auto& sample : metadata.samples) {
                    EXPECT_EQ(sample.influencing_parent_geometry_dofs,
                              metadata.parent_geometry_dofs);
                    ASSERT_EQ(sample.shape_values.size(),
                              metadata.parent_geometry_dofs.size());
                    ASSERT_EQ(sample.shape_gradients.size(),
                              metadata.parent_geometry_dofs.size());
                    ASSERT_EQ(sample.influencing_parent_geometry_dofs.size(),
                              sample.shape_values.size());
                    FE::Real value_sum = 0.0;
                    std::array<FE::Real, 3> gradient_sum{{0.0, 0.0, 0.0}};
                    for (std::size_t i = 0; i < sample.shape_values.size(); ++i) {
                        value_sum += sample.shape_values[i];
                        gradient_sum[0] += sample.shape_gradients[i][0];
                        gradient_sum[1] += sample.shape_gradients[i][1];
                        gradient_sum[2] += sample.shape_gradients[i][2];
                    }
                    EXPECT_NEAR(value_sum, 1.0, 1.0e-12);
                    EXPECT_NEAR(gradient_sum[0], 0.0, 1.0e-12);
                    EXPECT_NEAR(gradient_sum[1], 0.0, 1.0e-12);
                    EXPECT_NEAR(gradient_sum[2], 0.0, 1.0e-12);
                }
                if (metadata.target_kind == "generated_level_set_interface") {
                    saw_interface_metadata = true;
                    EXPECT_TRUE(metadata.location_sensitivity_available);
                    EXPECT_TRUE(metadata.normal_sensitivity_available);
                } else if (metadata.target_kind == "generated_level_set_cut_volume") {
                    saw_volume_metadata = true;
                    EXPECT_FALSE(metadata.location_sensitivity_available);
                    EXPECT_FALSE(metadata.normal_sensitivity_available);
                } else {
                    ADD_FAILURE() << "unexpected generated sensitivity target kind: "
                                  << metadata.target_kind;
                }
            }
            EXPECT_TRUE(saw_interface_metadata);
            EXPECT_TRUE(saw_volume_metadata);
        };

    expect_metadata(result);

    const auto cached_result = lifecycle.build(system, options, solution);
    ASSERT_TRUE(cached_result.success) << cached_result.diagnostic;
    EXPECT_EQ(cached_result.domain_cache_hits, 1u);
    expect_metadata(cached_result);
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleP1LineMatchesLinearMeasures)
{
    constexpr int interface_marker = 84;
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad4);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex, x[0]);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.interface_marker, interface_marker);
    EXPECT_EQ(result.corner_linearized_cell_count, 0u);
    EXPECT_EQ(result.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    EXPECT_NEAR(result.summary.negative_volume_measure, 2.0, 1.0e-12);
    EXPECT_NEAR(result.summary.positive_volume_measure, 2.0, 1.0e-12);
    EXPECT_NEAR(result.summary.measure, 2.0, 1.0e-12);
    for (const auto& region : result.domain.volumeRegions()) {
        if (!region.active() || region.full_cell_equivalent) {
            continue;
        }
        ASSERT_FALSE(region.reference_subcells.empty());
        for (const auto& subcell : region.reference_subcells) {
            EXPECT_EQ(subcell.vertex_count, 3u);
            EXPECT_GT(subcell.measure_scale, 0.0);
        }
    }
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleSeededLineCutsMatchAnalyticAreas)
{
    constexpr int interface_marker = 184;
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad4);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 4u);
    const auto offset = system.fieldDofOffset(phi);

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 2;

    std::mt19937_64 rng(0x5eed1234ull);
    std::uniform_real_distribution<FE::Real> cut_distribution(-0.75, 0.75);
    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    for (int sample = 0; sample < 6; ++sample) {
        const FE::Real cut = cut_distribution(rng);
        std::vector<FE::Real> solution(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
        for (std::size_t i = 0; i < 4u; ++i) {
            const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
            solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
                x[0] - cut;
        }

        const auto result = lifecycle.build(system, options, solution);
        ASSERT_TRUE(result.success) << result.diagnostic;
        EXPECT_EQ(result.corner_linearized_cell_count, 0u);
        EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u);
        EXPECT_NEAR(result.summary.negative_volume_measure,
                    2.0 * (cut + 1.0),
                    1.0e-12);
        EXPECT_NEAR(result.summary.positive_volume_measure,
                    2.0 * (1.0 - cut),
                    1.0e-12);
        EXPECT_NEAR(result.summary.measure, 2.0, 1.0e-12);
        expectSingleParentVolumeRulesPartitionMeasure(result.domain, 1.0e-12);
        expectGeneratedCutRulesAreFinite(result.domain);
    }
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleP1PlaneMatchesHexMeasures)
{
    constexpr int interface_marker = 91;
    const auto mesh = std::make_shared<SingleHexMeshAccess>(FE::ElementType::Hex8);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleHexSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 8; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex, x[0]);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.interface_marker, interface_marker);
    EXPECT_EQ(result.corner_linearized_cell_count, 0u);
    EXPECT_EQ(result.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    EXPECT_NEAR(result.summary.negative_volume_measure, 4.0, 1.0e-12);
    EXPECT_NEAR(result.summary.positive_volume_measure, 4.0, 1.0e-12);
    EXPECT_NEAR(result.summary.measure, 4.0, 1.0e-12);
    for (const auto& region : result.domain.volumeRegions()) {
        if (!region.active() || region.full_cell_equivalent) {
            continue;
        }
        ASSERT_FALSE(region.reference_subcells.empty());
        for (const auto& subcell : region.reference_subcells) {
            EXPECT_EQ(subcell.vertex_count, 4u);
            EXPECT_GT(subcell.measure_scale, 0.0);
        }
    }
}

// A hexahedron with a trilinear level set of one sign at every corner is a
// full cell: one region, flagged full, integrated by the cell's own tensor
// rule (six linearized tetrahedral sub-rules are exact only to total degree 3,
// are never full, and are rejected as a fallback by the default policy).
TEST(LevelSetInterfaceLifecycle, WhollyActiveTrilinearHexIsOneFullCell)
{
    for (const FE::Real sign : {FE::Real{-1.0}, FE::Real{1.0}}) {
        const auto mesh = std::make_shared<SingleHexMeshAccess>(FE::ElementType::Hex8);
        auto scalar_space = FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);
        FE::systems::FESystem system(mesh);
        const auto phi = system.addField(FE::systems::FieldSpec{.name = "phi", .space = scalar_space, .components = 1});
        ASSERT_NO_THROW(system.setup({}, makeSingleHexSetupInputs()));
        std::vector<FE::Real> solution(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
        for (FE::GlobalIndex vertex = 0; vertex < 8; ++vertex) {
            const auto x = mesh->getNodeCoordinates(vertex);
            // Trilinear and of one sign: 3 + x y z on [-1, 1]^3 lies in [2, 4].
            setFieldComponentValue(solution, system, phi, vertex, sign * (FE::Real{3.0} + x[0] * x[1] * x[2]));
        }
        level_set::LevelSetGeneratedInterfaceOptions options{};
        options.level_set_field_name = "phi";
        options.requested_interface_marker = 93;
        options.domain_id = "full-hex";
        options.geometry_mode = level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
        options.implicit_cut_quadrature_backend = level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
        options.volume_quadrature_order = 3;

        level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
        const auto result = lifecycle.build(system, options, solution);
        ASSERT_TRUE(result.success) << result.diagnostic;
        std::size_t regions = 0u;
        for (const auto& region : result.domain.volumeRegions()) {
            if (!region.active()) continue;
            ++regions;
            EXPECT_TRUE(region.full_cell_equivalent);
            EXPECT_EQ(region.side, sign < 0 ? FE::geometry::CutIntegrationSide::Negative
                                            : FE::geometry::CutIntegrationSide::Positive);
        }
        EXPECT_EQ(regions, 1u) << "sign " << sign;
        EXPECT_NEAR(sign < 0 ? result.summary.negative_volume_measure : result.summary.positive_volume_measure,
                    8.0, 1.0e-12);
    }
}

TEST(LevelSetInterfaceLifecycle,
     SayeHexReferenceVolumeRulesMapToPhysicalCutVolume)
{
    constexpr int interface_marker = 191;
    const std::array<FE::Real, 3> origin{{2.0, -1.0, 4.0}};
    const std::array<FE::Real, 3> extents{{2.0, 3.0, 4.0}};
    const auto mesh = std::make_shared<SingleHexMeshAccess>(
        FE::ElementType::Hex8, origin, extents);
    auto scalar_space = FE::spaces::Space(
        FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleHexSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto cut_x = origin[0] + FE::Real{0.5} * extents[0];
    for (FE::GlobalIndex vertex = 0; vertex < 8; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex, x[0] - cut_x);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "saye-physical-volume-regression";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto generated = lifecycle.build(system, options, solution);
    ASSERT_TRUE(generated.success) << generated.diagnostic;

    // Generated-domain summaries are explicitly reference-frame measures: a
    // half cut of [-1,1]^3 has measure four regardless of physical scaling.
    EXPECT_NEAR(generated.summary.negative_volume_measure, 4.0, 1.0e-12);

    FE::assembly::CutIntegrationContext context;
    ASSERT_NO_THROW(context.addGeneratedInterfaceDomain(
        generated.domain, FE::geometry::CutIntegrationSide::Negative));

    FE::assembly::StandardAssembler assembler;
    assembler.setDofMap(system.fieldDofHandler(phi).getDofMap());
    assembler.initialize();
    FE::assembly::DenseVectorView rhs(
        system.fieldDofHandler(phi).getNumDofs());
    PhysicalCutVolumeMeasureKernel kernel;
    const auto assembly = assembler.assembleCutVolumes(
        *mesh,
        context,
        interface_marker,
        FE::geometry::CutIntegrationSide::Negative,
        *scalar_space,
        *scalar_space,
        kernel,
        /*matrix_view=*/nullptr,
        &rhs,
        /*assemble_matrix=*/false,
        /*assemble_vector=*/true);
    ASSERT_TRUE(assembly.success) << assembly.error_message;
    ASSERT_GT(assembly.elements_assembled, 0);

    const auto assembled_physical_volume =
        std::accumulate(rhs.data().begin(), rhs.data().end(), FE::Real{0.0});
    const auto expected_physical_volume =
        FE::Real{0.5} * extents[0] * extents[1] * extents[2];
    EXPECT_NEAR(assembled_physical_volume,
                expected_physical_volume,
                1.0e-11);
}

TEST(LevelSetInterfaceLifecycle,
     DistortedQ1HexUsesPointwisePhysicalVolumeAndSurfaceMoments)
{
    constexpr int interface_marker = 2191;
    constexpr FE::Real cut = 0.15;
    std::array<std::array<FE::Real, 3>, 8> coordinates{};
    for (std::size_t node = 0; node < coordinates.size(); ++node) {
        const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
            FE::ElementType::Hex8, node);
        coordinates[node] = {{
            xi[0],
            xi[1],
            xi[2] * (FE::Real{1.0} + FE::Real{0.2} * xi[0]),
        }};
    }
    const auto mesh = std::make_shared<SingleHexMeshAccess>(
        FE::ElementType::Hex8, coordinates);
    auto scalar_space = FE::spaces::Space(
        FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleHexSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 8; ++vertex) {
        const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(
            FE::ElementType::Hex8, static_cast<std::size_t>(vertex));
        setFieldComponentValue(solution, system, phi, vertex, xi[0] - cut);
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "distorted-q1-hex-reference-cut";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto generated = lifecycle.build(system, options, solution);
    ASSERT_TRUE(generated.success) << generated.diagnostic;
    EXPECT_NEAR(generated.summary.negative_volume_measure,
                FE::Real{4.0} * (FE::Real{1.0} + cut),
                1.0e-12);
    EXPECT_NEAR(generated.summary.positive_volume_measure,
                FE::Real{4.0} * (FE::Real{1.0} - cut),
                1.0e-12);

    std::vector<FE::math::Vector<FE::Real, 3>> mapping_nodes;
    mapping_nodes.reserve(coordinates.size());
    for (const auto& coordinate : coordinates) {
        mapping_nodes.push_back(toMathPoint(coordinate));
    }
    FE::geometry::MappingRequest mapping_request{};
    mapping_request.element_type = FE::ElementType::Hex8;
    mapping_request.geometry_order = 1;
    mapping_request.use_affine = false;
    const auto mapping =
        FE::geometry::MappingFactory::create(mapping_request, mapping_nodes);
    ASSERT_FALSE(mapping->isAffine());

    const auto reference_volume = [&](FE::Real lower, FE::Real upper) {
        const FE::Real half = FE::Real{0.5} * (upper - lower);
        const FE::Real center = FE::Real{0.5} * (upper + lower);
        FE::Real measure = 0.0;
        for (std::size_t i = 0; i < reference_gauss_points.size(); ++i) {
            for (std::size_t j = 0; j < reference_gauss_points.size(); ++j) {
                for (std::size_t k = 0; k < reference_gauss_points.size(); ++k) {
                    FE::math::Vector<FE::Real, 3> xi{};
                    xi[0] = center + half * reference_gauss_points[i];
                    xi[1] = reference_gauss_points[j];
                    xi[2] = reference_gauss_points[k];
                    measure += half * reference_gauss_weights[i] *
                               reference_gauss_weights[j] *
                               reference_gauss_weights[k] *
                               std::abs(mapping->jacobian_determinant(xi));
                }
            }
        }
        return measure;
    };
    const FE::Real negative_reference = reference_volume(-1.0, cut);
    const FE::Real positive_reference = reference_volume(cut, 1.0);

    const auto assemble_side = [&](FE::geometry::CutIntegrationSide side) {
        FE::assembly::CutIntegrationContext context;
        context.addGeneratedInterfaceDomain(generated.domain, side);
        FE::assembly::StandardAssembler assembler;
        assembler.setDofMap(system.fieldDofHandler(phi).getDofMap());
        assembler.initialize();
        FE::assembly::DenseVectorView rhs(
            system.fieldDofHandler(phi).getNumDofs());
        PhysicalCutVolumeMeasureKernel kernel;
        const auto assembly = assembler.assembleCutVolumes(
            *mesh,
            context,
            interface_marker,
            side,
            *scalar_space,
            *scalar_space,
            kernel,
            /*matrix_view=*/nullptr,
            &rhs,
            /*assemble_matrix=*/false,
            /*assemble_vector=*/true);
        EXPECT_TRUE(assembly.success) << assembly.error_message;
        return std::accumulate(
            rhs.data().begin(), rhs.data().end(), FE::Real{0.0});
    };
    const FE::Real assembled_negative =
        assemble_side(FE::geometry::CutIntegrationSide::Negative);
    const FE::Real assembled_positive =
        assemble_side(FE::geometry::CutIntegrationSide::Positive);
    EXPECT_NEAR(assembled_negative, negative_reference, 2.0e-11);
    EXPECT_NEAR(assembled_positive, positive_reference, 2.0e-11);

    FE::Real mapped_area = 0.0;
    FE::Real mapped_x_moment = 0.0;
    for (const auto& rule : generated.domain.interfaceQuadratureRules()) {
        mapped_area += mappedInterfaceMeasure(rule, *mapping);
        mapped_x_moment += mappedInterfaceMoment(
            rule,
            *mapping,
            [](const FE::math::Vector<FE::Real, 3>& x) { return x[0]; });
    }
    FE::Real reference_area = 0.0;
    FE::Real reference_x_moment = 0.0;
    const std::array<FE::Real, 3> reference_normal{{1.0, 0.0, 0.0}};
    for (std::size_t j = 0; j < reference_gauss_points.size(); ++j) {
        for (std::size_t k = 0; k < reference_gauss_points.size(); ++k) {
            FE::math::Vector<FE::Real, 3> xi{};
            xi[0] = cut;
            xi[1] = reference_gauss_points[j];
            xi[2] = reference_gauss_points[k];
            const auto transform =
                FE::geometry::surfaceTransformFromJacobianInverse(
                    reference_normal,
                    FE::Real{1.0},
                    toGeometryMatrix(mapping->jacobian_inverse(xi)),
                    mapping->jacobian_determinant(xi));
            const FE::Real weight = reference_gauss_weights[j] *
                                    reference_gauss_weights[k] *
                                    transform.measure;
            const auto x = mapping->map_to_physical(xi);
            reference_area += weight;
            reference_x_moment += weight * x[0];
        }
    }
    EXPECT_NEAR(mapped_area, reference_area, 2.0e-11);
    EXPECT_NEAR(mapped_x_moment, reference_x_moment, 2.0e-11);
    RecordProperty("distorted_q1_hex_negative_volume_error",
                   ::testing::PrintToString(
                       std::abs(assembled_negative - negative_reference)));
    RecordProperty("distorted_q1_hex_positive_volume_error",
                   ::testing::PrintToString(
                       std::abs(assembled_positive - positive_reference)));
    RecordProperty("distorted_q1_hex_surface_moment_error",
                   ::testing::PrintToString(
                       std::abs(mapped_x_moment - reference_x_moment)));
}

TEST(LevelSetInterfaceLifecycle,
     CurvedQ3HexMapsPhaseVolumesAndSurfaceMomentsToIndependentReference)
{
    constexpr FE::Real cut = 0.27;
    const auto generated = buildSayeAffineHyperrectangleCut(
        FE::ElementType::Hex8,
        /*interface_marker=*/2192,
        cut,
        /*subdivision_depth=*/3,
        /*interface_order=*/1,
        /*volume_order=*/2);
    ASSERT_TRUE(generated.success) << generated.diagnostic;
    const auto mapping = makeCurvedHexQ3Mapping();
    ASSERT_FALSE(mapping->isAffine());

    FE::Real mapped_negative = 0.0;
    FE::Real mapped_positive = 0.0;
    for (const auto& rule : generated.domain.volumeQuadratureRules()) {
        if (rule.side == FE::geometry::CutIntegrationSide::Negative) {
            mapped_negative += mappedVolumeMeasure(rule, *mapping);
        } else if (rule.side == FE::geometry::CutIntegrationSide::Positive) {
            mapped_positive += mappedVolumeMeasure(rule, *mapping);
        }
    }
    FE::Real mapped_area = 0.0;
    FE::Real mapped_x_moment = 0.0;
    for (const auto& rule : generated.domain.interfaceQuadratureRules()) {
        mapped_area += mappedInterfaceMeasure(rule, *mapping);
        mapped_x_moment += mappedInterfaceMoment(
            rule,
            *mapping,
            [](const FE::math::Vector<FE::Real, 3>& x) {
                return x[0];
            });
    }

    const auto reference_volume = [&](FE::Real lower, FE::Real upper) {
        const FE::Real half = FE::Real{0.5} * (upper - lower);
        const FE::Real center = FE::Real{0.5} * (upper + lower);
        FE::Real measure = 0.0;
        for (std::size_t i = 0; i < reference_gauss_points.size(); ++i) {
            for (std::size_t j = 0; j < reference_gauss_points.size(); ++j) {
                for (std::size_t k = 0; k < reference_gauss_points.size(); ++k) {
                    FE::math::Vector<FE::Real, 3> xi{};
                    xi[0] = center + half * reference_gauss_points[i];
                    xi[1] = reference_gauss_points[j];
                    xi[2] = reference_gauss_points[k];
                    measure += half * reference_gauss_weights[i] *
                               reference_gauss_weights[j] *
                               reference_gauss_weights[k] *
                               std::abs(mapping->jacobian_determinant(xi));
                }
            }
        }
        return measure;
    };
    const FE::Real reference_negative = reference_volume(-1.0, cut);
    const FE::Real reference_positive = reference_volume(cut, 1.0);

    FE::Real reference_area = 0.0;
    FE::Real reference_x_moment = 0.0;
    const std::array<FE::Real, 3> reference_normal{{1.0, 0.0, 0.0}};
    for (std::size_t j = 0; j < reference_gauss_points.size(); ++j) {
        for (std::size_t k = 0; k < reference_gauss_points.size(); ++k) {
            FE::math::Vector<FE::Real, 3> xi{};
            xi[0] = cut;
            xi[1] = reference_gauss_points[j];
            xi[2] = reference_gauss_points[k];
            const auto transform =
                FE::geometry::surfaceTransformFromJacobianInverse(
                    reference_normal,
                    FE::Real{1.0},
                    toGeometryMatrix(mapping->jacobian_inverse(xi)),
                    mapping->jacobian_determinant(xi));
            const auto x = mapping->map_to_physical(xi);
            const FE::Real weight = reference_gauss_weights[j] *
                                    reference_gauss_weights[k] *
                                    transform.measure;
            reference_area += weight;
            reference_x_moment += weight * x[0];
        }
    }

    EXPECT_NEAR(mapped_negative, reference_negative, 2.0e-11);
    EXPECT_NEAR(mapped_positive, reference_positive, 2.0e-11);
    EXPECT_NEAR(mapped_area, reference_area, 2.0e-11);
    EXPECT_NEAR(mapped_x_moment, reference_x_moment, 2.0e-11);
    RecordProperty("curved_physical_geometry_order", 3);
    RecordProperty("curved_q3_hex_negative_volume_error",
                   ::testing::PrintToString(
                       std::abs(mapped_negative - reference_negative)));
    RecordProperty("curved_q3_hex_positive_volume_error",
                   ::testing::PrintToString(
                       std::abs(mapped_positive - reference_positive)));
    RecordProperty("curved_q3_hex_surface_measure_error",
                   ::testing::PrintToString(
                       std::abs(mapped_area - reference_area)));
    RecordProperty("curved_q3_hex_surface_moment_error",
                   ::testing::PrintToString(
                       std::abs(mapped_x_moment - reference_x_moment)));
}

TEST(LevelSetInterfaceLifecycle,
     AnalyticCutSweepCoversTopologyFractionsRotationsAndPhaseReversal)
{
    const std::array<FE::Real, 8> fractions{{
        1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 0.1, 0.25, 0.49, 0.5}};
    FE::Real maximum_partition_error = 0.0;
    FE::Real maximum_radial_volume_error = 0.0;
    FE::Real maximum_radial_surface_error = 0.0;
    constexpr FE::Real pi =
        3.141592653589793238462643383279502884;
    int marker = 2210;
    for (const FE::Real fraction : fractions) {
        const FE::Real cut = FE::Real{-1.0} + FE::Real{2.0} * fraction;
        for (const FE::Real phase_sign : {FE::Real{1.0}, FE::Real{-1.0}}) {
            const auto result = buildSayeAffineHyperrectangleCut(
                FE::ElementType::Quad4,
                marker++,
                cut,
                /*subdivision_depth=*/3,
                /*interface_order=*/1,
                /*volume_order=*/2,
                /*require_production_qualified_backend=*/false,
                phase_sign);
            ASSERT_TRUE(result.success) << result.diagnostic;
            const FE::Real expected_negative =
                phase_sign > FE::Real{0.0}
                    ? FE::Real{4.0} * fraction
                    : FE::Real{4.0} * (FE::Real{1.0} - fraction);
            const FE::Real expected_positive = FE::Real{4.0} - expected_negative;
            EXPECT_NEAR(result.summary.negative_volume_measure,
                        expected_negative,
                        2.0e-10);
            EXPECT_NEAR(result.summary.positive_volume_measure,
                        expected_positive,
                        2.0e-10);
            maximum_partition_error = std::max(
                maximum_partition_error,
                std::abs(result.summary.negative_volume_measure +
                         result.summary.positive_volume_measure - FE::Real{4.0}));
            expectSingleParentVolumeRulesPartitionMeasure(result.domain, 2.0e-10);
            expectGeneratedCutRulesAreFinite(result.domain);
        }
    }

    constexpr FE::Real rotation = 0.37;
    const auto rotated_plane = buildSingleQuadSayeCut(
        [](const std::array<FE::Real, 3>& x) {
            return std::cos(rotation) * x[0] +
                   std::sin(rotation) * x[1] - FE::Real{0.1};
        },
        /*subdivision_depth=*/4,
        /*interface_order=*/1,
        /*volume_order=*/2,
        marker++);
    ASSERT_TRUE(rotated_plane.success) << rotated_plane.diagnostic;
    maximum_partition_error = std::max(
        maximum_partition_error,
        std::abs(rotated_plane.summary.negative_volume_measure +
                 rotated_plane.summary.positive_volume_measure - FE::Real{4.0}));
    expectSingleParentVolumeRulesPartitionMeasure(rotated_plane.domain, 1.0e-10);
    expectGeneratedCutRulesAreFinite(rotated_plane.domain);

    struct RadialCase {
        std::array<FE::Real, 3> center;
        FE::Real radius;
        const char* feature;
        FE::Real inside_measure;
        FE::Real interface_measure;
    };
    const auto check_radial = [&](const auto& result, const RadialCase& entry,
                                  FE::Real volume_relative_tolerance,
                                  FE::Real surface_relative_tolerance) {
        const FE::Real volume_error =
            std::abs(result.summary.negative_volume_measure - entry.inside_measure);
        const FE::Real surface_error =
            std::abs(result.summary.measure - entry.interface_measure);
        EXPECT_LT(volume_error, volume_relative_tolerance * entry.inside_measure);
        EXPECT_LT(surface_error, surface_relative_tolerance * entry.interface_measure);
        maximum_radial_volume_error = std::max(maximum_radial_volume_error, volume_error);
        maximum_radial_surface_error = std::max(maximum_radial_surface_error, surface_error);
    };
    const auto disk = [&](std::array<FE::Real, 3> center, FE::Real r, const char* feature) {
        return RadialCase{center, r, feature, pi * r * r, 2.0 * pi * r};
    };
    // The vertex disk loses two disjoint circular segments outside the parent.
    constexpr FE::Real disk_face_distance = 0.25;
    const FE::Real disk_vertex_radius = std::sqrt(2.0) * disk_face_distance;
    const std::array<RadialCase, 5> circle_cases{{
        disk({0.0, 0.0, 0.0}, 0.5, "interior"),
        {{-0.75, -0.75, 0.0}, disk_vertex_radius, "vertex",
         (pi + 2.0) * disk_face_distance * disk_face_distance, pi * disk_vertex_radius},
        disk({0.0, -0.6, 0.0}, 0.4, "edge"),
        disk({0.0, 0.0, 0.0}, 1.0, "face_tangent"),
        disk({0.0, 0.0, 0.0}, 1.0 - 1.0e-7, "near_tangent"),
    }};
    for (const auto& entry : circle_cases) {
        SCOPED_TRACE(entry.feature);
        try {
            const auto circle = buildSingleQuadSayeCut(
                [entry](const std::array<FE::Real, 3>& x) {
                    const FE::Real dx = x[0] - entry.center[0];
                    const FE::Real dy = x[1] - entry.center[1];
                    return dx * dx + dy * dy - entry.radius * entry.radius;
                },
                /*subdivision_depth=*/6,
                /*interface_order=*/1,
                /*volume_order=*/2,
                marker++,
                level_set::ImplicitCutFallbackPolicy::LinearCorner);
            EXPECT_TRUE(circle.success) << circle.diagnostic;
            if (circle.success) {
                maximum_partition_error = std::max(
                    maximum_partition_error,
                    std::abs(circle.summary.negative_volume_measure +
                             circle.summary.positive_volume_measure -
                             FE::Real{4.0}));
                expectSingleParentVolumeRulesPartitionMeasure(circle.domain,
                                                               2.0e-9);
                expectGeneratedCutRulesAreFinite(circle.domain);
                check_radial(circle, entry, 2.5e-3, 1.3e-3);
            }
        } catch (const std::exception& error) {
            ADD_FAILURE() << entry.feature << ": " << error.what();
        }
    }

    const auto ball = [&](std::array<FE::Real, 3> center, FE::Real r, const char* feature) {
        return RadialCase{center, r, feature, 4.0 * pi * r * r * r / 3.0, 4.0 * pi * r * r};
    };
    // For the clipped spheres, subtract the spherical caps outside the box,
    // adding back their pairwise lenses for the three-face vertex cut. With
    // face distance d, the divergence theorem gives 3V = r A_sphere + d A_faces.
    constexpr FE::Real d = 0.3;
    const std::array<RadialCase, 5> sphere_cases{{
        ball({0.0, 0.0, 0.0}, 0.5, "interior"),
        {{-0.7, -0.7, -0.7}, std::sqrt(3.0) * d, "vertex",
         (4.0 * pi + 2.0) * d * d * d, 3.0 * std::sqrt(3.0) * pi * d * d},
        {{-0.7, -0.7, 0.0}, std::sqrt(2.0) * d, "edge",
         10.0 * pi * d * d * d / 3.0, 4.0 * std::sqrt(2.0) * pi * d * d},
        ball({0.0, 0.0, -0.6}, 0.4, "face"),
        ball({0.0, 0.0, 0.0}, 1.0 - 1.0e-7, "near_tangent"),
    }};
    for (const auto& entry : sphere_cases) {
        SCOPED_TRACE(entry.feature);
        try {
            const auto sphere = buildSingleHexSayeCut(
                [entry](const std::array<FE::Real, 3>& x) {
                    const FE::Real dx = x[0] - entry.center[0];
                    const FE::Real dy = x[1] - entry.center[1];
                    const FE::Real dz = x[2] - entry.center[2];
                    return dx * dx + dy * dy + dz * dz -
                           entry.radius * entry.radius;
                },
                /*subdivision_depth=*/5,
                /*interface_order=*/1,
                /*volume_order=*/2,
                marker++,
                level_set::ImplicitCutFallbackPolicy::LinearCorner);
            EXPECT_TRUE(sphere.success) << sphere.diagnostic;
            if (sphere.success) {
                maximum_partition_error = std::max(
                    maximum_partition_error,
                    std::abs(sphere.summary.negative_volume_measure +
                             sphere.summary.positive_volume_measure -
                             FE::Real{8.0}));
                expectSingleParentVolumeRulesPartitionMeasure(sphere.domain,
                                                               5.0e-9);
                expectGeneratedCutRulesAreFinite(sphere.domain);
                check_radial(sphere, entry, 2.4e-2, 1.3e-2);
            }
        } catch (const std::exception& error) {
            ADD_FAILURE() << entry.feature << ": " << error.what();
        }
    }

    const auto circle_negative = buildSingleQuadSayeCut(
        [](const std::array<FE::Real, 3>& x) {
            return x[0] * x[0] + x[1] * x[1] - FE::Real{0.25};
        },
        /*subdivision_depth=*/6,
        /*interface_order=*/1,
        /*volume_order=*/2,
        marker++);
    const auto circle_positive = buildSingleQuadSayeCut(
        [](const std::array<FE::Real, 3>& x) {
            return -(x[0] * x[0] + x[1] * x[1] - FE::Real{0.25});
        },
        /*subdivision_depth=*/6,
        /*interface_order=*/1,
        /*volume_order=*/2,
        marker++);
    ASSERT_TRUE(circle_negative.success) << circle_negative.diagnostic;
    ASSERT_TRUE(circle_positive.success) << circle_positive.diagnostic;
    EXPECT_NEAR(circle_negative.summary.negative_volume_measure,
                circle_positive.summary.positive_volume_measure,
                2.0e-10);
    EXPECT_NEAR(circle_negative.summary.positive_volume_measure,
                circle_positive.summary.negative_volume_measure,
                2.0e-10);
    EXPECT_NEAR(circle_negative.summary.measure,
                circle_positive.summary.measure,
                2.0e-10);
    maximum_partition_error = std::max(
        {maximum_partition_error,
         std::abs(circle_negative.summary.negative_volume_measure +
                  circle_negative.summary.positive_volume_measure -
                  FE::Real{4.0}),
         std::abs(circle_positive.summary.negative_volume_measure +
                  circle_positive.summary.positive_volume_measure -
                  FE::Real{4.0})});

    const auto sphere_level_set = [](FE::Real sign) {
        return [sign](const std::array<FE::Real, 3>& x) {
            return sign * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] -
                           FE::Real{0.25});
        };
    };
    const auto sphere_negative = buildSingleHexSayeCut(
        sphere_level_set(FE::Real{1.0}), 5, 1, 2, marker++);
    const auto sphere_positive = buildSingleHexSayeCut(
        sphere_level_set(FE::Real{-1.0}), 5, 1, 2, marker++);
    ASSERT_TRUE(sphere_negative.success) << sphere_negative.diagnostic;
    ASSERT_TRUE(sphere_positive.success) << sphere_positive.diagnostic;
    EXPECT_NEAR(sphere_negative.summary.negative_volume_measure,
                sphere_positive.summary.positive_volume_measure,
                2.0e-9);
    EXPECT_NEAR(sphere_negative.summary.positive_volume_measure,
                sphere_positive.summary.negative_volume_measure,
                2.0e-9);
    EXPECT_NEAR(sphere_negative.summary.measure,
                sphere_positive.summary.measure,
                2.0e-9);
    maximum_partition_error = std::max(
        {maximum_partition_error,
         std::abs(sphere_negative.summary.negative_volume_measure +
                  sphere_negative.summary.positive_volume_measure -
                  FE::Real{8.0}),
         std::abs(sphere_positive.summary.negative_volume_measure +
                  sphere_positive.summary.positive_volume_measure -
                  FE::Real{8.0})});
    EXPECT_LT(maximum_partition_error, 5.0e-12);

    RecordProperty("analytic_cut_sweep_fraction_count",
                   static_cast<int>(fractions.size()));
    RecordProperty("analytic_cut_sweep_radial_topology_count",
                   static_cast<int>(circle_cases.size() + sphere_cases.size()));
    RecordProperty("analytic_cut_sweep_maximum_partition_error",
                   ::testing::PrintToString(maximum_partition_error));
    RecordProperty("analytic_cut_sweep_maximum_radial_volume_error",
                   ::testing::PrintToString(maximum_radial_volume_error));
    RecordProperty("analytic_cut_sweep_maximum_radial_surface_error",
                   ::testing::PrintToString(maximum_radial_surface_error));
}

TEST(LevelSetInterfaceLifecycle, LargeFiniteGradientsOrientReevaluatedSimplexNormals)
{
    const FE::Real magnitude = std::ldexp(1.0, 600);
    for (const FE::Real sign : {-1.0, 1.0}) {
        const auto field = [=](const std::array<FE::Real, 3>& x) {
            return sign * magnitude * (x[0] - 0.5);
        };
        for (const int dimension : {2, 3}) {
            SCOPED_TRACE(dimension);
            SCOPED_TRACE(sign);
            const auto cut = dimension == 2
                ? buildSingleTriangleHighOrderSubcellCut(field, 1972, 0, 1, 2)
                : buildSingleTetraHighOrderSubcellCut(field, 1973, 0, 1, 2);
            ASSERT_TRUE(cut.success) << cut.diagnostic;
            ASSERT_FALSE(cut.domain.fragments().empty());
            EXPECT_NEAR(cut.summary.measure, dimension == 2 ? 0.5 : 0.125, 1.0e-13);
            for (const auto& fragment : cut.domain.fragments()) {
                EXPECT_NEAR(fragment.normal[0], sign, 1.0e-14);
                EXPECT_NEAR(fragment.normal[1], 0.0, 1.0e-14);
                EXPECT_NEAR(fragment.normal[2], 0.0, 1.0e-14);
                for (const auto& point : fragment.quadrature_points) {
                    EXPECT_NEAR(point.normal[0], sign, 1.0e-14);
                }
            }
        }
    }
}

TEST(LevelSetInterfaceLifecycle, HighOrderSubcellP1LineMatchesLinearTriangleMeasures)
{
    constexpr int interface_marker = 87;
    const auto mesh =
        std::make_shared<SingleTriangleMeshAccess>(FE::ElementType::Triangle3);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTriangleSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 3; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex, x[0] - FE::Real{0.5});
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::HighOrderSubcell;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.interface_marker, interface_marker);
    EXPECT_EQ(result.corner_linearized_cell_count, 0u);
    EXPECT_EQ(result.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_NEAR(result.summary.negative_volume_measure, 0.375, 1.0e-12);
    EXPECT_NEAR(result.summary.positive_volume_measure, 0.125, 1.0e-12);
    EXPECT_NEAR(result.summary.measure, 0.5, 1.0e-12);
}

TEST(LevelSetInterfaceLifecycle, HighOrderSubcellP2CircleSegmentApproximatesAreaAndLength)
{
    constexpr int interface_marker = 88;
    constexpr FE::Real radius = 0.5;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const auto mesh =
        std::make_shared<SingleTriangleMeshAccess>(FE::ElementType::Triangle6);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTriangleSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 6u);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < 6u; ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            x[0] * x[0] + x[1] * x[1] - radius * radius;
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::HighOrderSubcell;
    options.implicit_cut_max_subdivision_depth = 6;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.corner_linearized_cell_count, 0u);
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u);
    EXPECT_EQ(result.achieved_interface_quadrature_order, 2);
    EXPECT_EQ(result.achieved_volume_quadrature_order, 2);
    EXPECT_NE(result.diagnostic.find("HighOrderSubcell"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("linearized_leaves="), std::string::npos);
    EXPECT_EQ(result.diagnostic.find("root_finder_iterations=0"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("curved_fragments="), std::string::npos);
    EXPECT_NE(result.diagnostic.find("fallback_used=false"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("achieved_interface_order=2"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("achieved_volume_order=2"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("status="), std::string::npos);
    EXPECT_GT(result.summary.active_fragment_count, 1u);
    EXPECT_NEAR(result.summary.negative_volume_measure,
                pi * radius * radius / 4.0,
                8.0e-5);
    EXPECT_NEAR(result.summary.positive_volume_measure,
                0.5 - pi * radius * radius / 4.0,
                8.0e-5);
    EXPECT_NEAR(result.summary.measure,
                pi * radius / 2.0,
                1.0e-9);

    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_FALSE(interface_rules.empty());
    std::set<std::string> interface_rule_topology_ids;
    for (const auto& rule : interface_rules) {
        EXPECT_TRUE(interface_rule_topology_ids
                        .insert(rule.provenance.cut_topology_id)
                        .second)
            << rule.provenance.cut_topology_id;
    }
    EXPECT_EQ(interface_rules.front().provenance.implicit_quadrature_backend,
              "HighOrderSubcell");
    EXPECT_EQ(interface_rules.front().provenance.requested_quadrature_order, 2);
    EXPECT_EQ(interface_rules.front().provenance.achieved_quadrature_order, 2);
    EXPECT_TRUE(interface_rules.front().curved_geometry);
    EXPECT_LT(interface_rules.front().points.front().level_set_residual,
              options.implicit_cut_root_tolerance * 10.0);

    const auto volume_rules = result.domain.volumeQuadratureRules();
    ASSERT_FALSE(volume_rules.empty());
    EXPECT_EQ(volume_rules.front().provenance.implicit_quadrature_backend,
              "HighOrderSubcell");
    EXPECT_EQ(volume_rules.front().provenance.requested_quadrature_order, 2);
    EXPECT_EQ(volume_rules.front().provenance.achieved_quadrature_order, 2);
}

TEST(LevelSetInterfaceLifecycle, HighOrderSubcellTriangleCircleErrorsDecreaseUnderHRefinement)
{
    constexpr FE::Real radius = 0.5;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const FE::Real expected_area = pi * radius * radius / 4.0;
    const FE::Real expected_length = pi * radius / 2.0;
    const auto circle = [](const std::array<FE::Real, 3>& x) {
        return x[0] * x[0] + x[1] * x[1] - radius * radius;
    };

    const auto coarse = buildSingleTriangleHighOrderSubcellCut(
        circle,
        /*interface_marker=*/1896,
        /*subdivision_depth=*/3,
        /*interface_order=*/1,
        /*volume_order=*/2);
    const auto fine = buildSingleTriangleHighOrderSubcellCut(
        circle,
        /*interface_marker=*/1897,
        /*subdivision_depth=*/6,
        /*interface_order=*/1,
        /*volume_order=*/2);
    ASSERT_TRUE(coarse.success) << coarse.diagnostic;
    ASSERT_TRUE(fine.success) << fine.diagnostic;

    const FE::Real coarse_area_error =
        std::abs(coarse.summary.negative_volume_measure - expected_area);
    const FE::Real fine_area_error =
        std::abs(fine.summary.negative_volume_measure - expected_area);
    const FE::Real coarse_length_error =
        std::abs(coarse.summary.measure - expected_length);
    const FE::Real fine_length_error =
        std::abs(fine.summary.measure - expected_length);

    EXPECT_LT(fine_area_error, 0.75 * coarse_area_error);
    EXPECT_LT(fine_length_error, 0.75 * coarse_length_error);
    EXPECT_EQ(fine.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(fine.implicit_cut_fallback_cell_count, 0u);
    EXPECT_EQ(fine.achieved_interface_quadrature_order, 1);
    EXPECT_EQ(fine.achieved_volume_quadrature_order, 2);
    EXPECT_GT(fine.summary.active_fragment_count,
              coarse.summary.active_fragment_count);
}

TEST(LevelSetInterfaceLifecycle, HighOrderSubcellTriangleCircleErrorsDecreaseUnderPRefinement)
{
    constexpr FE::Real radius = 0.5;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const FE::Real expected_area = pi * radius * radius / 4.0;
    const FE::Real expected_length = pi * radius / 2.0;
    const auto circle = [](const std::array<FE::Real, 3>& x) {
        return x[0] * x[0] + x[1] * x[1] - radius * radius;
    };

    const auto coarse = buildSingleTriangleHighOrderSubcellCut(
        circle,
        /*interface_marker=*/1908,
        /*subdivision_depth=*/6,
        /*interface_order=*/1,
        /*volume_order=*/1,
        FE::ElementType::Triangle3,
        /*level_set_order=*/1);
    const auto fine = buildSingleTriangleHighOrderSubcellCut(
        circle,
        /*interface_marker=*/1909,
        /*subdivision_depth=*/6,
        /*interface_order=*/2,
        /*volume_order=*/2,
        FE::ElementType::Triangle6,
        /*level_set_order=*/2);
    ASSERT_TRUE(coarse.success) << coarse.diagnostic;
    ASSERT_TRUE(fine.success) << fine.diagnostic;

    const FE::Real coarse_area_error =
        std::abs(coarse.summary.negative_volume_measure - expected_area);
    const FE::Real fine_area_error =
        std::abs(fine.summary.negative_volume_measure - expected_area);
    const FE::Real coarse_length_error =
        std::abs(coarse.summary.measure - expected_length);
    const FE::Real fine_length_error =
        std::abs(fine.summary.measure - expected_length);

    EXPECT_LT(fine_area_error, 0.75 * coarse_area_error);
    EXPECT_LT(fine_length_error, 0.75 * coarse_length_error);
    EXPECT_EQ(coarse.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(fine.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(fine.implicit_cut_fallback_cell_count, 0u);
    EXPECT_EQ(fine.achieved_interface_quadrature_order, 2);
    EXPECT_EQ(fine.achieved_volume_quadrature_order, 2);
    EXPECT_GT(fine.summary.active_fragment_count,
              coarse.summary.active_fragment_count);
}

TEST(LevelSetInterfaceLifecycle, HighOrderSubcellTriangleP2EdgeDofMovesCutVolume)
{
    constexpr int interface_marker = 188;
    const auto mesh =
        std::make_shared<SingleTriangleMeshAccess>(FE::ElementType::Triangle6);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTriangleSetupInputs()));

    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 6u);
    const auto offset = system.fieldDofOffset(phi);

    const auto make_solution = [&](FE::Real edge_mid_value) {
        std::vector<FE::Real> solution(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
        for (std::size_t i = 0; i < 6u; ++i) {
            const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
            solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
                x[0] - FE::Real{0.5};
        }
        solution[static_cast<std::size_t>(offset + cell_dofs[3])] = edge_mid_value;
        return solution;
    };

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::HighOrderSubcell;
    options.implicit_cut_max_subdivision_depth = 5;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto linear_edge = lifecycle.build(system, options, make_solution(0.0));
    const auto curved_edge = lifecycle.build(system, options, make_solution(-0.35));
    const auto restored_edge = lifecycle.build(system, options, make_solution(0.0));

    ASSERT_TRUE(linear_edge.success) << linear_edge.diagnostic;
    ASSERT_TRUE(curved_edge.success) << curved_edge.diagnostic;
    ASSERT_TRUE(restored_edge.success) << restored_edge.diagnostic;
    EXPECT_EQ(linear_edge.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(curved_edge.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(restored_edge.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(linear_edge.value_revision, 1u);
    EXPECT_EQ(curved_edge.value_revision, linear_edge.value_revision + 1u);
    EXPECT_EQ(restored_edge.value_revision, curved_edge.value_revision + 1u);
    EXPECT_EQ(linear_edge.domain.request().source.value_revision,
              linear_edge.value_revision);
    EXPECT_EQ(curved_edge.domain.request().source.value_revision,
              curved_edge.value_revision);
    EXPECT_EQ(restored_edge.domain.request().source.value_revision,
              restored_edge.value_revision);
    EXPECT_GT(std::abs(curved_edge.summary.negative_volume_measure -
                       linear_edge.summary.negative_volume_measure),
              1.0e-3);
    EXPECT_NEAR(restored_edge.summary.negative_volume_measure,
                linear_edge.summary.negative_volume_measure,
                1.0e-12);
    EXPECT_GT(std::abs(curved_edge.summary.negative_volume_measure -
                       restored_edge.summary.negative_volume_measure),
              1.0e-3);

    const auto linear_rules = linear_edge.domain.volumeQuadratureRules();
    const auto curved_rules = curved_edge.domain.volumeQuadratureRules();
    const auto restored_rules = restored_edge.domain.volumeQuadratureRules();
    ASSERT_FALSE(linear_rules.empty());
    ASSERT_FALSE(curved_rules.empty());
    ASSERT_FALSE(restored_rules.empty());
    EXPECT_EQ(linear_rules.front().provenance.source_value_revision,
              linear_edge.value_revision);
    EXPECT_EQ(curved_rules.front().provenance.source_value_revision,
              curved_edge.value_revision);
    EXPECT_EQ(restored_rules.front().provenance.source_value_revision,
              restored_edge.value_revision);
    EXPECT_NE(linear_rules.front().provenance.cut_topology_revision,
              curved_rules.front().provenance.cut_topology_revision);
    EXPECT_NE(curved_rules.front().provenance.cut_topology_revision,
              restored_rules.front().provenance.cut_topology_revision);
}

TEST(LevelSetInterfaceLifecycle, HighOrderSubcellTriangleVertexAndEdgeTouchesAreDegenerate)
{
    const auto vertex_touch =
        buildSingleTriangleHighOrderSubcellCut(
            [](const std::array<FE::Real, 3>& x) {
                return x[0] + x[1];
            },
            /*interface_marker=*/1891);
    ASSERT_TRUE(vertex_touch.success) << vertex_touch.diagnostic;
    EXPECT_EQ(vertex_touch.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(vertex_touch.implicit_cut_fallback_cell_count, 0u);
    EXPECT_EQ(vertex_touch.summary.active_fragment_count, 0u);
    EXPECT_NEAR(vertex_touch.summary.negative_volume_measure, 0.0, 1.0e-12);
    EXPECT_NEAR(vertex_touch.summary.positive_volume_measure, 0.5, 1.0e-12);
    EXPECT_NE(vertex_touch.diagnostic.find("status=Degenerate"),
              std::string::npos);
    EXPECT_NE(vertex_touch.diagnostic.find("fallback_used=false"),
              std::string::npos);

    const auto edge_touch =
        buildSingleTriangleHighOrderSubcellCut(
            [](const std::array<FE::Real, 3>& x) {
                return x[1];
            },
            /*interface_marker=*/1892);
    ASSERT_TRUE(edge_touch.success) << edge_touch.diagnostic;
    EXPECT_EQ(edge_touch.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(edge_touch.implicit_cut_fallback_cell_count, 0u);
    EXPECT_EQ(edge_touch.summary.active_fragment_count, 0u);
    EXPECT_NEAR(edge_touch.summary.negative_volume_measure, 0.0, 1.0e-12);
    EXPECT_NEAR(edge_touch.summary.positive_volume_measure, 0.5, 1.0e-12);
    EXPECT_NE(edge_touch.diagnostic.find("status=Degenerate"),
              std::string::npos);
    EXPECT_NE(edge_touch.diagnostic.find("fallback_used=false"),
              std::string::npos);
}

TEST(LevelSetInterfaceLifecycle, SubdivisionRetainsTheWholeParentPhaseAboveThePruningThreshold)
{
    using Context = FE::assembly::CutIntegrationContext;
    using Side = FE::geometry::CutIntegrationSide;
    constexpr int marker = 917;
    const auto threshold = Context::minGeneratedCutVolumeFraction();
    const auto boundary = -1.0 + 4.0 * threshold;
    const auto field = [boundary](const std::array<FE::Real, 3>& x) {
        return x[0] - boundary;
    };
    const auto cut = buildSingleQuadSayeCut(
        field, 0, 2, 2, marker, level_set::ImplicitCutFallbackPolicy::Fail, true);
    ASSERT_TRUE(cut.success) << cut.diagnostic;

    // The narrow phase on [-1,1]^2 occupies twice the pruning threshold
    // overall, but each individual quadrature region falls below it.
    std::size_t leaves = 0;
    for (const auto& region : cut.domain.volumeRegions()) {
        if (region.side == Side::Negative) {
            EXPECT_LT(region.volume_fraction, threshold);
            ++leaves;
        }
    }
    ASSERT_GT(leaves, 2u);
    const FE::Real expected_area = 2.0 * (1.0 + boundary);
    EXPECT_NEAR(cut.summary.negative_volume_measure, expected_area, 2.0e-12);

    FE::interfaces::LevelSetGeometryScalarEvaluator scalar;
    scalar.value = [field](FE::GlobalIndex, const auto& x, const auto&) {
        return field(x);
    };
    scalar.reference_gradient = [](FE::GlobalIndex, const auto&, const auto&) {
        return std::array<FE::Real, 3>{1.0, 0.0, 0.0};
    };
    FE::interfaces::LevelSetGeometrySnapshotPolicy policy;
    policy.minimum_retained_volume_fraction = threshold;
    policy.require_complete_exterior_boundary_partition = false;
    policy.interface_retention_side = Side::Negative;
    const SingleQuadMeshAccess mesh(FE::ElementType::Quad9);
    const auto snapshot = FE::interfaces::buildLevelSetGeometrySnapshot(
        cut.domain, {}, {}, mesh, policy, scalar, "subdivided-strip");
    ASSERT_TRUE(snapshot);
    EXPECT_EQ(snapshot->ledger().pruned_rule_count, 0u);
    EXPECT_NEAR(snapshot->ledger().retained_negative_physical_volume, expected_area, 2.0e-12);

    for (bool import_snapshot : {false, true}) {
        SCOPED_TRACE(import_snapshot);
        Context context;
        if (import_snapshot) {
            context.addLevelSetGeometrySnapshot(snapshot, Side::Negative);
        } else {
            context.addGeneratedInterfaceDomain(cut.domain, Side::Negative);
        }
        EXPECT_EQ(context.generatedPrunedVolumeRuleCount(), 0u);
        EXPECT_EQ(context.volumeRules().size(), leaves);
        FE::Real area = 0;
        for (const auto& rule : context.volumeRules()) {
            area += rule.measure;
        }
        EXPECT_NEAR(area, expected_area, 2.0e-12);
        EXPECT_FALSE(context.interfaceRulesForMarker(marker).empty());
    }
}

TEST(LevelSetInterfaceLifecycle, CurvedQualifiedPhaseVolumeAgreesWithFluxAndExactMoments)
{
    using Side = FE::geometry::CutIntegrationSide;
    constexpr int marker = 923;
    // x = (1 + y^2)/4. The exterior left face carries zero flux for
    // F=(x+1,0); the remaining two exterior faces have zero x-normal.
    const auto field = [](const std::array<FE::Real, 3>& p) {
        return p[0] - (1.0 + p[1] * p[1]) / 4.0;
    };
    const auto cut = buildSingleQuadSayeCut(
        field, 0, 2, 2, marker, level_set::ImplicitCutFallbackPolicy::Fail, true);
    ASSERT_TRUE(cut.success) << cut.diagnostic;
    FE::Real flux = 0;
    for (const auto& fragment : cut.domain.fragments()) {
        for (const auto& q : fragment.quadrature_points) {
            flux += (1.0 + q.parent_coordinate[0]) * q.normal[0] * q.weight;
        }
    }
    FE::Real x_moment = 0;
    FE::Real y2_moment = 0;
    for (const auto& rule : cut.domain.volumeQuadratureRules()) {
        if (rule.side == Side::Negative) {
            for (const auto& q : rule.points) {
                x_moment += q.weight * q.parent_coordinate[0];
                y2_moment += q.weight * q.parent_coordinate[1] * q.parent_coordinate[1];
            }
        }
    }
    EXPECT_NEAR(flux, 8.0 / 3.0, 1.0e-10);
    EXPECT_NEAR(cut.summary.negative_volume_measure, flux, 1.0e-10);
    EXPECT_NEAR(cut.summary.positive_volume_measure, 4.0 / 3.0, 1.0e-10);
    EXPECT_NEAR(x_moment, -53.0 / 60.0, 1.0e-10);
    EXPECT_NEAR(y2_moment, 14.0 / 15.0, 1.0e-10);

    FE::interfaces::LevelSetGeometryScalarEvaluator scalar;
    scalar.value = [field](FE::GlobalIndex, const auto& x, const auto&) { return field(x); };
    scalar.reference_gradient = [](FE::GlobalIndex, const auto& x, const auto&) {
        return std::array<FE::Real, 3>{1.0, -x[1] / 2.0, 0.0};
    };
    FE::interfaces::LevelSetGeometrySnapshotPolicy policy;
    policy.require_complete_exterior_boundary_partition = false;
    const SingleQuadMeshAccess mesh(FE::ElementType::Quad9);
    const auto snapshot = FE::interfaces::buildLevelSetGeometrySnapshot(
        cut.domain, {}, {}, mesh, policy, scalar, "curved-strip");
    ASSERT_TRUE(snapshot);
    EXPECT_NEAR(snapshot->ledger().retained_negative_physical_volume, 8.0 / 3.0, 1.0e-10);
    // Preserve the measure and both phase signs while perturbing a first
    // moment. The snapshot must check the independent boundary certificate.
    FE::interfaces::LevelSetInterfaceDomain altered(cut.domain.request());
    for (const auto& fragment : cut.domain.fragments()) {
        altered.addFragment(fragment);
    }
    bool changed = false;
    for (auto region : cut.domain.volumeRegions()) {
        if (!changed && !region.boundary_moments.empty()) {
            auto& points = region.quadrature_points.mutate();
            ASSERT_GE(points.size(), 2u);
            const auto delta = 0.25 * std::min(points[0].weight, points[1].weight);
            points[0].weight += delta;
            points[1].weight -= delta;
            changed = true;
        }
        altered.addVolumeRegion(std::move(region));
    }
    ASSERT_TRUE(changed);
    try {
        (void)FE::interfaces::buildLevelSetGeometrySnapshot(
            altered, {}, {}, mesh, policy, scalar, "altered-curved-strip");
        FAIL() << "perturbed volume weights passed their moment certificate";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string_view(error.what()).find("polynomial-moment certificate"),
                  std::string_view::npos);
    }

}

TEST(LevelSetInterfaceLifecycle, ClosedQualifiedCurveRetainsItsAreaAndCentroidUnderPhaseReversal)
{
    using Side = FE::geometry::CutIntegrationSide;
    constexpr FE::Real x_center = 0.07, y_center = -0.11, radius = 0.4;
    const FE::Real expected_area = std::acos(-1.0) * radius * radius;
    for (const FE::Real sign : {-1.0, 1.0}) {
        SCOPED_TRACE(sign);
        const auto cut = buildSingleQuadSayeCut(
            [=](const std::array<FE::Real, 3>& p) {
                const auto dx = p[0] - x_center, dy = p[1] - y_center;
                return sign * (dx * dx + dy * dy - radius * radius);
            }, 1, 2, 2, 924, level_set::ImplicitCutFallbackPolicy::Fail, true);
        ASSERT_TRUE(cut.success) << cut.diagnostic;
        const auto side = sign > 0 ? Side::Negative : Side::Positive;
        FE::Real area = 0, first_x = 0, first_y = 0;
        for (const auto& rule : cut.domain.volumeQuadratureRules()) {
            if (rule.side != side) {
                continue;
            }
            for (const auto& q : rule.points) {
                area += q.weight;
                first_x += q.parent_coordinate[0] * q.weight;
                first_y += q.parent_coordinate[1] * q.weight;
            }
        }
        EXPECT_NEAR(area, expected_area, 2.0e-10);
        EXPECT_NEAR(first_x, x_center * expected_area, 2.0e-10);
        EXPECT_NEAR(first_y, y_center * expected_area, 2.0e-10);
    }
}

TEST(LevelSetInterfaceLifecycle, CurvedTetrahedronVolumeRulesIntegrateTheCubicPhysicalJacobian)
{
    // X_i=xi_i+xi_i^2/2 on the reference tetrahedron.
    const auto mesh = std::make_shared<SingleTetra10GeometryMeshAccess>(0.5);
    FE::systems::FESystem system(mesh);
    const auto phi = system.addField({
        .name = "phi", .space = FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, 2, 1), .components = 1});
    system.setup({}, makeSingleTetraSetupInputs());
    // Integral over r+s+t<c of r^p(1+r)(1+s)(1+t). Each generated
    // weight must integrate the physical metric, also when testing r or r^2.
    const auto moment = [](FE::Real c, int p) {
        FE::Real result = 0;
        for (int i = 0; i <= 1; ++i) {
            for (int j = 0; j <= 1; ++j) {
                for (int k = 0; k <= 1; ++k) {
                    const int degree = p + i + j + k + 3;
                    result += std::tgamma(p + i + 1) * std::pow(c, degree) / std::tgamma(degree + 1);
                }
            }
        }
        return result;
    };
    for (const FE::Real cut_position : {0.75, 1.25}) {
        SCOPED_TRACE(cut_position);
        std::vector<FE::Real> solution(static_cast<std::size_t>(system.dofHandler().getNumDofs()));
        const auto cell_dofs = system.fieldDofHandler(phi).getCellDofs(0);
        ASSERT_EQ(cell_dofs.size(), 10u);
        for (std::size_t i = 0; i < cell_dofs.size(); ++i) {
            const auto xi = FE::basis::ReferenceNodeLayout::get_node_coords(FE::ElementType::Tetra10, i);
            solution.at(static_cast<std::size_t>(cell_dofs[i])) = xi[0] + xi[1] + xi[2] - cut_position;
        }
        level_set::LevelSetGeneratedInterfaceOptions options;
        options.level_set_field_name = "phi";
        options.requested_interface_marker = 925;
        options.geometry_mode = level_set::GeneratedInterfaceGeometryMode::LinearCorner;
        options.allow_corner_linearized_geometry = true;
        options.volume_quadrature_order = 2;
        options.interface_quadrature_order = 2;
        level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
        const auto generated = lifecycle.build(system, options, solution);
        ASSERT_TRUE(generated.success) << generated.diagnostic;

        std::array<FE::Real, 3> negative{}, positive{};
        for (const auto& rule : generated.domain.volumeQuadratureRules()) {
            const auto mapped = FE::geometry::mapCutQuadratureRuleToPhysical(*mesh, rule);
            auto& integral = rule.side == FE::geometry::CutIntegrationSide::Negative ? negative : positive;
            for (const auto& q : mapped.points) {
                for (int p = 0; p <= 2; ++p) {
                    integral[p] += q.physical_weight * std::pow(q.reference_point[0], p);
                }
            }
        }
        for (int p = 0; p <= 2; ++p) {
            EXPECT_NEAR(negative[p], moment(std::min(cut_position, 1.0), p), 2.0e-13);
            EXPECT_NEAR(positive[p], moment(1.0, p) - moment(std::min(cut_position, 1.0), p), 2.0e-13);
        }
    }
}

TEST(LevelSetInterfaceLifecycle, UnsampledQuadraticSimplexIslandsAreNotPublishedAsFullCells)
{
    const FE::Real pi = std::acos(-1.0);
    const auto disk = [pi](const std::array<FE::Real, 3>& x) {
        const auto dx = x[0] - 0.21, dy = x[1] - 0.18;
        return dx * dx + dy * dy - 0.0504 / pi;
    };
    const auto ball = [](const std::array<FE::Real, 3>& x) {
        const auto dx = x[0] - 0.20, dy = x[1] - 0.18, dz = x[2] - 0.14;
        return dx * dx + dy * dy + dz * dz - 0.09 * 0.09;
    };
    // The vertices, edge midpoints, face centres and cell barycentres all
    // see the positive phase of these enclosed quadratic components.
    const auto triangle = buildSingleTriangleHighOrderSubcellCut(disk, 926, 5, 2, 2);
    ASSERT_TRUE(triangle.success) << triangle.diagnostic;
    EXPECT_GT(triangle.summary.active_fragment_count, 0u);
    EXPECT_NEAR(triangle.summary.negative_volume_measure, 0.0504, 1.6e-3);
    EXPECT_NEAR(triangle.summary.positive_volume_measure, 0.5 - 0.0504, 1.6e-3);

    const auto tetrahedron = buildSingleTetraHighOrderSubcellCut(ball, 927, 6, 1, 2);
    ASSERT_TRUE(tetrahedron.success) << tetrahedron.diagnostic;
    EXPECT_GT(tetrahedron.summary.active_fragment_count, 0u);
    const auto exact_volume = 4.0 * pi * std::pow(0.09, 3) / 3.0;
    EXPECT_NEAR(tetrahedron.summary.negative_volume_measure, exact_volume, 7.0e-4);
    RecordProperty("enclosed_disk_area", ::testing::PrintToString(triangle.summary.negative_volume_measure));
    RecordProperty("enclosed_ball_volume", ::testing::PrintToString(tetrahedron.summary.negative_volume_measure));

    const auto positive = buildSingleTriangleHighOrderSubcellCut(
        [](const auto& p) {
            const auto dx = p[0] - 0.2137, dy = p[1] - 0.1831;
            return dx * dx + dy * dy + 1.0e-6;
        }, 929, 0, 1, 2);
    ASSERT_TRUE(positive.success);
    EXPECT_DOUBLE_EQ(positive.summary.negative_volume_measure, 0);
    EXPECT_EQ(positive.summary.active_fragment_count, 0u);

}

TEST(LevelSetInterfaceLifecycle, BackendIndependentValidationFixturesCheckRuleInvariants)
{
    const auto saye_circle =
        buildSingleQuadCircleCut(FE::ElementType::Quad9,
                                 /*level_set_order=*/2,
                                 /*subdivision_depth=*/6,
                                 /*interface_order=*/1,
                                 /*volume_order=*/2,
                                 /*interface_marker=*/1893);
    ASSERT_TRUE(saye_circle.success) << saye_circle.diagnostic;
    expectSingleParentVolumeRulesPartitionMeasure(saye_circle.domain, 1.0e-10);
    expectGeneratedCutRulesAreFinite(saye_circle.domain);

    const auto subcell_circle =
        buildSingleTriangleHighOrderSubcellCut(
            [](const std::array<FE::Real, 3>& x) {
                constexpr FE::Real radius = 0.5;
                return x[0] * x[0] + x[1] * x[1] - radius * radius;
            },
            /*interface_marker=*/1894);
    ASSERT_TRUE(subcell_circle.success) << subcell_circle.diagnostic;
    expectSingleParentVolumeRulesPartitionMeasure(subcell_circle.domain, 1.0e-10);
    expectGeneratedCutRulesAreFinite(subcell_circle.domain);
}

TEST(LevelSetInterfaceLifecycle,
     CurvedInterfaceMomentsUseIndependentBackendReferenceRules)
{
    constexpr FE::Real radius = 0.5;
    constexpr int interface_marker = 2191;
    const auto make_result = [&]() {
        return buildSingleQuadCircleCut(FE::ElementType::Quad9,
                                        /*level_set_order=*/2,
                                        /*subdivision_depth=*/6,
                                        /*interface_order=*/2,
                                        /*volume_order=*/2,
                                        interface_marker,
                                        radius);
    };
    const auto make_scalar = []() {
        FE::interfaces::LevelSetGeometryScalarEvaluator scalar;
        scalar.value = [](FE::GlobalIndex,
                          const std::array<FE::Real, 3>& xi,
                          const FE::geometry::CutQuadratureProvenance&) {
            return xi[0] * xi[0] + xi[1] * xi[1] - radius * radius;
        };
        scalar.reference_gradient =
            [](FE::GlobalIndex,
               const std::array<FE::Real, 3>& xi,
               const FE::geometry::CutQuadratureProvenance&) {
                return std::array<FE::Real, 3>{{
                    FE::Real{2.0} * xi[0],
                    FE::Real{2.0} * xi[1],
                    FE::Real{0.0},
                }};
            };
        return scalar;
    };
    FE::interfaces::LevelSetGeometrySnapshotPolicy policy;
    policy.require_complete_exterior_boundary_partition = false;
    const SingleQuadMeshAccess mesh(FE::ElementType::Quad9);
    const auto complete_interface_domain = [](
        const FE::interfaces::LevelSetInterfaceDomain& source) {
        FE::interfaces::LevelSetInterfaceDomain domain(source.request());
        for (const auto& fragment : source.fragments()) {
            domain.addFragment(fragment);
        }
        for (const auto& region : source.volumeRegions()) {
            domain.addVolumeRegion(region);
        }
        return domain;
    };

    auto result = make_result();
    ASSERT_TRUE(result.success) << result.diagnostic;
    const auto complete_snapshot =
        FE::interfaces::buildLevelSetGeometrySnapshot(
            result.domain,
            {},
            {},
            mesh,
            policy,
            make_scalar(),
            "curved-complete-reference-rule");
    ASSERT_NE(complete_snapshot, nullptr);
    EXPECT_GT(complete_snapshot->ledger().represented_phase_point_count, 0u);
    EXPECT_GT(
        complete_snapshot->ledger().represented_phase_disagreement_count,
        0u);
    EXPECT_GT(
        complete_snapshot->ledger().maximum_represented_phase_disagreement,
        0.0);

    auto interface_domain = complete_interface_domain(result.domain);
    const auto snapshot =
        FE::interfaces::buildLevelSetGeometrySnapshot(
            std::move(interface_domain),
            {},
            {},
            mesh,
            policy,
            make_scalar(),
            "curved-interface-reference-rule");
    ASSERT_NE(snapshot, nullptr);
    EXPECT_GT(snapshot->ledger().backend_reference_moment_certificate_count,
              0u);
    EXPECT_EQ(snapshot->ledger().stored_generated_moment_certificate_count,
              0u);
    std::size_t curved_interface_rule_count = 0u;
    for (const auto& record : snapshot->rules()) {
        if (record.role !=
            FE::interfaces::LevelSetGeometryRuleRole::Interface) {
            continue;
        }
        ++curved_interface_rule_count;
        EXPECT_TRUE(record.reference_rule.curved_geometry);
        EXPECT_EQ(
            record.moment_certificate.source,
            FE::interfaces::LevelSetGeometryMomentCertificateSource::
                BackendReferenceQuadrature);
    }
    EXPECT_GT(curved_interface_rule_count, 0u);
    EXPECT_EQ(snapshot->ledger().backend_reference_moment_certificate_count,
              curved_interface_rule_count);

    auto defect_result = make_result();
    ASSERT_TRUE(defect_result.success) << defect_result.diagnostic;
    FE::interfaces::LevelSetInterfaceDomain defect(
        defect_result.domain.request());
    bool changed = false;
    for (auto fragment : defect_result.domain.fragments()) {
        if (!changed && fragment.active() &&
            fragment.kind ==
                FE::interfaces::CutInterfaceFragmentKind::CurvedPatch &&
            fragment.quadrature_points.size() >= 2u) {
            const FE::Real shift =
                FE::Real{0.05} *
                std::min(fragment.quadrature_points[0].weight,
                         fragment.quadrature_points[1].weight);
            fragment.quadrature_points[0].weight += shift;
            fragment.quadrature_points[1].weight -= shift;
            changed = true;
        }
        defect.addFragment(std::move(fragment));
    }
    for (auto region : defect_result.domain.volumeRegions()) {
        defect.addVolumeRegion(std::move(region));
    }
    ASSERT_TRUE(changed);
    EXPECT_THROW(
        (void)FE::interfaces::buildLevelSetGeometrySnapshot(
            std::move(defect),
            {},
            {},
            mesh,
            policy,
            make_scalar(),
            "curved-interface-reference-rule-defect"),
        std::invalid_argument);

    const auto duplicate_result = make_result();
    ASSERT_TRUE(duplicate_result.success) << duplicate_result.diagnostic;
    FE::interfaces::LevelSetInterfaceDomain duplicate(
        duplicate_result.domain.request());
    std::uint64_t first_active_stable_id = 0u;
    bool duplicated = false;
    for (auto fragment : duplicate_result.domain.fragments()) {
        if (fragment.active() && first_active_stable_id == 0u) {
            first_active_stable_id = fragment.stable_id;
        } else if (fragment.active() && !duplicated) {
            fragment.stable_id = first_active_stable_id;
            duplicated = true;
        }
        duplicate.addFragment(std::move(fragment));
    }
    for (auto region : duplicate_result.domain.volumeRegions()) {
        duplicate.addVolumeRegion(std::move(region));
    }
    ASSERT_TRUE(duplicated);
    EXPECT_THROW(
        (void)FE::interfaces::buildLevelSetGeometrySnapshot(
            std::move(duplicate),
            {},
            {},
            mesh,
            policy,
            make_scalar(),
            "curved-interface-duplicate-source"),
        std::invalid_argument);
}

TEST(LevelSetInterfaceLifecycle, GeneratedOrderSummariesMatchRuleProvenance)
{
    const auto result =
        buildSingleQuadCircleCut(FE::ElementType::Quad9,
                                 /*level_set_order=*/2,
                                 /*subdivision_depth=*/6,
                                 /*interface_order=*/3,
                                 /*volume_order=*/5,
                                 /*interface_marker=*/1895);

    ASSERT_TRUE(result.success) << result.diagnostic;
    const auto interface_rules = result.domain.interfaceQuadratureRules();
    const auto volume_rules = result.domain.volumeQuadratureRules();
    ASSERT_FALSE(interface_rules.empty());
    ASSERT_FALSE(volume_rules.empty());

    int min_interface_order = std::numeric_limits<int>::max();
    for (const auto& rule : interface_rules) {
        min_interface_order =
            std::min(min_interface_order,
                     rule.provenance.achieved_quadrature_order);
        EXPECT_LE(rule.provenance.achieved_quadrature_order,
                  rule.provenance.requested_quadrature_order);
    }

    int min_volume_order = std::numeric_limits<int>::max();
    for (const auto& rule : volume_rules) {
        min_volume_order =
            std::min(min_volume_order,
                     rule.provenance.achieved_quadrature_order);
        EXPECT_LE(rule.provenance.achieved_quadrature_order,
                  rule.provenance.requested_quadrature_order);
    }

    EXPECT_EQ(result.achieved_interface_quadrature_order, min_interface_order);
    EXPECT_EQ(result.achieved_volume_quadrature_order, min_volume_order);
    EXPECT_EQ(result.domain.request().achieved_interface_quadrature_order,
              min_interface_order);
    EXPECT_EQ(result.domain.request().achieved_volume_quadrature_order,
              min_volume_order);
}

TEST(LevelSetInterfaceLifecycle, HighOrderSubcellP1PlaneMatchesLinearTetraMeasures)
{
    constexpr int interface_marker = 89;
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex, x[0] - FE::Real{0.5});
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::HighOrderSubcell;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.interface_marker, interface_marker);
    EXPECT_EQ(result.corner_linearized_cell_count, 0u);
    EXPECT_EQ(result.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(result.achieved_interface_quadrature_order, 1);
    EXPECT_EQ(result.achieved_volume_quadrature_order, 2);
    EXPECT_NEAR(result.summary.negative_volume_measure,
                7.0 / 48.0,
                1.0e-12);
    EXPECT_NEAR(result.summary.positive_volume_measure,
                1.0 / 48.0,
                1.0e-12);
    EXPECT_NEAR(result.summary.measure, 0.125, 1.0e-12);
}

TEST(LevelSetInterfaceLifecycle, AffineCutsMatchLinearMeasuresForSupportedHighOrderCells)
{
    constexpr FE::Real cut = 0.37;
    constexpr FE::Real quad_negative = 2.0 * (1.0 + cut);
    constexpr FE::Real quad_positive = 2.0 * (1.0 - cut);
    constexpr FE::Real hex_negative = 4.0 * (1.0 + cut);
    constexpr FE::Real hex_positive = 4.0 * (1.0 - cut);
    constexpr FE::Real tri_negative = cut - 0.5 * cut * cut;
    constexpr FE::Real tri_positive = 0.5 - tri_negative;
    constexpr FE::Real tri_interface = 1.0 - cut;
    constexpr FE::Real tet_positive =
        (1.0 - cut) * (1.0 - cut) * (1.0 - cut) / 6.0;
    constexpr FE::Real tet_negative = 1.0 / 6.0 - tet_positive;
    constexpr FE::Real tet_interface = 0.5 * (1.0 - cut) * (1.0 - cut);

    struct Case {
        FE::ElementType element_type{FE::ElementType::Unknown};
        level_set::ImplicitCutQuadratureBackend backend{
            level_set::ImplicitCutQuadratureBackend::Auto};
        FE::Real negative_measure{0.0};
        FE::Real positive_measure{0.0};
        FE::Real interface_measure{0.0};
    };

    const std::array<Case, 10> cases{{
        {FE::ElementType::Quad4,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         quad_negative,
         quad_positive,
         2.0},
        {FE::ElementType::Quad8,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         quad_negative,
         quad_positive,
         2.0},
        {FE::ElementType::Quad9,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         quad_negative,
         quad_positive,
         2.0},
        {FE::ElementType::Hex8,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         hex_negative,
         hex_positive,
         4.0},
        {FE::ElementType::Hex20,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         hex_negative,
         hex_positive,
         4.0},
        {FE::ElementType::Hex27,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         hex_negative,
         hex_positive,
         4.0},
        {FE::ElementType::Triangle3,
         level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
         tri_negative,
         tri_positive,
         tri_interface},
        {FE::ElementType::Triangle6,
         level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
         tri_negative,
         tri_positive,
         tri_interface},
        {FE::ElementType::Tetra4,
         level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
         tet_negative,
         tet_positive,
         tet_interface},
        {FE::ElementType::Tetra10,
         level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
         tet_negative,
         tet_positive,
         tet_interface},
    }};

    int interface_marker = 2100;
    for (const auto& entry : cases) {
        SCOPED_TRACE(static_cast<int>(entry.element_type));
        level_set::LevelSetGeneratedInterfaceResult result{};
        try {
            result =
                entry.backend == level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle
                    ? buildSayeAffineHyperrectangleCut(entry.element_type,
                                                       interface_marker++,
                                                       cut)
                    : buildHighOrderSubcellAffineSimplexCut(entry.element_type,
                                                            interface_marker++,
                                                            cut);
        } catch (const std::exception& ex) {
            FAIL() << "element_type=" << static_cast<int>(entry.element_type)
                   << " threw: " << ex.what();
        }
        SCOPED_TRACE(result.diagnostic);
        ASSERT_TRUE(result.success) << result.diagnostic;
        EXPECT_EQ(result.corner_linearized_cell_count, 0u);
        EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u)
            << result.diagnostic;
        EXPECT_EQ(result.implicit_cut_quadrature_backend, entry.backend);
        EXPECT_NEAR(result.summary.negative_volume_measure,
                    entry.negative_measure,
                    1.0e-12);
        EXPECT_NEAR(result.summary.positive_volume_measure,
                    entry.positive_measure,
                    1.0e-12);
        EXPECT_NEAR(result.summary.measure, entry.interface_measure, 1.0e-12);
        expectSingleParentVolumeRulesPartitionMeasure(result.domain, 1.0e-12);
        expectGeneratedCutRulesAreFinite(result.domain);
    }
}

TEST(LevelSetInterfaceLifecycle, AffinePlaneCutsStayPlanarOnHighOrderPhysicalCells)
{
    constexpr FE::Real cut = 0.37;
    constexpr FE::Real hex_negative = 4.0 * (1.0 + cut);
    constexpr FE::Real hex_positive = 4.0 * (1.0 - cut);
    constexpr FE::Real tet_positive =
        (1.0 - cut) * (1.0 - cut) * (1.0 - cut) / 6.0;
    constexpr FE::Real tet_negative = 1.0 / 6.0 - tet_positive;

    struct Case {
        FE::ElementType element_type{FE::ElementType::Unknown};
        level_set::ImplicitCutQuadratureBackend backend{
            level_set::ImplicitCutQuadratureBackend::Auto};
        FE::Real negative_measure{0.0};
        FE::Real positive_measure{0.0};
        FE::Real interface_measure{0.0};
    };

    const std::array<Case, 3> cases{{
        {FE::ElementType::Quad9,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         2.0 * (1.0 + cut),
         2.0 * (1.0 - cut),
         2.0},
        {FE::ElementType::Hex27,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         hex_negative,
         hex_positive,
         4.0},
        {FE::ElementType::Tetra10,
         level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
         tet_negative,
         tet_positive,
         0.5 * (1.0 - cut) * (1.0 - cut)},
    }};

    int interface_marker = 2120;
    for (const auto& entry : cases) {
        SCOPED_TRACE(static_cast<int>(entry.element_type));
        const auto result =
            entry.backend == level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle
                ? buildSayeAffineHyperrectangleCut(entry.element_type,
                                                   interface_marker++,
                                                   cut)
                : buildHighOrderSubcellAffineSimplexCut(entry.element_type,
                                                        interface_marker++,
                                                        cut);
        ASSERT_TRUE(result.success) << result.diagnostic;
        EXPECT_EQ(result.implicit_cut_quadrature_backend, entry.backend);
        EXPECT_EQ(result.corner_linearized_cell_count, 0u);
        EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u);
        EXPECT_NEAR(result.summary.negative_volume_measure,
                    entry.negative_measure,
                    1.0e-12);
        EXPECT_NEAR(result.summary.positive_volume_measure,
                    entry.positive_measure,
                    1.0e-12);
        EXPECT_NEAR(result.summary.measure, entry.interface_measure, 1.0e-12);

        const auto interface_rules = result.domain.interfaceQuadratureRules();
        ASSERT_FALSE(interface_rules.empty());
        for (const auto& rule : interface_rules) {
            EXPECT_EQ(rule.provenance.implicit_quadrature_backend,
                      entry.backend == level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle
                          ? "SayeHyperrectangle"
                          : "HighOrderSubcell");
            for (const auto& point : rule.points) {
                EXPECT_NEAR(point.point[0], cut, 1.0e-12);
                EXPECT_LE(point.level_set_residual, 1.0e-12);
                EXPECT_GT(point.weight, 0.0);
            }
        }
    }
}

TEST(LevelSetInterfaceLifecycle, Affine2DCutRulesIntegratePolynomialMomentsToAdvertisedOrder)
{
    constexpr FE::Real cut = 0.37;

    const auto x5 = [](const std::array<FE::Real, 3>& x) {
        return std::pow(x[0], 5);
    };
    const auto shifted_y5 = [](const std::array<FE::Real, 3>& x) {
        return std::pow(x[1] + FE::Real{0.25}, 5);
    };
    const auto saye_quad =
        buildSayeAffineHyperrectangleCut(FE::ElementType::Quad9,
                                         /*interface_marker=*/2130,
                                         cut,
                                         /*subdivision_depth=*/3,
                                         /*interface_order=*/5,
                                         /*volume_order=*/5);
    ASSERT_TRUE(saye_quad.success) << saye_quad.diagnostic;
    EXPECT_EQ(saye_quad.achieved_interface_quadrature_order, 5);
    EXPECT_EQ(saye_quad.achieved_volume_quadrature_order, 5);
    EXPECT_NEAR(integrateVolumeMoment(saye_quad.domain,
                                      FE::geometry::CutIntegrationSide::Negative,
                                      x5),
                (std::pow(cut, 6) - 1.0) / 3.0,
                1.0e-12);
    EXPECT_NEAR(integrateVolumeMoment(saye_quad.domain,
                                      FE::geometry::CutIntegrationSide::Positive,
                                      x5),
                (1.0 - std::pow(cut, 6)) / 3.0,
                1.0e-12);
    EXPECT_NEAR(integrateInterfaceMoment(saye_quad.domain, shifted_y5),
                (std::pow(1.25, 6) - std::pow(-0.75, 6)) / 6.0,
                1.0e-12);

    const auto subcell_triangle =
        buildHighOrderSubcellAffineSimplexCut(FE::ElementType::Triangle6,
                                              /*interface_marker=*/2131,
                                              cut,
                                              /*subdivision_depth=*/3,
                                              /*interface_order=*/5,
                                              /*volume_order=*/5);
    ASSERT_TRUE(subcell_triangle.success) << subcell_triangle.diagnostic;
    EXPECT_EQ(subcell_triangle.achieved_interface_quadrature_order, 5);
    EXPECT_EQ(subcell_triangle.achieved_volume_quadrature_order, 5);
    const FE::Real triangle_negative_x5 =
        std::pow(cut, 6) / 6.0 - std::pow(cut, 7) / 7.0;
    EXPECT_NEAR(integrateVolumeMoment(subcell_triangle.domain,
                                      FE::geometry::CutIntegrationSide::Negative,
                                      x5),
                triangle_negative_x5,
                1.0e-12);
    EXPECT_NEAR(integrateVolumeMoment(subcell_triangle.domain,
                                      FE::geometry::CutIntegrationSide::Positive,
                                      x5),
                1.0 / 42.0 - triangle_negative_x5,
                1.0e-12);
    EXPECT_NEAR(integrateInterfaceMoment(subcell_triangle.domain, shifted_y5),
                (std::pow(1.0 - cut + 0.25, 6) - std::pow(0.25, 6)) / 6.0,
                1.0e-11);
}

TEST(LevelSetInterfaceLifecycle, Affine3DCutRulesIntegratePolynomialMomentsToAdvertisedOrder)
{
    constexpr FE::Real cut = 0.37;
    constexpr FE::Real shift = 0.25;

    const auto x2 = [](const std::array<FE::Real, 3>& x) {
        return x[0] * x[0];
    };
    const auto shifted_y = [](const std::array<FE::Real, 3>& x) {
        return x[1] + shift;
    };
    const auto shifted_y2 = [](const std::array<FE::Real, 3>& x) {
        return (x[1] + shift) * (x[1] + shift);
    };

    const auto saye_hex =
        buildSayeAffineHyperrectangleCut(FE::ElementType::Hex27,
                                         /*interface_marker=*/2132,
                                         cut,
                                         /*subdivision_depth=*/3,
                                         /*interface_order=*/1,
                                         /*volume_order=*/2);
    ASSERT_TRUE(saye_hex.success) << saye_hex.diagnostic;
    EXPECT_EQ(saye_hex.achieved_interface_quadrature_order, 1);
    EXPECT_EQ(saye_hex.achieved_volume_quadrature_order, 2);
    EXPECT_NEAR(integrateVolumeMoment(saye_hex.domain,
                                      FE::geometry::CutIntegrationSide::Negative,
                                      x2),
                4.0 * (std::pow(cut, 3) + 1.0) / 3.0,
                1.0e-12);
    EXPECT_NEAR(integrateVolumeMoment(saye_hex.domain,
                                      FE::geometry::CutIntegrationSide::Positive,
                                      x2),
                4.0 * (1.0 - std::pow(cut, 3)) / 3.0,
                1.0e-12);
    EXPECT_NEAR(integrateInterfaceMoment(saye_hex.domain, shifted_y),
                1.0,
                1.0e-12);

    const auto subcell_tetra =
        buildHighOrderSubcellAffineSimplexCut(FE::ElementType::Tetra10,
                                              /*interface_marker=*/2133,
                                              cut,
                                              /*subdivision_depth=*/3,
                                              /*interface_order=*/2,
                                              /*volume_order=*/2);
    ASSERT_TRUE(subcell_tetra.success) << subcell_tetra.diagnostic;
    EXPECT_EQ(subcell_tetra.achieved_interface_quadrature_order, 2);
    EXPECT_EQ(subcell_tetra.achieved_volume_quadrature_order, 2);
    const FE::Real tetra_negative_x2 =
        0.5 * (std::pow(cut, 3) / 3.0 -
               std::pow(cut, 4) / 2.0 +
               std::pow(cut, 5) / 5.0);
    EXPECT_NEAR(integrateVolumeMoment(subcell_tetra.domain,
                                      FE::geometry::CutIntegrationSide::Negative,
                                      x2),
                tetra_negative_x2,
                1.0e-12);
    EXPECT_NEAR(integrateVolumeMoment(subcell_tetra.domain,
                                      FE::geometry::CutIntegrationSide::Positive,
                                      x2),
                1.0 / 60.0 - tetra_negative_x2,
                1.0e-12);
    const FE::Real tetra_interface_edge = 1.0 - cut;
    const FE::Real tetra_interface_upper = tetra_interface_edge + shift;
    const FE::Real tetra_interface_y2 =
        tetra_interface_upper *
            (std::pow(tetra_interface_upper, 3) - std::pow(shift, 3)) / 3.0 -
        (std::pow(tetra_interface_upper, 4) - std::pow(shift, 4)) / 4.0;
    EXPECT_NEAR(integrateInterfaceMoment(subcell_tetra.domain, shifted_y2),
                tetra_interface_y2,
                2.0e-12);
}

TEST(LevelSetInterfaceLifecycle, PromotedAffineCutRulesUseConsistentNormalsAndSides)
{
    constexpr FE::Real cut = 0.37;
    struct Case {
        FE::ElementType element_type;
        level_set::ImplicitCutQuadratureBackend backend;
        int marker;
    };
    const std::array<Case, 10> cases{{
        {FE::ElementType::Triangle3,
         level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
         2140},
        {FE::ElementType::Triangle6,
         level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
         2141},
        {FE::ElementType::Quad4,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         2142},
        {FE::ElementType::Quad8,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         2143},
        {FE::ElementType::Quad9,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         2144},
        {FE::ElementType::Tetra4,
         level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
         2145},
        {FE::ElementType::Tetra10,
         level_set::ImplicitCutQuadratureBackend::HighOrderSubcell,
         2146},
        {FE::ElementType::Hex8,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         2147},
        {FE::ElementType::Hex20,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         2148},
        {FE::ElementType::Hex27,
         level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle,
         2149},
    }};

    for (const auto& test_case : cases) {
        SCOPED_TRACE(static_cast<int>(test_case.element_type));
        SCOPED_TRACE(static_cast<int>(test_case.backend));
        const auto result =
            test_case.backend ==
                    level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle
                ? buildSayeAffineHyperrectangleCut(
                      test_case.element_type,
                      test_case.marker,
                      cut,
                      /*subdivision_depth=*/3,
                      /*interface_order=*/1,
                      /*volume_order=*/2)
                : buildHighOrderSubcellAffineSimplexCut(
                      test_case.element_type,
                      test_case.marker,
                      cut,
                      /*subdivision_depth=*/3,
                      /*interface_order=*/1,
                      /*volume_order=*/2);
        ASSERT_TRUE(result.success) << result.diagnostic;
        EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u);
        expectAffineXCutNormalOrientationAndSideConvention(result.domain, cut);
    }
}

TEST(LevelSetInterfaceLifecycle, Affine2DCutRulesImprovePolynomialMomentsUnderQRefinement)
{
    constexpr FE::Real cut = 0.37;
    const auto x5 = [](const std::array<FE::Real, 3>& x) {
        return std::pow(x[0], 5);
    };
    const auto shifted_y5 = [](const std::array<FE::Real, 3>& x) {
        return std::pow(x[1] + FE::Real{0.25}, 5);
    };

    const FE::Real quad_exact_volume = (std::pow(cut, 6) - 1.0) / 3.0;
    const FE::Real quad_exact_interface =
        (std::pow(1.25, 6) - std::pow(-0.75, 6)) / 6.0;
    const auto quad_low =
        buildSayeAffineHyperrectangleCut(FE::ElementType::Quad9,
                                         /*interface_marker=*/2134,
                                         cut,
                                         /*subdivision_depth=*/3,
                                         /*interface_order=*/1,
                                         /*volume_order=*/1);
    const auto quad_high =
        buildSayeAffineHyperrectangleCut(FE::ElementType::Quad9,
                                         /*interface_marker=*/2135,
                                         cut,
                                         /*subdivision_depth=*/3,
                                         /*interface_order=*/5,
                                         /*volume_order=*/5);
    ASSERT_TRUE(quad_low.success) << quad_low.diagnostic;
    ASSERT_TRUE(quad_high.success) << quad_high.diagnostic;
    const FE::Real quad_low_volume_error =
        std::abs(integrateVolumeMoment(quad_low.domain,
                                       FE::geometry::CutIntegrationSide::Negative,
                                       x5) -
                 quad_exact_volume);
    const FE::Real quad_high_volume_error =
        std::abs(integrateVolumeMoment(quad_high.domain,
                                       FE::geometry::CutIntegrationSide::Negative,
                                       x5) -
                 quad_exact_volume);
    const FE::Real quad_low_interface_error =
        std::abs(integrateInterfaceMoment(quad_low.domain, shifted_y5) -
                 quad_exact_interface);
    const FE::Real quad_high_interface_error =
        std::abs(integrateInterfaceMoment(quad_high.domain, shifted_y5) -
                 quad_exact_interface);
    EXPECT_GT(quad_low_volume_error, 1.0e-4);
    EXPECT_GT(quad_low_interface_error, 1.0e-4);
    EXPECT_LT(quad_high_volume_error, 1.0e-11);
    EXPECT_LT(quad_high_interface_error, 1.0e-11);

    const FE::Real triangle_exact_volume =
        std::pow(cut, 6) / 6.0 - std::pow(cut, 7) / 7.0;
    const FE::Real triangle_exact_interface =
        (std::pow(1.0 - cut + 0.25, 6) - std::pow(0.25, 6)) / 6.0;
    const auto triangle_low =
        buildHighOrderSubcellAffineSimplexCut(FE::ElementType::Triangle6,
                                              /*interface_marker=*/2136,
                                              cut,
                                              /*subdivision_depth=*/3,
                                              /*interface_order=*/1,
                                              /*volume_order=*/1);
    const auto triangle_high =
        buildHighOrderSubcellAffineSimplexCut(FE::ElementType::Triangle6,
                                              /*interface_marker=*/2137,
                                              cut,
                                              /*subdivision_depth=*/3,
                                              /*interface_order=*/5,
                                              /*volume_order=*/5);
    ASSERT_TRUE(triangle_low.success) << triangle_low.diagnostic;
    ASSERT_TRUE(triangle_high.success) << triangle_high.diagnostic;
    const FE::Real triangle_low_volume_error =
        std::abs(integrateVolumeMoment(triangle_low.domain,
                                       FE::geometry::CutIntegrationSide::Negative,
                                       x5) -
                 triangle_exact_volume);
    const FE::Real triangle_high_volume_error =
        std::abs(integrateVolumeMoment(triangle_high.domain,
                                       FE::geometry::CutIntegrationSide::Negative,
                                       x5) -
                 triangle_exact_volume);
    const FE::Real triangle_low_interface_error =
        std::abs(integrateInterfaceMoment(triangle_low.domain, shifted_y5) -
                 triangle_exact_interface);
    const FE::Real triangle_high_interface_error =
        std::abs(integrateInterfaceMoment(triangle_high.domain, shifted_y5) -
                 triangle_exact_interface);
    EXPECT_GT(triangle_low_volume_error, 1.0e-7);
    EXPECT_GT(triangle_low_interface_error, 1.0e-4);
    EXPECT_LT(triangle_high_volume_error, 1.0e-11);
    EXPECT_LT(triangle_high_interface_error, 1.0e-10);
}

TEST(LevelSetInterfaceLifecycle, GeneratedRulesConserveParentMeasureAndUsePositiveWeights)
{
    constexpr FE::Real radius = 0.5;
    const auto circle2d = [](const std::array<FE::Real, 3>& x) {
        return x[0] * x[0] + x[1] * x[1] - radius * radius;
    };
    const auto sphere3d = [](const std::array<FE::Real, 3>& x) {
        return x[0] * x[0] + x[1] * x[1] + x[2] * x[2] -
               radius * radius;
    };

    const auto saye_quad =
        buildSingleQuadCircleCut(FE::ElementType::Quad9,
                                 /*level_set_order=*/2,
                                 /*subdivision_depth=*/6,
                                 /*interface_order=*/2,
                                 /*volume_order=*/2,
                                 /*interface_marker=*/2138);
    ASSERT_TRUE(saye_quad.success) << saye_quad.diagnostic;
    expectSingleParentVolumeRulesPartitionMeasure(saye_quad.domain, 1.0e-10);
    expectGeneratedCutRulesAreFinite(saye_quad.domain);

    const auto subcell_triangle =
        buildSingleTriangleHighOrderSubcellCut(circle2d,
                                               /*interface_marker=*/2139,
                                               /*subdivision_depth=*/6,
                                               /*interface_order=*/2,
                                               /*volume_order=*/2);
    ASSERT_TRUE(subcell_triangle.success) << subcell_triangle.diagnostic;
    expectSingleParentVolumeRulesPartitionMeasure(subcell_triangle.domain, 1.0e-10);
    expectGeneratedCutRulesAreFinite(subcell_triangle.domain);

    const auto saye_hex =
        buildSingleHexSayeCut(sphere3d,
                              /*subdivision_depth=*/4,
                              /*interface_order=*/2,
                              /*volume_order=*/2,
                              /*interface_marker=*/2140);
    ASSERT_TRUE(saye_hex.success) << saye_hex.diagnostic;
    expectSingleParentVolumeRulesPartitionMeasure(saye_hex.domain, 1.0e-10);
    expectGeneratedCutRulesAreFinite(saye_hex.domain);

    const auto subcell_tetra =
        buildSingleTetraHighOrderSubcellCut(sphere3d,
                                            /*interface_marker=*/2141,
                                            /*subdivision_depth=*/5,
                                            /*interface_order=*/2,
                                            /*volume_order=*/2);
    ASSERT_TRUE(subcell_tetra.success) << subcell_tetra.diagnostic;
    expectSingleParentVolumeRulesPartitionMeasure(subcell_tetra.domain, 1.0e-10);
    expectGeneratedCutRulesAreFinite(subcell_tetra.domain);
}

TEST(LevelSetInterfaceLifecycle, HighOrderSubcellP2SphereCapApproximatesVolumeAndArea)
{
    constexpr int interface_marker = 90;
    constexpr FE::Real radius = 0.5;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const auto mesh = std::make_shared<SingleTetra10GeometryMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 10u);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < 10u; ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            x[0] * x[0] + x[1] * x[1] + x[2] * x[2] - radius * radius;
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::HighOrderSubcell;
    options.implicit_cut_max_subdivision_depth = 5;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.corner_linearized_cell_count, 0u);
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u) << result.diagnostic;
    EXPECT_EQ(result.achieved_interface_quadrature_order, 2) << result.diagnostic;
    EXPECT_EQ(result.achieved_volume_quadrature_order, 2);
    EXPECT_NE(result.diagnostic.find("HighOrderSubcell"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("linearized_leaves="), std::string::npos);
    EXPECT_NE(result.diagnostic.find("curved_fragment_failures=0"),
              std::string::npos);
    EXPECT_NE(result.diagnostic.find("curved_edge_root_mismatches=0"),
              std::string::npos);
    EXPECT_NE(result.diagnostic.find("curved_boundary_degenerate="),
              std::string::npos);
    EXPECT_NE(result.diagnostic.find("fallback_used=false"),
              std::string::npos);
    EXPECT_NE(result.diagnostic.find("achieved_interface_order=2"),
              std::string::npos);
    EXPECT_GT(result.summary.active_fragment_count, 1u);
    EXPECT_NEAR(result.summary.negative_volume_measure,
                pi * radius * radius * radius / 6.0,
                5.0e-4);
    EXPECT_NEAR(result.summary.positive_volume_measure,
                1.0 / 6.0 - pi * radius * radius * radius / 6.0,
                5.0e-4);
    EXPECT_NEAR(result.summary.measure,
                pi * radius * radius / 2.0,
                1.5e-2) << result.diagnostic;

    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_FALSE(interface_rules.empty());
    EXPECT_EQ(interface_rules.front().provenance.implicit_quadrature_backend,
              "HighOrderSubcell");
    EXPECT_EQ(interface_rules.front().provenance.requested_quadrature_order, 2);
    EXPECT_EQ(interface_rules.front().provenance.achieved_quadrature_order, 2);
    EXPECT_TRUE(interface_rules.front().curved_geometry);
    EXPECT_EQ(interface_rules.front().policy.name,
              "root-polished-level-set-interface");
    expectInterfaceNormalsAlignWithGradient(
        result.domain,
        [](const std::array<FE::Real, 3>& x) {
            return std::array<FE::Real, 3>{
                2.0 * x[0], 2.0 * x[1], 2.0 * x[2]};
        },
        0.999999);

    std::size_t root_polished_active_fragment_count = 0u;
    std::size_t boundary_degenerate_fragment_count = 0u;
    for (const auto& fragment : result.domain.fragments()) {
        if (fragment.conditioning_diagnostic ==
            "boundary-only-curved-degenerate") {
            EXPECT_FALSE(fragment.active());
            EXPECT_TRUE(fragment.root_polished);
            EXPECT_EQ(fragment.kind,
                      FE::interfaces::CutInterfaceFragmentKind::CurvedPatch);
            EXPECT_EQ(fragment.measure, 0.0);
            ++boundary_degenerate_fragment_count;
            continue;
        }
        if (!fragment.active()) {
            continue;
        }
        EXPECT_TRUE(fragment.root_polished);
        EXPECT_EQ(fragment.kind,
                  FE::interfaces::CutInterfaceFragmentKind::CurvedPatch);
        EXPECT_EQ(fragment.conditioning_diagnostic, "ok");
        EXPECT_GE(fragment.root_finder_iterations, 0);
        EXPECT_LE(fragment.max_root_residual,
                  options.implicit_cut_root_tolerance * 10.0);
        EXPECT_GT(fragment.min_gradient_norm, 1.0e-12);
        EXPECT_EQ(fragment.moment_certificate_order, 2);
        EXPECT_GT(fragment.moment_certificate_points.size(),
                  fragment.quadrature_points.size());
        ++root_polished_active_fragment_count;
    }
    EXPECT_EQ(root_polished_active_fragment_count,
              result.summary.active_fragment_count);
    EXPECT_GT(boundary_degenerate_fragment_count, 0u);

    for (const auto& rule : interface_rules) {
        EXPECT_TRUE(rule.curved_geometry);
        EXPECT_EQ(rule.provenance.achieved_quadrature_order, 2);
        for (const auto& point : rule.points) {
            EXPECT_GT(point.weight, 0.0);
            EXPECT_GT(point.reference_measure_factor, 0.0);
            EXPECT_LE(point.level_set_residual,
                      options.implicit_cut_root_tolerance * 10.0);
            EXPECT_GT(point.gradient_norm, 1.0e-12);
        }
    }

    const auto volume_rules = result.domain.volumeQuadratureRules();
    ASSERT_FALSE(volume_rules.empty());
    EXPECT_EQ(volume_rules.front().provenance.implicit_quadrature_backend,
              "HighOrderSubcell");
    EXPECT_EQ(volume_rules.front().provenance.requested_quadrature_order, 2);
    EXPECT_EQ(volume_rules.front().provenance.achieved_quadrature_order, 2);
}

TEST(LevelSetInterfaceLifecycle, HighOrderSubcellTetraSphereCapErrorsDecreaseUnderHRefinement)
{
    constexpr FE::Real radius = 0.5;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const FE::Real expected_volume = pi * radius * radius * radius / 6.0;
    const FE::Real expected_area = pi * radius * radius / 2.0;
    const auto sphere = [](const std::array<FE::Real, 3>& x) {
        return x[0] * x[0] + x[1] * x[1] + x[2] * x[2] -
               radius * radius;
    };

    const auto coarse = buildSingleTetraHighOrderSubcellCut(
        sphere,
        /*interface_marker=*/1898,
        /*subdivision_depth=*/3,
        /*interface_order=*/2,
        /*volume_order=*/2);
    const auto fine = buildSingleTetraHighOrderSubcellCut(
        sphere,
        /*interface_marker=*/1899,
        /*subdivision_depth=*/5,
        /*interface_order=*/2,
        /*volume_order=*/2);
    ASSERT_TRUE(coarse.success) << coarse.diagnostic;
    ASSERT_TRUE(fine.success) << fine.diagnostic;

    const FE::Real coarse_volume_error =
        std::abs(coarse.summary.negative_volume_measure - expected_volume);
    const FE::Real fine_volume_error =
        std::abs(fine.summary.negative_volume_measure - expected_volume);
    const FE::Real coarse_area_error =
        std::abs(coarse.summary.measure - expected_area);
    const FE::Real fine_area_error =
        std::abs(fine.summary.measure - expected_area);

    EXPECT_LT(fine_volume_error, 0.75 * coarse_volume_error);
    EXPECT_LT(fine_area_error, 0.75 * coarse_area_error);
    EXPECT_EQ(fine.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(fine.implicit_cut_fallback_cell_count, 0u);
    EXPECT_EQ(fine.achieved_interface_quadrature_order, 2);
    EXPECT_EQ(fine.achieved_volume_quadrature_order, 2);
    EXPECT_GT(fine.summary.active_fragment_count,
              coarse.summary.active_fragment_count);
}

TEST(LevelSetInterfaceLifecycle, HighOrderSubcellTetraP2EdgeDofMovesCutVolume)
{
    constexpr int interface_marker = 190;
    const auto mesh = std::make_shared<SingleTetra10GeometryMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 10u);
    const auto offset = system.fieldDofOffset(phi);

    const auto make_solution = [&](FE::Real edge_mid_value) {
        std::vector<FE::Real> solution(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
        for (std::size_t i = 0; i < 10u; ++i) {
            const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
            solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
                x[0] - FE::Real{0.5};
        }
        solution[static_cast<std::size_t>(offset + cell_dofs[4])] = edge_mid_value;
        return solution;
    };

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::HighOrderSubcell;
    options.implicit_cut_max_subdivision_depth = 4;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto linear_edge = lifecycle.build(system, options, make_solution(0.0));
    const auto curved_edge = lifecycle.build(system, options, make_solution(-0.35));

    ASSERT_TRUE(linear_edge.success) << linear_edge.diagnostic;
    ASSERT_TRUE(curved_edge.success) << curved_edge.diagnostic;
    EXPECT_EQ(linear_edge.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(curved_edge.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(linear_edge.value_revision, 1u);
    EXPECT_EQ(curved_edge.value_revision, linear_edge.value_revision + 1u);
    EXPECT_EQ(linear_edge.domain.request().source.value_revision,
              linear_edge.value_revision);
    EXPECT_EQ(curved_edge.domain.request().source.value_revision,
              curved_edge.value_revision);
    EXPECT_GT(std::abs(curved_edge.summary.negative_volume_measure -
                       linear_edge.summary.negative_volume_measure),
              1.0e-4);

    const auto linear_rules = linear_edge.domain.volumeQuadratureRules();
    const auto curved_rules = curved_edge.domain.volumeQuadratureRules();
    ASSERT_FALSE(linear_rules.empty());
    ASSERT_FALSE(curved_rules.empty());
    EXPECT_EQ(linear_rules.front().provenance.source_value_revision,
              linear_edge.value_revision);
    EXPECT_EQ(curved_rules.front().provenance.source_value_revision,
              curved_edge.value_revision);
    EXPECT_NE(linear_rules.front().provenance.cut_topology_revision,
              curved_rules.front().provenance.cut_topology_revision);
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleQuadP3DofMovesGeometryAndQuadrature)
{
    constexpr int interface_marker = 191;
    constexpr FE::Real cut = 0.37;
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad4);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/3, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto dof_coordinates =
        FE::basis::ReferenceNodeLayout::get_lagrange_node_coords(FE::ElementType::Quad4, 3);
    ASSERT_EQ(cell_dofs.size(), dof_coordinates.size());
    const auto offset = system.fieldDofOffset(phi);

    const auto make_solution = [&](FE::Real edge_dof_delta) {
        std::vector<FE::Real> solution(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
        for (std::size_t i = 0; i < dof_coordinates.size(); ++i) {
            const auto& xi = dof_coordinates[i];
            solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
                xi[0] - cut;
        }
        constexpr std::size_t lower_edge_x_plus_third_dof = 5u;
        solution[static_cast<std::size_t>(
            offset + cell_dofs[lower_edge_x_plus_third_dof])] += edge_dof_delta;
        return solution;
    };

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_max_subdivision_depth = 6;
    options.interface_quadrature_order = 3;
    options.volume_quadrature_order = 3;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto affine = lifecycle.build(system, options, make_solution(0.0));
    const auto perturbed = lifecycle.build(system, options, make_solution(0.55));

    ASSERT_TRUE(affine.success) << affine.diagnostic;
    ASSERT_TRUE(perturbed.success) << perturbed.diagnostic;
    EXPECT_EQ(affine.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    EXPECT_EQ(perturbed.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    EXPECT_EQ(affine.implicit_cut_fallback_cell_count, 0u);
    EXPECT_EQ(perturbed.implicit_cut_fallback_cell_count, 0u);
    EXPECT_EQ(affine.value_revision, 1u);
    EXPECT_EQ(perturbed.value_revision, affine.value_revision + 1u);

    const auto y_moment = [](const std::array<FE::Real, 3>& x) {
        return x[1];
    };
    EXPECT_GT(std::abs(perturbed.summary.negative_volume_measure -
                       affine.summary.negative_volume_measure),
              1.0e-3);
    EXPECT_GT(std::abs(integrateInterfaceMoment(perturbed.domain, y_moment) -
                       integrateInterfaceMoment(affine.domain, y_moment)),
              1.0e-3);

    const auto affine_interface_rules = affine.domain.interfaceQuadratureRules();
    const auto perturbed_interface_rules = perturbed.domain.interfaceQuadratureRules();
    ASSERT_FALSE(affine_interface_rules.empty());
    ASSERT_FALSE(perturbed_interface_rules.empty());
    EXPECT_NE(ruleSignatures(affine_interface_rules),
              ruleSignatures(perturbed_interface_rules));
}

TEST(LevelSetInterfaceLifecycle, HighOrderSubcellTriangleP3DofMovesGeometryAndQuadrature)
{
    constexpr int interface_marker = 192;
    constexpr FE::Real cut = 0.37;
    const auto mesh =
        std::make_shared<SingleTriangleMeshAccess>(FE::ElementType::Triangle3);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/3, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTriangleSetupInputs()));

    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    const auto dof_coordinates =
        FE::basis::ReferenceNodeLayout::get_lagrange_node_coords(FE::ElementType::Triangle3, 3);
    ASSERT_EQ(cell_dofs.size(), dof_coordinates.size());
    const auto offset = system.fieldDofOffset(phi);

    const auto make_solution = [&](FE::Real edge_dof_delta) {
        std::vector<FE::Real> solution(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
        for (std::size_t i = 0; i < dof_coordinates.size(); ++i) {
            const auto& xi = dof_coordinates[i];
            solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
                xi[0] - cut;
        }
        constexpr std::size_t lower_edge_x_one_third_dof = 3u;
        solution[static_cast<std::size_t>(
            offset + cell_dofs[lower_edge_x_one_third_dof])] += edge_dof_delta;
        return solution;
    };

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::HighOrderSubcell;
    options.implicit_cut_max_subdivision_depth = 5;
    options.interface_quadrature_order = 3;
    options.volume_quadrature_order = 3;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto affine = lifecycle.build(system, options, make_solution(0.0));
    const auto perturbed = lifecycle.build(system, options, make_solution(0.55));

    ASSERT_TRUE(affine.success) << affine.diagnostic;
    ASSERT_TRUE(perturbed.success) << perturbed.diagnostic;
    EXPECT_EQ(affine.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(perturbed.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(affine.implicit_cut_fallback_cell_count, 0u);
    EXPECT_EQ(perturbed.implicit_cut_fallback_cell_count, 0u);
    EXPECT_EQ(affine.value_revision, 1u);
    EXPECT_EQ(perturbed.value_revision, affine.value_revision + 1u);

    const auto y_moment = [](const std::array<FE::Real, 3>& x) {
        return x[1];
    };
    EXPECT_GT(std::abs(perturbed.summary.negative_volume_measure -
                       affine.summary.negative_volume_measure),
              1.0e-3);
    EXPECT_GT(std::abs(integrateInterfaceMoment(perturbed.domain, y_moment) -
                       integrateInterfaceMoment(affine.domain, y_moment)),
              1.0e-4);

    const auto affine_interface_rules = affine.domain.interfaceQuadratureRules();
    const auto perturbed_interface_rules = perturbed.domain.interfaceQuadratureRules();
    ASSERT_FALSE(affine_interface_rules.empty());
    ASSERT_FALSE(perturbed_interface_rules.empty());
    EXPECT_NE(ruleSignatures(affine_interface_rules),
              ruleSignatures(perturbed_interface_rules));
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleP2CircleApproximatesAreaAndLength)
{
    constexpr int interface_marker = 85;
    constexpr FE::Real radius = 0.5;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad9);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 9u);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < 9u; ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            x[0] * x[0] + x[1] * x[1] - radius * radius;
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_max_subdivision_depth = 6;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.corner_linearized_cell_count, 0u);
    EXPECT_EQ(result.achieved_interface_quadrature_order, 2);
    EXPECT_EQ(result.achieved_volume_quadrature_order, 2);
    EXPECT_NE(result.diagnostic.find("SayeHyperrectangle"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("max_depth_reached="), std::string::npos);
    EXPECT_NE(result.diagnostic.find("linearized_leaves="), std::string::npos);
    EXPECT_NE(result.diagnostic.find("interface_fragments="), std::string::npos);
    EXPECT_NE(result.diagnostic.find("root_finder_iterations="), std::string::npos);
    EXPECT_EQ(result.diagnostic.find("root_finder_iterations=0"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("fallback_used=false"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("achieved_interface_order=2"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("achieved_volume_order=2"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("status="), std::string::npos);
    EXPECT_GT(result.summary.active_fragment_count, 1u);
    EXPECT_NEAR(result.summary.negative_volume_measure,
                pi * radius * radius,
                1.2e-3);
    EXPECT_NEAR(result.summary.measure,
                2.0 * pi * radius,
                1.0e-9);

    const auto x_moment = [](const std::array<FE::Real, 3>& x) { return x[0]; };
    const auto y_moment = [](const std::array<FE::Real, 3>& x) { return x[1]; };
    const auto r2_moment = [](const std::array<FE::Real, 3>& x) {
        return x[0] * x[0] + x[1] * x[1];
    };
    EXPECT_NEAR(integrateVolumeMoment(result.domain,
                                      FE::geometry::CutIntegrationSide::Negative,
                                      x_moment),
                0.0,
                1.0e-12);
    EXPECT_NEAR(integrateVolumeMoment(result.domain,
                                      FE::geometry::CutIntegrationSide::Negative,
                                      y_moment),
                0.0,
                1.0e-12);
    EXPECT_NEAR(integrateVolumeMoment(result.domain,
                                      FE::geometry::CutIntegrationSide::Negative,
                                      r2_moment),
                pi * radius * radius * radius * radius / 2.0,
                3.0e-4);
    EXPECT_NEAR(integrateInterfaceMoment(result.domain, x_moment), 0.0, 1.0e-12);
    EXPECT_NEAR(integrateInterfaceMoment(result.domain, y_moment), 0.0, 1.0e-12);
    EXPECT_NEAR(integrateInterfaceMoment(result.domain, r2_moment),
                2.0 * pi * radius * radius * radius,
                1.0e-9);

    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_FALSE(interface_rules.empty());
    std::set<std::string> interface_rule_topology_ids;
    for (const auto& rule : interface_rules) {
        EXPECT_TRUE(interface_rule_topology_ids
                        .insert(rule.provenance.cut_topology_id)
                        .second)
            << rule.provenance.cut_topology_id;
    }
    EXPECT_EQ(interface_rules.front().provenance.requested_quadrature_order, 2);
    EXPECT_EQ(interface_rules.front().provenance.achieved_quadrature_order, 2);
    EXPECT_TRUE(interface_rules.front().curved_geometry);
    EXPECT_EQ(interface_rules.front().policy.name,
              "root-polished-level-set-interface");
    expectInterfaceNormalsAlignWithGradient(
        result.domain,
        [](const std::array<FE::Real, 3>& x) {
            return std::array<FE::Real, 3>{2.0 * x[0], 2.0 * x[1], 0.0};
        },
        0.999999);

    std::size_t root_polished_fragment_count = 0u;
    int recorded_root_iterations = 0;
    std::set<std::string> active_fragment_topology_ids;
    for (const auto& fragment : result.domain.fragments()) {
        if (!fragment.active()) {
            continue;
        }
        EXPECT_TRUE(active_fragment_topology_ids.insert(fragment.topology_id).second)
            << fragment.topology_id;
        EXPECT_TRUE(fragment.root_polished);
        EXPECT_EQ(fragment.kind, FE::interfaces::CutInterfaceFragmentKind::CurvedPatch);
        EXPECT_FALSE(fragment.branch_id.empty());
        EXPECT_EQ(fragment.branch_id, fragment.topology_id);
        EXPECT_EQ(fragment.conditioning_diagnostic, "ok");
        EXPECT_GE(fragment.root_finder_iterations, 0);
        EXPECT_LE(fragment.max_root_residual, 1.0e-8);
        EXPECT_GT(fragment.min_gradient_norm, 1.0e-12);
        recorded_root_iterations += fragment.root_finder_iterations;
        ++root_polished_fragment_count;
    }
    EXPECT_EQ(root_polished_fragment_count, result.summary.active_fragment_count);
    EXPECT_GT(recorded_root_iterations, 0);

    for (const auto& rule : interface_rules) {
        EXPECT_TRUE(rule.curved_geometry);
        for (const auto& point : rule.points) {
            EXPECT_GT(point.weight, 0.0);
            EXPECT_GT(point.reference_measure_factor, 0.0);
            EXPECT_LE(point.level_set_residual, 1.0e-8);
            EXPECT_GT(point.gradient_norm, 1.0e-12);
        }
    }

    const std::string vtp =
        FE::interfaces::levelSetInterfaceGeometryVtpString(result.domain);
    EXPECT_NE(vtp.find("<VTKFile type=\"PolyData\""), std::string::npos);
    EXPECT_EQ(vtp.find("NumberOfLines=\"0\""), std::string::npos);
    EXPECT_NE(vtp.find("Name=\"level_set_value\""), std::string::npos);
    EXPECT_NE(vtp.find("Name=\"interface_normal\" NumberOfComponents=\"3\""),
              std::string::npos);
    EXPECT_NE(vtp.find("Name=\"negative_volume_fraction\""), std::string::npos);
    EXPECT_NE(vtp.find("Name=\"interface_marker\""), std::string::npos);
    EXPECT_NE(vtp.find("Name=\"root_polished\""), std::string::npos);
    EXPECT_NE(vtp.find("Name=\"root_finder_iterations\""), std::string::npos);
    EXPECT_NE(vtp.find("Name=\"max_root_residual\""), std::string::npos);
    EXPECT_NE(vtp.find("Name=\"min_gradient_norm\""), std::string::npos);

    const std::string debug_json =
        FE::interfaces::levelSetInterfaceQuadratureDebugJsonString(result.domain, 0);
    EXPECT_NE(debug_json.find("\"parent_coordinate\""), std::string::npos);
    EXPECT_NE(debug_json.find("\"reference_measure_factor\""), std::string::npos);
    EXPECT_NE(debug_json.find("\"level_set_residual\""), std::string::npos);
    EXPECT_NE(debug_json.find("\"gradient_norm\""), std::string::npos);
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleVolumeNormalsFollowSideConvention)
{
    constexpr int interface_marker = 94;
    const auto result = buildSingleQuadCircleCut(FE::ElementType::Quad9,
                                                 /*level_set_order=*/2,
                                                 /*subdivision_depth=*/6,
                                                 /*interface_order=*/1,
                                                 /*volume_order=*/2,
                                                 interface_marker);

    ASSERT_TRUE(result.success) << result.diagnostic;
    std::size_t checked_negative_regions = 0u;
    std::size_t checked_positive_regions = 0u;
    for (const auto& region : result.domain.volumeRegions()) {
        if (!region.active()) {
            continue;
        }
        const FE::Real radius =
            std::sqrt(region.centroid[0] * region.centroid[0] +
                      region.centroid[1] * region.centroid[1]);
        if (radius <= FE::Real{1.0e-10}) {
            continue;
        }
        const FE::Real radial_dot =
            region.normal[0] * region.centroid[0] +
            region.normal[1] * region.centroid[1];
        if (region.side == FE::geometry::CutIntegrationSide::Negative) {
            EXPECT_GT(radial_dot, 0.0);
            ++checked_negative_regions;
        } else if (region.side == FE::geometry::CutIntegrationSide::Positive) {
            EXPECT_LT(radial_dot, 0.0);
            ++checked_positive_regions;
        }
    }

    EXPECT_GT(checked_negative_regions, 0u);
    EXPECT_GT(checked_positive_regions, 0u);
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleP2EllipseIntegratesAreaAndArcLength)
{
    constexpr int interface_marker = 87;
    constexpr FE::Real semi_major = 0.65;
    constexpr FE::Real semi_minor = 0.35;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad9);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 9u);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < 9u; ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            x[0] * x[0] / (semi_major * semi_major) +
            x[1] * x[1] / (semi_minor * semi_minor) - 1.0;
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_max_subdivision_depth = 7;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.achieved_interface_quadrature_order, 1);
    EXPECT_EQ(result.achieved_volume_quadrature_order, 2);
    EXPECT_NE(result.diagnostic.find("SayeHyperrectangle"), std::string::npos);
    EXPECT_GT(result.summary.active_fragment_count, 1u);

    const FE::Real expected_area = pi * semi_major * semi_minor;
    const FE::Real expected_length =
        ellipsePerimeterReference(semi_major, semi_minor);
    EXPECT_NEAR(result.summary.negative_volume_measure, expected_area, 4.0e-4);
    EXPECT_NEAR(result.summary.positive_volume_measure,
                4.0 - expected_area,
                4.0e-4);
    EXPECT_NEAR(result.summary.measure, expected_length, 6.0e-4);

    const auto x2_moment = [](const std::array<FE::Real, 3>& x) {
        return x[0] * x[0];
    };
    const auto y2_moment = [](const std::array<FE::Real, 3>& x) {
        return x[1] * x[1];
    };
    EXPECT_NEAR(integrateVolumeMoment(result.domain,
                                      FE::geometry::CutIntegrationSide::Negative,
                                      x2_moment),
                pi * semi_major * semi_major * semi_major * semi_minor / 4.0,
                8.0e-5);
    EXPECT_NEAR(integrateVolumeMoment(result.domain,
                                      FE::geometry::CutIntegrationSide::Negative,
                                      y2_moment),
                pi * semi_major * semi_minor * semi_minor * semi_minor / 4.0,
                3.0e-5);

    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_FALSE(interface_rules.empty());
    EXPECT_EQ(interface_rules.front().provenance.requested_quadrature_order, 1);
    EXPECT_EQ(interface_rules.front().provenance.achieved_quadrature_order, 1);

    const auto volume_rules = result.domain.volumeQuadratureRules();
    ASSERT_FALSE(volume_rules.empty());
    EXPECT_EQ(volume_rules.front().provenance.requested_quadrature_order, 2);
    EXPECT_EQ(volume_rules.front().provenance.achieved_quadrature_order, 2);
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleCircleErrorsDecreaseUnderHAndPRefinement)
{
    constexpr FE::Real radius = 0.5;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const FE::Real expected_area = pi * radius * radius;
    const FE::Real expected_length = 2.0 * pi * radius;

    const auto coarse_h = buildSingleQuadCircleCut(FE::ElementType::Quad9,
                                                  /*level_set_order=*/2,
                                                  /*subdivision_depth=*/3,
                                                  /*interface_order=*/1,
                                                  /*volume_order=*/2,
                                                  /*interface_marker=*/1881);
    const auto fine_h = buildSingleQuadCircleCut(FE::ElementType::Quad9,
                                                /*level_set_order=*/2,
                                                /*subdivision_depth=*/6,
                                                /*interface_order=*/1,
                                                /*volume_order=*/2,
                                                /*interface_marker=*/1882);
    ASSERT_TRUE(coarse_h.success) << coarse_h.diagnostic;
    ASSERT_TRUE(fine_h.success) << fine_h.diagnostic;

    const FE::Real coarse_h_area_error =
        std::abs(coarse_h.summary.negative_volume_measure - expected_area);
    const FE::Real fine_h_area_error =
        std::abs(fine_h.summary.negative_volume_measure - expected_area);
    const FE::Real coarse_h_length_error =
        std::abs(coarse_h.summary.measure - expected_length);
    const FE::Real fine_h_length_error =
        std::abs(fine_h.summary.measure - expected_length);

    EXPECT_LT(fine_h_area_error, 0.75 * coarse_h_area_error);
    EXPECT_LT(fine_h_length_error, 0.75 * coarse_h_length_error);
    EXPECT_EQ(fine_h.achieved_interface_quadrature_order, 1);
    EXPECT_EQ(fine_h.achieved_volume_quadrature_order, 2);
    EXPECT_GT(fine_h.summary.active_fragment_count,
              coarse_h.summary.active_fragment_count);

    const auto coarse_p = buildSingleQuadCircleCut(FE::ElementType::Quad4,
                                                  /*level_set_order=*/1,
                                                  /*subdivision_depth=*/6,
                                                  /*interface_order=*/1,
                                                  /*volume_order=*/1,
                                                  /*interface_marker=*/1883);
    const auto fine_p = buildSingleQuadCircleCut(FE::ElementType::Quad9,
                                                /*level_set_order=*/2,
                                                /*subdivision_depth=*/6,
                                                /*interface_order=*/1,
                                                /*volume_order=*/2,
                                                /*interface_marker=*/1884);
    ASSERT_TRUE(coarse_p.success) << coarse_p.diagnostic;
    ASSERT_TRUE(fine_p.success) << fine_p.diagnostic;

    const FE::Real coarse_p_area_error =
        std::abs(coarse_p.summary.negative_volume_measure - expected_area);
    const FE::Real fine_p_area_error =
        std::abs(fine_p.summary.negative_volume_measure - expected_area);
    const FE::Real coarse_p_length_error =
        std::abs(coarse_p.summary.measure - expected_length);
    const FE::Real fine_p_length_error =
        std::abs(fine_p.summary.measure - expected_length);

    EXPECT_LT(fine_p_area_error, 0.25 * coarse_p_area_error);
    EXPECT_LT(fine_p_length_error, 0.25 * coarse_p_length_error);
    EXPECT_EQ(coarse_p.summary.active_fragment_count, 0u);
    EXPECT_GT(fine_p.summary.active_fragment_count, 0u);
    EXPECT_EQ(fine_p.achieved_interface_quadrature_order, 1);
    EXPECT_EQ(fine_p.achieved_volume_quadrature_order, 2);
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleEllipseErrorsDecreaseUnderHRefinement)
{
    constexpr FE::Real semi_major = 0.65;
    constexpr FE::Real semi_minor = 0.35;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const FE::Real expected_area = pi * semi_major * semi_minor;
    const FE::Real expected_length =
        ellipsePerimeterReference(semi_major, semi_minor);

    const auto coarse = buildSingleQuadEllipseCut(semi_major,
                                                  semi_minor,
                                                  /*subdivision_depth=*/3,
                                                  /*interface_order=*/1,
                                                  /*volume_order=*/2,
                                                  /*interface_marker=*/1886);
    const auto fine = buildSingleQuadEllipseCut(semi_major,
                                                semi_minor,
                                                /*subdivision_depth=*/7,
                                                /*interface_order=*/1,
                                                /*volume_order=*/2,
                                                /*interface_marker=*/1887);
    ASSERT_TRUE(coarse.success) << coarse.diagnostic;
    ASSERT_TRUE(fine.success) << fine.diagnostic;

    const FE::Real coarse_area_error =
        std::abs(coarse.summary.negative_volume_measure - expected_area);
    const FE::Real fine_area_error =
        std::abs(fine.summary.negative_volume_measure - expected_area);
    const FE::Real coarse_length_error =
        std::abs(coarse.summary.measure - expected_length);
    const FE::Real fine_length_error =
        std::abs(fine.summary.measure - expected_length);

    EXPECT_LT(fine_area_error, 0.75 * coarse_area_error);
    EXPECT_LT(fine_length_error, 0.75 * coarse_length_error);
    EXPECT_EQ(fine.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    EXPECT_EQ(fine.implicit_cut_fallback_cell_count, 0u);
    EXPECT_EQ(fine.achieved_interface_quadrature_order, 1);
    EXPECT_EQ(fine.achieved_volume_quadrature_order, 2);
    EXPECT_GT(fine.summary.active_fragment_count,
              coarse.summary.active_fragment_count);
}

TEST(LevelSetInterfaceLifecycle, QuadraticTriangleLeavesShareBothCrossingsOfAnEdge)
{
    constexpr FE::Real radius = 0.05;
    constexpr FE::Real isovalue = 0.25;
    const FE::Real exact_arc = std::acos(-1.0) * radius / 2.0;
    using Point = std::array<FE::Real, 3>;
    for (const FE::Real sign : {-1.0, 1.0}) {
        SCOPED_TRACE(sign);
        const auto cut = buildSingleTriangleHighOrderSubcellCut(
            [=](const Point& x) {
                return isovalue + sign * (x[0] * x[0] + x[1] * x[1] - radius * radius);
            },
            1913, /*subdivision_depth=*/7, /*interface_order=*/1, /*volume_order=*/2,
            FE::ElementType::Triangle6, 2, isovalue);
        ASSERT_TRUE(cut.success) << cut.diagnostic;
        EXPECT_NEAR(cut.summary.measure, exact_arc, 3.0e-4);
        EXPECT_LE(cut.summary.measure, exact_arc + 1.0e-12);
        if (sign > 0.0) {
            RecordProperty("quarter_circle_chord_length", ::testing::PrintToString(cut.summary.measure));
            RecordProperty("quarter_disk_area", ::testing::PrintToString(cut.summary.negative_volume_measure));
        }

        // The three quarter-disk boundary pieces form a polygon. Both straight
        // sides pass through the origin, so only the interface chords contribute
        // to its shoelace area. Every interior endpoint has exactly two neighbours.
        std::vector<std::array<Point, 2>> chords;
        FE::Real area = 0;
        for (const auto& fragment : cut.domain.fragments()) {
            ASSERT_EQ(fragment.vertices.size(), 2u);
            auto a = fragment.vertices[0].point;
            auto b = fragment.vertices[1].point;
            if (a[1] > b[1]) {
                std::swap(a, b);
            }
            EXPECT_NEAR(std::hypot(a[0], a[1]), radius, 1.0e-11);
            EXPECT_NEAR(std::hypot(b[0], b[1]), radius, 1.0e-11);
            area += (a[0] * b[1] - a[1] * b[0]) / 2.0;
            chords.push_back({a, b});
        }
        ASSERT_FALSE(chords.empty());
        std::sort(chords.begin(), chords.end(), [](const auto& a, const auto& b) {
            return a[0][1] < b[0][1];
        });
        EXPECT_NEAR(chords.front()[0][1], 0.0, 1.0e-12);
        EXPECT_NEAR(chords.back()[1][0], 0.0, 1.0e-12);
        for (std::size_t i = 1; i < chords.size(); ++i) {
            const auto& a = chords[i - 1][1];
            const auto& b = chords[i][0];
            EXPECT_NEAR(std::hypot(a[0] - b[0], a[1] - b[1]), 0.0, 1.0e-11);
        }
        EXPECT_NEAR(sign > 0.0 ? cut.summary.negative_volume_measure
                               : cut.summary.positive_volume_measure, area, 1.0e-12);
    }
}

TEST(LevelSetInterfaceLifecycle, SmallVolumeCutsReturnFinitePositiveRules)
{
    constexpr FE::Real radius = 0.05;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;

    const auto saye_circle =
        buildSingleQuadCircleCut(FE::ElementType::Quad9,
                                 /*level_set_order=*/2,
                                 /*subdivision_depth=*/7,
                                 /*interface_order=*/1,
                                 /*volume_order=*/2,
                                 /*interface_marker=*/1902,
                                 radius);
    ASSERT_TRUE(saye_circle.success) << saye_circle.diagnostic;
    EXPECT_EQ(saye_circle.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    EXPECT_EQ(saye_circle.implicit_cut_fallback_cell_count, 0u);
    EXPECT_GT(saye_circle.summary.negative_volume_measure, 0.0);
    EXPECT_LT(saye_circle.summary.negative_volume_measure, 0.01);
    EXPECT_NEAR(saye_circle.summary.negative_volume_measure,
                pi * radius * radius,
                3.0e-4);
    EXPECT_NEAR(saye_circle.summary.measure,
                2.0 * pi * radius,
                4.0e-3);
    expectSingleParentVolumeRulesPartitionMeasure(saye_circle.domain, 1.0e-10);
    expectGeneratedCutRulesAreFinite(saye_circle.domain);

    const auto subcell_circle =
        buildSingleTriangleHighOrderSubcellCut(
            [](const std::array<FE::Real, 3>& x) {
                return x[0] * x[0] + x[1] * x[1] -
                       radius * radius;
            },
            /*interface_marker=*/1903,
            /*subdivision_depth=*/7,
            /*interface_order=*/1,
            /*volume_order=*/2);
    ASSERT_TRUE(subcell_circle.success) << subcell_circle.diagnostic;
    EXPECT_EQ(subcell_circle.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
    EXPECT_EQ(subcell_circle.implicit_cut_fallback_cell_count, 0u);
    EXPECT_GT(subcell_circle.summary.negative_volume_measure, 0.0);
    EXPECT_LT(subcell_circle.summary.negative_volume_measure, 0.003);
    EXPECT_NEAR(subcell_circle.summary.negative_volume_measure,
                pi * radius * radius / 4.0,
                2.0e-5);
    EXPECT_NEAR(subcell_circle.summary.measure,
                pi * radius / 2.0,
                3.0e-4);
    expectSingleParentVolumeRulesPartitionMeasure(subcell_circle.domain, 1.0e-10);
    expectGeneratedCutRulesAreFinite(subcell_circle.domain);
}

TEST(LevelSetInterfaceLifecycle, MultipleComponentsInSingleParentCellProduceSeparatedRules)
{
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;

    {
        constexpr FE::Real radius = 0.35;
        const auto two_circles = [=](const std::array<FE::Real, 3>& x) {
            const FE::Real left =
                (x[0] + 1.0) * (x[0] + 1.0) +
                (x[1] + 1.0) * (x[1] + 1.0) - radius * radius;
            const FE::Real right =
                (x[0] - 1.0) * (x[0] - 1.0) +
                (x[1] - 1.0) * (x[1] - 1.0) - radius * radius;
            return left * right;
        };

        const auto mesh =
            std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad4);
        auto scalar_space =
            FE::spaces::Space(FE::spaces::SpaceType::H1,
                              mesh,
                              /*order=*/4,
                              /*components=*/1);

        FE::systems::FESystem system(mesh);
        const auto phi = system.addField(FE::systems::FieldSpec{
            .name = "phi",
            .space = scalar_space,
            .components = 1,
        });
        ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

        std::vector<FE::Real> solution(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
        const auto& field_dofs = system.fieldDofHandler(phi);
        const auto cell_dofs = field_dofs.getCellDofs(0);
        const auto dof_coordinates =
            FE::basis::ReferenceNodeLayout::get_lagrange_node_coords(
                FE::ElementType::Quad4,
                4);
        ASSERT_EQ(cell_dofs.size(), dof_coordinates.size());
        const auto offset = system.fieldDofOffset(phi);
        for (std::size_t i = 0; i < dof_coordinates.size(); ++i) {
            const auto& xi = dof_coordinates[i];
            solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
                two_circles({{xi[0], xi[1], 0.0}});
        }

        level_set::LevelSetGeneratedInterfaceOptions options{};
        options.level_set_field_name = "phi";
        options.requested_interface_marker = 1904;
        options.domain_id = "water-air";
        options.geometry_mode =
            level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
        options.implicit_cut_quadrature_backend =
            level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
        options.implicit_cut_max_subdivision_depth = 7;
        options.interface_quadrature_order = 1;
        options.volume_quadrature_order = 2;

        level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
        const auto result = lifecycle.build(system, options, solution);

        ASSERT_TRUE(result.success) << result.diagnostic;
        EXPECT_EQ(result.implicit_cut_quadrature_backend,
                  level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
        EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u);
        EXPECT_GT(result.summary.active_fragment_count, 1u);
        EXPECT_NEAR(result.summary.negative_volume_measure,
                    0.5 * pi * radius * radius,
                    1.5e-4);
        EXPECT_NEAR(result.summary.measure,
                    pi * radius,
                    3.0e-4);

        const auto left_component = [](const std::array<FE::Real, 3>& x) {
            return x[0] < 0.0 ? FE::Real{1.0} : FE::Real{0.0};
        };
        const auto right_component = [](const std::array<FE::Real, 3>& x) {
            return x[0] > 0.0 ? FE::Real{1.0} : FE::Real{0.0};
        };
        EXPECT_NEAR(integrateInterfaceMoment(result.domain, left_component),
                    0.5 * pi * radius,
                    1.5e-4);
        EXPECT_NEAR(integrateInterfaceMoment(result.domain, right_component),
                    0.5 * pi * radius,
                    1.5e-4);
        expectSingleParentVolumeRulesPartitionMeasure(result.domain, 1.0e-10);
        expectGeneratedCutRulesAreFinite(result.domain);
    }

    {
        constexpr FE::Real radius = 0.18;
        const auto two_circles = [=](const std::array<FE::Real, 3>& x) {
            const FE::Real left =
                x[0] * x[0] + x[1] * x[1] - radius * radius;
            const FE::Real right =
                (x[0] - 1.0) * (x[0] - 1.0) + x[1] * x[1] -
                radius * radius;
            return left * right;
        };

        const auto mesh =
            std::make_shared<SingleTriangleMeshAccess>(FE::ElementType::Triangle3);
        auto scalar_space =
            FE::spaces::Space(FE::spaces::SpaceType::H1,
                              mesh,
                              /*order=*/4,
                              /*components=*/1);

        FE::systems::FESystem system(mesh);
        const auto phi = system.addField(FE::systems::FieldSpec{
            .name = "phi",
            .space = scalar_space,
            .components = 1,
        });
        ASSERT_NO_THROW(system.setup({}, makeSingleTriangleSetupInputs()));

        std::vector<FE::Real> solution(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
        const auto& field_dofs = system.fieldDofHandler(phi);
        const auto cell_dofs = field_dofs.getCellDofs(0);
        const auto dof_coordinates =
            FE::basis::ReferenceNodeLayout::get_lagrange_node_coords(
                FE::ElementType::Triangle3,
                4);
        ASSERT_EQ(cell_dofs.size(), dof_coordinates.size());
        const auto offset = system.fieldDofOffset(phi);
        for (std::size_t i = 0; i < dof_coordinates.size(); ++i) {
            const auto& xi = dof_coordinates[i];
            solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
                two_circles({{xi[0], xi[1], 0.0}});
        }

        level_set::LevelSetGeneratedInterfaceOptions options{};
        options.level_set_field_name = "phi";
        options.requested_interface_marker = 1905;
        options.domain_id = "water-air";
        options.geometry_mode =
            level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
        options.implicit_cut_quadrature_backend =
            level_set::ImplicitCutQuadratureBackend::HighOrderSubcell;
        options.implicit_cut_max_subdivision_depth = 7;
        options.interface_quadrature_order = 1;
        options.volume_quadrature_order = 2;

        level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
        const auto result = lifecycle.build(system, options, solution);

        ASSERT_TRUE(result.success) << result.diagnostic;
        EXPECT_EQ(result.implicit_cut_quadrature_backend,
                  level_set::ImplicitCutQuadratureBackend::HighOrderSubcell);
        EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u);
        EXPECT_GT(result.summary.active_fragment_count, 1u);
        EXPECT_NEAR(result.summary.negative_volume_measure,
                    3.0 * pi * radius * radius / 8.0,
                    2.5e-5);
        EXPECT_NEAR(result.summary.measure,
                    3.0 * pi * radius / 4.0,
                    9.0e-5);

        const auto left_component = [](const std::array<FE::Real, 3>& x) {
            return x[0] < 0.5 ? FE::Real{1.0} : FE::Real{0.0};
        };
        const auto right_component = [](const std::array<FE::Real, 3>& x) {
            return x[0] > 0.5 ? FE::Real{1.0} : FE::Real{0.0};
        };
        EXPECT_NEAR(integrateInterfaceMoment(result.domain, left_component),
                    0.5 * pi * radius,
                    7.0e-5);
        EXPECT_NEAR(integrateInterfaceMoment(result.domain, right_component),
                    0.25 * pi * radius,
                    2.5e-5);
        expectSingleParentVolumeRulesPartitionMeasure(result.domain, 1.0e-10);
        expectGeneratedCutRulesAreFinite(result.domain);
    }
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleNearTangentCircleReturnsRulesOrDiagnostic)
{
    const auto result = buildSingleQuadCircleCut(FE::ElementType::Quad9,
                                                /*level_set_order=*/2,
                                                /*subdivision_depth=*/7,
                                                /*interface_order=*/1,
                                                /*volume_order=*/2,
                                                /*interface_marker=*/1885,
                                                /*radius=*/1.0);

    EXPECT_NE(result.diagnostic.find("status="), std::string::npos);
    if (!result.success) {
        const bool explicit_diagnostic =
            result.diagnostic.find("Tangent") != std::string::npos ||
            result.diagnostic.find("Fallback") != std::string::npos ||
            result.diagnostic.find("Failed") != std::string::npos ||
            result.diagnostic.find("Degenerate") != std::string::npos;
        EXPECT_TRUE(explicit_diagnostic) << result.diagnostic;
        return;
    }

    EXPECT_EQ(result.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u);
    EXPECT_EQ(result.achieved_interface_quadrature_order, 1);
    EXPECT_EQ(result.achieved_volume_quadrature_order, 2);

    const auto interface_rules = result.domain.interfaceQuadratureRules();
    const auto volume_rules = result.domain.volumeQuadratureRules();
    ASSERT_FALSE(interface_rules.empty());
    ASSERT_FALSE(volume_rules.empty());
    for (const auto& rule : interface_rules) {
        EXPECT_GT(rule.measure, 0.0);
        EXPECT_FALSE(rule.points.empty());
        EXPECT_EQ(rule.provenance.implicit_quadrature_backend,
                  "SayeHyperrectangle");
        for (const auto& point : rule.points) {
            EXPECT_TRUE(std::isfinite(point.weight));
            EXPECT_GT(point.weight, 0.0);
            EXPECT_TRUE(std::isfinite(point.point[0]));
            EXPECT_TRUE(std::isfinite(point.point[1]));
            EXPECT_TRUE(std::isfinite(point.normal[0]));
            EXPECT_TRUE(std::isfinite(point.normal[1]));
        }
    }
    for (const auto& rule : volume_rules) {
        EXPECT_GE(rule.measure, 0.0);
        EXPECT_EQ(rule.provenance.implicit_quadrature_backend,
                  "SayeHyperrectangle");
        for (const auto& point : rule.points) {
            EXPECT_TRUE(std::isfinite(point.weight));
            EXPECT_GT(point.weight, 0.0);
            EXPECT_TRUE(std::isfinite(point.point[0]));
            EXPECT_TRUE(std::isfinite(point.point[1]));
            EXPECT_TRUE(std::isfinite(point.normal[0]));
            EXPECT_TRUE(std::isfinite(point.normal[1]));
        }
    }
}

TEST(LevelSetInterfaceLifecycle,
     LinearCornerQuad9AlignsNormalsWithHighOrderEvaluatorGradient)
{
    const auto result = buildSingleQuad9LinearCornerEvaluatorNormalFlipCut();

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.domain.request().implicit_geometry_mode, "LinearCorner");
    EXPECT_EQ(result.domain.request().implicit_quadrature_backend, "LinearCorner");
    EXPECT_EQ(result.corner_linearized_cell_count, 1u);
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u);

    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_EQ(interface_rules.size(), 1u);
    EXPECT_FALSE(interface_rules.front().linear_corner_surface.has_value());
    ASSERT_EQ(interface_rules.front().points.size(), 1u);
    const auto& point = interface_rules.front().points.front();
    EXPECT_NEAR(point.point[0], 0.0, 1.0e-12);
    EXPECT_NEAR(point.point[1], 0.0, 1.0e-12);
    EXPECT_NEAR(vectorNorm(point.normal), 1.0, 1.0e-12);
    EXPECT_NEAR(point.normal[0], 0.0, 1.0e-12);
    EXPECT_LT(point.normal[1], -0.99);

    expectSingleParentVolumeRulesPartitionMeasure(result.domain, 1.0e-12);
    expectGeneratedCutRulesAreFinite(result.domain);
}

TEST(LevelSetInterfaceLifecycle,
     SayeHyperrectangleMixedCornerLeafUsesMidpointHintRefinement)
{
    const auto result = buildSingleQuadSayeCut(
        [](const std::array<FE::Real, 3>& x) {
            return x[0] - FE::Real{1.01} + FE::Real{0.02} * x[1] * x[1];
        },
        /*subdivision_depth=*/0,
        /*interface_order=*/2,
        /*volume_order=*/2,
        /*interface_marker=*/1886);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u)
        << result.diagnostic;
    EXPECT_EQ(result.achieved_interface_quadrature_order, 2);
    EXPECT_EQ(result.achieved_volume_quadrature_order, 2);
    EXPECT_NE(result.diagnostic.find("fallback_used=false"), std::string::npos);
    EXPECT_EQ(result.diagnostic.find("first_curved_fragment_failure_detail"),
              std::string::npos);
    EXPECT_GT(result.summary.active_fragment_count, 1u);
    for (const auto& rule : result.domain.interfaceQuadratureRules()) {
        EXPECT_FALSE(rule.linear_corner_surface.has_value());
    }
}

TEST(LevelSetInterfaceLifecycle,
     SayeHyperrectangleTerminalMultiCrossingLeafRefinesLocally)
{
    constexpr FE::Real radius = 1.1;
    const auto result = buildSingleQuadSayeCut(
        [](const std::array<FE::Real, 3>& x) {
            return x[0] * x[0] + x[1] * x[1] - radius * radius;
        },
        /*subdivision_depth=*/0,
        /*interface_order=*/2,
        /*volume_order=*/2,
        /*interface_marker=*/1887);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.implicit_cut_quadrature_backend,
              level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 0u)
        << result.diagnostic;
    EXPECT_EQ(result.achieved_interface_quadrature_order, 2)
        << result.diagnostic;
    EXPECT_EQ(result.achieved_volume_quadrature_order, 2);
    EXPECT_NE(result.diagnostic.find("terminal_topology_refinements="),
              std::string::npos);
    EXPECT_EQ(result.diagnostic.find("terminal_topology_refinements=0"),
              std::string::npos)
        << result.diagnostic;
    EXPECT_EQ(result.diagnostic.find("first_curved_fragment_failure_detail"),
              std::string::npos)
        << result.diagnostic;
    EXPECT_GT(result.summary.active_fragment_count, 1u);
    expectSingleParentVolumeRulesPartitionMeasure(result.domain, 1.0e-10);
    expectGeneratedCutRulesAreFinite(result.domain);
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleP2SphereApproximatesVolumeAndArea)
{
    constexpr int interface_marker = 92;
    constexpr FE::Real radius = 0.5;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const auto mesh = std::make_shared<SingleHexMeshAccess>(FE::ElementType::Hex27);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleHexSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 27u);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < 27u; ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            x[0] * x[0] + x[1] * x[1] + x[2] * x[2] - radius * radius;
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_max_subdivision_depth = 4;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;
    options.implicit_cut_fallback_policy =
        level_set::ImplicitCutFallbackPolicy::LinearCorner;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.corner_linearized_cell_count, 0u);
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 1u);
    EXPECT_EQ(result.achieved_interface_quadrature_order, 1);
    EXPECT_EQ(result.achieved_volume_quadrature_order, 2);
    EXPECT_NE(result.diagnostic.find("SayeHyperrectangle"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("max_depth_reached="), std::string::npos);
    EXPECT_NE(result.diagnostic.find("linearized_leaves="), std::string::npos);
    EXPECT_GT(result.summary.active_fragment_count, 1u);
    EXPECT_NEAR(result.summary.negative_volume_measure,
                4.0 * pi * radius * radius * radius / 3.0,
                3.0e-2);
    EXPECT_NEAR(result.summary.measure,
                4.0 * pi * radius * radius,
                1.0e-1) << result.diagnostic;

    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_FALSE(interface_rules.empty());
    EXPECT_EQ(interface_rules.front().provenance.implicit_quadrature_backend,
              "SayeHyperrectangle");
    EXPECT_EQ(interface_rules.front().provenance.requested_quadrature_order, 2);
    EXPECT_EQ(interface_rules.front().provenance.achieved_quadrature_order, 1);

    const auto volume_rules = result.domain.volumeQuadratureRules();
    ASSERT_FALSE(volume_rules.empty());
    EXPECT_EQ(volume_rules.front().provenance.implicit_quadrature_backend,
              "SayeHyperrectangle");
    EXPECT_EQ(volume_rules.front().provenance.requested_quadrature_order, 2);
    EXPECT_EQ(volume_rules.front().provenance.achieved_quadrature_order, 2);
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleP2EllipsoidApproximatesVolumeAndArea)
{
    constexpr int interface_marker = 93;
    constexpr FE::Real axis_x = 0.65;
    constexpr FE::Real axis_y = 0.4;
    constexpr FE::Real axis_z = axis_y;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const auto mesh = std::make_shared<SingleHexMeshAccess>(FE::ElementType::Hex27);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleHexSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 27u);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < 27u; ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            (x[0] * x[0]) / (axis_x * axis_x) +
            (x[1] * x[1]) / (axis_y * axis_y) +
            (x[2] * x[2]) / (axis_z * axis_z) - FE::Real{1.0};
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_max_subdivision_depth = 5;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;
    options.implicit_cut_fallback_policy =
        level_set::ImplicitCutFallbackPolicy::LinearCorner;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    const FE::Real eccentricity =
        std::sqrt(FE::Real{1.0} - (axis_y * axis_y) / (axis_x * axis_x));
    const FE::Real expected_volume =
        FE::Real{4.0} * pi * axis_x * axis_y * axis_z / FE::Real{3.0};
    const FE::Real expected_area =
        FE::Real{2.0} * pi * axis_y * axis_y *
        (FE::Real{1.0} +
         axis_x * std::asin(eccentricity) / (axis_y * eccentricity));

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.corner_linearized_cell_count, 0u);
    EXPECT_EQ(result.implicit_cut_fallback_cell_count, 1u);
    EXPECT_EQ(result.achieved_interface_quadrature_order, 1);
    EXPECT_EQ(result.achieved_volume_quadrature_order, 2);
    EXPECT_NE(result.diagnostic.find("SayeHyperrectangle"), std::string::npos);
    EXPECT_NE(result.diagnostic.find("max_depth_reached="), std::string::npos);
    EXPECT_GT(result.summary.active_fragment_count, 1u);
    EXPECT_NEAR(result.summary.negative_volume_measure, expected_volume, 8.0e-3);
    EXPECT_NEAR(result.summary.measure, expected_area, 3.0e-2);
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleSphereAndEllipsoidErrorsDecreaseUnderHRefinement)
{
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;

    {
        constexpr FE::Real radius = 0.5;
        const FE::Real expected_volume =
            FE::Real{4.0} * pi * radius * radius * radius / FE::Real{3.0};
        const FE::Real expected_area = FE::Real{4.0} * pi * radius * radius;
        const auto sphere = [](const std::array<FE::Real, 3>& x) {
            return x[0] * x[0] + x[1] * x[1] + x[2] * x[2] -
                   radius * radius;
        };

        const auto coarse = buildSingleHexSayeCut(sphere,
                                                  /*subdivision_depth=*/3,
                                                  /*interface_order=*/2,
                                                  /*volume_order=*/2,
                                                  /*interface_marker=*/1888);
        const auto fine = buildSingleHexSayeCut(sphere,
                                                /*subdivision_depth=*/5,
                                                /*interface_order=*/2,
                                                /*volume_order=*/2,
                                                /*interface_marker=*/1889);
        ASSERT_TRUE(coarse.success) << coarse.diagnostic;
        ASSERT_TRUE(fine.success) << fine.diagnostic;

        const FE::Real coarse_volume_error =
            std::abs(coarse.summary.negative_volume_measure - expected_volume);
        const FE::Real fine_volume_error =
            std::abs(fine.summary.negative_volume_measure - expected_volume);
        const FE::Real coarse_area_error =
            std::abs(coarse.summary.measure - expected_area);
        const FE::Real fine_area_error =
            std::abs(fine.summary.measure - expected_area);

        EXPECT_LT(fine_volume_error, 0.75 * coarse_volume_error);
        EXPECT_LT(fine_area_error, 0.75 * coarse_area_error);
        EXPECT_EQ(fine.implicit_cut_quadrature_backend,
                  level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
        EXPECT_LE(fine.implicit_cut_fallback_cell_count,
                  coarse.implicit_cut_fallback_cell_count);
        EXPECT_EQ(fine.achieved_interface_quadrature_order, 1);
        EXPECT_EQ(fine.achieved_volume_quadrature_order, 2);
        EXPECT_GT(fine.summary.active_fragment_count,
                  coarse.summary.active_fragment_count);
    }

    {
        constexpr FE::Real axis_x = 0.65;
        constexpr FE::Real axis_y = 0.4;
        constexpr FE::Real axis_z = axis_y;
        const FE::Real expected_volume =
            FE::Real{4.0} * pi * axis_x * axis_y * axis_z / FE::Real{3.0};
        const FE::Real expected_area =
            prolateSpheroidSurfaceArea(axis_x, axis_y);
        const auto ellipsoid = [](const std::array<FE::Real, 3>& x) {
            return (x[0] * x[0]) / (axis_x * axis_x) +
                   (x[1] * x[1]) / (axis_y * axis_y) +
                   (x[2] * x[2]) / (axis_z * axis_z) - FE::Real{1.0};
        };

        const auto coarse = buildSingleHexSayeCut(ellipsoid,
                                                  /*subdivision_depth=*/2,
                                                  /*interface_order=*/2,
                                                  /*volume_order=*/2,
                                                  /*interface_marker=*/1900);
        const auto fine = buildSingleHexSayeCut(ellipsoid,
                                                /*subdivision_depth=*/5,
                                                /*interface_order=*/2,
                                                /*volume_order=*/2,
                                                /*interface_marker=*/1901);
        ASSERT_TRUE(coarse.success) << coarse.diagnostic;
        ASSERT_TRUE(fine.success) << fine.diagnostic;

        const FE::Real coarse_volume_error =
            std::abs(coarse.summary.negative_volume_measure - expected_volume);
        const FE::Real fine_volume_error =
            std::abs(fine.summary.negative_volume_measure - expected_volume);
        const FE::Real coarse_area_error =
            std::abs(coarse.summary.measure - expected_area);
        const FE::Real fine_area_error =
            std::abs(fine.summary.measure - expected_area);

        EXPECT_LT(fine_volume_error, 0.75 * coarse_volume_error);
        EXPECT_LT(fine_area_error, 0.75 * coarse_area_error);
        EXPECT_EQ(fine.implicit_cut_quadrature_backend,
                  level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle);
        EXPECT_LE(fine.implicit_cut_fallback_cell_count,
                  coarse.implicit_cut_fallback_cell_count);
        EXPECT_EQ(fine.achieved_interface_quadrature_order, 1);
        EXPECT_EQ(fine.achieved_volume_quadrature_order, 2);
        EXPECT_GT(fine.summary.active_fragment_count,
                  coarse.summary.active_fragment_count);
    }
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleRulesAssembleFixedGeometryMeasures)
{
    constexpr int interface_marker = 86;
    constexpr FE::Real radius = 0.5;
    constexpr FE::Real pi = 3.141592653589793238462643383279502884;
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad9);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 9u);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < 9u; ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            x[0] * x[0] + x[1] * x[1] - radius * radius;
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_max_subdivision_depth = 6;
    options.interface_quadrature_order = 2;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);
    ASSERT_TRUE(result.success) << result.diagnostic;

    FE::assembly::CutIntegrationContext context;
    ASSERT_NO_THROW(context.addGeneratedInterfaceDomain(result.domain));

    CutMeasureAssemblyKernel kernel;
    const auto build_context =
        [](const FE::assembly::CutRuleAssemblyRequest& request,
           FE::assembly::AssemblyContext& ctx) {
            ASSERT_NE(request.rule, nullptr);
            populateMeasureAssemblyContext(*request.rule, ctx);
        };

    FE::assembly::CutDomainAssemblyOptions volume_options;
    volume_options.include_interface_rules = false;
    volume_options.volume_marker = interface_marker;
    volume_options.volume_side = FE::geometry::CutIntegrationSide::Negative;
    const auto volume_summary =
        FE::assembly::assembleCutDomains(
            context, kernel, build_context, volume_options);

    ASSERT_GT(volume_summary.volume_rule_count, 0u);
    ASSERT_TRUE(volume_summary.hasVector());
    ASSERT_EQ(volume_summary.total_output.local_vector.size(), 1u);
    EXPECT_NEAR(volume_summary.total_output.local_vector[0],
                result.summary.negative_volume_measure,
                1.0e-12);
    EXPECT_NEAR(volume_summary.total_output.local_vector[0],
                pi * radius * radius,
                1.2e-3);

    FE::assembly::CutDomainAssemblyOptions interface_options;
    interface_options.include_volume_rules = false;
    interface_options.interface_marker = interface_marker;
    const auto interface_summary =
        FE::assembly::assembleCutDomains(
            context, kernel, build_context, interface_options);

    ASSERT_GT(interface_summary.interface_rule_count, 0u);
    ASSERT_TRUE(interface_summary.hasVector());
    ASSERT_EQ(interface_summary.total_output.local_vector.size(), 1u);
    EXPECT_NEAR(interface_summary.total_output.local_vector[0],
                result.summary.measure,
                1.0e-12);
    EXPECT_NEAR(interface_summary.total_output.local_vector[0],
                2.0 * pi * radius,
                1.0e-9);
}

TEST(LevelSetInterfaceLifecycle, BackendFactoryReturnsFailClosedDrivers)
{
    EXPECT_NO_THROW(
        (void)level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle));
    EXPECT_NO_THROW(
        (void)level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::HighOrderSubcell));
    EXPECT_NO_THROW(
        (void)level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::Auto));
    const auto& moment_fit =
        level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::MomentFit);
    EXPECT_EQ(moment_fit.kind(),
              level_set::ImplicitCutQuadratureBackend::MomentFit);
    EXPECT_STREQ(moment_fit.name(), "MomentFit");
    EXPECT_FALSE(moment_fit.supports(2, FE::ElementType::Quad9));
}

TEST(LevelSetInterfaceLifecycle, MomentFitBackendReportsUnavailableCapability)
{
    FE::interfaces::CutInterfaceDomainRequest request{};
    request.source = FE::interfaces::LevelSetInterfaceSource::fromEvaluator(
        "moment-fit-level-set", 0, 1);
    request.interface_marker = 905;
    request.interface_quadrature_order = 3;
    request.volume_quadrature_order = 3;

    level_set::ImplicitCutQuadratureBackendCellInput input{};
    input.linearized_input.parent_cell = 7;
    input.linearized_input.element_type = FE::ElementType::Quad9;
    input.linearized_input.node_coordinates = {
        std::array<FE::Real, 3>{-1.0, -1.0, 0.0},
        std::array<FE::Real, 3>{1.0, -1.0, 0.0},
        std::array<FE::Real, 3>{1.0, 1.0, 0.0},
        std::array<FE::Real, 3>{-1.0, 1.0, 0.0},
    };
    input.linearized_input.level_set_values = {-1.0, 1.0, 1.0, -1.0};

    const auto& backend =
        level_set::implicitCutQuadratureBackendDriver(
            level_set::ImplicitCutQuadratureBackend::MomentFit);
    const auto result = backend.cut(/*mesh_dimension=*/2, request, input);

    EXPECT_FALSE(result.cut.supported);
    EXPECT_EQ(result.diagnostic_status,
              level_set::ImplicitCutQuadratureDiagnosticStatus::Unsupported);
    EXPECT_EQ(result.requested_interface_quadrature_order, 3);
    EXPECT_EQ(result.requested_volume_quadrature_order, 3);
    EXPECT_EQ(result.possible_interface_quadrature_order, -1);
    EXPECT_EQ(result.possible_volume_quadrature_order, -1);
    EXPECT_EQ(result.achieved_interface_quadrature_order, -1);
    EXPECT_EQ(result.achieved_volume_quadrature_order, -1);
    EXPECT_EQ(result.verified_interface_quadrature_order, -1);
    EXPECT_EQ(result.verified_volume_quadrature_order, -1);
    EXPECT_EQ(result.volume_quadrature_point_count, 0u);
    EXPECT_EQ(result.interface_quadrature_point_count, 0u);
    EXPECT_GE(result.backend_elapsed_seconds, 0.0);
    EXPECT_EQ(result.selected_backend,
              level_set::ImplicitCutQuadratureBackend::MomentFit);
    EXPECT_NE(result.cut.diagnostic.find("capability_state=Unavailable"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("requested_interface_order=3"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("possible_interface_order=-1"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("verified_volume_order=-1"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("production_qualified=false"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("positive-weight policy"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("fallback_reason=MomentFit backend unavailable"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("root_polishing=not_performed"),
              std::string::npos);
    EXPECT_EQ(result.cut.diagnostic.find("root_finder_iterations=0"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("high_order_downgrade=false"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("volume_quadrature_points=0"),
              std::string::npos);
    EXPECT_NE(result.cut.diagnostic.find("backend_elapsed_seconds="),
              std::string::npos);
}

TEST(LevelSetInterfaceLifecycle, MomentFitConfigurationFailsClosedWithCapabilityDiagnostic)
{
    const auto mesh = std::make_shared<SingleQuadMeshAccess>(FE::ElementType::Quad9);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleQuadSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 9u);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < 9u; ++i) {
        const auto x = mesh->getNodeCoordinates(static_cast<FE::GlobalIndex>(i));
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            x[0] * x[0] + x[1] * x[1] - FE::Real{0.25};
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::MomentFit;
    options.interface_quadrature_order = 3;
    options.volume_quadrature_order = 3;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    try {
        (void)lifecycle.build(system, options, solution);
        FAIL() << "Expected unavailable MomentFit backend to fail closed";
    } catch (const std::invalid_argument& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("backend=MomentFit"), std::string::npos);
        EXPECT_NE(message.find("capability_state=Unavailable"), std::string::npos);
        EXPECT_NE(message.find("production_qualified=false"), std::string::npos);
    }
}

TEST(LevelSetInterfaceLifecycle, RejectsNonH1LevelSetField)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::L2, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NE(phi, FE::INVALID_FIELD_ID);
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.domain_id = "water-air";

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    try {
        (void)lifecycle.build(system, options, solution);
        FAIL() << "Expected non-H1 level-set field to be rejected";
    } catch (const std::invalid_argument& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("H1/C0"), std::string::npos);
    }
}

TEST(LevelSetInterfaceLifecycle, FullSideVolumeRegionSucceedsWithoutInterfaceFragment)
{
    constexpr int interface_marker = 76;
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        setFieldComponentValue(solution, system, phi, vertex, FE::Real(-1.0));
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water";
    options.tolerance = 1.0e-12;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.interface_marker, interface_marker);
    EXPECT_EQ(result.summary.active_fragment_count, 0u);
    EXPECT_EQ(result.summary.active_volume_region_count, 1u);
    EXPECT_GT(result.summary.negative_volume_measure, 0.0);
    EXPECT_EQ(result.summary.positive_volume_measure, 0.0);
}

TEST(LevelSetInterfaceLifecycle, GeneratedRulesUseReferenceCoordinatesOnPhysicalCells)
{
    constexpr int interface_marker = 79;
    const auto mesh = std::make_shared<SingleTetraMeshAccess>(
        std::vector<std::array<FE::Real, 3>>{
            std::array<FE::Real, 3>{10.0, 20.0, 30.0},
            std::array<FE::Real, 3>{12.0, 20.0, 30.0},
            std::array<FE::Real, 3>{10.0, 23.0, 30.0},
            std::array<FE::Real, 3>{10.0, 20.0, 34.0},
        });
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    setFieldComponentValue(solution, system, phi, 0, -0.5);
    setFieldComponentValue(solution, system, phi, 1, 0.5);
    setFieldComponentValue(solution, system, phi, 2, 0.5);
    setFieldComponentValue(solution, system, phi, 3, 0.5);

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.tolerance = 1.0e-12;
    options.interface_quadrature_order = 0;
    options.volume_quadrature_order = 1;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_EQ(interface_rules.size(), 1u);
    EXPECT_EQ(interface_rules.front().frame, FE::geometry::CutGeometryFrame::Reference);
    for (const auto& qp : interface_rules.front().points) {
        EXPECT_GE(qp.point[0], 0.0);
        EXPECT_GE(qp.point[1], 0.0);
        EXPECT_GE(qp.point[2], 0.0);
        EXPECT_LE(qp.point[0] + qp.point[1] + qp.point[2], 1.0);
    }

    const auto volume_rules = result.domain.volumeQuadratureRules();
    ASSERT_EQ(volume_rules.size(), 2u);
    FE::Real measure = 0.0;
    for (const auto& rule : volume_rules) {
        EXPECT_EQ(rule.frame, FE::geometry::CutGeometryFrame::Reference);
        measure += rule.measure;
        for (const auto& qp : rule.points) {
            EXPECT_GE(qp.point[0], 0.0);
            EXPECT_GE(qp.point[1], 0.0);
            EXPECT_GE(qp.point[2], 0.0);
            EXPECT_LE(qp.point[0] + qp.point[1] + qp.point[2], 1.0);
        }
    }
    EXPECT_NEAR(measure, FE::Real(1.0) / FE::Real(6.0), 1.0e-12);
}

TEST(LevelSetInterfaceLifecycle, SayeHyperrectangleReferenceRulesMapToCurvedHexGeometry)
{
    constexpr int interface_marker = 94;
    constexpr FE::Real sx = 1.25;
    constexpr FE::Real sy = 0.75;
    constexpr FE::Real sz = 1.5;
    constexpr FE::Real cut_zeta = 0.125;
    constexpr FE::Real physical_jacobian = sx * sy * sz;
    constexpr FE::Real reference_negative_volume = 4.0 * (1.0 + cut_zeta);
    constexpr FE::Real reference_positive_volume = 4.0 * (1.0 - cut_zeta);
    const auto mesh = std::make_shared<SingleHexMeshAccess>(FE::ElementType::Hex27);
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleHexSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    const auto& field_dofs = system.fieldDofHandler(phi);
    const auto cell_dofs = field_dofs.getCellDofs(0);
    ASSERT_GE(cell_dofs.size(), 27u);
    const auto offset = system.fieldDofOffset(phi);
    for (std::size_t i = 0; i < 27u; ++i) {
        const auto xi =
            FE::basis::ReferenceNodeLayout::get_node_coords(FE::ElementType::Hex27, i);
        solution[static_cast<std::size_t>(offset + cell_dofs[i])] =
            xi[2] - cut_zeta;
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.geometry_mode =
        level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    options.implicit_cut_quadrature_backend =
        level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
    options.implicit_cut_max_subdivision_depth = 3;
    options.interface_quadrature_order = 1;
    options.volume_quadrature_order = 2;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    ASSERT_NEAR(result.summary.negative_volume_measure,
                reference_negative_volume,
                1.0e-12);
    ASSERT_NEAR(result.summary.positive_volume_measure,
                reference_positive_volume,
                1.0e-12);
    ASSERT_NEAR(result.summary.measure, 4.0, 1.0e-12);

    const auto mapping = makeCurvedHex27Mapping();
    ASSERT_FALSE(mapping->isAffine());

    FE::Real physical_negative_volume = 0.0;
    FE::Real physical_positive_volume = 0.0;
    for (const auto& rule : result.domain.volumeQuadratureRules()) {
        EXPECT_EQ(rule.frame, FE::geometry::CutGeometryFrame::Reference);
        if (rule.side == FE::geometry::CutIntegrationSide::Negative) {
            physical_negative_volume += mappedVolumeMeasure(rule, *mapping);
        } else if (rule.side == FE::geometry::CutIntegrationSide::Positive) {
            physical_positive_volume += mappedVolumeMeasure(rule, *mapping);
        }
    }
    EXPECT_NEAR(physical_negative_volume,
                physical_jacobian * reference_negative_volume,
                1.0e-10);
    EXPECT_NEAR(physical_positive_volume,
                physical_jacobian * reference_positive_volume,
                1.0e-10);

    FE::Real physical_interface_measure = 0.0;
    const auto interface_rules = result.domain.interfaceQuadratureRules();
    ASSERT_FALSE(interface_rules.empty());
    for (const auto& rule : interface_rules) {
        EXPECT_EQ(rule.frame, FE::geometry::CutGeometryFrame::Reference);
        EXPECT_EQ(rule.provenance.implicit_quadrature_backend,
                  "SayeHyperrectangle");
        EXPECT_EQ(rule.provenance.requested_quadrature_order, 1);
        EXPECT_EQ(rule.provenance.achieved_quadrature_order, 1);
        physical_interface_measure += mappedInterfaceMeasure(rule, *mapping);
    }
    EXPECT_NE(physical_interface_measure, result.summary.measure);
    EXPECT_GT(physical_interface_measure, sx * sy * 4.0);
    EXPECT_NEAR(physical_interface_measure, expectedCurvedHexMidplaneArea(), 5.0e-3);
}

TEST(LevelSetInterfaceLifecycle, PreservesMarkerIdentity)
{
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    const auto make_solution = [&](FE::Real offset) {
        std::vector<FE::Real> solution(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
        for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
            const auto x = mesh->getNodeCoordinates(vertex);
            setFieldComponentValue(solution, system, phi, vertex,
                                   x[0] + x[1] + x[2] - offset);
        }
        return solution;
    };

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.domain_id = "water-air";

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto initial = lifecycle.build(system, options, make_solution(0.5));
    const auto updated = lifecycle.build(system, options, make_solution(0.75));

    ASSERT_TRUE(initial.success) << initial.diagnostic;
    ASSERT_TRUE(updated.success) << updated.diagnostic;
    EXPECT_GE(initial.interface_marker, 1000000);
    EXPECT_EQ(initial.interface_marker, updated.interface_marker);
    EXPECT_EQ(initial.domain.marker(), updated.domain.marker());
    EXPECT_EQ(updated.value_revision, initial.value_revision + 1u);
}

TEST(LevelSetInterfaceLifecycle, UpdatesGeometryAfterFieldChange)
{
    constexpr int interface_marker = 74;
    const auto mesh = std::make_shared<SingleTetraMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/1, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    const auto make_solution = [&](FE::Real offset) {
        std::vector<FE::Real> solution(
            static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
        for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
            const auto x = mesh->getNodeCoordinates(vertex);
            setFieldComponentValue(solution, system, phi, vertex,
                                   x[0] + x[1] + x[2] - offset);
        }
        return solution;
    };

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto initial = lifecycle.build(system, options, make_solution(0.5));
    const auto updated = lifecycle.build(system, options, make_solution(0.75));

    ASSERT_TRUE(initial.success) << initial.diagnostic;
    ASSERT_TRUE(updated.success) << updated.diagnostic;
    EXPECT_EQ(initial.value_revision, 1u);
    EXPECT_EQ(updated.value_revision, 2u);
    EXPECT_GT(initial.summary.measure, 0.0);
    EXPECT_GT(updated.summary.measure, 0.0);
    EXPECT_NE(initial.summary.measure, updated.summary.measure);
    ASSERT_EQ(initial.domain.fragments().size(), 1u);
    ASSERT_EQ(updated.domain.fragments().size(), 1u);
    EXPECT_NE(initial.domain.fragments().front().stable_id,
              updated.domain.fragments().front().stable_id);
}

TEST(LevelSetInterfaceLifecycle, CornerLinearizedHighOrderGeometryIsRejectedByDefault)
{
    constexpr int interface_marker = 81;
    const auto mesh = std::make_shared<SingleTetra10GeometryMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2] - FE::Real(0.5));
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    try {
        (void)lifecycle.build(system, options, solution);
        FAIL() << "Expected high-order generated interface geometry to be rejected";
    } catch (const std::invalid_argument& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("corner-linearize"), std::string::npos);
    }
}

TEST(LevelSetInterfaceLifecycle, CornerLinearizedHighOrderGeometryReportsDiagnosticsWhenAllowed)
{
    constexpr int interface_marker = 82;
    const auto mesh = std::make_shared<SingleTetra10GeometryMeshAccess>();
    auto scalar_space =
        FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, /*order=*/2, /*components=*/1);

    FE::systems::FESystem system(mesh);
    const auto phi = system.addField(FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    ASSERT_NO_THROW(system.setup({}, makeSingleTetraSetupInputs()));

    std::vector<FE::Real> solution(
        static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
        const auto x = mesh->getNodeCoordinates(vertex);
        setFieldComponentValue(solution, system, phi, vertex,
                               x[0] + x[1] + x[2] - FE::Real(0.5));
    }

    level_set::LevelSetGeneratedInterfaceOptions options{};
    options.level_set_field_name = "phi";
    options.requested_interface_marker = interface_marker;
    options.domain_id = "water-air";
    options.allow_corner_linearized_geometry = true;

    level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    const auto result = lifecycle.build(system, options, solution);

    ASSERT_TRUE(result.success) << result.diagnostic;
    EXPECT_EQ(result.cell_count, 1u);
    EXPECT_EQ(result.corner_linearized_cell_count, 1u);
    EXPECT_EQ(result.max_cell_node_count, 10u);
    EXPECT_EQ(result.max_corner_node_count, 4u);
    EXPECT_EQ(result.interface_marker, interface_marker);
}
