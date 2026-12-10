/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Physics/Formulations/MeshMotion/HarmonicMeshMotionModule.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Tests/Unit/PhysicsTestHelpers.h"

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#include "Mesh/Observer/ObserverRegistry.h"
#endif

#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Auxiliary/AuxiliaryBindings.h"
#include "FE/Auxiliary/AuxiliaryInputRegistry.h"
#include "FE/Dofs/EntityDofMap.h"
#include "FE/Forms/BoundaryFunctional.h"
#include "FE/Forms/FormExpr.h"
#include "FE/Forms/JIT/LLVMJITBuildInfo.h"
#include "FE/Forms/StandardBCs.h"
#include "FE/Forms/Vocabulary.h"
#include "FE/Spaces/SpaceFactory.h"
#include "FE/Systems/BoundaryConditionManager.h"
#include "FE/Systems/BoundaryReductionService.h"
#include "FE/Systems/FormsInstaller.h"
#include "FE/Systems/MeshNormalConstraintStageMeasurements.h"
#include "FE/Systems/TimeIntegrator.h"
#include "FE/Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "FE/TimeStepping/StepIntegration.h"
#include "Interfaces/GeneratedActiveBoundaryDomain.h"
#include "Interfaces/GeneratedInterfaceBoundaryIntersectionDomain.h"
#include "Interfaces/LevelSetInterfaceBuilder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include "FE/Constraints/SmallCutAggregationConstraint.h"

using svmp::FE::systems::meshNormalConstraintStageMeasurements;

namespace {
// Every small-cut aggregation prolongation report requested in this test
// binary is also built at its closure and compared bit for bit with the
// report built on request.
[[maybe_unused]] const bool small_cut_aggregation_lazy_report_verification =
    [] {
        svmp::FE::constraints::
            setSmallCutAggregationLazyReportVerificationForTesting(true);
        return true;
    }();
} // namespace


#if FE_HAS_MPI || defined(MESH_HAS_MPI)
#  include <mpi.h>
#endif
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#  include "Mesh/Core/MeshBase.h"
#  include "Mesh/Mesh.h"
#  include "Mesh/Topology/CellShape.h"
#endif

namespace svmp::Physics::test {
namespace {

namespace mm = formulations::mesh_motion;
namespace ns = formulations::navier_stokes;

constexpr std::array<FE::Real, 8> kWetFractions{{
    FE::Real{1.0e-8},
    FE::Real{1.0e-6},
    FE::Real{1.0e-4},
    FE::Real{1.0e-2},
    FE::Real{0.1},
    FE::Real{0.25},
    FE::Real{0.49},
    FE::Real{1.0},
}};

constexpr std::array<FE::geometry::CutIntegrationSide, 2> kActiveSides{{
    FE::geometry::CutIntegrationSide::Negative,
    FE::geometry::CutIntegrationSide::Positive,
}};

constexpr FE::Real kParentBoundaryMeasure{0.5};
constexpr FE::Real kPartitionTolerance{1.0e-11};

class PartitionedSingleTetraBoundaryMesh final
    : public FE::assembly::IMeshAccess {
public:
    PartitionedSingleTetraBoundaryMesh(int marker,
                                       int rank,
                                       int size,
                                       int owner_rank,
                                       FE::Real length_scale = FE::Real{1.0},
                                       std::optional<
                                           std::array<std::uint64_t, 8>>
                                           revision_stamp = std::nullopt)
        : marker_(marker)
        , rank_(rank)
        , size_(size)
        , owner_rank_(owner_rank)
        , revision_stamp_(std::move(revision_stamp))
    {
        nodes_ = {{
            {{0.0, 0.0, 0.0}},
            {{length_scale, 0.0, 0.0}},
            {{0.0, length_scale, 0.0}},
            {{0.0, 0.0, length_scale}},
        }};
        cell_ = {{0, 1, 2, 3}};
    }

    void enforcePartitionOwnership() { enforce_partition_ = true; }

    [[nodiscard]] FE::GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override
    {
        return ownsCell() ? 1 : 0;
    }
    [[nodiscard]] FE::GlobalIndex numVertices() const override { return 4; }
    [[nodiscard]] FE::GlobalIndex numOwnedVertices() const override
    {
        return ownsCell() ? 4 : 0;
    }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override { return 1; }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool revisionTrackingAvailable() const override { return true; }
    [[nodiscard]] std::uint64_t geometryRevision() const override
    {
        return revision_stamp_.has_value() ? (*revision_stamp_)[0] : 1u;
    }
    [[nodiscard]] std::uint64_t topologyRevision() const override
    {
        return revision_stamp_.has_value() ? (*revision_stamp_)[1] : 1u;
    }
    [[nodiscard]] std::uint64_t ownershipRevision() const override
    {
        return revision_stamp_.has_value()
                   ? (*revision_stamp_)[2]
                   : (enforce_partition_ ? 2u : 1u);
    }
    [[nodiscard]] std::uint64_t numberingRevision() const override
    {
        return revision_stamp_.has_value() ? (*revision_stamp_)[3] : 0u;
    }
    [[nodiscard]] std::uint64_t fieldLayoutRevision() const override
    {
        return revision_stamp_.has_value() ? (*revision_stamp_)[4] : 0u;
    }
    [[nodiscard]] std::uint64_t labelRevision() const override
    {
        return revision_stamp_.has_value() ? (*revision_stamp_)[5] : 0u;
    }
    [[nodiscard]] std::uint64_t activeConfigurationEpoch() const override
    {
        return revision_stamp_.has_value() ? (*revision_stamp_)[6] : 0u;
    }
    [[nodiscard]] std::uint64_t coordinateConfigurationKey() const override
    {
        return revision_stamp_.has_value() ? (*revision_stamp_)[7] : 0u;
    }
    [[nodiscard]] bool cellIdsAreDense() const override { return true; }
    [[nodiscard]] bool globalEntityIdsAvailable() const override { return true; }
    [[nodiscard]] FE::GlobalIndex getCellGlobalId(
        FE::GlobalIndex /*cell_id*/) const override
    {
        return 1701;
    }
    [[nodiscard]] FE::GlobalIndex getBoundaryFaceGlobalId(
        FE::GlobalIndex /*face_id*/) const override
    {
        return 2701;
    }
    [[nodiscard]] int parallelRank() const override { return rank_; }
    [[nodiscard]] int parallelSize() const override { return size_; }
    [[nodiscard]] int getCellOwnerRank(
        FE::GlobalIndex /*cell_id*/) const override
    {
        return owner_rank_;
    }
    [[nodiscard]] int getBoundaryFaceOwnerRank(
        FE::GlobalIndex /*face_id*/,
        FE::GlobalIndex /*parent_cell*/) const override
    {
        return owner_rank_;
    }
    [[nodiscard]] bool isOwnedCell(
        FE::GlobalIndex /*cell_id*/) const override
    {
        return ownsCell();
    }
    [[nodiscard]] FE::ElementType getCellType(
        FE::GlobalIndex /*cell_id*/) const override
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
        std::vector<std::array<FE::Real, 3>>& coordinates) const override
    {
        coordinates.assign(nodes_.begin(), nodes_.end());
    }
    [[nodiscard]] bool supportsCoordinateFrame(
        FE::assembly::CoordinateFrame frame) const override
    {
        return frame == FE::assembly::CoordinateFrame::Active ||
               frame == FE::assembly::CoordinateFrame::Reference ||
               frame == FE::assembly::CoordinateFrame::Current;
    }
    void getCellCoordinates(
        FE::GlobalIndex /*cell_id*/,
        FE::assembly::CoordinateFrame /*frame*/,
        std::vector<std::array<FE::Real, 3>>& coordinates) const override
    {
        coordinates.assign(nodes_.begin(), nodes_.end());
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
        return marker_;
    }
    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }
    void forEachCell(
        std::function<void(FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }
    void forEachOwnedCell(
        std::function<void(FE::GlobalIndex)> callback) const override
    {
        if (ownsCell()) {
            callback(0);
        }
    }
    void forEachBoundaryFace(
        int marker,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> callback)
        const override
    {
        if (marker < 0 || marker == marker_) {
            callback(0, 0);
        }
    }
    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex,
                           FE::GlobalIndex,
                           FE::GlobalIndex)> /*callback*/) const override
    {
    }

private:
    [[nodiscard]] bool ownsCell() const
    {
        return !enforce_partition_ || rank_ == owner_rank_;
    }

    int marker_{-1};
    int rank_{0};
    int size_{1};
    int owner_rank_{0};
    bool enforce_partition_{false};
    std::optional<std::array<std::uint64_t, 8>> revision_stamp_{};
    std::array<std::array<FE::Real, 3>, 4> nodes_{};
    std::array<FE::GlobalIndex, 4> cell_{};
};

FE::systems::SetupInputs makePartitionedSingleTetraSetupInputs(int owner_rank)
{
    auto topology = makeSingleTetraTopology();
    topology.cell_owner_ranks = {owner_rank};
    FE::systems::SetupInputs inputs;
    inputs.topology_override = std::move(topology);
    return inputs;
}

constexpr int kChannelInletMarker{241};
constexpr int kChannelOutletMarker{242};
constexpr int kChannelSideWallMarker{243};
constexpr int kChannelOtherWallMarker{244};

enum class ChannelPartition {
    Serial,
    XSlab,
    RoundRobin,
};

class StructuredChannelBoundaryMesh final
    : public FE::assembly::IMeshAccess {
public:
    StructuredChannelBoundaryMesh(int cells_per_unit_length,
                                  int rank,
                                  int size,
                                  ChannelPartition partition)
        : n_(cells_per_unit_length)
        , nx_(2 * cells_per_unit_length)
        , ny_(cells_per_unit_length)
        , nz_(cells_per_unit_length)
        , rank_(rank)
        , size_(size)
        , partition_(partition)
    {
        if (n_ < 1 || rank_ < 0 || size_ < 1 || rank_ >= size_) {
            throw std::invalid_argument(
                "structured sharp-boundary channel dimensions are invalid");
        }

        nodes_.resize(static_cast<std::size_t>(
            (nx_ + 1) * (ny_ + 1) * (nz_ + 1)));
        for (int k = 0; k <= nz_; ++k) {
            for (int j = 0; j <= ny_; ++j) {
                for (int i = 0; i <= nx_; ++i) {
                    nodes_[static_cast<std::size_t>(nodeId(i, j, k))] = {{
                        static_cast<FE::Real>(i) /
                            static_cast<FE::Real>(n_),
                        static_cast<FE::Real>(j) /
                            static_cast<FE::Real>(n_),
                        static_cast<FE::Real>(k) /
                            static_cast<FE::Real>(n_),
                    }};
                }
            }
        }

        cells_.reserve(static_cast<std::size_t>(
            6 * nx_ * ny_ * nz_));
        cell_owner_ranks_.reserve(cells_.capacity());
        for (int k = 0; k < nz_; ++k) {
            for (int j = 0; j < ny_; ++j) {
                for (int i = 0; i < nx_; ++i) {
                    const FE::GlobalIndex v000 = nodeId(i, j, k);
                    const FE::GlobalIndex v100 = nodeId(i + 1, j, k);
                    const FE::GlobalIndex v010 = nodeId(i, j + 1, k);
                    const FE::GlobalIndex v110 = nodeId(i + 1, j + 1, k);
                    const FE::GlobalIndex v001 = nodeId(i, j, k + 1);
                    const FE::GlobalIndex v101 = nodeId(i + 1, j, k + 1);
                    const FE::GlobalIndex v011 = nodeId(i, j + 1, k + 1);
                    const FE::GlobalIndex v111 =
                        nodeId(i + 1, j + 1, k + 1);
                    const std::array<std::array<FE::GlobalIndex, 4>, 6>
                        cube_cells{{
                            {{v000, v100, v110, v111}},
                            {{v000, v100, v101, v111}},
                            {{v000, v010, v110, v111}},
                            {{v000, v010, v011, v111}},
                            {{v000, v001, v101, v111}},
                            {{v000, v001, v011, v111}},
                        }};
                    for (std::size_t local_tet = 0;
                         local_tet < cube_cells.size();
                         ++local_tet) {
                        cells_.push_back(cube_cells[local_tet]);
                        cell_owner_ranks_.push_back(
                            cellOwner(i, j, k, local_tet));
                    }
                }
            }
        }

        struct FaceCandidate {
            FE::GlobalIndex parent_cell{0};
            FE::LocalIndex local_face{0};
            int incidence_count{0};
        };
        constexpr std::array<std::array<std::size_t, 3>, 4>
            local_face_corners{{
                {{0u, 2u, 1u}},
                {{0u, 1u, 3u}},
                {{1u, 2u, 3u}},
                {{2u, 0u, 3u}},
            }};
        std::map<std::array<FE::GlobalIndex, 3>, FaceCandidate>
            face_candidates;
        for (FE::GlobalIndex cell = 0; cell < numCells(); ++cell) {
            const auto& vertices =
                cells_[static_cast<std::size_t>(cell)];
            for (std::size_t local_face = 0u;
                 local_face < local_face_corners.size();
                 ++local_face) {
                std::array<FE::GlobalIndex, 3> key{{
                    vertices[local_face_corners[local_face][0]],
                    vertices[local_face_corners[local_face][1]],
                    vertices[local_face_corners[local_face][2]],
                }};
                std::sort(key.begin(), key.end());
                auto [entry, inserted] = face_candidates.emplace(
                    key,
                    FaceCandidate{
                        .parent_cell = cell,
                        .local_face =
                            static_cast<FE::LocalIndex>(local_face),
                        .incidence_count = 1,
                    });
                if (!inserted) {
                    ++entry->second.incidence_count;
                }
            }
        }
        for (const auto& [vertices, candidate] : face_candidates) {
            if (candidate.incidence_count != 1) {
                continue;
            }
            boundary_faces_.push_back(BoundaryFace{
                .parent_cell = candidate.parent_cell,
                .local_face = candidate.local_face,
                .marker = boundaryMarker(vertices),
            });
        }

        vertex_owner_ranks_.assign(nodes_.size(), size_);
        for (std::size_t cell = 0u; cell < cells_.size(); ++cell) {
            const int owner = cell_owner_ranks_[cell];
            for (const auto vertex : cells_[cell]) {
                auto& vertex_owner =
                    vertex_owner_ranks_[static_cast<std::size_t>(vertex)];
                vertex_owner = std::min(vertex_owner, owner);
            }
        }
    }

    void enforcePartitionOwnership() { enforce_partition_ = true; }

    [[nodiscard]] FE::GlobalIndex numCells() const override
    {
        return static_cast<FE::GlobalIndex>(cells_.size());
    }
    [[nodiscard]] FE::GlobalIndex numOwnedCells() const override
    {
        if (!enforce_partition_) {
            return numCells();
        }
        return static_cast<FE::GlobalIndex>(std::count(
            cell_owner_ranks_.begin(), cell_owner_ranks_.end(), rank_));
    }
    [[nodiscard]] FE::GlobalIndex numVertices() const override
    {
        return static_cast<FE::GlobalIndex>(nodes_.size());
    }
    [[nodiscard]] FE::GlobalIndex numOwnedVertices() const override
    {
        if (!enforce_partition_) {
            return numVertices();
        }
        return static_cast<FE::GlobalIndex>(std::count(
            vertex_owner_ranks_.begin(), vertex_owner_ranks_.end(), rank_));
    }
    [[nodiscard]] FE::GlobalIndex numBoundaryFaces() const override
    {
        return static_cast<FE::GlobalIndex>(boundary_faces_.size());
    }
    [[nodiscard]] FE::GlobalIndex numInteriorFaces() const override
    {
        return 0;
    }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool revisionTrackingAvailable() const override
    {
        return true;
    }
    [[nodiscard]] std::uint64_t geometryRevision() const override
    {
        return 31u;
    }
    [[nodiscard]] std::uint64_t topologyRevision() const override
    {
        return static_cast<std::uint64_t>(32 + n_);
    }
    [[nodiscard]] std::uint64_t ownershipRevision() const override
    {
        return static_cast<std::uint64_t>(
            40 + static_cast<int>(partition_));
    }
    [[nodiscard]] bool cellIdsAreDense() const override { return true; }
    [[nodiscard]] bool globalEntityIdsAvailable() const override
    {
        return true;
    }
    [[nodiscard]] FE::GlobalIndex getCellGlobalId(
        FE::GlobalIndex cell_id) const override
    {
        return 17000 + cell_id;
    }
    [[nodiscard]] FE::GlobalIndex getBoundaryFaceGlobalId(
        FE::GlobalIndex face_id) const override
    {
        return 27000 + face_id;
    }
    [[nodiscard]] int parallelRank() const override { return rank_; }
    [[nodiscard]] int parallelSize() const override { return size_; }
    [[nodiscard]] int getCellOwnerRank(
        FE::GlobalIndex cell_id) const override
    {
        return cell_owner_ranks_.at(
            static_cast<std::size_t>(cell_id));
    }
    [[nodiscard]] int getBoundaryFaceOwnerRank(
        FE::GlobalIndex face_id,
        FE::GlobalIndex parent_cell) const override
    {
        const auto& face =
            boundary_faces_.at(static_cast<std::size_t>(face_id));
        if (face.parent_cell != parent_cell) {
            throw std::invalid_argument(
                "structured channel boundary parent-cell mismatch");
        }
        return getCellOwnerRank(parent_cell);
    }
    [[nodiscard]] bool isOwnedCell(
        FE::GlobalIndex cell_id) const override
    {
        return !enforce_partition_ ||
               getCellOwnerRank(cell_id) == rank_;
    }
    [[nodiscard]] FE::ElementType getCellType(
        FE::GlobalIndex /*cell_id*/) const override
    {
        return FE::ElementType::Tetra4;
    }
    void getCellNodes(
        FE::GlobalIndex cell_id,
        std::vector<FE::GlobalIndex>& nodes) const override
    {
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_id));
        nodes.assign(cell.begin(), cell.end());
    }
    [[nodiscard]] std::array<FE::Real, 3> getNodeCoordinates(
        FE::GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }
    void getCellCoordinates(
        FE::GlobalIndex cell_id,
        std::vector<std::array<FE::Real, 3>>& coordinates) const override
    {
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_id));
        coordinates.resize(cell.size());
        for (std::size_t i = 0u; i < cell.size(); ++i) {
            coordinates[i] =
                nodes_.at(static_cast<std::size_t>(cell[i]));
        }
    }
    [[nodiscard]] FE::LocalIndex getLocalFaceIndex(
        FE::GlobalIndex face_id,
        FE::GlobalIndex cell_id) const override
    {
        const auto& face =
            boundary_faces_.at(static_cast<std::size_t>(face_id));
        if (face.parent_cell != cell_id) {
            throw std::invalid_argument(
                "structured channel local-face parent mismatch");
        }
        return face.local_face;
    }
    [[nodiscard]] int getBoundaryFaceMarker(
        FE::GlobalIndex face_id) const override
    {
        return boundary_faces_.at(
            static_cast<std::size_t>(face_id)).marker;
    }
    [[nodiscard]] std::pair<FE::GlobalIndex, FE::GlobalIndex>
    getInteriorFaceCells(FE::GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }
    void forEachCell(
        std::function<void(FE::GlobalIndex)> callback) const override
    {
        for (FE::GlobalIndex cell = 0; cell < numCells(); ++cell) {
            callback(cell);
        }
    }
    void forEachOwnedCell(
        std::function<void(FE::GlobalIndex)> callback) const override
    {
        for (FE::GlobalIndex cell = 0; cell < numCells(); ++cell) {
            if (isOwnedCell(cell)) {
                callback(cell);
            }
        }
    }
    void forEachBoundaryFace(
        int marker,
        std::function<void(FE::GlobalIndex, FE::GlobalIndex)> callback)
        const override
    {
        for (FE::GlobalIndex face = 0;
             face < numBoundaryFaces();
             ++face) {
            const auto& record =
                boundary_faces_[static_cast<std::size_t>(face)];
            if (marker < 0 || record.marker == marker) {
                callback(face, record.parent_cell);
            }
        }
    }
    void forEachInteriorFace(
        std::function<void(FE::GlobalIndex,
                           FE::GlobalIndex,
                           FE::GlobalIndex)> /*callback*/) const override
    {
    }

    [[nodiscard]] int cellsPerUnitLength() const noexcept { return n_; }
    [[nodiscard]] std::span<const int> cellOwnerRanks() const noexcept
    {
        return cell_owner_ranks_;
    }

    [[nodiscard]] FE::Real boundaryFaceMeasure(
        FE::GlobalIndex face_id) const
    {
        constexpr std::array<std::array<std::size_t, 3>, 4>
            local_face_corners{{
                {{0u, 2u, 1u}},
                {{0u, 1u, 3u}},
                {{1u, 2u, 3u}},
                {{2u, 0u, 3u}},
            }};
        const auto& face =
            boundary_faces_.at(static_cast<std::size_t>(face_id));
        const auto& cell =
            cells_.at(static_cast<std::size_t>(face.parent_cell));
        const auto& corners = local_face_corners.at(
            static_cast<std::size_t>(face.local_face));
        const auto& a =
            nodes_.at(static_cast<std::size_t>(cell[corners[0]]));
        const auto& b =
            nodes_.at(static_cast<std::size_t>(cell[corners[1]]));
        const auto& c =
            nodes_.at(static_cast<std::size_t>(cell[corners[2]]));
        const std::array<FE::Real, 3> ab{{
            b[0] - a[0], b[1] - a[1], b[2] - a[2]}};
        const std::array<FE::Real, 3> ac{{
            c[0] - a[0], c[1] - a[1], c[2] - a[2]}};
        const std::array<FE::Real, 3> cross{{
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        }};
        return FE::Real{0.5} *
               std::sqrt(cross[0] * cross[0] +
                         cross[1] * cross[1] +
                         cross[2] * cross[2]);
    }

    [[nodiscard]] FE::Real boundaryMarkerMeasure(int marker) const
    {
        FE::Real measure{0.0};
        for (FE::GlobalIndex face = 0;
             face < numBoundaryFaces();
             ++face) {
            if (getBoundaryFaceMarker(face) == marker) {
                measure += boundaryFaceMeasure(face);
            }
        }
        return measure;
    }

private:
    struct BoundaryFace {
        FE::GlobalIndex parent_cell{0};
        FE::LocalIndex local_face{0};
        int marker{-1};
    };

    [[nodiscard]] FE::GlobalIndex nodeId(int i, int j, int k) const
    {
        return static_cast<FE::GlobalIndex>(
            i + (nx_ + 1) * (j + (ny_ + 1) * k));
    }

    [[nodiscard]] int cellOwner(
        int i,
        int j,
        int k,
        std::size_t local_tet) const
    {
        if (partition_ == ChannelPartition::Serial || size_ == 1) {
            return 0;
        }
        if (partition_ == ChannelPartition::XSlab) {
            return std::min(size_ - 1, (i * size_) / nx_);
        }
        const std::size_t cube = static_cast<std::size_t>(
            i + nx_ * (j + ny_ * k));
        return static_cast<int>((6u * cube + local_tet) %
                                static_cast<std::size_t>(size_));
    }

    [[nodiscard]] int boundaryMarker(
        const std::array<FE::GlobalIndex, 3>& vertices) const
    {
        const auto all_on = [&](int component, FE::Real value) {
            return std::all_of(
                vertices.begin(),
                vertices.end(),
                [&](FE::GlobalIndex vertex) {
                    return std::abs(
                               nodes_[static_cast<std::size_t>(vertex)]
                                     [static_cast<std::size_t>(component)] -
                               value) <= FE::Real{1.0e-14};
                });
        };
        if (all_on(0, FE::Real{0.0})) {
            return kChannelInletMarker;
        }
        if (all_on(0, FE::Real{2.0})) {
            return kChannelOutletMarker;
        }
        if (all_on(2, FE::Real{0.0})) {
            return kChannelSideWallMarker;
        }
        return kChannelOtherWallMarker;
    }

    int n_{1};
    int nx_{2};
    int ny_{1};
    int nz_{1};
    int rank_{0};
    int size_{1};
    ChannelPartition partition_{ChannelPartition::Serial};
    bool enforce_partition_{false};
    std::vector<std::array<FE::Real, 3>> nodes_{};
    std::vector<std::array<FE::GlobalIndex, 4>> cells_{};
    std::vector<int> cell_owner_ranks_{};
    std::vector<int> vertex_owner_ranks_{};
    std::vector<BoundaryFace> boundary_faces_{};
};

FE::systems::SetupInputs makeStructuredChannelSetupInputs(
    const StructuredChannelBoundaryMesh& mesh,
    int rank,
    int size)
{
    FE::dofs::MeshTopologyInfo topology;
    topology.n_cells = mesh.numCells();
    topology.n_vertices = mesh.numVertices();
    topology.dim = 3;
    topology.cell2vertex_offsets.resize(
        static_cast<std::size_t>(topology.n_cells) + 1u, 0);
    topology.cell2vertex_data.resize(
        static_cast<std::size_t>(4 * topology.n_cells), 0);
    std::vector<FE::GlobalIndex> nodes;
    for (FE::GlobalIndex cell = 0; cell < topology.n_cells; ++cell) {
        topology.cell2vertex_offsets[static_cast<std::size_t>(cell)] =
            static_cast<FE::MeshOffset>(4 * cell);
        mesh.getCellNodes(cell, nodes);
        if (nodes.size() != 4u) {
            throw std::runtime_error(
                "structured channel topology requires Tetra4 cells");
        }
        for (std::size_t local = 0u; local < 4u; ++local) {
            topology.cell2vertex_data[static_cast<std::size_t>(
                4 * cell + static_cast<FE::GlobalIndex>(local))] =
                static_cast<FE::MeshIndex>(nodes[local]);
        }
    }
    topology.cell2vertex_offsets.back() =
        static_cast<FE::MeshOffset>(4 * topology.n_cells);
    topology.vertex_gids.resize(
        static_cast<std::size_t>(topology.n_vertices), 0);
    for (FE::GlobalIndex vertex = 0;
         vertex < topology.n_vertices;
         ++vertex) {
        topology.vertex_gids[static_cast<std::size_t>(vertex)] =
            static_cast<FE::dofs::gid_t>(vertex);
    }
    topology.cell_gids.resize(
        static_cast<std::size_t>(topology.n_cells), 0);
    topology.cell_owner_ranks.assign(
        mesh.cellOwnerRanks().begin(), mesh.cellOwnerRanks().end());
    for (FE::GlobalIndex cell = 0; cell < topology.n_cells; ++cell) {
        topology.cell_gids[static_cast<std::size_t>(cell)] =
            static_cast<FE::dofs::gid_t>(cell);
    }
    for (int neighbor = 0; neighbor < size; ++neighbor) {
        if (neighbor != rank) {
            topology.neighbor_ranks.push_back(neighbor);
        }
    }
    FE::systems::SetupInputs inputs;
    inputs.topology_override = std::move(topology);
    return inputs;
}

std::shared_ptr<FE::spaces::FunctionSpace> makeVelocitySpace(
    const std::shared_ptr<const FE::assembly::IMeshAccess>& mesh)
{
    return FE::spaces::VectorSpace(
        FE::spaces::SpaceType::H1, mesh, 1, 3);
}

std::shared_ptr<FE::spaces::FunctionSpace> makePressureSpace(
    const std::shared_ptr<const FE::assembly::IMeshAccess>& mesh)
{
    return FE::spaces::Space(FE::spaces::SpaceType::H1, mesh, 1, 1);
}

ns::IncompressibleNavierStokesVMSOptions baseOptions()
{
    ns::IncompressibleNavierStokesVMSOptions options;
    options.velocity_field_name = "u";
    options.pressure_field_name = "p";
    options.density = 1.0;
    options.viscosity = 0.01;
    options.enable_convection = false;
    options.enable_vms = false;
    options.jit_policy.enable = false;
    return options;
}

using FreeSurfaceContactLine =
    ns::IncompressibleNavierStokesVMSOptions::FreeSurfaceContactLine;

FreeSurfaceContactLine dynamicContactLine(int wall_marker)
{
    return FreeSurfaceContactLine{
        .configuration = FreeSurfaceContactLine::DynamicRenE{
            .wall_boundary_marker = wall_marker,
            .contact_line_marker = -1,
            .equilibrium_contact_angle_radians =
                FE::Real{1.57079632679489661923},
            .wall_normal = {0.0, 0.0, -1.0},
            .mobility = 0.5,
            .slip_length = 0.2,
        },
    };
}

int stableContactMarker(FE::FieldId level_set_field,
                        int interface_marker,
                        int wall_marker)
{
    FE::interfaces::GeneratedInterfaceBoundaryIntersectionMarkerKey key{};
    key.source = FE::interfaces::LevelSetInterfaceSource::fromField(
        level_set_field);
    key.domain_id = "free_surface";
    key.interface_marker = interface_marker;
    key.boundary_marker = wall_marker;
    return FE::interfaces::stableGeneratedInterfaceBoundaryIntersectionMarker(
        key);
}

std::vector<FE::Real> affineScalarTetraCoefficients(
    FE::Real offset,
    const std::array<FE::Real, 3>& gradient)
{
    return {
        offset,
        offset + gradient[0],
        offset + gradient[1],
        offset + gradient[2],
    };
}

void setFieldComponentValue(std::vector<FE::Real>& solution,
                            const FE::systems::FESystem& system,
                            FE::FieldId field,
                            FE::GlobalIndex vertex,
                            int component,
                            FE::Real value)
{
    const auto& handler = system.fieldDofHandler(field);
    const auto offset = system.fieldDofOffset(field);
    const auto* entity_map = handler.getEntityDofMap();
    if (entity_map == nullptr) {
        throw std::runtime_error(
            "sharp-boundary field has no entity DOF map");
    }
    const auto dofs = entity_map->getVertexDofs(vertex);
    if (component < 0 ||
        static_cast<std::size_t>(component) >= dofs.size()) {
        throw std::runtime_error(
            "sharp-boundary field component is out of range");
    }
    const auto index = static_cast<std::size_t>(
        offset + dofs[static_cast<std::size_t>(component)]);
    if (index >= solution.size()) {
        throw std::runtime_error(
            "sharp-boundary field DOF is out of range");
    }
    solution[index] = value;
}

void setPrescribedVertexValue(
    std::vector<FE::Real>& coefficients,
    const FE::systems::FESystem& system,
    FE::FieldId field,
    FE::GlobalIndex vertex,
    FE::Real value)
{
    const auto& handler = system.fieldDofHandler(field);
    const auto* entity_map = handler.getEntityDofMap();
    if (entity_map == nullptr) {
        throw std::runtime_error(
            "structured channel prescribed field has no entity DOF map");
    }
    const auto dofs = entity_map->getVertexDofs(vertex);
    if (dofs.size() != 1u ||
        static_cast<std::size_t>(dofs.front()) >= coefficients.size()) {
        throw std::runtime_error(
            "structured channel prescribed vertex DOF is invalid");
    }
    coefficients[static_cast<std::size_t>(dofs.front())] = value;
}

struct StructuredChannelGeometry {
    std::shared_ptr<FE::assembly::CutIntegrationContext> context{};
    std::array<FE::Real, 3> active_measures{};
    std::array<FE::Real, 3> parent_measures{};
    std::array<std::size_t, 3> active_rule_counts{};
    std::array<int, 3> active_markers{};
};

StructuredChannelGeometry makeStructuredChannelGeometry(
    const StructuredChannelBoundaryMesh& mesh,
    FE::FieldId level_set_field,
    int interface_marker,
    FE::Real interface_height,
    FE::geometry::CutIntegrationSide active_side)
{
    namespace interfaces = FE::interfaces;
    if (!std::isfinite(interface_height) ||
        interface_height <= FE::Real{0.0} ||
        interface_height >= FE::Real{1.0}) {
        throw std::invalid_argument(
            "structured channel interface height must lie in (0,1)");
    }

    constexpr std::uint64_t source_revision = 71u;
    constexpr std::uint64_t quadrature_policy_key = 73u;
    interfaces::CutInterfaceDomainRequest interface_request;
    interface_request.source =
        interfaces::LevelSetInterfaceSource::fromField(
            level_set_field, 0u, source_revision);
    interface_request.interface_marker = interface_marker;
    interface_request.tolerance = FE::Real{1.0e-12};
    interface_request.quadrature_order = 2;
    interface_request.interface_quadrature_order = 1;
    interface_request.volume_quadrature_order = 2;
    interface_request.mesh_geometry_revision = mesh.geometryRevision();
    interface_request.mesh_topology_revision = mesh.topologyRevision();
    interface_request.ownership_revision = mesh.ownershipRevision();
    interface_request.quadrature_policy_key = quadrature_policy_key;
    interface_request.implicit_geometry_mode = "LinearCorner";
    interface_request.implicit_quadrature_backend = "LinearCorner";
    interface_request.implicit_fallback_status = "None";

    interfaces::LevelSetInterfaceDomain interface_domain(
        interface_request);
    std::uint64_t stable_id = 1001u;
    std::vector<FE::GlobalIndex> cell_nodes;
    for (FE::GlobalIndex cell = 0; cell < mesh.numCells(); ++cell) {
        interfaces::LevelSetCellCutInput input;
        input.parent_cell = cell;
        input.element_type = FE::ElementType::Tetra4;
        input.node_coordinates = {
            {{0.0, 0.0, 0.0}},
            {{1.0, 0.0, 0.0}},
            {{0.0, 1.0, 0.0}},
            {{0.0, 0.0, 1.0}},
        };
        mesh.getCellNodes(cell, cell_nodes);
        input.level_set_values.reserve(cell_nodes.size());
        for (const auto vertex : cell_nodes) {
            input.level_set_values.push_back(
                mesh.getNodeCoordinates(vertex)[1] - interface_height);
        }
        auto cut = interfaces::cutLinearLevelSetCell3D(
            interface_request, input);
        if (!cut.supported) {
            throw std::runtime_error(
                "structured channel cut is unsupported: " +
                cut.diagnostic);
        }
        for (auto& fragment : cut.fragments) {
            fragment.parent_cell_global_id =
                mesh.getCellGlobalId(cell);
            fragment.owner_rank = mesh.getCellOwnerRank(cell);
            fragment.stable_id = stable_id++;
            if (fragment.implicit_quadrature_backend.empty()) {
                fragment.implicit_quadrature_backend = "LinearCorner";
            }
            if (fragment.implicit_fallback_status.empty()) {
                fragment.implicit_fallback_status = "None";
            }
            interface_domain.addFragment(std::move(fragment));
        }
        for (auto& region : cut.volume_regions) {
            region.parent_cell_global_id = mesh.getCellGlobalId(cell);
            region.owner_rank = mesh.getCellOwnerRank(cell);
            region.stable_id = stable_id++;
            if (region.implicit_quadrature_backend.empty()) {
                region.implicit_quadrature_backend = "LinearCorner";
            }
            if (region.implicit_fallback_status.empty()) {
                region.implicit_fallback_status = "None";
            }
            interface_domain.addVolumeRegion(std::move(region));
        }
    }

    auto context =
        std::make_shared<FE::assembly::CutIntegrationContext>();
    context->addGeneratedInterfaceDomain(interface_domain, active_side);

    constexpr std::array<int, 3> physical_markers{{
        kChannelInletMarker,
        kChannelOutletMarker,
        kChannelSideWallMarker,
    }};
    StructuredChannelGeometry result;
    result.context = context;
    for (std::size_t role = 0u;
         role < physical_markers.size();
         ++role) {
        const int boundary_marker = physical_markers[role];
        interfaces::GeneratedInterfaceBoundaryIntersectionMarkerKey
            contact_key{};
        contact_key.source = interface_request.source;
        contact_key.domain_id = "free_surface";
        contact_key.interface_marker = interface_marker;
        contact_key.boundary_marker = boundary_marker;

        interfaces::GeneratedInterfaceBoundaryIntersectionRequest
            contact_request;
        contact_request.source = interface_request.source;
        contact_request.generated_domain_id = "free_surface";
        contact_request.interface_marker = interface_marker;
        contact_request.boundary_marker = boundary_marker;
        contact_request.intersection_marker =
            interfaces::
                stableGeneratedInterfaceBoundaryIntersectionMarker(
                    contact_key);
        contact_request.tolerance = interface_request.tolerance;
        contact_request.quadrature_order = 2;
        contact_request.frame = interface_request.frame;
        contact_request.mesh_geometry_revision =
            interface_request.mesh_geometry_revision;
        contact_request.mesh_topology_revision =
            interface_request.mesh_topology_revision;
        contact_request.ownership_revision =
            interface_request.ownership_revision;
        contact_request.quadrature_policy_key =
            interface_request.quadrature_policy_key;
        contact_request.source_value_revision = source_revision;
        auto contact_domain =
            interfaces::
                buildGeneratedInterfaceBoundaryIntersectionDomain(
                    std::move(contact_request),
                    interface_domain,
                    mesh);

        interfaces::GeneratedActiveBoundaryMarkerKey active_key{};
        active_key.source = interface_request.source;
        active_key.domain_id = "free_surface";
        active_key.interface_marker = interface_marker;
        active_key.boundary_marker = boundary_marker;
        active_key.side = active_side;
        const int active_marker =
            interfaces::stableGeneratedActiveBoundaryMarker(active_key);

        interfaces::GeneratedActiveBoundaryRequest active_request;
        active_request.source = interface_request.source;
        active_request.generated_domain_id = "free_surface";
        active_request.interface_marker = interface_marker;
        active_request.boundary_marker = boundary_marker;
        active_request.active_boundary_marker = active_marker;
        active_request.side = active_side;
        active_request.tolerance = interface_request.tolerance;
        active_request.quadrature_order = 2;
        active_request.frame = interface_request.frame;
        active_request.mesh_geometry_revision =
            interface_request.mesh_geometry_revision;
        active_request.mesh_topology_revision =
            interface_request.mesh_topology_revision;
        active_request.ownership_revision =
            interface_request.ownership_revision;
        active_request.quadrature_policy_key =
            interface_request.quadrature_policy_key;
        active_request.source_value_revision = source_revision;

        interfaces::GeneratedActiveBoundaryScalarField scalar_field;
        scalar_field.value_at_node =
            [&mesh, interface_height](FE::GlobalIndex vertex) {
                return mesh.getNodeCoordinates(vertex)[1] -
                       interface_height;
            };
        auto active_domain =
            interfaces::buildGeneratedActiveBoundaryDomain(
                std::move(active_request),
                interface_domain,
                contact_domain,
                mesh,
                scalar_field);
        result.parent_measures[role] =
            mesh.boundaryMarkerMeasure(boundary_marker);
        for (const auto& fragment : active_domain.fragments()) {
            if (!(fragment.parent_measure > FE::Real{0.0})) {
                throw std::runtime_error(
                    "structured sharp boundary has nonpositive reference parent measure");
            }
            const FE::Real physical_parent_measure =
                mesh.boundaryFaceMeasure(fragment.parent_face);
            result.active_measures[role] +=
                physical_parent_measure *
                fragment.measure / fragment.parent_measure;
        }
        result.active_rule_counts[role] =
            active_domain.boundaryQuadratureRules().size();
        result.active_markers[role] = active_marker;
        context->addGeneratedActiveBoundaryDomain(active_domain);
    }
    return result;
}

struct StructuredChannelOperatorScales {
    FE::Real inlet_traction{1.0};
    FE::Real outlet_pressure{1.0};
    FE::Real sidewall_nitsche_gamma{12.0};
};

struct StructuredChannelResidualSample {
    std::vector<FE::Real> residual{};
    StructuredChannelGeometry geometry{};
};

struct StructuredChannelOwnedRuleObservation {
    int rule_count{0};
    FE::Real measure{0.0};
};

class StructuredChannelAssemblyHarness {
public:
    StructuredChannelAssemblyHarness(
        int cells_per_unit_length,
        int rank,
        int size,
        ChannelPartition partition,
        StructuredChannelOperatorScales scales,
        bool serial_communicator,
        bool use_generated_boundary_nitsche = true)
        : rank_(rank)
        , size_(size)
        , scales_(scales)
        , mesh_(std::make_shared<StructuredChannelBoundaryMesh>(
              cells_per_unit_length,
              serial_communicator ? 0 : rank,
              serial_communicator ? 1 : size,
              serial_communicator ? ChannelPartition::Serial
                                  : partition))
        , system_(std::make_unique<FE::systems::FESystem>(mesh_))
    {
        auto velocity_space = makeVelocitySpace(mesh_);
        auto pressure_space = makePressureSpace(mesh_);
        auto options = baseOptions();
        options.traction_neumann.push_back(
            ns::IncompressibleNavierStokesVMSOptions::TractionNeumannBC{
                .boundary_marker = kChannelInletMarker,
                .traction = {
                    FE::Real{1.25} * scales_.inlet_traction,
                    FE::Real{-0.5} * scales_.inlet_traction,
                    FE::Real{0.75} * scales_.inlet_traction,
                },
            });
        options.pressure_outflow.push_back(
            ns::IncompressibleNavierStokesVMSOptions::PressureOutflowBC{
                .boundary_marker = kChannelOutletMarker,
                .pressure = FE::Real{1.2} * scales_.outlet_pressure,
                .backflow_beta = FE::Real{0.0},
            });
        if (use_generated_boundary_nitsche) {
            options.velocity_dirichlet_weak.push_back(
                ns::IncompressibleNavierStokesVMSOptions::VelocityDirichletBC{
                    .boundary_marker = kChannelSideWallMarker,
                    .value = {0.1, -0.05, 0.2},
                });
        } else {
            options.velocity_dirichlet.push_back(
                ns::IncompressibleNavierStokesVMSOptions::VelocityDirichletBC{
                    .boundary_marker = kChannelSideWallMarker,
                    .value = {0.1, -0.05, 0.2},
                });
        }
        options.nitsche_gamma = scales_.sidewall_nitsche_gamma;
        options.nitsche_symmetric = true;
        options.nitsche_scale_with_p = false;
        options.free_surface.push_back(
            ns::IncompressibleNavierStokesVMSOptions::FreeSurfaceBoundary{
                .implementation =
                    ns::FreeSurfaceImplementation::UnfittedLevelSet,
                .interface_marker = interface_marker_,
                .level_set_field_name = "phi_structured_channel",
                .generated_interface_domain_id = "free_surface",
                .active_domain =
                    ns::FreeSurfaceActiveDomain::LevelSetNegative,
                .surface_tension = FE::Real{0.0},
                .small_cut_aggregation = false,
            });

        level_set_ = system_->addField(FE::systems::FieldSpec{
            .name = "phi_structured_channel",
            .space = pressure_space,
            .components = 1,
            .source_kind =
                FE::systems::FieldSourceKind::PrescribedData,
        });
        ns::IncompressibleNavierStokesVMSModule module(
            velocity_space, pressure_space, std::move(options));
        module.registerOn(*system_);
        mesh_->enforcePartitionOwnership();

        velocity_ = system_->findFieldByName("u");
        pressure_ = system_->findFieldByName("p");
        if (velocity_ == FE::INVALID_FIELD_ID ||
            pressure_ == FE::INVALID_FIELD_ID) {
            throw std::runtime_error(
                "structured channel did not register fluid fields");
        }

        auto initial_geometry = makeStructuredChannelGeometry(
            *mesh_,
            level_set_,
            interface_marker_,
            FE::Real{0.37},
            FE::geometry::CutIntegrationSide::Negative);
        FE::systems::SetupOptions setup_options;
#if FE_HAS_MPI || defined(MESH_HAS_MPI)
        if (serial_communicator) {
            setup_options.dof_options.my_rank = 0;
            setup_options.dof_options.world_size = 1;
            setup_options.dof_options.mpi_comm = MPI_COMM_SELF;
        } else {
            setup_options.dof_options.my_rank = rank_;
            setup_options.dof_options.world_size = size_;
            setup_options.dof_options.mpi_comm = MPI_COMM_WORLD;
        }
#else
        (void)serial_communicator;
#endif
        system_->setup(
            setup_options,
            makeStructuredChannelSetupInputs(
                *mesh_,
                serial_communicator ? 0 : rank_,
                serial_communicator ? 1 : size_));
        system_->setCutIntegrationContext(initial_geometry.context);

        solution_.assign(
            static_cast<std::size_t>(
                system_->dofHandler().getNumDofs()),
            FE::Real{0.0});
        for (FE::GlobalIndex vertex = 0;
             vertex < mesh_->numVertices();
             ++vertex) {
            setFieldComponentValue(
                solution_, *system_, velocity_, vertex, 0, 0.4);
            setFieldComponentValue(
                solution_, *system_, velocity_, vertex, 1, -0.2);
            setFieldComponentValue(
                solution_, *system_, velocity_, vertex, 2, 0.3);
            setFieldComponentValue(
                solution_, *system_, pressure_, vertex, 0, 0.0);
        }
        previous_solution_ = solution_;
        setLevelSetCoefficients(FE::Real{0.37});
    }

    [[nodiscard]] StructuredChannelResidualSample assemble(
        FE::Real interface_height)
    {
        auto geometry = makeStructuredChannelGeometry(
            *mesh_,
            level_set_,
            interface_marker_,
            interface_height,
            FE::geometry::CutIntegrationSide::Negative);
        setLevelSetCoefficients(interface_height);
        system_->setCutIntegrationContext(geometry.context);

        const auto dof_count = system_->dofHandler().getNumDofs();
        FE::assembly::DenseVectorView residual(dof_count);
        residual.zero();
        FE::systems::SystemStateView state;
        state.dt = FE::Real{1.0};
        state.u = std::span<const FE::Real>(solution_);
        state.u_prev = std::span<const FE::Real>(previous_solution_);
        const FE::systems::BackwardDifferenceIntegrator integrator;
        const auto time_context = integrator.buildContext(1, state);
        state.time_integration = &time_context;
        FE::systems::AssemblyRequest request;
        request.op = "equations";
        request.want_matrix = false;
        request.want_vector = true;
        const auto assembly =
            system_->assemble(request, state, nullptr, &residual);
        if (!assembly.success) {
            throw std::runtime_error(
                "structured channel assembly failed: " +
                assembly.error_message);
        }

        StructuredChannelResidualSample sample;
        sample.geometry = std::move(geometry);
        sample.residual.resize(static_cast<std::size_t>(dof_count));
        for (FE::GlobalIndex row = 0; row < dof_count; ++row) {
            sample.residual[static_cast<std::size_t>(row)] =
                residual[row];
        }
        return sample;
    }

    [[nodiscard]] std::vector<FE::Real> constantVelocityProbe(
        const std::array<FE::Real, 3>& value) const
    {
        std::vector<FE::Real> probe(solution_.size(), FE::Real{0.0});
        for (FE::GlobalIndex vertex = 0;
             vertex < mesh_->numVertices();
             ++vertex) {
            for (int component = 0; component < 3; ++component) {
                setFieldComponentValue(
                    probe,
                    *system_,
                    velocity_,
                    vertex,
                    component,
                    value[static_cast<std::size_t>(component)]);
            }
        }
        return probe;
    }

    [[nodiscard]] FE::GlobalIndex cellCount() const noexcept
    {
        return mesh_->numCells();
    }

    [[nodiscard]] StructuredChannelOwnedRuleObservation observeOwnedRules(
        const StructuredChannelGeometry& geometry) const
    {
        StructuredChannelOwnedRuleObservation observation;
        observation.measure = std::accumulate(
            geometry.active_measures.begin(),
            geometry.active_measures.end(),
            FE::Real{0.0});
        for (const int marker : geometry.active_markers) {
            for (const auto* rule :
                 geometry.context->interfaceRulesForMarker(marker)) {
                if (rule != nullptr &&
                    rule->provenance.owner_rank == rank_) {
                    ++observation.rule_count;
                }
            }
        }
        return observation;
    }

private:
    void setLevelSetCoefficients(FE::Real interface_height)
    {
        const auto& handler = system_->fieldDofHandler(level_set_);
        std::vector<FE::Real> coefficients(
            static_cast<std::size_t>(handler.getNumDofs()),
            FE::Real{0.0});
        for (FE::GlobalIndex vertex = 0;
             vertex < mesh_->numVertices();
             ++vertex) {
            setPrescribedVertexValue(
                coefficients,
                *system_,
                level_set_,
                vertex,
                mesh_->getNodeCoordinates(vertex)[1] -
                    interface_height);
        }
        system_->setPrescribedFieldCoefficients(
            level_set_, std::move(coefficients));
    }

    static constexpr int interface_marker_{239};
    int rank_{0};
    int size_{1};
    StructuredChannelOperatorScales scales_{};
    std::shared_ptr<StructuredChannelBoundaryMesh> mesh_{};
    std::unique_ptr<FE::systems::FESystem> system_{};
    FE::FieldId level_set_{FE::INVALID_FIELD_ID};
    FE::FieldId velocity_{FE::INVALID_FIELD_ID};
    FE::FieldId pressure_{FE::INVALID_FIELD_ID};
    std::vector<FE::Real> solution_{};
    std::vector<FE::Real> previous_solution_{};
};

struct StructuredGeneratedCoupledOutflowSample {
    FE::Real flow_rate{0.0};
    std::array<FE::Real, 4> local_gradient_actions{};
    FE::Real local_traction_work{0.0};
    FE::Real local_active_measure{0.0};
    int local_owned_rule_count{0};
    int local_owner_mismatch_count{0};
    int local_outlet_contributor_count{0};
};

class StructuredGeneratedCoupledOutflowHarness {
public:
    StructuredGeneratedCoupledOutflowHarness(
        int rank,
        int size,
        ChannelPartition partition,
        bool serial_communicator)
        : rank_(serial_communicator ? 0 : rank)
        , size_(serial_communicator ? 1 : size)
        , mesh_(std::make_shared<StructuredChannelBoundaryMesh>(
              1,
              rank_,
              size_,
              serial_communicator ? ChannelPartition::Serial
                                  : partition))
        , system_(std::make_unique<FE::systems::FESystem>(mesh_))
    {
        const auto velocity_space = makeVelocitySpace(mesh_);
        const auto level_set_space = makePressureSpace(mesh_);
        velocity_ = system_->addField(FE::systems::FieldSpec{
            .name = "u_generated_coupled_outflow",
            .space = velocity_space,
            .components = 3,
        });
        level_set_ = system_->addField(FE::systems::FieldSpec{
            .name = "phi_generated_coupled_outflow",
            .space = level_set_space,
            .components = 1,
            .source_kind =
                FE::systems::FieldSourceKind::PrescribedData,
        });
        system_->addOperator(operator_tag_);
        mesh_->enforcePartitionOwnership();

        geometry_ = makeStructuredChannelGeometry(
            *mesh_,
            level_set_,
            interface_marker_,
            interface_height_,
            FE::geometry::CutIntegrationSide::Negative);
        active_marker_ = geometry_.active_markers[1];
        system_->registerGeneratedEmbeddedInterfaceMarker(active_marker_);

        FE::forms::BoundaryFunctional flow;
        flow.integrand = FE::forms::inner(
            FE::forms::FormExpr::discreteField(
                velocity_, *velocity_space, "u_generated_coupled_outflow"),
            FE::forms::FormExpr::normal());
        flow.boundary_marker = kChannelOutletMarker;
        flow.generated_active_boundary_marker = active_marker_;
        flow.reduction =
            FE::forms::BoundaryFunctional::Reduction::Sum;
        flow_rate_ = system_->boundaryIntegral(
            std::move(flow),
            FE::systems::AuxiliaryInputUpdateSchedule::
                EachNonlinearIteration);

        const auto u = FE::forms::FormExpr::stateField(
            velocity_, *velocity_space, "u_generated_coupled_outflow");
        const auto v = FE::forms::FormExpr::testFunction(
            *velocity_space, "v_generated_coupled_outflow");
        const auto pressure =
            FE::forms::FormExpr::constant(resistance_) *
            flow_rate_.expr();
        const auto flux =
            -(pressure * FE::forms::FormExpr::normal());
        FE::systems::BoundaryConditionManager boundary_conditions;
        boundary_conditions.add(
            std::make_unique<FE::forms::bc::NaturalBC>(
                FE::forms::bc::Boundary::of(kChannelOutletMarker, active_marker_),
                flux));
        auto residual =
            (FE::forms::FormExpr::constant(0.0) *
             FE::forms::inner(u, v))
                .dx();
        boundary_conditions.applyAll(
            *system_, residual, u, v, velocity_);
        (void)FE::systems::installFormulation(
            *system_, operator_tag_, {velocity_}, residual);

        FE::systems::SetupOptions setup_options;
#if FE_HAS_MPI || defined(MESH_HAS_MPI)
        setup_options.dof_options.my_rank = rank_;
        setup_options.dof_options.world_size = size_;
        setup_options.dof_options.mpi_comm =
            serial_communicator ? MPI_COMM_SELF : MPI_COMM_WORLD;
#else
        (void)serial_communicator;
#endif
        system_->setup(
            setup_options,
            makeStructuredChannelSetupInputs(
                *mesh_, rank_, size_));
        system_->setCutIntegrationContext(geometry_.context);

        solution_.assign(
            static_cast<std::size_t>(
                system_->dofHandler().getNumDofs()),
            FE::Real{0.0});
        for (FE::GlobalIndex vertex = 0;
             vertex < mesh_->numVertices();
             ++vertex) {
            setFieldComponentValue(
                solution_,
                *system_,
                velocity_,
                vertex,
                0,
                velocity_magnitude_);
        }
        setLevelSetCoefficients();
    }

    [[nodiscard]] StructuredGeneratedCoupledOutflowSample sample()
    {
        FE::systems::SystemStateView state;
        state.dt = FE::Real{1.0};
        state.u = std::span<const FE::Real>(solution_);
        system_->prepareAuxiliaryForAssembly(
            state, /*is_nonlinear_iteration=*/true);

        const auto* registry =
            system_->auxiliaryInputRegistryIfPresent();
        if (registry == nullptr ||
            !registry->hasInput(flow_rate_.registryName())) {
            throw std::runtime_error(
                "generated coupled-outflow flow input is unavailable");
        }

        StructuredGeneratedCoupledOutflowSample result;
        result.flow_rate =
            registry->get(flow_rate_.registryName());

        auto* reductions =
            system_->boundaryReductionServiceIfPresent(velocity_);
        if (reductions == nullptr ||
            !reductions->hasFunctional(flow_rate_.registryName())) {
            throw std::runtime_error(
                "generated coupled-outflow reduction service is unavailable");
        }
        const auto gradient =
            reductions->evaluateFunctionalGradient(
                flow_rate_.registryName(),
                velocity_,
                state,
                /*apply_constraints=*/false);
        const auto probes = velocityProbes();
        for (const auto& entry : gradient) {
            if (entry.dof < 0 ||
                static_cast<std::size_t>(entry.dof) >=
                    solution_.size()) {
                throw std::runtime_error(
                    "generated coupled-outflow gradient DOF is out of range");
            }
            const auto index =
                static_cast<std::size_t>(entry.dof);
            for (std::size_t probe_index = 0;
                 probe_index < probes.size();
                 ++probe_index) {
                result.local_gradient_actions[probe_index] +=
                    entry.value * probes[probe_index][index];
            }
        }

        const auto dof_count =
            system_->dofHandler().getNumDofs();
        FE::assembly::DenseVectorView residual(dof_count);
        residual.zero();
        FE::systems::AssemblyRequest request;
        request.op = operator_tag_;
        request.want_matrix = false;
        request.want_vector = true;
        request.is_nonlinear_iteration = true;
        const auto assembly =
            system_->assemble(
                request, state, nullptr, &residual);
        if (!assembly.success) {
            throw std::runtime_error(
                "generated coupled-outflow assembly failed: " +
                assembly.error_message);
        }
        std::vector<FE::Real> residual_values(
            static_cast<std::size_t>(dof_count),
            FE::Real{0.0});
        for (FE::GlobalIndex row = 0;
             row < dof_count;
             ++row) {
            residual_values[static_cast<std::size_t>(row)] =
                residual[row];
        }
        for (std::size_t dof = 0;
             dof < residual_values.size();
             ++dof) {
            result.local_traction_work +=
                residual_values[dof] * probes[0][dof];
        }
        result.local_active_measure =
            geometry_.active_measures[1];
        result.local_outlet_contributor_count =
            result.local_active_measure >
                    FE::Real{1.0e-14}
                ? 1
                : 0;

        for (const auto* rule :
             geometry_.context->interfaceRulesForMarker(
                 active_marker_)) {
            if (rule == nullptr) {
                ++result.local_owner_mismatch_count;
                continue;
            }
            const auto parent_cell =
                static_cast<FE::GlobalIndex>(
                    rule->provenance.parent_entity);
            if (parent_cell < 0 ||
                parent_cell >= mesh_->numCells()) {
                ++result.local_owner_mismatch_count;
                continue;
            }
            const int expected_owner =
                mesh_->getCellOwnerRank(parent_cell);
            if (rule->provenance.owner_rank != expected_owner ||
                expected_owner != rank_ ||
                !mesh_->isOwnedCell(parent_cell)) {
                ++result.local_owner_mismatch_count;
                continue;
            }
            ++result.local_owned_rule_count;
        }
        return result;
    }

    [[nodiscard]] bool hasDualMarkerContract() const
    {
        const auto* definition = flow_rate_.definition();
        const auto* registry =
            system_->auxiliaryInputRegistryIfPresent();
        const auto* reductions =
            system_->boundaryReductionServiceIfPresent(velocity_);
        if (definition == nullptr ||
            registry == nullptr ||
            reductions == nullptr ||
            !registry->hasInput(flow_rate_.registryName()) ||
            !reductions->hasFunctional(flow_rate_.registryName())) {
            return false;
        }
        const auto& functional =
            reductions->functionalDef(flow_rate_.registryName());
        return definition->boundary_marker ==
                   kChannelOutletMarker &&
               definition->generated_active_boundary_marker ==
                   active_marker_ &&
               registry->specOf(flow_rate_.registryName())
                       .boundary_marker ==
                   kChannelOutletMarker &&
               functional.boundary_marker ==
                   kChannelOutletMarker &&
               functional.generated_active_boundary_marker ==
                   active_marker_;
    }

    [[nodiscard]] FE::GlobalIndex cellCount() const noexcept
    {
        return mesh_->numCells();
    }

private:
    [[nodiscard]] std::array<std::vector<FE::Real>, 4>
    velocityProbes() const
    {
        std::array<std::vector<FE::Real>, 4> probes;
        for (auto& probe : probes) {
            probe.assign(solution_.size(), FE::Real{0.0});
        }
        for (FE::GlobalIndex vertex = 0;
             vertex < mesh_->numVertices();
             ++vertex) {
            const auto point =
                mesh_->getNodeCoordinates(vertex);
            setFieldComponentValue(
                probes[0],
                *system_,
                velocity_,
                vertex,
                0,
                FE::Real{1.0});
            setFieldComponentValue(
                probes[1],
                *system_,
                velocity_,
                vertex,
                0,
                point[1]);
            setFieldComponentValue(
                probes[2],
                *system_,
                velocity_,
                vertex,
                0,
                point[2]);
            setFieldComponentValue(
                probes[3],
                *system_,
                velocity_,
                vertex,
                1,
                FE::Real{1.0});
        }
        return probes;
    }

    void setLevelSetCoefficients()
    {
        const auto& handler =
            system_->fieldDofHandler(level_set_);
        std::vector<FE::Real> coefficients(
            static_cast<std::size_t>(
                handler.getNumDofs()),
            FE::Real{0.0});
        for (FE::GlobalIndex vertex = 0;
             vertex < mesh_->numVertices();
             ++vertex) {
            setPrescribedVertexValue(
                coefficients,
                *system_,
                level_set_,
                vertex,
                mesh_->getNodeCoordinates(vertex)[1] -
                    interface_height_);
        }
        system_->setPrescribedFieldCoefficients(
            level_set_, std::move(coefficients));
    }

    static constexpr const char* operator_tag_ =
        "generated_active_coupled_outflow";
    static constexpr int interface_marker_{238};
    static constexpr FE::Real interface_height_{0.37};
    static constexpr FE::Real velocity_magnitude_{0.4};
    static constexpr FE::Real resistance_{2.0};
    int rank_{0};
    int size_{1};
    std::shared_ptr<StructuredChannelBoundaryMesh> mesh_{};
    std::unique_ptr<FE::systems::FESystem> system_{};
    FE::FieldId velocity_{FE::INVALID_FIELD_ID};
    FE::FieldId level_set_{FE::INVALID_FIELD_ID};
    int active_marker_{-1};
    StructuredChannelGeometry geometry_{};
    FE::systems::AuxiliaryInputHandle flow_rate_{};
    std::vector<FE::Real> solution_{};
};

std::shared_ptr<FE::assembly::CutIntegrationContext>
makeFreeSurfaceContext(
    int interface_marker,
    int wall_marker,
    int contact_marker,
    FE::FieldId level_set_field,
    FE::geometry::CutIntegrationSide active_side,
    int owner_rank,
    std::optional<FE::Real> active_boundary_measure)
{
    namespace interfaces = FE::interfaces;

    const std::array<FE::Real, 3> interface_normal =
        active_side == FE::geometry::CutIntegrationSide::Positive
            ? std::array<FE::Real, 3>{{0.0, -1.0, 0.0}}
            : std::array<FE::Real, 3>{{0.0, 1.0, 0.0}};
    constexpr std::array<FE::Real, 3> boundary_normal{{0.0, 0.0, -1.0}};

    interfaces::CutInterfaceDomainRequest interface_request;
    interface_request.source = interfaces::LevelSetInterfaceSource::fromField(
        level_set_field, 0u, 1u);
    interface_request.interface_marker = interface_marker;
    interface_request.quadrature_order = 0;
    interface_request.interface_quadrature_order = 0;
    interface_request.volume_quadrature_order = 0;

    interfaces::LevelSetInterfaceDomain interface_domain(interface_request);
    interfaces::CutInterfaceFragment interface_fragment;
    interface_fragment.interface_marker = interface_marker;
    interface_fragment.parent_cell = 0;
    interface_fragment.parent_cell_global_id = 1701;
    interface_fragment.owner_rank = owner_rank;
    interface_fragment.local_fragment_index = 0;
    interface_fragment.stable_id = 10;
    interface_fragment.kind = interfaces::CutInterfaceFragmentKind::Polygon;
    interface_fragment.measure = FE::Real{0.038};
    interface_fragment.normal = interface_normal;
    interface_fragment.quadrature_points.push_back(
        interfaces::CutInterfaceQuadraturePoint{
            .point = {{0.20, 0.25, 0.15}},
            .parent_coordinate = {{0.20, 0.25, 0.15}},
            .normal = interface_normal,
            .weight = FE::Real{0.020},
        });
    interface_fragment.quadrature_points.push_back(
        interfaces::CutInterfaceQuadraturePoint{
            .point = {{0.35, 0.18, 0.22}},
            .parent_coordinate = {{0.35, 0.18, 0.22}},
            .normal = interface_normal,
            .weight = FE::Real{0.018},
        });
    interface_domain.addFragment(std::move(interface_fragment));

    for (const auto side : kActiveSides) {
        interfaces::CutInterfaceVolumeRegion region;
        region.interface_marker = interface_marker;
        region.parent_cell = 0;
        region.parent_cell_global_id = 1701;
        region.owner_rank = owner_rank;
        region.local_region_index =
            side == FE::geometry::CutIntegrationSide::Negative ? 0 : 1;
        region.stable_id =
            side == FE::geometry::CutIntegrationSide::Negative ? 11 : 12;
        region.side = side;
        region.measure = FE::Real{1.0} / FE::Real{12.0};
        region.parent_measure = FE::Real{1.0} / FE::Real{6.0};
        region.volume_fraction = region.measure / region.parent_measure;
        region.centroid =
            side == FE::geometry::CutIntegrationSide::Negative
                ? std::array<FE::Real, 3>{{0.24, 0.18, 0.20}}
                : std::array<FE::Real, 3>{{0.44, 0.20, 0.18}};
        region.normal = interface_normal;
        interface_domain.addVolumeRegion(std::move(region));
    }

    auto context = std::make_shared<FE::assembly::CutIntegrationContext>();
    context->addGeneratedInterfaceDomain(interface_domain, active_side);

    interfaces::GeneratedInterfaceBoundaryIntersectionRequest contact_request;
    contact_request.source = interfaces::LevelSetInterfaceSource::fromField(
        level_set_field, 0u, 1u);
    contact_request.generated_domain_id = "free_surface";
    contact_request.interface_marker = interface_marker;
    contact_request.boundary_marker = wall_marker;
    contact_request.intersection_marker = contact_marker;
    contact_request.quadrature_order = 1;

    interfaces::GeneratedInterfaceBoundaryIntersectionDomain contact_domain(
        contact_request);
    interfaces::GeneratedInterfaceBoundaryIntersectionFragment contact_fragment;
    contact_fragment.interface_marker = interface_marker;
    contact_fragment.boundary_marker = wall_marker;
    contact_fragment.intersection_marker = contact_marker;
    contact_fragment.parent_cell = 0;
    contact_fragment.parent_face = 0;
    contact_fragment.parent_cell_global_id = 1701;
    contact_fragment.parent_face_global_id = 2701;
    contact_fragment.owner_rank = owner_rank;
    contact_fragment.kind =
        interfaces::GeneratedInterfaceBoundaryIntersectionKind::Segment;
    contact_fragment.measure = FE::Real{0.125};
    contact_fragment.interface_normal = interface_normal;
    contact_fragment.boundary_normal = boundary_normal;
    contact_fragment.tangent = {{1.0, 0.0, 0.0}};
    contact_fragment.quadrature_points.push_back(
        interfaces::GeneratedInterfaceBoundaryIntersectionQuadraturePoint{
            .point = {{0.2, 0.2, 0.0}},
            .parent_coordinate = {{0.2, 0.2, 0.0}},
            .interface_normal = interface_normal,
            .boundary_normal = boundary_normal,
            .tangent = {{1.0, 0.0, 0.0}},
            .weight = contact_fragment.measure,
            .reference_measure_factor = contact_fragment.measure,
            .gradient_norm = FE::Real{1.0},
        });
    contact_domain.addFragment(std::move(contact_fragment));
    context->addGeneratedInterfaceBoundaryIntersectionDomain(contact_domain);

    if (active_boundary_measure.has_value()) {
        interfaces::GeneratedActiveBoundaryRequest active_request;
        active_request.source = interfaces::LevelSetInterfaceSource::fromField(
            level_set_field, 0u, 1u);
        active_request.generated_domain_id = "free_surface";
        active_request.interface_marker = interface_marker;
        active_request.boundary_marker = wall_marker;
        active_request.side = active_side;
        active_request.quadrature_order = 1;

        interfaces::GeneratedActiveBoundaryDomain active_domain(active_request);
        if (*active_boundary_measure > FE::Real{0.0}) {
            interfaces::GeneratedActiveBoundaryFragment active_fragment;
            active_fragment.interface_marker = interface_marker;
            active_fragment.boundary_marker = wall_marker;
            active_fragment.parent_cell = 0;
            active_fragment.parent_face = 0;
            active_fragment.parent_cell_global_id = 1701;
            active_fragment.parent_face_global_id = 2701;
            active_fragment.owner_rank = owner_rank;
            active_fragment.side = active_side;
            active_fragment.represented_implicit_geometry_mode =
                "LinearCorner";
            active_fragment.represented_implicit_quadrature_backend =
                "LinearCorner";
            active_fragment.represented_implicit_fallback_status = "None";
            active_fragment.boundary_normal = boundary_normal;
            active_fragment.measure = *active_boundary_measure;
            active_fragment.parent_measure = kParentBoundaryMeasure;
            active_fragment.achieved_quadrature_order = 1;
            active_fragment.topology_id =
                "partitioned-single-tetra-sharp-wall";
            active_fragment.quadrature_points.push_back(
                FE::geometry::CutQuadraturePoint{
                    .point = {{0.10, 0.30, 0.0}},
                    .normal = boundary_normal,
                    .weight = *active_boundary_measure,
                    .parent_coordinate = {{0.10, 0.30, 0.0}},
                    .reference_measure_factor = *active_boundary_measure,
                });
            active_domain.addFragment(std::move(active_fragment));
        }
        context->addGeneratedActiveBoundaryDomain(active_domain);
    }
    return context;
}

enum class OperatorFamily {
    Traction,
    Robin,
    Outflow,
    SymmetricNitsche,
    UnsymmetricNitsche,
    WallSlip,
};

constexpr std::array<OperatorFamily, 4> kSyntheticAssemblyOperatorFamilies{{
    OperatorFamily::Traction,
    OperatorFamily::Robin,
    OperatorFamily::Outflow,
    OperatorFamily::WallSlip,
}};

constexpr std::array<OperatorFamily, 2> kNitscheOperatorFamilies{{
    OperatorFamily::SymmetricNitsche,
    OperatorFamily::UnsymmetricNitsche,
}};

struct AssemblySample {
    std::vector<FE::Real> residual{};
    std::vector<FE::Real> jacobian{};
};

struct ActiveRuleObservation {
    bool valid{false};
    int owner_rank{-1};
    FE::Real measure{0.0};
};

struct GeneratedBoundaryAssemblySample {
    AssemblySample assembly{};
    FE::Real active_measure{0.0};
    FE::Real parent_measure{0.0};
    std::size_t active_rule_count{0u};
};

struct GeneratedBoundaryContext {
    std::shared_ptr<FE::assembly::CutIntegrationContext> context{};
    FE::Real active_measure{0.0};
    FE::Real parent_measure{0.0};
    std::size_t active_rule_count{0u};
};

struct GeneratedBoundaryMetricSample {
    FE::Real active_measure{0.0};
    FE::Real parent_measure{0.0};
    FE::Real cell_diameter{0.0};
    FE::Real cell_measure{0.0};
    FE::Real facet_measure{0.0};
    std::size_t active_rule_count{0u};
};

struct EmptyGeneratedDomainObservation {
    bool active_marker_registered{false};
    bool contact_marker_registered{false};
    std::size_t active_rule_count{0u};
    std::size_t contact_rule_count{0u};
};

FE::Real work(std::span<const FE::Real> residual,
              std::span<const FE::Real> solution);

class SharpBoundaryAssemblyHarness {
public:
    SharpBoundaryAssemblyHarness(OperatorFamily family,
                                 FE::geometry::CutIntegrationSide active_side,
                                 int rank,
                                 int size,
                                 int owner_rank,
                                 bool serial_communicator = false,
                                 FE::Real operator_scale = FE::Real{1.0},
                                 FE::Real length_scale = FE::Real{1.0},
                                 FE::Real nitsche_gamma = FE::Real{12.0})
        : family_(family)
        , active_side_(active_side)
        , owner_rank_(serial_communicator ? 0 : owner_rank)
        , operator_scale_(operator_scale)
        , length_scale_(length_scale)
        , nitsche_gamma_(nitsche_gamma)
        , mesh_(std::make_shared<PartitionedSingleTetraBoundaryMesh>(
              wall_marker_,
              serial_communicator ? 0 : rank,
              serial_communicator ? 1 : size,
              serial_communicator ? 0 : owner_rank,
              length_scale))
        , system_(std::make_unique<FE::systems::FESystem>(mesh_))
    {
        auto velocity_space = makeVelocitySpace(mesh_);
        auto pressure_space = makePressureSpace(mesh_);
        auto options = baseOptions();

        auto free_surface =
            ns::IncompressibleNavierStokesVMSOptions::FreeSurfaceBoundary{
                .implementation =
                    ns::FreeSurfaceImplementation::UnfittedLevelSet,
                .interface_marker = interface_marker_,
                .level_set_field_name = "phi_sharp_partition_work",
                .generated_interface_domain_id = "free_surface",
                .active_domain =
                    active_side == FE::geometry::CutIntegrationSide::Positive
                        ? ns::FreeSurfaceActiveDomain::LevelSetPositive
                        : ns::FreeSurfaceActiveDomain::LevelSetNegative,
                .surface_tension = FE::Real{0.0},
                .small_cut_aggregation = false,
            };

        switch (family_) {
        case OperatorFamily::Traction:
            options.traction_neumann.push_back(
                ns::IncompressibleNavierStokesVMSOptions::TractionNeumannBC{
                    .boundary_marker = wall_marker_,
                    .traction = {1.25 * operator_scale_,
                                 -0.5 * operator_scale_,
                                 0.75 * operator_scale_},
                });
            break;
        case OperatorFamily::Robin:
            options.traction_robin.push_back(
                ns::IncompressibleNavierStokesVMSOptions::TractionRobinBC{
                    .boundary_marker = wall_marker_,
                    .alpha = 1.7,
                    .rhs = {0.1, -0.2, 0.3},
                });
            break;
        case OperatorFamily::Outflow:
            options.pressure_outflow.push_back(
                ns::IncompressibleNavierStokesVMSOptions::PressureOutflowBC{
                    .boundary_marker = wall_marker_,
                    .pressure = 1.2,
                    .backflow_beta = 0.25,
                });
            break;
        case OperatorFamily::SymmetricNitsche:
        case OperatorFamily::UnsymmetricNitsche:
            options.velocity_dirichlet_weak.push_back(
                ns::IncompressibleNavierStokesVMSOptions::VelocityDirichletBC{
                    .boundary_marker = wall_marker_,
                    .value = {0.1, -0.05, 0.2},
                });
            options.nitsche_gamma = nitsche_gamma_;
            options.nitsche_symmetric =
                family_ == OperatorFamily::SymmetricNitsche;
            options.nitsche_scale_with_p = false;
            break;
        case OperatorFamily::WallSlip:
            options.velocity_dirichlet.push_back(
                ns::IncompressibleNavierStokesVMSOptions::VelocityDirichletBC{
                    .boundary_marker = wall_marker_,
                    .value = {0.0, 0.0, 0.0},
                    .active_components = {false, false, true},
                });
            free_surface.surface_tension = 0.8;
            free_surface.contact_lines.push_back(
                dynamicContactLine(wall_marker_));
            break;
        }
        options.free_surface.push_back(std::move(free_surface));

        level_set_ = system_->addField(FE::systems::FieldSpec{
            .name = "phi_sharp_partition_work",
            .space = pressure_space,
            .components = 1,
            .source_kind =
                family_ == OperatorFamily::WallSlip
                    ? FE::systems::FieldSourceKind::Unknown
                    : FE::systems::FieldSourceKind::PrescribedData,
        });
        if (family_ == OperatorFamily::WallSlip) {
            system_->addOperator("equations");
            const auto phi_state = FE::forms::StateField(
                level_set_, *pressure_space, "phi_partition_owner");
            const auto eta = FE::forms::TestField(
                level_set_, *pressure_space, "eta_partition_owner");
            (void)FE::systems::installFormulation(
                *system_,
                "equations",
                {level_set_},
                (FE::forms::dt(phi_state) * eta).dx());
            system_->gaugeRegistry().addAnchoring(
                FE::gauge::AnchoringEvidence{
                    .field = level_set_,
                    .component = -1,
                    .region = -1,
                    .family = FE::gauge::NullspaceModeFamily::ScalarConstant,
                    .verdict = FE::gauge::AnchoringVerdict::Anchored,
                    .source =
                        "Transient level-set owner in partition fixture",
                });
        }

        ns::IncompressibleNavierStokesVMSModule module(
            velocity_space, pressure_space, std::move(options));
        module.registerOn(*system_);
        // Registration-time wall validation precedes FESystem setup and thus
        // has only a self communicator for synthetic mesh adapters.  Every
        // rank validates its visible ghost face locally; assembly ownership is
        // enforced immediately afterward and remains enforced for all samples.
        mesh_->enforcePartitionOwnership();
        velocity_ = system_->findFieldByName("u");
        pressure_ = system_->findFieldByName("p");
        if (velocity_ == FE::INVALID_FIELD_ID ||
            pressure_ == FE::INVALID_FIELD_ID) {
            throw std::runtime_error(
                "sharp-boundary partition fixture did not register fluid fields");
        }

        FE::interfaces::GeneratedActiveBoundaryMarkerKey marker_key;
        marker_key.source =
            FE::interfaces::LevelSetInterfaceSource::fromField(level_set_);
        marker_key.domain_id = "free_surface";
        marker_key.interface_marker = interface_marker_;
        marker_key.boundary_marker = wall_marker_;
        marker_key.side = active_side_;
        active_marker_ =
            FE::interfaces::stableGeneratedActiveBoundaryMarker(marker_key);
        contact_marker_ = stableContactMarker(
            level_set_, interface_marker_, wall_marker_);

        system_->addOperator("sharp_entity_measure_probe");
        system_->addOperator("sharp_empty_probe");
        const auto metric_test = FE::forms::TestField(
            velocity_, *velocity_space, "sharp_entity_measure_test");
        const auto metric_values = FE::forms::FormExpr::asVector({
            FE::forms::h(),
            FE::forms::vol(),
            FE::forms::area(),
        });
        (void)FE::systems::installFormulation(
            *system_,
            "sharp_entity_measure_probe",
            {velocity_},
            FE::forms::inner(metric_values, metric_test)
                .dExteriorBoundary(
                    FE::forms::ExteriorBoundaryMeasure::generatedActiveSubset(
                        wall_marker_, active_marker_)));

        FE::systems::SetupOptions setup_options;
#if FE_HAS_MPI || defined(MESH_HAS_MPI)
        if (serial_communicator) {
            setup_options.dof_options.my_rank = 0;
            setup_options.dof_options.world_size = 1;
            setup_options.dof_options.mpi_comm = MPI_COMM_SELF;
        } else {
            setup_options.dof_options.my_rank = rank;
            setup_options.dof_options.world_size = size;
            setup_options.dof_options.mpi_comm = MPI_COMM_WORLD;
        }
#else
        (void)serial_communicator;
#endif
        system_->setup(
            setup_options,
            makePartitionedSingleTetraSetupInputs(
                serial_communicator ? 0 : owner_rank_));
        system_->setCutIntegrationContext(context(FE::Real{0.0}));

        const std::array<FE::Real, 3> level_set_gradient =
            active_side_ == FE::geometry::CutIntegrationSide::Positive
                ? std::array<FE::Real, 3>{{0.0, -1.0, 0.0}}
                : std::array<FE::Real, 3>{{0.0, 1.0, 0.0}};
        const auto level_set_values =
            affineScalarTetraCoefficients(-0.2, level_set_gradient);
        if (family_ != OperatorFamily::WallSlip) {
            system_->setPrescribedFieldCoefficients(
                level_set_, level_set_values);
        }

        solution_.assign(
            static_cast<std::size_t>(system_->dofHandler().getNumDofs()),
            FE::Real{0.0});
        for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
            setFieldComponentValue(
                solution_, *system_, velocity_, vertex, 0, 0.4);
            setFieldComponentValue(
                solution_, *system_, velocity_, vertex, 1, -0.2);
            setFieldComponentValue(
                solution_, *system_, velocity_, vertex, 2, 0.4);
            setFieldComponentValue(
                solution_,
                *system_,
                pressure_,
                vertex,
                0,
                FE::Real{0.0});
            if (family_ == OperatorFamily::WallSlip) {
                setFieldComponentValue(
                    solution_,
                    *system_,
                    level_set_,
                    vertex,
                    0,
                    level_set_values[static_cast<std::size_t>(vertex)]);
            }
        }
        previous_solution_ = solution_;
    }

    [[nodiscard]] AssemblySample assemble(
        std::optional<FE::Real> active_measure)
    {
        return assembleContext(context(active_measure));
    }

    [[nodiscard]] GeneratedBoundaryAssemblySample assembleGeneratedFraction(
        FE::Real fraction,
        const char* operation = "equations")
    {
        if (!std::isfinite(fraction) || fraction < FE::Real{0.0} ||
            fraction > FE::Real{1.0}) {
            throw std::invalid_argument(
                "generated sharp-boundary fraction must lie in [0,1]");
        }
        FE::Real intercept{0.0};
        if (fraction <= FE::Real{0.0}) {
            intercept = -FE::Real{0.125} * length_scale_;
        } else if (fraction >= FE::Real{1.0}) {
            auto generated = generatedContext(
                FE::Real{0.5} * length_scale_, true);
            return GeneratedBoundaryAssemblySample{
                .assembly = assembleContext(generated.context, operation),
                .active_measure = generated.active_measure,
                .parent_measure = generated.parent_measure,
                .active_rule_count = generated.active_rule_count,
            };
        } else {
            intercept = length_scale_ *
                        (FE::Real{1.0} -
                         std::sqrt(FE::Real{1.0} - fraction));
        }
        return assembleGeneratedIntercept(intercept, operation);
    }

    [[nodiscard]] EmptyGeneratedDomainObservation
    observeExplicitlyEmptyGeneratedDomains() const
    {
        auto generated = generatedContext(
            -FE::Real{0.125} * length_scale_);
        const auto active_rules =
            generated.context->interfaceRulesForMarker(active_marker_);
        const auto contact_rules =
            generated.context->interfaceRulesForMarker(contact_marker_);
        return EmptyGeneratedDomainObservation{
            .active_marker_registered =
                generated.context->hasGeneratedInterfaceMarker(
                    active_marker_),
            .contact_marker_registered =
                generated.context->hasGeneratedInterfaceMarker(
                    contact_marker_),
            .active_rule_count = active_rules.size(),
            .contact_rule_count = contact_rules.size(),
        };
    }

    [[nodiscard]] GeneratedBoundaryMetricSample
    observeGeneratedMetrics(FE::Real fraction)
    {
        if (!std::isfinite(fraction) || !(fraction > FE::Real{0.0}) ||
            fraction > FE::Real{1.0}) {
            throw std::invalid_argument(
                "generated metric fraction must lie in (0,1]");
        }
        GeneratedBoundaryContext generated;
        if (fraction >= FE::Real{1.0}) {
            generated = generatedContext(
                FE::Real{0.5} * length_scale_, true);
        } else {
            const FE::Real intercept =
                length_scale_ *
                (FE::Real{1.0} -
                 std::sqrt(FE::Real{1.0} - fraction));
            generated = generatedContext(intercept);
        }
        if (!(generated.active_measure > FE::Real{0.0})) {
            throw std::runtime_error(
                "generated metric trace has nonpositive measure");
        }
        const auto metric_sample = assembleContext(
            generated.context, "sharp_entity_measure_probe");
        std::array<FE::Real, 3> values{};
        for (int component = 0; component < 3; ++component) {
            std::array<FE::Real, 3> direction{{0.0, 0.0, 0.0}};
            direction[static_cast<std::size_t>(component)] = FE::Real{1.0};
            const auto probe = constantVelocityProbe(direction);
            values[static_cast<std::size_t>(component)] =
                work(metric_sample.residual, probe) /
                generated.active_measure;
        }
        return GeneratedBoundaryMetricSample{
            .active_measure = generated.active_measure,
            .parent_measure = generated.parent_measure,
            .cell_diameter = values[0],
            .cell_measure = values[1],
            .facet_measure = values[2],
            .active_rule_count = generated.active_rule_count,
        };
    }

    [[nodiscard]] GeneratedBoundaryAssemblySample
    assembleGeneratedVertexOffset(FE::Real relative_offset)
    {
        if (!std::isfinite(relative_offset)) {
            throw std::invalid_argument(
                "generated sharp-boundary vertex offset must be finite");
        }
        return assembleGeneratedIntercept(relative_offset * length_scale_);
    }

    [[nodiscard]] GeneratedBoundaryAssemblySample
    assembleGeneratedPhysicalIntercept(FE::Real intercept)
    {
        auto generated = generatedContext(
            intercept,
            false,
            false);
        return GeneratedBoundaryAssemblySample{
            .assembly = assembleContext(generated.context),
            .active_measure = generated.active_measure,
            .parent_measure = generated.parent_measure,
            .active_rule_count = generated.active_rule_count,
        };
    }

    [[nodiscard]] std::vector<FE::Real> constantVelocityProbe(
        const std::array<FE::Real, 3>& value) const
    {
        std::vector<FE::Real> probe(solution_.size(), FE::Real{0.0});
        for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
            for (int component = 0; component < 3; ++component) {
                setFieldComponentValue(
                    probe,
                    *system_,
                    velocity_,
                    vertex,
                    component,
                    value[static_cast<std::size_t>(component)]);
            }
        }
        return probe;
    }

    [[nodiscard]] FE::Real parentBoundaryMeasure() const noexcept
    {
        return FE::Real{0.5} * length_scale_ * length_scale_;
    }

    [[nodiscard]] ActiveRuleObservation observeActiveRule(
        FE::Real active_measure) const
    {
        const auto local_context = context(active_measure);
        const auto rules =
            local_context->interfaceRulesForMarker(active_marker_);
        if (rules.size() != 1u || rules.front() == nullptr) {
            return {};
        }
        return ActiveRuleObservation{
            .valid = true,
            .owner_rank = rules.front()->provenance.owner_rank,
            .measure = rules.front()->measure,
        };
    }

    [[nodiscard]] std::span<const FE::Real> solution() const
    {
        return solution_;
    }

private:
    [[nodiscard]] AssemblySample assembleContext(
        const std::shared_ptr<FE::assembly::CutIntegrationContext>&
            assembly_context,
        const char* operation = "equations")
    {
        system_->setCutIntegrationContext(assembly_context);

        const auto dof_count = system_->dofHandler().getNumDofs();
        FE::assembly::DenseMatrixView jacobian(dof_count);
        FE::assembly::DenseVectorView residual(dof_count);
        jacobian.zero();
        residual.zero();

        FE::systems::SystemStateView state;
        state.dt = 1.0;
        state.u = std::span<const FE::Real>(solution_);
        state.u_prev = std::span<const FE::Real>(previous_solution_);
        const FE::systems::BackwardDifferenceIntegrator integrator;
        const auto time_context =
            integrator.buildContext(1, state);
        state.time_integration = &time_context;

        FE::systems::AssemblyRequest request;
        request.op = operation;
        request.want_matrix = true;
        request.want_vector = true;
        const auto result =
            system_->assemble(request, state, &jacobian, &residual);
        if (!result.success) {
            throw std::runtime_error(
                "sharp-boundary partition assembly failed: " +
                result.error_message);
        }

        AssemblySample sample;
        sample.residual.resize(static_cast<std::size_t>(dof_count));
        sample.jacobian.resize(
            static_cast<std::size_t>(dof_count * dof_count));
        for (FE::GlobalIndex row = 0; row < dof_count; ++row) {
            sample.residual[static_cast<std::size_t>(row)] = residual[row];
            for (FE::GlobalIndex column = 0; column < dof_count; ++column) {
                sample.jacobian[static_cast<std::size_t>(
                    row * dof_count + column)] =
                    jacobian.getMatrixEntry(row, column);
            }
        }
        return sample;
    }

    [[nodiscard]] GeneratedBoundaryAssemblySample
    assembleGeneratedIntercept(FE::Real intercept,
                               const char* operation = "equations")
    {
        auto generated = generatedContext(intercept);
        return GeneratedBoundaryAssemblySample{
            .assembly = assembleContext(generated.context, operation),
            .active_measure = generated.active_measure,
            .parent_measure = generated.parent_measure,
            .active_rule_count = generated.active_rule_count,
        };
    }

    [[nodiscard]] GeneratedBoundaryContext generatedContext(
        FE::Real intercept,
        bool full_boundary_with_interior_cut = false,
        bool orient_level_set_to_active_side = true) const
    {
        namespace interfaces = FE::interfaces;
        constexpr std::uint64_t source_revision = 17u;
        constexpr std::uint64_t quadrature_policy_key = 23u;

        const auto signed_value = [&](FE::GlobalIndex vertex) {
            const auto coordinates = mesh_->getNodeCoordinates(vertex);
            const FE::Real negative_side_value =
                full_boundary_with_interior_cut
                    ? coordinates[2] - intercept
                    : coordinates[0] - intercept;
            return !orient_level_set_to_active_side ||
                           active_side_ ==
                               FE::geometry::CutIntegrationSide::Negative
                       ? negative_side_value
                       : -negative_side_value;
        };

        interfaces::CutInterfaceDomainRequest interface_request;
        interface_request.source =
            interfaces::LevelSetInterfaceSource::fromField(
                level_set_, 0u, source_revision);
        interface_request.interface_marker = interface_marker_;
        interface_request.tolerance = FE::Real{1.0e-12};
        interface_request.quadrature_order = 2;
        interface_request.interface_quadrature_order = 1;
        interface_request.volume_quadrature_order = 2;
        interface_request.mesh_geometry_revision =
            mesh_->geometryRevision();
        interface_request.mesh_topology_revision =
            mesh_->topologyRevision();
        interface_request.ownership_revision =
            mesh_->ownershipRevision();
        interface_request.quadrature_policy_key = quadrature_policy_key;
        interface_request.implicit_geometry_mode = "LinearCorner";
        interface_request.implicit_quadrature_backend = "LinearCorner";
        interface_request.implicit_fallback_status = "None";

        interfaces::LevelSetCellCutInput input;
        input.parent_cell = 0;
        input.element_type = FE::ElementType::Tetra4;
        input.node_coordinates = {
            {{0.0, 0.0, 0.0}},
            {{1.0, 0.0, 0.0}},
            {{0.0, 1.0, 0.0}},
            {{0.0, 0.0, 1.0}},
        };
        input.level_set_values.reserve(4u);
        for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
            input.level_set_values.push_back(signed_value(vertex));
        }
        auto cut = interfaces::cutLinearLevelSetCell3D(
            interface_request, input);
        if (!cut.supported) {
            throw std::runtime_error(
                "generated sharp-boundary plane cut is unsupported: " +
                cut.diagnostic);
        }

        interfaces::LevelSetInterfaceDomain interface_domain(
            interface_request);
        std::uint64_t stable_id = 101u;
        for (auto& fragment : cut.fragments) {
            fragment.parent_cell_global_id = 1701;
            fragment.owner_rank = owner_rank_;
            fragment.stable_id = stable_id++;
            if (fragment.implicit_quadrature_backend.empty()) {
                fragment.implicit_quadrature_backend = "LinearCorner";
            }
            if (fragment.implicit_fallback_status.empty()) {
                fragment.implicit_fallback_status = "None";
            }
            interface_domain.addFragment(std::move(fragment));
        }
        for (auto& region : cut.volume_regions) {
            region.parent_cell_global_id = 1701;
            region.owner_rank = owner_rank_;
            region.stable_id = stable_id++;
            if (region.implicit_quadrature_backend.empty()) {
                region.implicit_quadrature_backend = "LinearCorner";
            }
            if (region.implicit_fallback_status.empty()) {
                region.implicit_fallback_status = "None";
            }
            interface_domain.addVolumeRegion(std::move(region));
        }

        interfaces::GeneratedInterfaceBoundaryIntersectionRequest
            contact_request;
        contact_request.source = interface_request.source;
        contact_request.generated_domain_id = "free_surface";
        contact_request.interface_marker = interface_marker_;
        contact_request.boundary_marker = wall_marker_;
        contact_request.intersection_marker = contact_marker_;
        contact_request.tolerance = interface_request.tolerance;
        contact_request.quadrature_order = 2;
        contact_request.frame = interface_request.frame;
        contact_request.mesh_geometry_revision =
            interface_request.mesh_geometry_revision;
        contact_request.mesh_topology_revision =
            interface_request.mesh_topology_revision;
        contact_request.ownership_revision =
            interface_request.ownership_revision;
        contact_request.quadrature_policy_key =
            interface_request.quadrature_policy_key;
        contact_request.source_value_revision = source_revision;
        auto contact_domain =
            interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(
                std::move(contact_request), interface_domain, *mesh_);

        interfaces::GeneratedActiveBoundaryRequest active_request;
        active_request.source = interface_request.source;
        active_request.generated_domain_id = "free_surface";
        active_request.interface_marker = interface_marker_;
        active_request.boundary_marker = wall_marker_;
        active_request.active_boundary_marker = active_marker_;
        active_request.side = active_side_;
        active_request.tolerance = interface_request.tolerance;
        active_request.quadrature_order = 2;
        active_request.frame = interface_request.frame;
        active_request.mesh_geometry_revision =
            interface_request.mesh_geometry_revision;
        active_request.mesh_topology_revision =
            interface_request.mesh_topology_revision;
        active_request.ownership_revision =
            interface_request.ownership_revision;
        active_request.quadrature_policy_key =
            interface_request.quadrature_policy_key;
        active_request.source_value_revision = source_revision;
        interfaces::GeneratedActiveBoundaryScalarField scalar_field;
        scalar_field.value_at_node = signed_value;
        auto active_domain = interfaces::buildGeneratedActiveBoundaryDomain(
            std::move(active_request),
            interface_domain,
            contact_domain,
            *mesh_,
            scalar_field);

        const auto summary = active_domain.summary();
        const auto active_rule_count =
            active_domain.boundaryQuadratureRules().size();
        std::optional<interfaces::LevelSetInterfaceDomain> pressure_support;
        if (interface_domain.empty()) {
            // Immediately before a boundary-vertex crossing, the local plane
            // has left this one-cell wall patch even though a global free
            // surface can remain elsewhere.  Retain a separate interior cut
            // for the pressure anchor; the exterior rule above still comes
            // exclusively from the manufactured crossing field.
            interfaces::LevelSetCellCutInput support_input = input;
            support_input.level_set_values.clear();
            support_input.level_set_values.reserve(4u);
            for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
                const FE::Real negative_side_value =
                    mesh_->getNodeCoordinates(vertex)[2] -
                    FE::Real{0.5} * length_scale_;
                support_input.level_set_values.push_back(
                    active_side_ ==
                            FE::geometry::CutIntegrationSide::Negative
                        ? negative_side_value
                        : -negative_side_value);
            }
            auto support_cut = interfaces::cutLinearLevelSetCell3D(
                interface_request, support_input);
            if (!support_cut.supported || support_cut.fragments.empty()) {
                throw std::runtime_error(
                    "generated dry-wall pressure support cut is unavailable");
            }
            pressure_support.emplace(interface_request);
            std::uint64_t support_stable_id = 501u;
            for (auto& fragment : support_cut.fragments) {
                fragment.parent_cell_global_id = 1701;
                fragment.owner_rank = owner_rank_;
                fragment.stable_id = support_stable_id++;
                pressure_support->addFragment(std::move(fragment));
            }
            for (auto& region : support_cut.volume_regions) {
                region.parent_cell_global_id = 1701;
                region.owner_rank = owner_rank_;
                region.stable_id = support_stable_id++;
                pressure_support->addVolumeRegion(std::move(region));
            }
        }
        auto generated_context =
            std::make_shared<FE::assembly::CutIntegrationContext>();
        generated_context->addGeneratedInterfaceDomain(
            pressure_support.has_value() ? *pressure_support
                                         : interface_domain,
            active_side_);
        generated_context->addGeneratedInterfaceBoundaryIntersectionDomain(
            contact_domain);
        generated_context->addGeneratedActiveBoundaryDomain(active_domain);
        return GeneratedBoundaryContext{
            .context = std::move(generated_context),
            .active_measure = summary.measure * length_scale_ * length_scale_,
            .parent_measure = summary.parent_measure *
                              length_scale_ * length_scale_,
            .active_rule_count = active_rule_count,
        };
    }

    [[nodiscard]] std::shared_ptr<FE::assembly::CutIntegrationContext> context(
        std::optional<FE::Real> active_measure) const
    {
        return makeFreeSurfaceContext(
            interface_marker_,
            wall_marker_,
            contact_marker_,
            level_set_,
            active_side_,
            owner_rank_,
            active_measure);
    }

    static constexpr int interface_marker_{231};
    static constexpr int wall_marker_{232};
    OperatorFamily family_;
    FE::geometry::CutIntegrationSide active_side_;
    int owner_rank_{0};
    FE::Real operator_scale_{1.0};
    FE::Real length_scale_{1.0};
    FE::Real nitsche_gamma_{12.0};
    std::shared_ptr<PartitionedSingleTetraBoundaryMesh> mesh_{};
    std::unique_ptr<FE::systems::FESystem> system_{};
    FE::FieldId level_set_{FE::INVALID_FIELD_ID};
    FE::FieldId velocity_{FE::INVALID_FIELD_ID};
    FE::FieldId pressure_{FE::INVALID_FIELD_ID};
    int active_marker_{-1};
    int contact_marker_{-1};
    std::vector<FE::Real> solution_{};
    std::vector<FE::Real> previous_solution_{};
};

std::vector<FE::Real> difference(std::span<const FE::Real> wet,
                                 std::span<const FE::Real> dry)
{
    if (wet.size() != dry.size()) {
        throw std::invalid_argument(
            "sharp-boundary sample sizes do not match");
    }
    std::vector<FE::Real> result(wet.size(), FE::Real{0.0});
    for (std::size_t i = 0; i < wet.size(); ++i) {
        result[i] = wet[i] - dry[i];
    }
    return result;
}

FE::Real maximumAbsoluteDifference(std::span<const FE::Real> first,
                                   std::span<const FE::Real> second)
{
    if (first.size() != second.size()) {
        throw std::invalid_argument(
            "sharp-boundary comparison sizes do not match");
    }
    FE::Real maximum{0.0};
    for (std::size_t i = 0; i < first.size(); ++i) {
        maximum = std::max(maximum, std::abs(first[i] - second[i]));
    }
    return maximum;
}

FE::Real maximumScalingError(std::span<const FE::Real> sample,
                             std::span<const FE::Real> full,
                             FE::Real fraction)
{
    if (sample.size() != full.size()) {
        throw std::invalid_argument(
            "sharp-boundary scaling sizes do not match");
    }
    FE::Real maximum{0.0};
    for (std::size_t i = 0; i < sample.size(); ++i) {
        maximum = std::max(
            maximum, std::abs(sample[i] - fraction * full[i]));
    }
    return maximum;
}

FE::Real vectorNorm(std::span<const FE::Real> values)
{
    FE::Real squared{0.0};
    for (const auto value : values) {
        squared += value * value;
    }
    return std::sqrt(squared);
}

FE::Real work(std::span<const FE::Real> residual,
              std::span<const FE::Real> solution)
{
    if (residual.size() != solution.size()) {
        throw std::invalid_argument(
            "sharp-boundary work vectors do not match");
    }
    FE::Real value{0.0};
    for (std::size_t i = 0; i < residual.size(); ++i) {
        value += residual[i] * solution[i];
    }
    return value;
}

FE::Real quadraticWork(std::span<const FE::Real> matrix,
                       std::span<const FE::Real> probe)
{
    const std::size_t dimension = probe.size();
    if (matrix.size() != dimension * dimension) {
        throw std::invalid_argument(
            "sharp-boundary quadratic work dimensions do not match");
    }
    FE::Real value{0.0};
    for (std::size_t row = 0u; row < dimension; ++row) {
        for (std::size_t column = 0u; column < dimension; ++column) {
            value += probe[row] * matrix[row * dimension + column] *
                     probe[column];
        }
    }
    return value;
}

FE::Real scaledAbsoluteError(FE::Real actual,
                             FE::Real expected,
                             FE::Real scale)
{
    if (!std::isfinite(scale) || !(std::abs(scale) > FE::Real{0.0})) {
        throw std::invalid_argument(
            "sharp-boundary comparison scale must be finite and nonzero");
    }
    return std::abs(actual - expected) / std::abs(scale);
}

void recordRealProperty(const char* name, FE::Real value)
{
    std::ostringstream text;
    text << std::scientific
         << std::setprecision(std::numeric_limits<FE::Real>::max_digits10)
         << value;
    ::testing::Test::RecordProperty(name, text.str());
}

TEST(FreeSurfaceSharpBoundaryOperators,
     WetFractionSweepMatchesAnalyticOperatorWork)
{
    FE::Real maximum_force_error{0.0};
    FE::Real maximum_flux_error{0.0};
    FE::Real maximum_robin_error{0.0};
    FE::Real maximum_penalty_error{0.0};
    for (const auto family : kSyntheticAssemblyOperatorFamilies) {
        for (const auto side : kActiveSides) {
            SharpBoundaryAssemblyHarness harness(
                family, side, 0, 1, 0, true);
            const auto dry = harness.assemble(FE::Real{0.0});
            const auto full =
                harness.assemble(kParentBoundaryMeasure);
            const auto full_residual =
                difference(full.residual, dry.residual);
            const auto full_jacobian =
                difference(full.jacobian, dry.jacobian);
            ASSERT_GT(
                std::max(vectorNorm(full_residual),
                         vectorNorm(full_jacobian)),
                FE::Real{1.0e-12});

            for (const FE::Real fraction : kWetFractions) {
                const auto sample = harness.assemble(
                    kParentBoundaryMeasure * fraction);
                const FE::Real residual_error =
                    maximumScalingError(
                        difference(sample.residual, dry.residual),
                        full_residual,
                        fraction);
                const FE::Real jacobian_error =
                    maximumScalingError(
                        difference(sample.jacobian, dry.jacobian),
                        full_jacobian,
                        fraction);
                const FE::Real family_error =
                    std::max(residual_error, jacobian_error);
                switch (family) {
                case OperatorFamily::Traction:
                    maximum_force_error =
                        std::max(maximum_force_error, family_error);
                    break;
                case OperatorFamily::Robin:
                    maximum_robin_error =
                        std::max(maximum_robin_error, family_error);
                    break;
                case OperatorFamily::Outflow:
                    maximum_flux_error =
                        std::max(maximum_flux_error, family_error);
                    break;
                case OperatorFamily::SymmetricNitsche:
                case OperatorFamily::UnsymmetricNitsche:
                case OperatorFamily::WallSlip:
                    maximum_penalty_error =
                        std::max(maximum_penalty_error, family_error);
                    break;
                }
            }
        }
    }

    EXPECT_LE(maximum_force_error, FE::Real{1.0e-10});
    EXPECT_LE(maximum_flux_error, FE::Real{1.0e-10});
    EXPECT_LE(maximum_robin_error, FE::Real{1.0e-10});
    EXPECT_LE(maximum_penalty_error, FE::Real{1.0e-10});
    ::testing::Test::RecordProperty(
        "sharp_operator_fraction_case_count",
        static_cast<int>(kWetFractions.size()));
    ::testing::Test::RecordProperty(
        "sharp_operator_family_count",
        static_cast<int>(kSyntheticAssemblyOperatorFamilies.size()));
    ::testing::Test::RecordProperty(
        "sharp_operator_active_side_case_count",
        static_cast<int>(kActiveSides.size()));
    recordRealProperty(
        "sharp_operator_maximum_scaled_force_error",
        maximum_force_error);
    recordRealProperty(
        "sharp_operator_maximum_scaled_flux_error",
        maximum_flux_error);
    recordRealProperty(
        "sharp_operator_maximum_scaled_robin_error",
        maximum_robin_error);
    recordRealProperty(
        "sharp_operator_maximum_scaled_penalty_error",
        maximum_penalty_error);
}

TEST(FreeSurfaceSharpBoundaryOperators,
     ActiveSideReversalUsesComplementarySharpSubset)
{
    SharpBoundaryAssemblyHarness negative(
        OperatorFamily::Traction,
        FE::geometry::CutIntegrationSide::Negative,
        0,
        1,
        0,
        true);
    SharpBoundaryAssemblyHarness positive(
        OperatorFamily::Traction,
        FE::geometry::CutIntegrationSide::Positive,
        0,
        1,
        0,
        true);
    SharpBoundaryAssemblyHarness negative_zero(
        OperatorFamily::Traction,
        FE::geometry::CutIntegrationSide::Negative,
        0,
        1,
        0,
        true,
        FE::Real{0.0});
    SharpBoundaryAssemblyHarness positive_zero(
        OperatorFamily::Traction,
        FE::geometry::CutIntegrationSide::Positive,
        0,
        1,
        0,
        true,
        FE::Real{0.0});
    const auto negative_full =
        negative.assembleGeneratedFraction(FE::Real{1.0});
    const auto negative_zero_full =
        negative_zero.assembleGeneratedFraction(FE::Real{1.0});
    const auto negative_full_delta = difference(
        negative_full.assembly.residual,
        negative_zero_full.assembly.residual);

    FE::Real maximum_complement_error{0.0};
    int marker_mismatch_count = 0;
    constexpr std::array<FE::Real, 4> fractions{{
        FE::Real{0.01},
        FE::Real{0.25},
        FE::Real{0.49},
        FE::Real{0.8},
    }};
    for (const FE::Real fraction : fractions) {
        const FE::Real intercept =
            FE::Real{1.0} -
            std::sqrt(FE::Real{1.0} - fraction);
        const auto negative_sample =
            negative.assembleGeneratedPhysicalIntercept(intercept);
        const auto positive_sample =
            positive.assembleGeneratedPhysicalIntercept(intercept);
        const auto negative_zero_sample =
            negative_zero.assembleGeneratedPhysicalIntercept(intercept);
        const auto positive_zero_sample =
            positive_zero.assembleGeneratedPhysicalIntercept(intercept);
        const auto negative_delta = difference(
            negative_sample.assembly.residual,
            negative_zero_sample.assembly.residual);
        const auto positive_delta = difference(
            positive_sample.assembly.residual,
            positive_zero_sample.assembly.residual);
        std::vector<FE::Real> partition_sum = negative_delta;
        for (std::size_t i = 0u; i < partition_sum.size(); ++i) {
            partition_sum[i] += positive_delta[i];
        }
        maximum_complement_error = std::max(
            maximum_complement_error,
            maximumAbsoluteDifference(
                partition_sum, negative_full_delta));
        EXPECT_NEAR(
            negative_sample.active_measure +
                positive_sample.active_measure,
            kParentBoundaryMeasure,
            FE::Real{2.0e-12});
        if (negative_sample.active_rule_count == 0u ||
            positive_sample.active_rule_count == 0u) {
            ++marker_mismatch_count;
        }
    }

    EXPECT_LE(maximum_complement_error, FE::Real{1.0e-12});
    EXPECT_EQ(marker_mismatch_count, 0);
    ::testing::Test::RecordProperty(
        "sharp_active_side_case_count",
        static_cast<int>(kActiveSides.size()));
    recordRealProperty(
        "sharp_active_side_maximum_complement_error",
        maximum_complement_error);
    ::testing::Test::RecordProperty(
        "sharp_active_side_marker_mismatch_count",
        marker_mismatch_count);
}

TEST(FreeSurfaceSharpBoundaryOperators,
     CompletelyDryBoundaryProducesExactlyZeroWetRows)
{
    FE::Real maximum_repeatability_error{0.0};
    FE::Real maximum_dry_entry_magnitude{0.0};
    int dry_rule_count = 0;
    int explicit_empty_marker_registration_count = 0;
    int whole_face_contribution_count = 0;
    for (const auto family : kSyntheticAssemblyOperatorFamilies) {
        SharpBoundaryAssemblyHarness harness(
            family,
            FE::geometry::CutIntegrationSide::Negative,
            0,
            1,
            0,
            true);
        const auto empty_domains =
            harness.observeExplicitlyEmptyGeneratedDomains();
        EXPECT_TRUE(empty_domains.active_marker_registered);
        EXPECT_TRUE(empty_domains.contact_marker_registered);
        EXPECT_EQ(empty_domains.active_rule_count, 0u);
        EXPECT_EQ(empty_domains.contact_rule_count, 0u);
        if (empty_domains.active_marker_registered &&
            empty_domains.contact_marker_registered) {
            ++explicit_empty_marker_registration_count;
        }
        EXPECT_NO_THROW(
            (void)harness.assembleGeneratedFraction(FE::Real{0.0}));
        const auto first =
            harness.assembleGeneratedFraction(
                FE::Real{0.0}, "sharp_entity_measure_probe");
        const auto second =
            harness.assembleGeneratedFraction(
                FE::Real{0.0}, "sharp_entity_measure_probe");
        const auto empty =
            harness.assembleGeneratedFraction(
                FE::Real{0.0}, "sharp_empty_probe");
        dry_rule_count += static_cast<int>(first.active_rule_count);
        maximum_repeatability_error = std::max(
            maximum_repeatability_error,
            std::max(
                maximumAbsoluteDifference(
                    first.assembly.residual,
                    second.assembly.residual),
                maximumAbsoluteDifference(
                    first.assembly.jacobian,
                    second.assembly.jacobian)));
        for (const auto value : difference(
                 first.assembly.residual, empty.assembly.residual)) {
            maximum_dry_entry_magnitude = std::max(
                maximum_dry_entry_magnitude, std::abs(value));
        }
        for (const auto value : difference(
                 first.assembly.jacobian, empty.assembly.jacobian)) {
            maximum_dry_entry_magnitude = std::max(
                maximum_dry_entry_magnitude, std::abs(value));
        }
        if (first.active_measure != FE::Real{0.0} ||
            first.active_rule_count != 0u) {
            ++whole_face_contribution_count;
        }
    }

    EXPECT_EQ(dry_rule_count, 0);
    EXPECT_EQ(maximum_repeatability_error, FE::Real{0.0});
    EXPECT_EQ(maximum_dry_entry_magnitude, FE::Real{0.0});
    EXPECT_EQ(
        explicit_empty_marker_registration_count,
        static_cast<int>(kSyntheticAssemblyOperatorFamilies.size()));
    EXPECT_EQ(whole_face_contribution_count, 0);
    ::testing::Test::RecordProperty(
        "sharp_dry_operator_family_count",
        static_cast<int>(kSyntheticAssemblyOperatorFamilies.size()));
    ::testing::Test::RecordProperty(
        "sharp_dry_generated_rule_count",
        dry_rule_count);
    recordRealProperty(
        "sharp_dry_repeatability_maximum_error",
        maximum_repeatability_error);
    recordRealProperty(
        "sharp_dry_maximum_entry_magnitude",
        maximum_dry_entry_magnitude);
    ::testing::Test::RecordProperty(
        "sharp_dry_explicit_empty_marker_registration_count",
        explicit_empty_marker_registration_count);
    ::testing::Test::RecordProperty(
        "sharp_dry_whole_face_contribution_count",
        whole_face_contribution_count);
}

TEST(FreeSurfaceSharpBoundaryOperators,
     MissingGeneratedActiveDomainFailsClosed)
{
    int rejection_count = 0;
    for (const auto family : kSyntheticAssemblyOperatorFamilies) {
        SharpBoundaryAssemblyHarness harness(
            family,
            FE::geometry::CutIntegrationSide::Negative,
            0,
            1,
            0,
            true);
        try {
            (void)harness.assemble(std::nullopt);
        } catch (const std::exception& error) {
            if (std::string(error.what()).find(
                    "generated-active boundary selector marker has no "
                    "generated-active provenance") !=
                std::string::npos) {
                ++rejection_count;
                continue;
            }
            throw;
        }
        ADD_FAILURE()
            << "missing generated active domain did not fail for family "
            << static_cast<int>(family);
    }
    EXPECT_EQ(
        rejection_count,
        static_cast<int>(kSyntheticAssemblyOperatorFamilies.size()));
    ::testing::Test::RecordProperty(
        "sharp_missing_domain_rejection_count",
        rejection_count);
}

TEST(FreeSurfaceSharpBoundaryOperators,
     HigherOrderSpacesAndImplicitGeometryFailClosed)
{
    const auto expect_rejection =
        [](int velocity_order,
           int pressure_order,
           ns::FreeSurfaceGeneratedInterfaceGeometry generated_geometry,
           std::string_view expected_message) {
            auto mesh =
                std::make_shared<PartitionedSingleTetraBoundaryMesh>(
                    232, 0, 1, 0);
            auto velocity_space = FE::spaces::VectorSpace(
                FE::spaces::SpaceType::H1,
                mesh,
                velocity_order,
                3);
            auto pressure_space = FE::spaces::Space(
                FE::spaces::SpaceType::H1,
                mesh,
                pressure_order,
                1);
            auto level_set_space = FE::spaces::Space(
                FE::spaces::SpaceType::H1, mesh, 1, 1);
            FE::systems::FESystem system(mesh);
            (void)system.addField(FE::systems::FieldSpec{
                .name = "phi_high_order_guard",
                .space = level_set_space,
                .components = 1,
                .source_kind =
                    FE::systems::FieldSourceKind::PrescribedData,
            });
            auto options = baseOptions();
            options.traction_neumann.push_back(
                ns::IncompressibleNavierStokesVMSOptions::
                    TractionNeumannBC{
                        .boundary_marker = 232,
                        .traction = {1.0, 0.0, 0.0},
                    });
            options.free_surface.push_back(
                ns::IncompressibleNavierStokesVMSOptions::
                    FreeSurfaceBoundary{
                        .implementation =
                            ns::FreeSurfaceImplementation::
                                UnfittedLevelSet,
                        .interface_marker = 231,
                        .level_set_field_name =
                            "phi_high_order_guard",
                        .generated_interface_domain_id =
                            "free_surface",
                        .generated_interface_geometry =
                            generated_geometry,
                        .active_domain =
                            ns::FreeSurfaceActiveDomain::
                                LevelSetNegative,
                        .surface_tension = FE::Real{0.0},
                        .small_cut_aggregation = false,
                    });
            ns::IncompressibleNavierStokesVMSModule module(
                velocity_space,
                pressure_space,
                std::move(options));
            try {
                module.registerOn(system);
            } catch (const std::invalid_argument& error) {
                EXPECT_NE(
                    std::string(error.what()).find(expected_message),
                    std::string::npos);
                return;
            }
            FAIL() << "sharp high-order envelope did not fail closed";
        };

    expect_rejection(2, 1, ns::FreeSurfaceGeneratedInterfaceGeometry::LinearCorner,
                     "order-1 velocity and pressure");
    expect_rejection(1, 2, ns::FreeSurfaceGeneratedInterfaceGeometry::LinearCorner,
                     "order-1 velocity and pressure");
    expect_rejection(
        1,
        1,
        ns::FreeSurfaceGeneratedInterfaceGeometry::HighOrderImplicit,
        "Generated_interface_geometry=LinearCorner");
    ::testing::Test::RecordProperty(
        "sharp_high_order_envelope_rejection_count", 3);
}

TEST(FreeSurfaceSharpBoundaryOperators,
     StructuredManufacturedChannelTracksDistinctExteriorRoles)
{
    constexpr std::array<FE::Real, 9> interface_heights{{
        FE::Real{0.05},
        FE::Real{0.125},
        FE::Real{0.25},
        FE::Real{0.375},
        FE::Real{0.505},
        FE::Real{0.625},
        FE::Real{0.75},
        FE::Real{0.875},
        FE::Real{0.95},
    }};
    constexpr FE::Real reference_height = FE::Real{0.75};
    constexpr std::array<FE::Real, 3> probe_value{{
        FE::Real{0.7}, FE::Real{-0.4}, FE::Real{0.6}}};

    const StructuredChannelOperatorScales baseline_scales{
        .inlet_traction = FE::Real{0.0},
        .outlet_pressure = FE::Real{0.0},
        .sidewall_nitsche_gamma = FE::Real{6.0},
    };
    auto force_scales = baseline_scales;
    force_scales.inlet_traction = FE::Real{1.0};
    auto flux_scales = baseline_scales;
    flux_scales.outlet_pressure = FE::Real{1.0};

    StructuredChannelAssemblyHarness baseline(
        2, 0, 1, ChannelPartition::Serial, baseline_scales, true, false);
    StructuredChannelAssemblyHarness force(
        2, 0, 1, ChannelPartition::Serial, force_scales, true, false);
    StructuredChannelAssemblyHarness flux(
        2, 0, 1, ChannelPartition::Serial, flux_scales, true, false);
    const auto probe = baseline.constantVelocityProbe(probe_value);

    const auto baseline_reference = baseline.assemble(reference_height);
    const auto force_reference = force.assemble(reference_height);
    const auto flux_reference = flux.assemble(reference_height);
    const FE::Real reference_force_work = work(
        difference(force_reference.residual,
                   baseline_reference.residual),
        probe);
    const FE::Real reference_flux_work = work(
        difference(flux_reference.residual,
                   baseline_reference.residual),
        probe);
    ASSERT_GT(std::abs(reference_force_work), FE::Real{1.0e-12});
    ASSERT_GT(std::abs(reference_flux_work), FE::Real{1.0e-12});

    FE::Real maximum_force_error{0.0};
    FE::Real maximum_flux_error{0.0};
    FE::Real maximum_measure_error{0.0};
    for (const FE::Real height : interface_heights) {
        const auto baseline_sample = baseline.assemble(height);
        const auto force_sample = force.assemble(height);
        const auto flux_sample = flux.assemble(height);

        constexpr std::array<FE::Real, 3> parent_measures{{
            FE::Real{1.0}, FE::Real{1.0}, FE::Real{2.0}}};
        for (std::size_t role = 0u; role < 3u; ++role) {
            const FE::Real expected_measure =
                parent_measures[role] * height;
            maximum_measure_error = std::max(
                maximum_measure_error,
                std::abs(
                    force_sample.geometry.active_measures[role] -
                    expected_measure));
            EXPECT_NEAR(
                force_sample.geometry.parent_measures[role],
                parent_measures[role],
                FE::Real{2.0e-12});
            EXPECT_GT(
                force_sample.geometry.active_rule_counts[role], 0u);
        }
        const FE::Real force_work = work(
            difference(force_sample.residual,
                       baseline_sample.residual),
            probe);
        const FE::Real flux_work = work(
            difference(flux_sample.residual,
                       baseline_sample.residual),
            probe);
        const FE::Real ratio = height / reference_height;
        maximum_force_error = std::max(
            maximum_force_error,
            scaledAbsoluteError(force_work,
                                ratio * reference_force_work,
                                reference_force_work));
        maximum_flux_error = std::max(
            maximum_flux_error,
            scaledAbsoluteError(flux_work,
                                ratio * reference_flux_work,
                                reference_flux_work));
    }

    EXPECT_LE(maximum_measure_error, FE::Real{2.0e-11});
    EXPECT_LE(maximum_force_error, FE::Real{1.0e-9});
    EXPECT_LE(maximum_flux_error, FE::Real{1.0e-9});
    ::testing::Test::RecordProperty("sharp_channel_boundary_role_count", 3);
    ::testing::Test::RecordProperty(
        "sharp_channel_structured_cell_count",
        static_cast<int>(baseline.cellCount()));
    ::testing::Test::RecordProperty(
        "sharp_channel_crossing_state_count",
        static_cast<int>(interface_heights.size()));
    recordRealProperty(
        "sharp_channel_maximum_wet_measure_error",
        maximum_measure_error);
    recordRealProperty(
        "sharp_channel_maximum_scaled_force_error",
        maximum_force_error);
    recordRealProperty(
        "sharp_channel_maximum_scaled_flux_error",
        maximum_flux_error);
}

TEST(FreeSurfaceSharpBoundaryOperators,
     StructuredVertexCrossingGlobalWorkJumpConvergesUnderRefinement)
{
    constexpr std::array<int, 4> cells_per_unit_length{{
        2,
        4,
        6,
        8,
    }};
    constexpr FE::Real crossing_offset = FE::Real{0.05};
    constexpr std::array<FE::Real, 3> probe_value{{
        FE::Real{1.25}, FE::Real{-0.5}, FE::Real{0.75}}};
    const StructuredChannelOperatorScales baseline_scales{
        .inlet_traction = FE::Real{0.0},
        .outlet_pressure = FE::Real{0.0},
        .sidewall_nitsche_gamma = FE::Real{6.0},
    };
    auto traction_scales = baseline_scales;
    traction_scales.inlet_traction = FE::Real{1.0};

    std::array<FE::Real, cells_per_unit_length.size()> jumps{};
    int finest_cell_count = 0;
    for (std::size_t level = 0u;
         level < cells_per_unit_length.size();
         ++level) {
        const int resolution = cells_per_unit_length[level];
        StructuredChannelAssemblyHarness baseline(
            resolution,
            0,
            1,
            ChannelPartition::Serial,
            baseline_scales,
            true,
            false);
        StructuredChannelAssemblyHarness traction(
            resolution,
            0,
            1,
            ChannelPartition::Serial,
            traction_scales,
            true,
            false);
        const auto probe = baseline.constantVelocityProbe(probe_value);
        const FE::Real mesh_size =
            FE::Real{1.0} / static_cast<FE::Real>(resolution);
        const FE::Real left_height =
            FE::Real{0.5} - crossing_offset * mesh_size;
        const FE::Real right_height =
            FE::Real{0.5} + crossing_offset * mesh_size;
        const auto baseline_left = baseline.assemble(left_height);
        const auto traction_left = traction.assemble(left_height);
        const auto baseline_right = baseline.assemble(right_height);
        const auto traction_right = traction.assemble(right_height);
        const auto left_work = difference(
            traction_left.residual, baseline_left.residual);
        const auto right_work = difference(
            traction_right.residual, baseline_right.residual);
        jumps[level] = std::abs(
            work(difference(right_work, left_work), probe));
        EXPECT_TRUE(std::isfinite(jumps[level]));
        EXPECT_GT(jumps[level], FE::Real{0.0});
        EXPECT_NEAR(
            traction_left.geometry.active_measures[0],
            left_height,
            FE::Real{2.0e-11});
        EXPECT_NEAR(
            traction_right.geometry.active_measures[0],
            right_height,
            FE::Real{2.0e-11});
        finest_cell_count = static_cast<int>(traction.cellCount());
    }

    int strict_decrease_count = 0;
    for (std::size_t level = 1u; level < jumps.size(); ++level) {
        if (jumps[level] < jumps[level - 1u]) {
            ++strict_decrease_count;
        }
        EXPECT_LT(jumps[level], jumps[level - 1u]);
    }
    const FE::Real fine_to_coarse_ratio = jumps.back() / jumps.front();
    EXPECT_LT(fine_to_coarse_ratio, FE::Real{1.0});

    ::testing::Test::RecordProperty(
        "sharp_vertex_crossing_refinement_level_count",
        static_cast<int>(cells_per_unit_length.size()));
    ::testing::Test::RecordProperty(
        "sharp_vertex_crossing_strict_decrease_count",
        strict_decrease_count);
    ::testing::Test::RecordProperty(
        "sharp_vertex_crossing_finest_structured_cell_count",
        finest_cell_count);
    recordRealProperty(
        "sharp_vertex_crossing_fine_to_coarse_jump_ratio",
        fine_to_coarse_ratio);
}

TEST(FreeSurfaceSharpBoundaryOperators,
     SyntheticNitscheTraceSamplingFailsWithoutAggregationCertificate)
{
    int rejection_count = 0;
    for (const auto policy : kNitscheOperatorFamilies) {
        for (const auto side : kActiveSides) {
            try {
                SharpBoundaryAssemblyHarness harness(
                    policy, side, 0, 1, 0, true);
                (void)harness;
            } catch (const std::invalid_argument& error) {
                EXPECT_NE(
                    std::string(error.what()).find(
                        "generated-boundary Nitsche routes require CutVolume "
                        "small-cut aggregation and aggregate-trace "
                        "certification"),
                    std::string::npos);
                ++rejection_count;
                continue;
            }
            ADD_FAILURE()
                << "synthetic generated-boundary Nitsche route did not "
                   "fail before trace sampling for policy "
                << static_cast<int>(policy);
        }
    }

    const int expected_rejection_count = static_cast<int>(
        kNitscheOperatorFamilies.size() * kActiveSides.size());
    EXPECT_EQ(rejection_count, expected_rejection_count);
    ::testing::Test::RecordProperty(
        "sharp_nitsche_uncertified_registration_rejection_count",
        rejection_count);
    ::testing::Test::RecordProperty(
        "sharp_nitsche_uncertified_registration_case_count",
        expected_rejection_count);
}

TEST(FreeSurfaceSharpBoundaryOperators,
     StructuredSyntheticNitscheRouteFailsWithoutAggregationCertificate)
{
    const StructuredChannelOperatorScales scales{
        .inlet_traction = FE::Real{0.0},
        .outlet_pressure = FE::Real{0.0},
        .sidewall_nitsche_gamma = FE::Real{12.0},
    };
    try {
        StructuredChannelAssemblyHarness harness(
            2, 0, 1, ChannelPartition::Serial, scales, true);
        (void)harness;
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(
            std::string(error.what()).find(
                "generated-boundary Nitsche routes require CutVolume "
                "small-cut aggregation and aggregate-trace certification"),
            std::string::npos);
        ::testing::Test::RecordProperty(
            "sharp_structured_nitsche_uncertified_registration_rejection_count",
            1);
        return;
    }
    FAIL() << "structured synthetic generated-boundary Nitsche route did not "
              "fail before assembly";
}
#if FE_HAS_MPI || defined(MESH_HAS_MPI)

std::vector<FE::Real> globalSum(std::span<const FE::Real> local)
{
    static_assert(std::is_same_v<FE::Real, double>);
    if (local.size() > static_cast<std::size_t>(
                           std::numeric_limits<int>::max())) {
        throw std::overflow_error(
            "sharp-boundary reduction exceeds the MPI count range");
    }
    std::vector<FE::Real> global(local.size(), FE::Real{0.0});
    const int count = static_cast<int>(local.size());
    if (MPI_Allreduce(local.data(),
                      global.data(),
                      count,
                      MPI_DOUBLE,
                      MPI_SUM,
                      MPI_COMM_WORLD) != MPI_SUCCESS) {
        throw std::runtime_error("sharp-boundary vector reduction failed");
    }
    return global;
}

int globalSum(int local)
{
    int global = 0;
    if (MPI_Allreduce(
            &local, &global, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD) !=
        MPI_SUCCESS) {
        throw std::runtime_error("sharp-boundary count reduction failed");
    }
    return global;
}

FE::Real globalSum(FE::Real local)
{
    FE::Real global{0.0};
    if (MPI_Allreduce(
            &local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD) !=
        MPI_SUCCESS) {
        throw std::runtime_error("sharp-boundary scalar reduction failed");
    }
    return global;
}

FE::Real globalMaximum(FE::Real local)
{
    FE::Real global{0.0};
    if (MPI_Allreduce(
            &local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD) !=
        MPI_SUCCESS) {
        throw std::runtime_error("sharp-boundary maximum reduction failed");
    }
    return global;
}

bool mpiWorld(int& rank, int& size)
{
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) {
        return false;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    return true;
}

#if FE_HAS_MPI

class FittedALENumericHistoryFixture {
public:
    static constexpr int boundary_marker = 246;

    FittedALENumericHistoryFixture(int rank,
                                   int size,
                                   bool drift_declaration = false)
        : revision_stamp_(makeRevisionStamp(rank))
        , mesh_(std::make_shared<PartitionedSingleTetraBoundaryMesh>(
              boundary_marker,
              rank,
              size,
              /*owner_rank=*/0,
              FE::Real{1.0},
              std::optional<std::array<std::uint64_t, 8>>{
                  revision_stamp_}))
        , system_(mesh_)
    {
        auto displacement_space = makeVelocitySpace(mesh_);
        auto pressure_space = makePressureSpace(mesh_);

        // MeshNitsche: the fluid equation registers first; the harmonic mesh
        // motion registered after it acts on the mesh velocity.
        auto fluid_options = baseOptions();
        const std::string velocity_field_name =
            drift_declaration && rank == 0
                ? "u_rank_zero_declaration_drift"
                : "u";
        fluid_options.velocity_field_name = velocity_field_name;
        fluid_options.enable_ale = true;
        fluid_options.mesh_displacement_field_name =
            "mesh_displacement";
        fluid_options.mesh_velocity_field_name = "mesh_velocity";
        fluid_options.auto_register_mesh_displacement_field = true;
        fluid_options.free_surface.push_back(
            ns::IncompressibleNavierStokesVMSOptions::FreeSurfaceBoundary{
                .implementation = ns::FreeSurfaceImplementation::FittedALE,
                .boundary_marker = boundary_marker,
                .external_pressure = FE::Real{0.0},
                .tangential_mesh_policy =
                    ns::FreeSurfaceTangentialMeshPolicy::Free,
                .tangential_mesh_penalty = FE::Real{1.0},
                .kinematic_enforcement =
                    ns::FreeSurfaceKinematicEnforcement::MeshNitsche,
            });
        ns::IncompressibleNavierStokesVMSModule fluid_module(
            displacement_space, pressure_space, std::move(fluid_options));
        fluid_module.registerOn(system_);

        mm::HarmonicMeshMotionOptions mesh_options;
        mesh_options.field_name = "mesh_displacement";
        mesh_options.operator_tag = "mesh_motion";
        mesh_options.kappa = FE::Real{1.5};
        mesh_options.quantity = mm::HarmonicQuantity::Velocity;
        mm::HarmonicMeshMotionModule mesh_module(
            displacement_space, std::move(mesh_options));
        mesh_module.registerOn(system_);

        displacement_ = system_.findFieldByName("mesh_displacement");
        velocity_ = system_.findFieldByName(velocity_field_name);
        pressure_ = system_.findFieldByName("p");
        if (displacement_ == FE::INVALID_FIELD_ID ||
            velocity_ == FE::INVALID_FIELD_ID ||
            pressure_ == FE::INVALID_FIELD_ID ||
            meshNormalConstraintStageMeasurements(system_).fittedALENormalOperatorStageMeasurementDeclarations()
                    .size() != 1u) {
            throw std::runtime_error(
                "fitted-ALE numeric-history fixture registration failed");
        }

        mesh_->enforcePartitionOwnership();
        FE::systems::SetupOptions setup_options;
        setup_options.dof_options.my_rank = rank;
        setup_options.dof_options.world_size = size;
        setup_options.dof_options.mpi_comm = MPI_COMM_WORLD;
        system_.setup(
            setup_options,
            makePartitionedSingleTetraSetupInputs(/*owner_rank=*/0));

        const auto state_size = static_cast<std::size_t>(
            system_.dofHandler().getNumDofs());
        stage_state_.assign(state_size, FE::Real{0.0});
        stage_rate_.assign(state_size, FE::Real{0.0});
        for (FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
            setFieldComponentValue(
                stage_state_, system_, velocity_, vertex, 0, FE::Real{0.35});
            setFieldComponentValue(
                stage_state_, system_, velocity_, vertex, 1, FE::Real{-0.2});
            setFieldComponentValue(
                stage_state_, system_, velocity_, vertex, 2, FE::Real{0.1});
            setFieldComponentValue(
                stage_state_, system_, pressure_, vertex, 0, FE::Real{0.0});
            setFieldComponentValue(
                stage_rate_, system_, displacement_, vertex, 0, FE::Real{0.1});
            setFieldComponentValue(
                stage_rate_, system_, displacement_, vertex, 1, FE::Real{-0.05});
            setFieldComponentValue(
                stage_rate_, system_, displacement_, vertex, 2, FE::Real{0.3});
        }
    }

    [[nodiscard]] FE::systems::FESystem& system() noexcept
    {
        return system_;
    }

    [[nodiscard]] FE::systems::SystemStateView state() const
    {
        FE::systems::SystemStateView result;
        result.time = FE::Real{0.35};
        result.dt = FE::Real{0.05};
        result.effective_dt = FE::Real{0.05};
        result.dt_prev = FE::Real{0.05};
        result.u = std::span<const FE::Real>(stage_state_);
        result.u_prev = std::span<const FE::Real>(stage_rate_);
        return result;
    }

    [[nodiscard]] FE::systems::OperatorStageMeasurementMetadata metadata(
        std::uint64_t state_revision,
        std::uint64_t rate_revision) const
    {
        // The backward-Euler level of step 7 from t = 0.30 to 0.35, with the
        // stage stamp, revisions and derivative fields a participant certifies.
        namespace ts = FE::timestepping;
        const auto backward_euler =
            ts::test::schemeOptions(ts::SchemeKind::BackwardEuler);
        auto level = ts::endpointTimeLevel(
            ts::operatorStageCapabilities(backward_euler),
            ts::operatorStageRecordName(backward_euler), 1, 7u, 0u,
            FE::Real{0.30}, FE::Real{0.35}, FE::Real{0.05});
        level.expected_stage_geometry = stageGeometry();
        level.state_revision = state_revision;
        level.rate_revision = rate_revision;
        level.derivative_fields = {displacement_};
        return level;
    }

    [[nodiscard]] FE::systems::OperatorStageGeometryMetadata
    stageGeometry() const noexcept
    {
        return FE::systems::OperatorStageGeometryMetadata{
            .geometry_revision = revision_stamp_[0],
            .topology_revision = revision_stamp_[1],
            .ownership_revision = revision_stamp_[2],
            .numbering_revision = revision_stamp_[3],
            .field_layout_revision = revision_stamp_[4],
            .label_revision = revision_stamp_[5],
            .active_configuration_epoch = revision_stamp_[6],
            .coordinate_configuration_key = revision_stamp_[7],
        };
    }

private:
    [[nodiscard]] static std::array<std::uint64_t, 8>
    makeRevisionStamp(int rank)
    {
        const auto base = std::uint64_t{1000} +
                          std::uint64_t{100} *
                              static_cast<std::uint64_t>(rank);
        return {{base + 1u,
                 base + 2u,
                 base + 3u,
                 base + 4u,
                 base + 5u,
                 base + 6u,
                 base + 7u,
                 base + 8u}};
    }

    std::array<std::uint64_t, 8> revision_stamp_{};
    std::shared_ptr<PartitionedSingleTetraBoundaryMesh> mesh_{};
    FE::systems::FESystem system_;
    FE::FieldId displacement_{FE::INVALID_FIELD_ID};
    FE::FieldId velocity_{FE::INVALID_FIELD_ID};
    FE::FieldId pressure_{FE::INVALID_FIELD_ID};
    std::vector<FE::Real> stage_state_{};
    std::vector<FE::Real> stage_rate_{};
};

#endif

#endif

TEST(MovingDomainPhysicsMPI,
     FittedALEOperatorStageHistoryCommitsCompleteGlobalMomentsAndRejectsRankDrift)
{
#if FE_HAS_MPI
    int rank = 0;
    int size = 1;
    if (!mpiWorld(rank, size) || size != 2) {
        GTEST_SKIP() << "requires an MPI launch with exactly two ranks";
    }

    FittedALENumericHistoryFixture fixture(rank, size);
    auto& system = fixture.system();
    const auto state = fixture.state();
    const auto metadata = fixture.metadata(
        /*state_revision=*/101u,
        /*rate_revision=*/202u);

    ASSERT_NO_THROW(
        meshNormalConstraintStageMeasurements(system).stageFittedALENormalOperatorStageMeasurements(
            state, metadata));
    auto pending =
        meshNormalConstraintStageMeasurements(system).pendingFittedALENormalOperatorStageMeasurements();
    ASSERT_EQ(pending.size(), 1u);
    ASSERT_TRUE(pending.front().stage.expected_stage_geometry.has_value());
    const auto raw = pending.front().raw;
    const auto expected_geometry = fixture.stageGeometry();
    EXPECT_EQ(*pending.front().stage.expected_stage_geometry,
              expected_geometry);
    EXPECT_EQ(raw.stage_mesh_revision, expected_geometry);
    EXPECT_EQ(
        raw.stage_mesh_revision.geometry_revision,
        std::uint64_t{1001} +
            std::uint64_t{100} * static_cast<std::uint64_t>(rank));

    const auto expect_global_value = [size](FE::Real value) {
        const FE::Real sum = globalSum(value);
        const FE::Real scale = std::max(
            FE::Real{1.0},
            std::abs(value) * static_cast<FE::Real>(size));
        EXPECT_NEAR(
            sum,
            static_cast<FE::Real>(size) * value,
            FE::Real{1.0e-12} * scale);
    };
    EXPECT_TRUE(std::isfinite(raw.A));
    EXPECT_TRUE(std::isfinite(raw.Wn));
    EXPECT_TRUE(std::isfinite(raw.Un));
    EXPECT_TRUE(std::isfinite(raw.gap_sq));
    EXPECT_TRUE(std::isfinite(raw.mesh_velocity_sq));
    EXPECT_TRUE(std::isfinite(raw.mesh_normal_sq));
    EXPECT_TRUE(std::isfinite(raw.mesh_tangential_sq));
    EXPECT_FALSE(raw.tangential_target_gap_sq.has_value());
    EXPECT_NEAR(raw.A, kParentBoundaryMeasure, FE::Real{1.0e-12});
    EXPECT_GT(std::abs(raw.Wn), FE::Real{0.0});
    EXPECT_GT(std::abs(raw.Un), FE::Real{0.0});
    EXPECT_GT(raw.gap_sq, FE::Real{0.0});
    EXPECT_NEAR(
        raw.mesh_velocity_sq,
        raw.A * FE::Real{0.1025},
        FE::Real{1.0e-12});
    EXPECT_GE(raw.mesh_normal_sq, FE::Real{0.0});
    EXPECT_GE(raw.mesh_tangential_sq, FE::Real{0.0});
    EXPECT_NEAR(
        raw.mesh_velocity_sq,
        raw.mesh_normal_sq + raw.mesh_tangential_sq,
        FE::Real{1.0e-12});
    EXPECT_NEAR(
        raw.gap_sq,
        (raw.Wn - raw.Un) * (raw.Wn - raw.Un) / raw.A,
        FE::Real{1.0e-12});
    expect_global_value(raw.A);
    expect_global_value(raw.Wn);
    expect_global_value(raw.Un);
    expect_global_value(raw.gap_sq);
    expect_global_value(raw.mesh_velocity_sq);
    expect_global_value(raw.mesh_normal_sq);
    expect_global_value(raw.mesh_tangential_sq);
    EXPECT_TRUE(
        meshNormalConstraintStageMeasurements(system).fittedALENormalOperatorStageMeasurementHistory().empty());

    ASSERT_NO_THROW(
        meshNormalConstraintStageMeasurements(system).commitPendingFittedALENormalOperatorStageMeasurements(
            /*accepted_step=*/7u,
            FE::Real{0.35},
            FE::Real{0.05}));
    EXPECT_TRUE(
        meshNormalConstraintStageMeasurements(system).pendingFittedALENormalOperatorStageMeasurements().empty());
    auto history =
        meshNormalConstraintStageMeasurements(system).fittedALENormalOperatorStageMeasurementHistory();
    ASSERT_EQ(history.size(), 1u);
    EXPECT_DOUBLE_EQ(history.front().raw.A, raw.A);
    EXPECT_DOUBLE_EQ(history.front().raw.Wn, raw.Wn);
    EXPECT_DOUBLE_EQ(history.front().raw.Un, raw.Un);
    EXPECT_DOUBLE_EQ(history.front().raw.gap_sq, raw.gap_sq);
    EXPECT_DOUBLE_EQ(
        history.front().raw.mesh_velocity_sq,
        raw.mesh_velocity_sq);
    EXPECT_DOUBLE_EQ(
        history.front().raw.mesh_normal_sq,
        raw.mesh_normal_sq);
    EXPECT_DOUBLE_EQ(
        history.front().raw.mesh_tangential_sq,
        raw.mesh_tangential_sq);
    EXPECT_FALSE(
        history.front().raw.tangential_target_gap_sq.has_value());
    EXPECT_EQ(history.front().raw.stage_mesh_revision,
              expected_geometry);

    ASSERT_NO_THROW(
        meshNormalConstraintStageMeasurements(system).stageFittedALENormalOperatorStageMeasurements(
            state, metadata));
    ASSERT_NO_THROW(
        meshNormalConstraintStageMeasurements(system).commitPendingFittedALENormalOperatorStageMeasurements(
            /*accepted_step=*/7u,
            FE::Real{0.35},
            FE::Real{0.05}));
    EXPECT_EQ(
        meshNormalConstraintStageMeasurements(system).fittedALENormalOperatorStageMeasurementHistory().size(),
        1u);
    EXPECT_TRUE(
        meshNormalConstraintStageMeasurements(system).pendingFittedALENormalOperatorStageMeasurements().empty());

    ASSERT_NO_THROW(
        meshNormalConstraintStageMeasurements(system).stageFittedALENormalOperatorStageMeasurements(
            state, metadata));
    meshNormalConstraintStageMeasurements(system).discardPendingFittedALENormalOperatorStageMeasurements();
    EXPECT_TRUE(
        meshNormalConstraintStageMeasurements(system).pendingFittedALENormalOperatorStageMeasurements().empty());
    EXPECT_EQ(
        meshNormalConstraintStageMeasurements(system).fittedALENormalOperatorStageMeasurementHistory().size(),
        1u);

    const auto expect_coordinated_rejection =
        [&](FittedALENumericHistoryFixture& rejected_fixture,
            FE::systems::OperatorStageMeasurementMetadata rejected_metadata,
            std::size_t expected_history_size) {
            bool rejected = false;
            std::string error_message;
            try {
                meshNormalConstraintStageMeasurements(rejected_fixture.system())
                    .stageFittedALENormalOperatorStageMeasurements(
                        rejected_fixture.state(),
                        std::move(rejected_metadata));
            } catch (const std::exception& error) {
                rejected = true;
                error_message = error.what();
            }
            const int rejection_count = globalSum(rejected ? 1 : 0);
            const int consensus_message_count = globalSum(
                error_message.find(
                    "differ across active communicator ranks") !=
                        std::string::npos
                    ? 1
                    : 0);
            EXPECT_EQ(rejection_count, size);
            EXPECT_EQ(consensus_message_count, size);
            EXPECT_TRUE(
                meshNormalConstraintStageMeasurements(rejected_fixture.system())
                    .pendingFittedALENormalOperatorStageMeasurements()
                    .empty());
            EXPECT_EQ(
                meshNormalConstraintStageMeasurements(rejected_fixture.system())
                    .fittedALENormalOperatorStageMeasurementHistory()
                    .size(),
                expected_history_size);
            meshNormalConstraintStageMeasurements(rejected_fixture.system())
                .discardPendingFittedALENormalOperatorStageMeasurements();
        };

    auto state_revision_drift = fixture.metadata(
        /*state_revision=*/301u + static_cast<std::uint64_t>(rank),
        /*rate_revision=*/402u);
    expect_coordinated_rejection(
        fixture, std::move(state_revision_drift), 1u);

    auto rate_revision_drift = fixture.metadata(
        /*state_revision=*/501u,
        /*rate_revision=*/602u + static_cast<std::uint64_t>(rank));
    expect_coordinated_rejection(
        fixture, std::move(rate_revision_drift), 1u);

    bool declaration_rejected = false;
    std::string declaration_error;
    try {
        FittedALENumericHistoryFixture declaration_drift_fixture(
            rank, size, /*drift_declaration=*/true);
        static_cast<void>(declaration_drift_fixture);
    } catch (const std::exception& error) {
        declaration_rejected = true;
        declaration_error = error.what();
    }
    EXPECT_EQ(globalSum(declaration_rejected ? 1 : 0), size);
    EXPECT_EQ(
        globalSum(
            declaration_error.find(
                "boundary-reduction exterior-measure table differs across "
                "communicator ranks") != std::string::npos
                ? 1
                : 0),
        size);

    ::testing::Test::RecordProperty(
        "fitted_ale_operator_stage_global_moment_count", 4);
    ::testing::Test::RecordProperty(
        "fitted_ale_operator_stage_rank_local_revision_count", 8);
    ::testing::Test::RecordProperty(
        "fitted_ale_operator_stage_coordinated_drift_cases", 3);
#else
    GTEST_SKIP() << "requires an MPI-enabled build";
#endif
}

TEST(MovingDomainPhysicsMPI,
     MeshBoundaryHistoryRejectsRankDriftAndRollsBackCollectively)
{
#if FE_HAS_MPI
    int rank = 0;
    int size = 1;
    if (!mpiWorld(rank, size) || size < 2) {
        GTEST_SKIP() << "requires an MPI launch with at least two ranks";
    }

    constexpr int marker = 245;
    constexpr std::string_view operator_tag = "mpi_mesh_history";
    auto mesh = std::make_shared<PartitionedSingleTetraBoundaryMesh>(
        marker, rank, size, /*owner_rank=*/0);
    auto displacement_space = makeVelocitySpace(mesh);

    mm::HarmonicMeshMotionOptions options;
    options.operator_tag = std::string(operator_tag);
    options.normal_constraint.push_back(mm::NormalConstraintBC{
        .boundary_marker = marker,
        .quantity = mm::NormalConstraintQuantity::Displacement,
        .target = FE::Real{0.0},
        .penalty = FE::Real{4.0},
        .velocity_time_scale = FE::Real{1.0},
    });
    options.tangential_policy.push_back(mm::TangentialPolicyBC{
        .boundary_marker = marker,
        .policy = mm::TangentialMeshPolicy::Free,
        .quantity = mm::TangentialConstraintQuantity::Displacement,
        .target = {FE::Real{0.0}, FE::Real{0.0}, FE::Real{0.0}},
        .penalty = FE::Real{1.0},
        .velocity_time_scale = FE::Real{1.0},
    });

    FE::systems::FESystem system(mesh);
    mm::HarmonicMeshMotionModule module(
        displacement_space, std::move(options));
    module.registerOn(system);

    const auto normal_declarations =
        system.meshNormalBoundaryConstraints();
    const FE::analysis::BoundaryConditionDescriptor*
        duplicate_normal_descriptor_source = nullptr;
    if (normal_declarations.size() == 1u &&
        normal_declarations.front().consumer_binding.has_value()) {
        const auto& normal_binding =
            *normal_declarations.front().consumer_binding;
        const auto descriptor = std::find_if(
            system.boundaryConditionDescriptors().begin(),
            system.boundaryConditionDescriptors().end(),
            [&](const auto& candidate) {
                return candidate.source ==
                       normal_binding.mesh_descriptor_source;
            });
        if (descriptor != system.boundaryConditionDescriptors().end()) {
            duplicate_normal_descriptor_source = &*descriptor;
        }
    }
    const int fixture_ready_count = globalSum(
        duplicate_normal_descriptor_source != nullptr ? 1 : 0);
    ASSERT_EQ(fixture_ready_count, size)
        << "MPI mesh-history fixture must bind one normal row on every rank";
    ASSERT_NE(duplicate_normal_descriptor_source, nullptr);
    const auto duplicate_normal_descriptor =
        *duplicate_normal_descriptor_source;

    mesh->enforcePartitionOwnership();
    FE::systems::SetupOptions setup_options;
    setup_options.dof_options.my_rank = rank;
    setup_options.dof_options.world_size = size;
    setup_options.dof_options.mpi_comm = MPI_COMM_WORLD;
    system.setup(
        setup_options,
        makePartitionedSingleTetraSetupInputs(/*owner_rank=*/0));

    bool individual_rejected = false;
    std::string individual_error;
    try {
        system.recordAcceptedMeshNormalBoundaryConstraints(
            /*accepted_step=*/1u,
            FE::Real{0.1},
            FE::Real{0.1},
            /*state_revision=*/11u);
    } catch (const std::exception& error) {
        individual_rejected = true;
        individual_error = error.what();
    }
    const int individual_rejection_count =
        globalSum(individual_rejected ? 1 : 0);
    const int individual_message_count = globalSum(
        individual_error.find(
            "distributed accepted history requires the combined normal "
            "and tangential provenance transaction") != std::string::npos
            ? 1
            : 0);
    const int individual_empty_history_count = globalSum(
        system.meshNormalBoundaryConstraintHistory().empty() &&
                system.meshTangentialBoundaryPolicyHistory().empty()
            ? 1
            : 0);

    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    bool metadata_rejected = false;
    std::string metadata_error;
    try {
        system.recordAcceptedMeshBoundaryProvenance(
            /*accepted_step=*/2u,
            FE::Real{0.2},
            FE::Real{0.1},
            /*state_revision=*/20u +
                static_cast<std::uint64_t>(rank));
    } catch (const std::exception& error) {
        metadata_rejected = true;
        metadata_error = error.what();
    }
    auto metadata_log = testing::internal::GetCapturedStdout();
    metadata_log += testing::internal::GetCapturedStderr();

    const int metadata_rejection_count =
        globalSum(metadata_rejected ? 1 : 0);
    const int metadata_message_count = globalSum(
        metadata_error.find("accepted metadata") != std::string::npos &&
                metadata_error.find("differ across ranks") !=
                    std::string::npos
            ? 1
            : 0);
    const int metadata_empty_history_count = globalSum(
        system.meshNormalBoundaryConstraintHistory().empty() &&
                system.meshTangentialBoundaryPolicyHistory().empty()
            ? 1
            : 0);
    const int metadata_accepted_log_count = globalSum(
        metadata_log.find(
            "diagnostic=mesh_normal_boundary_constraint_history") !=
                std::string::npos ||
                metadata_log.find(
                    "diagnostic=mesh_tangential_boundary_policy_history") !=
                    std::string::npos
            ? 1
            : 0);

    bool duplicate_descriptor_inserted = true;
    std::string duplicate_descriptor_insertion_error;
    if (rank == 0) {
        try {
            system.addBoundaryConditionDescriptor(
                duplicate_normal_descriptor, operator_tag);
        } catch (const std::exception& error) {
            duplicate_descriptor_inserted = false;
            duplicate_descriptor_insertion_error = error.what();
        }
    }
    const int duplicate_descriptor_insertion_count = globalSum(
        duplicate_descriptor_inserted ? 1 : 0);
    ASSERT_EQ(duplicate_descriptor_insertion_count, size)
        << "rank-local duplicate descriptor insertion failed: "
        << duplicate_descriptor_insertion_error;

    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    bool duplicate_rejected = false;
    std::string duplicate_error;
    try {
        system.recordAcceptedMeshBoundaryProvenance(
            /*accepted_step=*/2u,
            FE::Real{0.2},
            FE::Real{0.1},
            /*state_revision=*/21u);
    } catch (const std::exception& error) {
        duplicate_rejected = true;
        duplicate_error = error.what();
    }
    auto duplicate_log = testing::internal::GetCapturedStdout();
    duplicate_log += testing::internal::GetCapturedStderr();

    const int duplicate_rejection_count =
        globalSum(duplicate_rejected ? 1 : 0);
    const int duplicate_local_validation_count = globalSum(
        duplicate_error.find(
            "requires exactly one matching mesh normal boundary descriptor") !=
                std::string::npos
            ? 1
            : 0);
    const int duplicate_remote_rejection_count = globalSum(
        duplicate_error.find(
            "another active FE communicator rank rejected accepted "
            "mesh-boundary provenance") != std::string::npos
            ? 1
            : 0);
    const int duplicate_empty_history_count = globalSum(
        system.meshNormalBoundaryConstraintHistory().empty() &&
                system.meshTangentialBoundaryPolicyHistory().empty()
            ? 1
            : 0);
    const int duplicate_accepted_log_count = globalSum(
        duplicate_log.find(
            "diagnostic=mesh_normal_boundary_constraint_history") !=
                std::string::npos ||
                duplicate_log.find(
                    "diagnostic=mesh_tangential_boundary_policy_history") !=
                    std::string::npos
            ? 1
            : 0);
    const int duplicate_rollback_log_count = globalSum(
        duplicate_log.find(
            "diagnostic=mesh_boundary_history_transaction_rollback") !=
                std::string::npos
            ? 1
            : 0);

    EXPECT_EQ(individual_rejection_count, size);
    EXPECT_EQ(individual_message_count, size);
    EXPECT_EQ(individual_empty_history_count, size);
    EXPECT_EQ(metadata_rejection_count, size);
    EXPECT_EQ(metadata_message_count, size);
    EXPECT_EQ(metadata_empty_history_count, size);
    EXPECT_EQ(metadata_accepted_log_count, 0);
    EXPECT_EQ(duplicate_rejection_count, size);
    EXPECT_EQ(duplicate_local_validation_count, 1);
    EXPECT_EQ(duplicate_remote_rejection_count, size - 1);
    EXPECT_EQ(duplicate_empty_history_count, size);
    EXPECT_EQ(duplicate_accepted_log_count, 0);

    ::testing::Test::RecordProperty(
        "mesh_boundary_history_mpi_rank_count", size);
    ::testing::Test::RecordProperty(
        "mesh_boundary_history_individual_rejection_count",
        individual_rejection_count);
    ::testing::Test::RecordProperty(
        "mesh_boundary_history_metadata_rejection_count",
        metadata_rejection_count);
    ::testing::Test::RecordProperty(
        "mesh_boundary_history_duplicate_rejection_count",
        duplicate_rejection_count);
    ::testing::Test::RecordProperty(
        "mesh_boundary_history_duplicate_local_validation_count",
        duplicate_local_validation_count);
    ::testing::Test::RecordProperty(
        "mesh_boundary_history_duplicate_remote_rejection_count",
        duplicate_remote_rejection_count);
    ::testing::Test::RecordProperty(
        "mesh_boundary_history_rollback_log_count",
        duplicate_rollback_log_count);
    ::testing::Test::RecordProperty(
        "mesh_boundary_history_accepted_log_count",
        metadata_accepted_log_count + duplicate_accepted_log_count);
#else
    GTEST_SKIP() << "requires an MPI-enabled build";
#endif
}

TEST(MovingDomainPhysicsMPI,
     GeneratedActiveCoupledOutflowReductionGradientAndTractionArePartitionIndependent)
{
#if FE_HAS_MPI || defined(MESH_HAS_MPI)
    int rank = 0;
    int size = 1;
    if (!mpiWorld(rank, size) || size < 2) {
        GTEST_SKIP() << "requires an MPI launch with at least two ranks";
    }

    constexpr FE::Real interface_height = FE::Real{0.37};
    constexpr FE::Real velocity_magnitude = FE::Real{0.4};
    constexpr FE::Real resistance = FE::Real{2.0};
    constexpr FE::Real expected_flow_rate =
        velocity_magnitude * interface_height;
    constexpr FE::Real expected_traction_work =
        resistance * velocity_magnitude *
        interface_height * interface_height;
    constexpr std::array<FE::Real, 4>
        expected_gradient_actions{{
            interface_height,
            interface_height * interface_height / FE::Real{2.0},
            interface_height / FE::Real{2.0},
            FE::Real{0.0},
        }};

    StructuredGeneratedCoupledOutflowHarness serial(
        rank,
        size,
        ChannelPartition::Serial,
        true);
    StructuredGeneratedCoupledOutflowHarness slab(
        rank,
        size,
        ChannelPartition::XSlab,
        false);
    StructuredGeneratedCoupledOutflowHarness round_robin(
        rank,
        size,
        ChannelPartition::RoundRobin,
        false);

    const bool serial_dual_marker =
        serial.hasDualMarkerContract();
    const bool slab_dual_marker =
        slab.hasDualMarkerContract();
    const bool round_robin_dual_marker =
        round_robin.hasDualMarkerContract();
    EXPECT_TRUE(serial_dual_marker);
    EXPECT_TRUE(slab_dual_marker);
    EXPECT_TRUE(round_robin_dual_marker);
    const int dual_marker_contract_count =
        static_cast<int>(serial_dual_marker) +
        static_cast<int>(slab_dual_marker) +
        static_cast<int>(round_robin_dual_marker);

    const auto serial_sample = serial.sample();
    const auto slab_sample = slab.sample();
    const auto round_robin_sample =
        round_robin.sample();

    std::array<FE::Real, 4> slab_gradient_actions{};
    std::array<FE::Real, 4>
        round_robin_gradient_actions{};
    for (std::size_t probe_index = 0;
         probe_index < expected_gradient_actions.size();
         ++probe_index) {
        slab_gradient_actions[probe_index] = globalSum(
            slab_sample.local_gradient_actions[probe_index]);
        round_robin_gradient_actions[probe_index] = globalSum(
            round_robin_sample.local_gradient_actions[probe_index]);
    }

    const FE::Real slab_traction_work =
        globalSum(slab_sample.local_traction_work);
    const FE::Real round_robin_traction_work =
        globalSum(round_robin_sample.local_traction_work);
    const FE::Real slab_active_measure =
        globalSum(slab_sample.local_active_measure);
    const FE::Real round_robin_active_measure =
        globalSum(round_robin_sample.local_active_measure);
    const int slab_rule_count =
        globalSum(slab_sample.local_owned_rule_count);
    const int round_robin_rule_count =
        globalSum(
            round_robin_sample.local_owned_rule_count);
    const int owner_mismatch_count =
        serial_sample.local_owner_mismatch_count +
        globalSum(
            slab_sample.local_owner_mismatch_count) +
        globalSum(
            round_robin_sample.local_owner_mismatch_count);
    const int slab_outlet_contributor_count =
        globalSum(
            slab_sample.local_outlet_contributor_count);
    const int round_robin_outlet_contributor_count =
        globalSum(
            round_robin_sample
                .local_outlet_contributor_count);
    const int expected_rule_count =
        serial_sample.local_owned_rule_count;
    const int rule_count_mismatch =
        std::abs(slab_rule_count - expected_rule_count) +
        std::abs(
            round_robin_rule_count -
            expected_rule_count);

    FE::Real maximum_gradient_action_error{0.0};
    for (std::size_t probe_index = 0;
         probe_index < expected_gradient_actions.size();
         ++probe_index) {
        EXPECT_NEAR(
            serial_sample.local_gradient_actions[probe_index],
            expected_gradient_actions[probe_index],
            kPartitionTolerance);
        EXPECT_NEAR(
            slab_gradient_actions[probe_index],
            expected_gradient_actions[probe_index],
            kPartitionTolerance);
        EXPECT_NEAR(
            round_robin_gradient_actions[probe_index],
            expected_gradient_actions[probe_index],
            kPartitionTolerance);
        maximum_gradient_action_error = std::max({
            maximum_gradient_action_error,
            std::abs(
                serial_sample.local_gradient_actions[probe_index] -
                expected_gradient_actions[probe_index]),
            std::abs(
                slab_gradient_actions[probe_index] -
                expected_gradient_actions[probe_index]),
            std::abs(
                round_robin_gradient_actions[probe_index] -
                expected_gradient_actions[probe_index]),
        });
    }
    maximum_gradient_action_error =
        globalMaximum(maximum_gradient_action_error);

    EXPECT_NEAR(
        serial_sample.flow_rate,
        expected_flow_rate,
        kPartitionTolerance);
    EXPECT_NEAR(
        slab_sample.flow_rate,
        expected_flow_rate,
        kPartitionTolerance);
    EXPECT_NEAR(
        round_robin_sample.flow_rate,
        expected_flow_rate,
        kPartitionTolerance);
    EXPECT_NEAR(
        serial_sample.local_traction_work,
        expected_traction_work,
        kPartitionTolerance);
    EXPECT_NEAR(
        slab_traction_work,
        expected_traction_work,
        kPartitionTolerance);
    EXPECT_NEAR(
        round_robin_traction_work,
        expected_traction_work,
        kPartitionTolerance);
    EXPECT_NEAR(
        serial_sample.local_active_measure,
        interface_height,
        kPartitionTolerance);
    EXPECT_NEAR(
        slab_active_measure,
        interface_height,
        kPartitionTolerance);
    EXPECT_NEAR(
        round_robin_active_measure,
        interface_height,
        kPartitionTolerance);

    ASSERT_GT(expected_rule_count, 0);
    EXPECT_EQ(slab_rule_count, expected_rule_count);
    EXPECT_EQ(
        round_robin_rule_count,
        expected_rule_count);
    EXPECT_EQ(rule_count_mismatch, 0);
    EXPECT_EQ(owner_mismatch_count, 0);
    EXPECT_EQ(slab_outlet_contributor_count, 1);
    EXPECT_EQ(round_robin_outlet_contributor_count, 2);
    EXPECT_EQ(serial.cellCount(), 12);

    const int whole_face_fallback_count =
        static_cast<int>(
            std::abs(
                serial_sample.flow_rate -
                velocity_magnitude) <=
            kPartitionTolerance) +
        static_cast<int>(
            std::abs(
                slab_sample.flow_rate -
                velocity_magnitude) <=
            kPartitionTolerance) +
        static_cast<int>(
            std::abs(
                round_robin_sample.flow_rate -
                velocity_magnitude) <=
            kPartitionTolerance);
    EXPECT_EQ(whole_face_fallback_count, 0);

    const FE::Real maximum_measure_error =
        globalMaximum(std::max({
            std::abs(
                serial_sample.local_active_measure -
                interface_height),
            std::abs(
                slab_active_measure - interface_height),
            std::abs(
                round_robin_active_measure -
                interface_height),
        }));
    const FE::Real maximum_flow_error =
        globalMaximum(std::max({
            std::abs(
                serial_sample.flow_rate -
                expected_flow_rate),
            std::abs(
                slab_sample.flow_rate -
                expected_flow_rate),
            std::abs(
                round_robin_sample.flow_rate -
                expected_flow_rate),
        }));
    const FE::Real maximum_traction_work_error =
        globalMaximum(std::max({
            std::abs(
                serial_sample.local_traction_work -
                expected_traction_work),
            std::abs(
                slab_traction_work -
                expected_traction_work),
            std::abs(
                round_robin_traction_work -
                expected_traction_work),
        }));
    EXPECT_LE(maximum_measure_error, kPartitionTolerance);
    EXPECT_LE(maximum_flow_error, kPartitionTolerance);
    EXPECT_LE(
        maximum_gradient_action_error,
        kPartitionTolerance);
    EXPECT_LE(
        maximum_traction_work_error,
        kPartitionTolerance);

    ::testing::Test::RecordProperty(
        "sharp_coupled_outflow_mpi_rank_count",
        size);
    ::testing::Test::RecordProperty(
        "sharp_coupled_outflow_mpi_cell_count",
        static_cast<int>(serial.cellCount()));
    ::testing::Test::RecordProperty(
        "sharp_coupled_outflow_mpi_partition_count",
        2);
    ::testing::Test::RecordProperty(
        "sharp_coupled_outflow_mpi_gradient_probe_count",
        static_cast<int>(
            expected_gradient_actions.size()));
    ::testing::Test::RecordProperty(
        "sharp_coupled_outflow_mpi_dual_marker_contract_count",
        dual_marker_contract_count);
    ::testing::Test::RecordProperty(
        "sharp_coupled_outflow_mpi_rule_count_mismatch",
        rule_count_mismatch);
    ::testing::Test::RecordProperty(
        "sharp_coupled_outflow_mpi_owner_mismatch_count",
        owner_mismatch_count);
    ::testing::Test::RecordProperty(
        "sharp_coupled_outflow_mpi_whole_face_fallback_count",
        whole_face_fallback_count);
    ::testing::Test::RecordProperty(
        "sharp_coupled_outflow_mpi_slab_outlet_contributor_count",
        slab_outlet_contributor_count);
    ::testing::Test::RecordProperty(
        "sharp_coupled_outflow_mpi_round_robin_outlet_contributor_count",
        round_robin_outlet_contributor_count);
    recordRealProperty(
        "sharp_coupled_outflow_mpi_maximum_measure_error",
        maximum_measure_error);
    recordRealProperty(
        "sharp_coupled_outflow_mpi_maximum_flow_error",
        maximum_flow_error);
    recordRealProperty(
        "sharp_coupled_outflow_mpi_maximum_gradient_action_error",
        maximum_gradient_action_error);
    recordRealProperty(
        "sharp_coupled_outflow_mpi_maximum_traction_work_error",
        maximum_traction_work_error);
#else
    GTEST_SKIP() << "requires an MPI-enabled build";
#endif
}

TEST(FreeSurfaceSharpBoundaryOperatorsMPI,
     StructuredChannelWorkIsInvariantUnderActualRepartition)
{
#if FE_HAS_MPI || defined(MESH_HAS_MPI)
    int rank = 0;
    int size = 1;
    if (!mpiWorld(rank, size) || size < 2) {
        GTEST_SKIP() << "requires an MPI launch with at least two ranks";
    }

    constexpr FE::Real interface_height = FE::Real{0.37};
    constexpr std::array<FE::Real, 3> probe_value{{
        FE::Real{0.7}, FE::Real{-0.4}, FE::Real{0.6}}};
    const StructuredChannelOperatorScales baseline_scales{
        .inlet_traction = FE::Real{0.0},
        .outlet_pressure = FE::Real{0.0},
        .sidewall_nitsche_gamma = FE::Real{6.0},
    };
    const StructuredChannelOperatorScales active_scales{
        .inlet_traction = FE::Real{1.0},
        .outlet_pressure = FE::Real{1.0},
        .sidewall_nitsche_gamma = FE::Real{12.0},
    };

    StructuredChannelAssemblyHarness serial_baseline(
        2,
        0,
        1,
        ChannelPartition::Serial,
        baseline_scales,
        true,
        false);
    StructuredChannelAssemblyHarness serial_active(
        2,
        0,
        1,
        ChannelPartition::Serial,
        active_scales,
        true,
        false);
    StructuredChannelAssemblyHarness slab_baseline(
        2,
        rank,
        size,
        ChannelPartition::XSlab,
        baseline_scales,
        false,
        false);
    StructuredChannelAssemblyHarness slab_active(
        2,
        rank,
        size,
        ChannelPartition::XSlab,
        active_scales,
        false,
        false);
    StructuredChannelAssemblyHarness round_robin_baseline(
        2,
        rank,
        size,
        ChannelPartition::RoundRobin,
        baseline_scales,
        false,
        false);
    StructuredChannelAssemblyHarness round_robin_active(
        2,
        rank,
        size,
        ChannelPartition::RoundRobin,
        active_scales,
        false,
        false);

    const auto serial_baseline_sample =
        serial_baseline.assemble(interface_height);
    const auto serial_active_sample =
        serial_active.assemble(interface_height);
    const auto slab_baseline_sample =
        slab_baseline.assemble(interface_height);
    const auto slab_active_sample =
        slab_active.assemble(interface_height);
    const auto round_robin_baseline_sample =
        round_robin_baseline.assemble(interface_height);
    const auto round_robin_active_sample =
        round_robin_active.assemble(interface_height);

    const auto serial_probe =
        serial_active.constantVelocityProbe(probe_value);
    const auto slab_probe =
        slab_active.constantVelocityProbe(probe_value);
    const auto round_robin_probe =
        round_robin_active.constantVelocityProbe(probe_value);
    const FE::Real serial_work = work(
        difference(serial_active_sample.residual,
                   serial_baseline_sample.residual),
        serial_probe);
    const FE::Real slab_work = globalSum(work(
        difference(slab_active_sample.residual,
                   slab_baseline_sample.residual),
        slab_probe));
    const FE::Real round_robin_work = globalSum(work(
        difference(round_robin_active_sample.residual,
                   round_robin_baseline_sample.residual),
        round_robin_probe));
    ASSERT_GT(std::abs(serial_work), FE::Real{1.0e-12});

    const auto slab_owned =
        slab_active.observeOwnedRules(slab_active_sample.geometry);
    const auto round_robin_owned =
        round_robin_active.observeOwnedRules(
            round_robin_active_sample.geometry);
    const int slab_rule_count = globalSum(slab_owned.rule_count);
    const int round_robin_rule_count =
        globalSum(round_robin_owned.rule_count);
    const FE::Real slab_measure = globalSum(slab_owned.measure);
    const FE::Real round_robin_measure =
        globalSum(round_robin_owned.measure);
    const int expected_rule_count = std::accumulate(
        serial_active_sample.geometry.active_rule_counts.begin(),
        serial_active_sample.geometry.active_rule_counts.end(),
        0);
    constexpr FE::Real expected_measure =
        FE::Real{4.0} * interface_height;

    const FE::Real maximum_work_error = std::max(
        std::abs(slab_work - serial_work),
        std::abs(round_robin_work - serial_work));
    const FE::Real maximum_measure_error = std::max(
        std::abs(slab_measure - expected_measure),
        std::abs(round_robin_measure - expected_measure));
    const int rule_count_mismatch =
        std::abs(slab_rule_count - expected_rule_count) +
        std::abs(round_robin_rule_count - expected_rule_count);

    EXPECT_EQ(slab_rule_count, expected_rule_count);
    EXPECT_EQ(round_robin_rule_count, expected_rule_count);
    EXPECT_EQ(rule_count_mismatch, 0);
    EXPECT_LE(maximum_measure_error, kPartitionTolerance);
    EXPECT_LE(maximum_work_error, kPartitionTolerance);
    ::testing::Test::RecordProperty(
        "sharp_structured_mpi_rank_count", size);
    ::testing::Test::RecordProperty(
        "sharp_structured_mpi_cell_count",
        static_cast<int>(serial_active.cellCount()));
    ::testing::Test::RecordProperty(
        "sharp_structured_mpi_partition_count", 2);
    ::testing::Test::RecordProperty(
        "sharp_structured_mpi_boundary_role_count", 3);
    ::testing::Test::RecordProperty(
        "sharp_structured_mpi_rule_count_mismatch",
        rule_count_mismatch);
    recordRealProperty(
        "sharp_structured_mpi_maximum_measure_error",
        maximum_measure_error);
    recordRealProperty(
        "sharp_structured_mpi_maximum_work_error",
        maximum_work_error);
#else
    GTEST_SKIP() << "requires an MPI-enabled build";
#endif
}

TEST(GeneratedActiveBoundaryDomainMPI,
     WetFractionSweepIsOwnershipUniqueAndPartitionIndependent)
{
#if FE_HAS_MPI || defined(MESH_HAS_MPI)
    int rank = 0;
    int size = 1;
    if (!mpiWorld(rank, size) || size < 2) {
        GTEST_SKIP() << "requires an MPI launch with at least two ranks";
    }

    int minimum_owner_multiplicity = std::numeric_limits<int>::max();
    int maximum_owner_multiplicity = 0;
    FE::Real maximum_measure_error{0.0};
    FE::Real maximum_residual_error{0.0};
    FE::Real maximum_work_error{0.0};
    FE::Real maximum_scaling_error{0.0};

    for (std::size_t side_index = 0;
         side_index < kActiveSides.size();
         ++side_index) {
        const int owner_rank = static_cast<int>(side_index) % size;
        SharpBoundaryAssemblyHarness reference_harness(
            OperatorFamily::Traction,
            kActiveSides[side_index],
            rank,
            size,
            rank,
            true);
        SharpBoundaryAssemblyHarness partition_harness(
            OperatorFamily::Traction,
            kActiveSides[side_index],
            rank,
            size,
            owner_rank);

        const auto reference_dry =
            reference_harness.assemble(FE::Real{0.0});
        const auto reference_full =
            reference_harness.assemble(kParentBoundaryMeasure);
        const auto reference_full_delta = difference(
            reference_full.residual, reference_dry.residual);
        const auto partition_dry =
            partition_harness.assemble(FE::Real{0.0});

        for (const auto fraction : kWetFractions) {
            const FE::Real measure =
                kParentBoundaryMeasure * fraction;
            const auto observation =
                partition_harness.observeActiveRule(measure);
            EXPECT_TRUE(observation.valid);
            EXPECT_EQ(observation.owner_rank, owner_rank);

            const int owner_multiplicity = globalSum(
                observation.valid && observation.owner_rank == rank ? 1 : 0);
            minimum_owner_multiplicity =
                std::min(minimum_owner_multiplicity, owner_multiplicity);
            maximum_owner_multiplicity =
                std::max(maximum_owner_multiplicity, owner_multiplicity);
            EXPECT_EQ(owner_multiplicity, 1);

            const FE::Real global_measure = globalSum(
                observation.valid && observation.owner_rank == rank
                    ? observation.measure
                    : FE::Real{0.0});
            maximum_measure_error = std::max(
                maximum_measure_error,
                std::abs(global_measure - measure));

            const auto reference_wet = reference_harness.assemble(measure);
            const auto reference_delta = difference(
                reference_wet.residual, reference_dry.residual);
            const auto partition_wet = partition_harness.assemble(measure);
            const auto partition_delta = difference(
                partition_wet.residual, partition_dry.residual);
            const auto global_delta = globalSum(partition_delta);

            maximum_residual_error = std::max(
                maximum_residual_error,
                maximumAbsoluteDifference(global_delta, reference_delta));
            maximum_scaling_error = std::max(
                maximum_scaling_error,
                maximumScalingError(
                    reference_delta, reference_full_delta, fraction));
            maximum_work_error = std::max(
                maximum_work_error,
                std::abs(work(global_delta, partition_harness.solution()) -
                         work(reference_delta,
                              reference_harness.solution())));
        }
    }

    maximum_measure_error = globalMaximum(maximum_measure_error);
    maximum_residual_error = globalMaximum(maximum_residual_error);
    maximum_work_error = globalMaximum(maximum_work_error);
    maximum_scaling_error = globalMaximum(maximum_scaling_error);

    EXPECT_EQ(minimum_owner_multiplicity, 1);
    EXPECT_EQ(maximum_owner_multiplicity, 1);
    EXPECT_LE(maximum_measure_error, kPartitionTolerance);
    EXPECT_LE(maximum_residual_error, kPartitionTolerance);
    EXPECT_LE(maximum_work_error, kPartitionTolerance);
    EXPECT_LE(maximum_scaling_error, kPartitionTolerance);

    ::testing::Test::RecordProperty("sharp_boundary_mpi_rank_count", size);
    ::testing::Test::RecordProperty(
        "sharp_boundary_mpi_fraction_case_count",
        static_cast<int>(kWetFractions.size()));
    ::testing::Test::RecordProperty(
        "sharp_boundary_mpi_active_side_case_count",
        static_cast<int>(kActiveSides.size()));
    ::testing::Test::RecordProperty(
        "sharp_boundary_mpi_partition_case_count",
        static_cast<int>(kWetFractions.size() * kActiveSides.size()));
    ::testing::Test::RecordProperty(
        "sharp_boundary_mpi_minimum_owner_multiplicity",
        minimum_owner_multiplicity);
    ::testing::Test::RecordProperty(
        "sharp_boundary_mpi_maximum_owner_multiplicity",
        maximum_owner_multiplicity);
    recordRealProperty(
        "sharp_boundary_mpi_maximum_measure_error",
        maximum_measure_error);
    recordRealProperty(
        "sharp_boundary_mpi_maximum_residual_error",
        maximum_residual_error);
    recordRealProperty(
        "sharp_boundary_mpi_maximum_work_error",
        maximum_work_error);
    recordRealProperty(
        "sharp_boundary_mpi_maximum_fraction_scaling_error",
        maximum_scaling_error);
#else
    GTEST_SKIP() << "requires an MPI-enabled build";
#endif
}

TEST(FreeSurfaceSharpBoundaryOperatorsMPI,
     OperatorWorkIsPartitionIndependent)
{
#if FE_HAS_MPI || defined(MESH_HAS_MPI)
    int rank = 0;
    int size = 1;
    if (!mpiWorld(rank, size) || size < 2) {
        GTEST_SKIP() << "requires an MPI launch with at least two ranks";
    }

    int minimum_owner_multiplicity = std::numeric_limits<int>::max();
    int maximum_owner_multiplicity = 0;
    FE::Real maximum_residual_error{0.0};
    FE::Real maximum_jacobian_error{0.0};
    FE::Real maximum_work_error{0.0};
    FE::Real maximum_residual_scaling_error{0.0};
    FE::Real maximum_jacobian_scaling_error{0.0};
    FE::Real minimum_full_residual_norm =
        std::numeric_limits<FE::Real>::infinity();

    for (std::size_t family_index = 0;
         family_index < kSyntheticAssemblyOperatorFamilies.size();
         ++family_index) {
        for (std::size_t side_index = 0;
             side_index < kActiveSides.size();
             ++side_index) {
            const int owner_rank = static_cast<int>(
                family_index * kActiveSides.size() + side_index) % size;
            SharpBoundaryAssemblyHarness reference_harness(
                kSyntheticAssemblyOperatorFamilies[family_index],
                kActiveSides[side_index],
                rank,
                size,
                rank,
                true);
            SharpBoundaryAssemblyHarness partition_harness(
                kSyntheticAssemblyOperatorFamilies[family_index],
                kActiveSides[side_index],
                rank,
                size,
                owner_rank);
            const auto reference_dry =
                reference_harness.assemble(FE::Real{0.0});
            const auto reference_full =
                reference_harness.assemble(kParentBoundaryMeasure);
            const auto reference_full_residual = difference(
                reference_full.residual, reference_dry.residual);
            const auto reference_full_jacobian = difference(
                reference_full.jacobian, reference_dry.jacobian);
            minimum_full_residual_norm = std::min(
                minimum_full_residual_norm,
                vectorNorm(reference_full_residual));
            const auto partition_dry =
                partition_harness.assemble(FE::Real{0.0});

            for (const auto fraction : kWetFractions) {
                const FE::Real measure =
                    kParentBoundaryMeasure * fraction;
                const auto observation =
                    partition_harness.observeActiveRule(measure);
                EXPECT_TRUE(observation.valid);
                EXPECT_EQ(observation.owner_rank, owner_rank);

                const int owner_multiplicity = globalSum(
                    observation.valid && observation.owner_rank == rank ? 1 : 0);
                minimum_owner_multiplicity =
                    std::min(minimum_owner_multiplicity, owner_multiplicity);
                maximum_owner_multiplicity =
                    std::max(maximum_owner_multiplicity, owner_multiplicity);
                EXPECT_EQ(owner_multiplicity, 1);

                const auto reference_wet =
                    reference_harness.assemble(measure);
                const auto reference_residual = difference(
                    reference_wet.residual, reference_dry.residual);
                const auto reference_jacobian = difference(
                    reference_wet.jacobian, reference_dry.jacobian);

                const auto partition_wet =
                    partition_harness.assemble(measure);
                const auto local_residual = difference(
                    partition_wet.residual, partition_dry.residual);
                const auto local_jacobian = difference(
                    partition_wet.jacobian, partition_dry.jacobian);
                const auto global_residual = globalSum(local_residual);
                const auto global_jacobian = globalSum(local_jacobian);

                maximum_residual_error = std::max(
                    maximum_residual_error,
                    maximumAbsoluteDifference(
                        global_residual, reference_residual));
                maximum_jacobian_error = std::max(
                    maximum_jacobian_error,
                    maximumAbsoluteDifference(
                        global_jacobian, reference_jacobian));
                maximum_work_error = std::max(
                    maximum_work_error,
                    std::abs(work(global_residual,
                                  partition_harness.solution()) -
                             work(reference_residual,
                                  reference_harness.solution())));
                maximum_residual_scaling_error = std::max(
                    maximum_residual_scaling_error,
                    maximumScalingError(reference_residual,
                                        reference_full_residual,
                                        fraction));
                maximum_jacobian_scaling_error = std::max(
                    maximum_jacobian_scaling_error,
                    maximumScalingError(reference_jacobian,
                                        reference_full_jacobian,
                                        fraction));
            }
        }
    }

    maximum_residual_error = globalMaximum(maximum_residual_error);
    maximum_jacobian_error = globalMaximum(maximum_jacobian_error);
    maximum_work_error = globalMaximum(maximum_work_error);
    maximum_residual_scaling_error =
        globalMaximum(maximum_residual_scaling_error);
    maximum_jacobian_scaling_error =
        globalMaximum(maximum_jacobian_scaling_error);
    minimum_full_residual_norm = -globalMaximum(-minimum_full_residual_norm);

    EXPECT_EQ(minimum_owner_multiplicity, 1);
    EXPECT_EQ(maximum_owner_multiplicity, 1);
    EXPECT_GT(minimum_full_residual_norm, FE::Real{1.0e-12});
    EXPECT_LE(maximum_residual_error, kPartitionTolerance);
    EXPECT_LE(maximum_jacobian_error, kPartitionTolerance);
    EXPECT_LE(maximum_work_error, kPartitionTolerance);
    EXPECT_LE(maximum_residual_scaling_error, kPartitionTolerance);
    EXPECT_LE(maximum_jacobian_scaling_error, kPartitionTolerance);

    ::testing::Test::RecordProperty("sharp_operator_mpi_rank_count", size);
    ::testing::Test::RecordProperty(
        "sharp_operator_mpi_fraction_case_count",
        static_cast<int>(kWetFractions.size()));
    ::testing::Test::RecordProperty(
        "sharp_operator_mpi_active_side_case_count",
        static_cast<int>(kActiveSides.size()));
    ::testing::Test::RecordProperty(
        "sharp_operator_mpi_family_count",
        static_cast<int>(kSyntheticAssemblyOperatorFamilies.size()));
    ::testing::Test::RecordProperty(
        "sharp_operator_mpi_partition_case_count",
        static_cast<int>(kWetFractions.size() * kActiveSides.size() *
                         kSyntheticAssemblyOperatorFamilies.size()));
    ::testing::Test::RecordProperty(
        "sharp_operator_mpi_minimum_owner_multiplicity",
        minimum_owner_multiplicity);
    ::testing::Test::RecordProperty(
        "sharp_operator_mpi_maximum_owner_multiplicity",
        maximum_owner_multiplicity);
    recordRealProperty(
        "sharp_operator_mpi_minimum_full_residual_norm",
        minimum_full_residual_norm);
    recordRealProperty(
        "sharp_operator_mpi_maximum_residual_error",
        maximum_residual_error);
    recordRealProperty(
        "sharp_operator_mpi_maximum_jacobian_error",
        maximum_jacobian_error);
    recordRealProperty(
        "sharp_operator_mpi_maximum_work_error",
        maximum_work_error);
    recordRealProperty(
        "sharp_operator_mpi_maximum_residual_scaling_error",
        maximum_residual_scaling_error);
    recordRealProperty(
        "sharp_operator_mpi_maximum_jacobian_scaling_error",
        maximum_jacobian_scaling_error);
#else
    GTEST_SKIP() << "requires an MPI-enabled build";
#endif
}

} // namespace

#if FE_HAS_MPI && defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
namespace {

constexpr int kFittedTankFreeSurface = 61;
constexpr int kFittedTankLeftWall = 62;
constexpr int kFittedTankRightWall = 63;
constexpr int kFittedTankBottom = 64;
constexpr int kFittedTankCellsX = 10;
constexpr int kFittedTankCellsY = 4;

/// The liquid of a 2D tank, [0, 1] x [0, h(x)] with a cosine free surface
/// h(x) = 0.5 + 0.05 cos(pi x), as Triangle3 cells (each grid quad split
/// along alternating diagonals); vertex and cell global ids are the indices.
struct FittedTankArrays {
    std::vector<svmp::real_t> coordinates;
    std::vector<svmp::offset_t> offsets;
    std::vector<svmp::index_t> connectivity;
    std::vector<svmp::CellShape> shapes;
};

[[nodiscard]] FE::Real fittedTankSurfaceHeight(FE::Real x)
{
    return FE::Real{0.5} + FE::Real{0.05} * std::cos(FE::Real{3.14159265358979323846} * x);
}

[[nodiscard]] FittedTankArrays makeFittedTankArrays()
{
    FittedTankArrays arrays;
    const auto vertex = [](int i, int j) {
        return static_cast<svmp::index_t>(j * (kFittedTankCellsX + 1) + i);
    };
    for (int j = 0; j <= kFittedTankCellsY; ++j) {
        for (int i = 0; i <= kFittedTankCellsX; ++i) {
            const FE::Real x = static_cast<FE::Real>(i) / kFittedTankCellsX;
            arrays.coordinates.push_back(static_cast<svmp::real_t>(x));
            arrays.coordinates.push_back(static_cast<svmp::real_t>(
                fittedTankSurfaceHeight(x) * static_cast<FE::Real>(j) / kFittedTankCellsY));
        }
    }
    svmp::CellShape triangle{};
    triangle.family = svmp::CellFamily::Triangle;
    triangle.num_corners = 3;
    triangle.order = 1;
    arrays.offsets.push_back(0);
    // Column by column, so that a block partition of the cells splits the
    // tank across the free surface and the bottom wall. The 80 cells fill
    // the assembler's cell batches (32 cells) differently on one rank and on
    // two, so a batch that reads one element's data for another shows.
    for (int i = 0; i < kFittedTankCellsX; ++i) {
        for (int j = 0; j < kFittedTankCellsY; ++j) {
            const auto a = vertex(i, j), b = vertex(i + 1, j), c = vertex(i + 1, j + 1), d = vertex(i, j + 1);
            const std::array<std::array<svmp::index_t, 3>, 2> cells =
                (i + j) % 2 == 0 ? std::array<std::array<svmp::index_t, 3>, 2>{{{a, b, c}, {a, c, d}}}
                                 : std::array<std::array<svmp::index_t, 3>, 2>{{{a, b, d}, {b, c, d}}};
            for (const auto& cell : cells) {
                arrays.connectivity.insert(arrays.connectivity.end(), cell.begin(), cell.end());
                arrays.offsets.push_back(static_cast<svmp::offset_t>(arrays.connectivity.size()));
                arrays.shapes.push_back(triangle);
            }
        }
    }
    return arrays;
}

/// Labels the faces of the tank boundary: the free surface (both vertices on
/// the top row), the side walls and the bottom.  Faces at the edge of a
/// partition's ghost layer are not tank boundary and stay unlabeled.
void labelFittedTank(svmp::Mesh& mesh)
{
    auto& local = mesh.local_mesh();
    const auto& X = local.X_ref();
    const auto x_of = [&](svmp::index_t v) { return FE::Real(X[2 * static_cast<std::size_t>(v)]); };
    const auto y_of = [&](svmp::index_t v) { return FE::Real(X[2 * static_cast<std::size_t>(v) + 1]); };
    const auto on_top = [&](svmp::index_t v) {
        return std::abs(y_of(v) - fittedTankSurfaceHeight(x_of(v))) < 1e-12;
    };
    for (const auto face : local.boundary_faces()) {
        const auto vertices = local.face_vertices(face);
        if (vertices.size() != 2u) {
            continue;
        }
        const auto a = vertices[0];
        const auto b = vertices[1];
        if (on_top(a) && on_top(b)) {
            mesh.set_boundary_label(face, kFittedTankFreeSurface);
        } else if (std::abs(x_of(a)) < 1e-12 && std::abs(x_of(b)) < 1e-12) {
            mesh.set_boundary_label(face, kFittedTankLeftWall);
        } else if (std::abs(x_of(a) - 1.0) < 1e-12 && std::abs(x_of(b) - 1.0) < 1e-12) {
            mesh.set_boundary_label(face, kFittedTankRightWall);
        } else if (std::abs(y_of(a)) < 1e-12 && std::abs(y_of(b)) < 1e-12) {
            mesh.set_boundary_label(face, kFittedTankBottom);
        }
    }
}

[[nodiscard]] std::shared_ptr<svmp::Mesh> makeFittedTank(bool partitioned, int ghost_layers)
{
    const auto arrays = makeFittedTankArrays();
    std::shared_ptr<svmp::Mesh> mesh;
    if (partitioned) {
        mesh = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
        mesh->build_from_arrays_global_and_partition(
            /*spatial_dim=*/2, arrays.coordinates, arrays.offsets, arrays.connectivity, arrays.shapes,
            svmp::PartitionHint::Cells, ghost_layers, {{"partition_method", "block"}});
    } else {
        auto base = std::make_shared<svmp::MeshBase>();
        base->build_from_arrays(2, arrays.coordinates, arrays.offsets, arrays.connectivity, arrays.shapes);
        std::vector<svmp::gid_t> vertex_gids(base->n_vertices());
        std::iota(vertex_gids.begin(), vertex_gids.end(), svmp::gid_t{0});
        std::vector<svmp::gid_t> cell_gids(base->n_cells());
        std::iota(cell_gids.begin(), cell_gids.end(), svmp::gid_t{0});
        base->set_vertex_gids(std::move(vertex_gids));
        base->set_cell_gids(std::move(cell_gids));
        base->finalize();
        mesh = svmp::create_mesh(std::move(base), svmp::MeshComm(MPI_COMM_SELF));
    }
    labelFittedTank(*mesh);
    return mesh;
}

/// The coupled fitted-ALE residual and Jacobian of the tank (Navier-Stokes
/// with ALE, convection, VMS, gravity, free-slip walls and a MeshNitsche free
/// surface with surface tension; the harmonic mesh-velocity operator with
/// sliding walls), with the wall constraints applied, at a smooth trial
/// state on the trial current configuration, by (vertex global id, field,
/// component), summed over the ranks of a partitioned mesh.
using FittedTankKey = std::tuple<svmp::gid_t, int, int>;
struct FittedTankOperator {
    std::map<FittedTankKey, FE::Real> residual;
    std::map<std::pair<FittedTankKey, FittedTankKey>, FE::Real> jacobian;
    std::size_t partition_changes_from_motion{0};  ///< PartitionChanged events of the coordinate updates
};

[[nodiscard]] FittedTankOperator fittedTankOperator(bool partitioned, int ghost_layers,
                                                  bool assemble_before_motion, bool jit,
                                                  bool refresh_topology_ownership = false)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    auto mesh = makeFittedTank(partitioned, ghost_layers);
    if (refresh_topology_ownership) {
        // As the application does after loading a mesh: the derived face and
        // edge ownership is refreshed, which leaves the exchange patterns to
        // be rebuilt by the first exchange.
        mesh->refresh_topology_ownership();
    }
    FE::systems::FESystem system(mesh);
    const auto vector_space = FE::spaces::Space(FE::spaces::SpaceType::H1, FE::ElementType::Triangle3, 1, 2);
    const auto scalar_space = FE::spaces::Space(FE::spaces::SpaceType::H1, FE::ElementType::Triangle3, 1, 1);

    auto fluid = baseOptions();
    fluid.jit_policy.enable = jit;
    fluid.enable_convection = true;
    fluid.enable_vms = true;
    fluid.body_force = {0.0, -9.81, 0.0};
    fluid.enable_ale = true;
    fluid.mesh_displacement_field_name = "mesh_displacement";
    fluid.mesh_velocity_field_name = "mesh_velocity";
    fluid.auto_register_mesh_displacement_field = true;
    fluid.free_surface.push_back(ns::IncompressibleNavierStokesVMSOptions::FreeSurfaceBoundary{
        .implementation = ns::FreeSurfaceImplementation::FittedALE,
        .boundary_marker = kFittedTankFreeSurface,
        .external_pressure = FE::Real{0.0},
        .surface_tension = FE::Real{0.07},
        .tangential_mesh_policy = ns::FreeSurfaceTangentialMeshPolicy::Free,
        .kinematic_enforcement = ns::FreeSurfaceKinematicEnforcement::MeshNitsche,
    });
    // Free-slip fluid walls and sliding mesh walls: the wall-normal component
    // is constrained, as the fitted decks state with Effective_direction.
    const std::array<std::pair<int, std::array<bool, 3>>, 3> walls{{
        {kFittedTankLeftWall, {true, false, false}},
        {kFittedTankRightWall, {true, false, false}},
        {kFittedTankBottom, {false, true, false}},
    }};
    for (const auto& [marker, components] : walls) {
        fluid.velocity_dirichlet.push_back({.boundary_marker = marker, .active_components = components});
    }
    ns::IncompressibleNavierStokesVMSModule(vector_space, scalar_space, std::move(fluid)).registerOn(system);
    mm::HarmonicMeshMotionOptions mesh_options;
    mesh_options.jit_policy.enable = jit;
    mesh_options.field_name = "mesh_displacement";
    mesh_options.kappa = FE::Real{1.0};
    mesh_options.quantity = mm::HarmonicQuantity::Velocity;
    for (const auto& [marker, components] : walls) {
        mesh_options.dirichlet.push_back({.boundary_marker = marker, .active_components = components});
    }
    mm::HarmonicMeshMotionModule(vector_space, std::move(mesh_options)).registerOn(system);

    const auto u_id = system.findFieldByName("u");
    const auto p_id = system.findFieldByName("p");
    const auto d_id = system.findFieldByName("mesh_displacement");
    FE::systems::SetupOptions setup_options;
    setup_options.dof_options.my_rank = partitioned ? rank : 0;
    setup_options.dof_options.world_size = partitioned ? size : 1;
    setup_options.dof_options.mpi_comm = partitioned ? MPI_COMM_WORLD : MPI_COMM_SELF;
    system.setup(setup_options);

    // A smooth state of the reference coordinates: u = (0.1 sin(pi x) + 0.2 y,
    // 0.05 cos(pi y)), p = 1 + 0.3 x, d = 0.02 (sin(pi x) y, x y); the
    // previous state holds 0.9 u and 0.5 d.
    const auto n = static_cast<std::size_t>(system.dofHandler().getNumDofs());
    std::vector<FE::Real> current(n, 0.0);
    std::vector<FE::Real> previous(n, 0.0);
    const auto& local = mesh->local_mesh();
    const auto& X = local.X_ref();
    const auto& gids = local.vertex_gids();
    const auto dof = [&](FE::FieldId field, svmp::index_t vertex, int component) {
        const auto dofs = system.fieldDofHandler(field).getEntityDofMap()->getVertexDofs(
            static_cast<FE::GlobalIndex>(vertex));
        return static_cast<std::size_t>(system.fieldDofOffset(field) + dofs[static_cast<std::size_t>(component)]);
    };
    std::map<std::size_t, FittedTankKey> key_of;
    constexpr FE::Real pi = 3.14159265358979323846;
    for (svmp::index_t v = 0; v < static_cast<svmp::index_t>(local.n_vertices()); ++v) {
        const FE::Real x = X[2 * static_cast<std::size_t>(v)];
        const FE::Real y = X[2 * static_cast<std::size_t>(v) + 1];
        const auto gid = gids[static_cast<std::size_t>(v)];
        const std::array<FE::Real, 2> u{0.1 * std::sin(pi * x) + 0.2 * y, 0.05 * std::cos(pi * y)};
        const std::array<FE::Real, 2> d{0.02 * std::sin(pi * x) * y, 0.02 * x * y};
        for (int c = 0; c < 2; ++c) {
            current[dof(u_id, v, c)] = u[static_cast<std::size_t>(c)];
            previous[dof(u_id, v, c)] = 0.9 * u[static_cast<std::size_t>(c)];
            current[dof(d_id, v, c)] = d[static_cast<std::size_t>(c)];
            previous[dof(d_id, v, c)] = 0.5 * d[static_cast<std::size_t>(c)];
            key_of[dof(u_id, v, c)] = {gid, 0, c};
            key_of[dof(d_id, v, c)] = {gid, 2, c};
        }
        current[dof(p_id, v, 0)] = 1.0 + 0.3 * x;
        previous[dof(p_id, v, 0)] = 1.0 + 0.3 * x;
        key_of[dof(p_id, v, 0)] = {gid, 1, 0};
    }
    std::size_t partition_changes = 0;
    FE::systems::SystemStateView state;
    state.time = 0.1;
    state.dt = 0.05;
    state.u = std::span<const FE::Real>(current);
    state.u_prev = std::span<const FE::Real>(previous);
    const FE::systems::BackwardDifferenceIntegrator integrator;
    const auto context = integrator.buildContext(1, state);
    state.time_integration = &context;
    if (assemble_before_motion) {
        // As a Newton solve does: the operator at the reference coordinates
        // first, then the trial coordinates of the moved state.
        std::vector<FE::Real> rest(n, 0.0);
        FE::systems::SystemStateView rest_state = state;
        rest_state.u = std::span<const FE::Real>(rest);
        rest_state.u_prev = std::span<const FE::Real>(rest);
        const auto rest_context = integrator.buildContext(1, rest_state);
        rest_state.time_integration = &rest_context;
        FE::systems::AssemblyRequest rest_request;
        rest_request.op = "equations";
        rest_request.want_vector = true;
        rest_request.want_matrix = true;
        FE::assembly::DenseVectorView rest_R(static_cast<FE::GlobalIndex>(n));
        FE::assembly::DenseMatrixView rest_J(static_cast<FE::GlobalIndex>(n));
        rest_R.zero();
        rest_J.zero();
        const auto events = svmp::ObserverRegistry::attach_event_counter(mesh->local_mesh().event_bus());
        (void)system.updateCurrentCoordinatesFromMeshDisplacement(rest_state);
        partition_changes += events->count(svmp::MeshEvent::PartitionChanged);
        EXPECT_TRUE(system.assemble(rest_request, rest_state, &rest_J, &rest_R).success);
    }
    {
        const auto events = svmp::ObserverRegistry::attach_event_counter(mesh->local_mesh().event_bus());
        (void)system.updateCurrentCoordinatesFromMeshDisplacement(state);
        partition_changes += events->count(svmp::MeshEvent::PartitionChanged);
    }

    FE::systems::AssemblyRequest request;
    request.op = "equations";
    request.want_vector = true;
    request.want_matrix = true;
    FE::assembly::DenseVectorView R(static_cast<FE::GlobalIndex>(n));
    FE::assembly::DenseMatrixView J(static_cast<FE::GlobalIndex>(n));
    R.zero();
    J.zero();
    const auto result = system.assemble(request, state, &J, &R);
    EXPECT_TRUE(result.success) << result.error_message;
    // The residual alone, as a Newton solve evaluates it after an update: the
    // residual-only cell loop must give the residual of the joint assembly.
    {
        FE::systems::AssemblyRequest vector_request;
        vector_request.op = "equations";
        vector_request.want_vector = true;
        FE::assembly::DenseVectorView R_only(static_cast<FE::GlobalIndex>(n));
        R_only.zero();
        EXPECT_TRUE(system.assemble(vector_request, state, nullptr, &R_only).success);
        FE::Real worst = 0.0;
        FE::Real scale = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            worst = std::max(worst, std::abs(R_only.getVectorEntry(static_cast<FE::GlobalIndex>(i)) -
                                             R.getVectorEntry(static_cast<FE::GlobalIndex>(i))));
            scale = std::max(scale, std::abs(R.getVectorEntry(static_cast<FE::GlobalIndex>(i))));
        }
        EXPECT_LE(worst, 1e-14 * std::max(scale, FE::Real{1.0}))
            << "residual-only assembly differs from the joint assembly by " << worst;
    }
    std::vector<FE::Real> r(n, 0.0);
    std::vector<FE::Real> jac(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        r[i] = R.getVectorEntry(static_cast<FE::GlobalIndex>(i));
        for (std::size_t j = 0; j < n; ++j) {
            jac[i * n + j] = J.getMatrixEntry(static_cast<FE::GlobalIndex>(i), static_cast<FE::GlobalIndex>(j));
        }
    }
    if (partitioned) {
        MPI_Allreduce(MPI_IN_PLACE, r.data(), static_cast<int>(n), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, jac.data(), static_cast<int>(n * n), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
    // Every rank holds the whole operator after the sum; name every DOF with
    // the keys the ranks know.
    if (partitioned) {
        std::vector<long long> mine;
        for (const auto& [index, key] : key_of) {
            mine.insert(mine.end(), {static_cast<long long>(index), static_cast<long long>(std::get<0>(key)),
                                     std::get<1>(key), std::get<2>(key)});
        }
        const int count = static_cast<int>(mine.size());
        std::vector<int> counts(static_cast<std::size_t>(size), 0);
        MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        std::vector<int> displacements(static_cast<std::size_t>(size), 0);
        std::partial_sum(counts.begin(), counts.end() - 1, displacements.begin() + 1);
        std::vector<long long> all(static_cast<std::size_t>(displacements.back() + counts.back()));
        MPI_Allgatherv(mine.data(), count, MPI_LONG_LONG, all.data(), counts.data(), displacements.data(),
                       MPI_LONG_LONG, MPI_COMM_WORLD);
        for (std::size_t k = 0; k + 3 < all.size(); k += 4) {
            key_of[static_cast<std::size_t>(all[k])] = {static_cast<svmp::gid_t>(all[k + 1]),
                                                        static_cast<int>(all[k + 2]), static_cast<int>(all[k + 3])};
        }
    }
    EXPECT_EQ(key_of.size(), n);
    FittedTankOperator out;
    out.partition_changes_from_motion = partition_changes;
    for (const auto& [row, row_key] : key_of) {
        out.residual[row_key] = r[row];
        for (const auto& [col, col_key] : key_of) {
            if (jac[row * n + col] != 0.0) {
                out.jacobian[{row_key, col_key}] = jac[row * n + col];
            }
        }
    }
    return out;
}

/// Expects a two-rank fitted tank operator to match the serial one entry by
/// entry, to round-off of the largest serial entry.
void expectFittedTankOperatorsMatch(const FittedTankOperator& serial, const FittedTankOperator& parallel)
{
    FE::Real residual_scale = 0.0;
    for (const auto& entry : serial.residual) {
        residual_scale = std::max(residual_scale, std::abs(entry.second));
    }
    FE::Real jacobian_scale = 0.0;
    for (const auto& entry : serial.jacobian) {
        jacobian_scale = std::max(jacobian_scale, std::abs(entry.second));
    }
    ASSERT_GT(residual_scale, 0.0);
    ASSERT_GT(jacobian_scale, 0.0);
    FE::Real residual_worst = 0.0;
    for (const auto& [key, value] : parallel.residual) {
        const auto it = serial.residual.find(key);
        ASSERT_NE(it, serial.residual.end());
        residual_worst = std::max(residual_worst, std::abs(value - it->second));
        EXPECT_LE(std::abs(value - it->second), 1e-12 * residual_scale)
            << "vertex " << std::get<0>(key) << " field " << std::get<1>(key) << " component "
            << std::get<2>(key) << ": serial " << it->second << " two ranks " << value;
    }
    FE::Real jacobian_worst = 0.0;
    std::map<std::pair<FittedTankKey, FittedTankKey>, std::pair<FE::Real, FE::Real>> entries;
    for (const auto& [key, value] : serial.jacobian) {
        entries[key].first = value;
    }
    for (const auto& [key, value] : parallel.jacobian) {
        entries[key].second = value;
    }
    for (const auto& [key, values] : entries) {
        const auto& [serial_value, value] = values;
        jacobian_worst = std::max(jacobian_worst, std::abs(value - serial_value));
        EXPECT_LE(std::abs(value - serial_value), 1e-12 * jacobian_scale)
            << "row vertex " << std::get<0>(key.first) << " field " << std::get<1>(key.first)
            << " component " << std::get<2>(key.first) << ", column vertex " << std::get<0>(key.second)
            << " field " << std::get<1>(key.second) << " component " << std::get<2>(key.second)
            << ": serial " << serial_value << " two ranks " << value;
    }
    EXPECT_EQ(parallel.residual.size(), serial.residual.size());
    EXPECT_FALSE(parallel.residual.empty());
    EXPECT_FALSE(parallel.jacobian.empty());
    std::cout << "fitted-ALE two-rank operator: residual rows " << parallel.residual.size() << " worst "
              << residual_worst << " (scale " << residual_scale << "), jacobian entries "
              << parallel.jacobian.size() << " worst " << jacobian_worst << " (scale " << jacobian_scale << ")"
              << std::endl;
}

/// The two-rank operator of the fitted tank, on a block partition with and
/// without a ghost layer, and with and without a first assembly at the
/// reference coordinates, against the serial one.
void expectFittedTankMatchesSerialOnTwoRanks(bool jit)
{
    for (const bool assemble_before_motion : {false, true}) {
        const auto serial = fittedTankOperator(/*partitioned=*/false, 0, assemble_before_motion, jit);
        for (const int ghost_layers : {0, 1}) {
            SCOPED_TRACE(::testing::Message() << "ghost layers " << ghost_layers
                                              << ", assembled before the motion " << assemble_before_motion);
            expectFittedTankOperatorsMatch(
                serial, fittedTankOperator(/*partitioned=*/true, ghost_layers, assemble_before_motion, jit));
        }
    }
}

} // namespace

// Fitted ALE assembles the same coupled residual and Jacobian on two ranks as
// on one: summed over the ranks, every residual entry and every Jacobian entry
// matches the serial entry of the same vertices, fields and components. The
// kernels are the compiled ones the solver runs by default: they evaluate the
// cells in batches, which fall differently on one rank and on two, and each
// cell of a batch must see its own moving-frame data (mesh velocity, current
// geometry).
TEST(MovingDomainPhysicsMPI, FittedALEOperatorMatchesSerialOnTwoRanks)
{
    int rank = 0;
    int size = 1;
    if (!mpiWorld(rank, size) || size != 2) {
        GTEST_SKIP() << "requires an MPI launch with exactly two ranks";
    }
    if (!FE::forms::jit::llvmJITEnabled()) {
        GTEST_SKIP() << "requires the compiled kernels (LLVM JIT)";
    }
    expectFittedTankMatchesSerialOnTwoRanks(/*jit=*/true);
}

// The same with the interpreted kernels, on one partition (they are slow):
// their batches of cells must see the reference gradients of every cell, which
// the interpreted mesh-motion sensitivity (the reference-gradient seed of the
// current Jacobian) reads in the mesh-displacement columns of the Jacobian.
TEST(MovingDomainPhysicsMPI, FittedALEInterpretedOperatorMatchesSerialOnTwoRanks)
{
    int rank = 0;
    int size = 1;
    if (!mpiWorld(rank, size) || size != 2) {
        GTEST_SKIP() << "requires an MPI launch with exactly two ranks";
    }
    expectFittedTankOperatorsMatch(
        fittedTankOperator(/*partitioned=*/false, 0, /*assemble_before_motion=*/false, /*jit=*/false),
        fittedTankOperator(/*partitioned=*/true, 0, /*assemble_before_motion=*/false, /*jit=*/false));
}

// The first coordinate update of a moving mesh whose exchange patterns were
// invalidated (as refreshing the derived face and edge ownership after
// loading does) rebuilds the patterns without announcing a partition change:
// ownership and ghosts are unchanged, and an announced change makes the FE
// system set itself up again in the middle of a run, with a new solver layout
// that the time history no longer matches. The operator still matches the
// serial one.
TEST(MovingDomainPhysicsMPI, CoordinateUpdateAfterOwnershipRefreshKeepsThePartition)
{
    int rank = 0;
    int size = 1;
    if (!mpiWorld(rank, size) || size != 2) {
        GTEST_SKIP() << "requires an MPI launch with exactly two ranks";
    }
    const bool jit = FE::forms::jit::llvmJITEnabled();
    const auto serial = fittedTankOperator(/*partitioned=*/false, 0, /*assemble_before_motion=*/true, jit);
    const auto parallel = fittedTankOperator(/*partitioned=*/true, 0, /*assemble_before_motion=*/true, jit,
                                             /*refresh_topology_ownership=*/true);
    EXPECT_EQ(parallel.partition_changes_from_motion, 0u);
    expectFittedTankOperatorsMatch(serial, parallel);
}
#endif

} // namespace svmp::Physics::test
