/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_StandardAssembler.cpp
 * @brief Unit tests for StandardAssembler
 *
 * Tests the primary serial assembly strategy including:
 * - Construction and configuration
 * - Matrix assembly with simple kernels
 * - Vector assembly
 * - Combined (matrix+vector) assembly
 * - Constraint application
 * - Verification of assembled values for known cases
 */

#include <gtest/gtest.h>

#include "Assembly/StandardAssembler.h"
#include "Assembly/BackgroundEntityMeasures.h"
#include "Assembly/GlobalSystemView.h"
#include "Assembly/MeshAccess.h"
#include "Assembly/AssemblyKernel.h"
#include "Assembly/Assembler.h"
#include "Assembly/CutIntegrationContext.h"
#include "Core/FEException.h"
#include "Dofs/DofMap.h"
#include "Forms/CutSurfaceGeometry.h"
#include "Forms/FormCompiler.h"
#include "Forms/FormKernels.h"
#include "Forms/JIT/JITCompiler.h"
#include "Forms/JIT/JITKernelWrapper.h"
#include "Forms/MixedBlockKernelSet.h"
#include "Forms/MonolithicCellKernel.h"
#include "Forms/Vocabulary.h"
#include "Interfaces/GeneratedInterfaceBoundaryIntersectionDomain.h"
#include "Interfaces/LevelSetInterfaceBuilder.h"
#include "Interfaces/LevelSetInterfaceDomain.h"
#include "Spaces/FunctionSpace.h"
#include "Spaces/SpaceFactory.h"
#include "Spaces/HDivSpace.h"
#include "Spaces/AdaptiveSpace.h"
#include "Spaces/H1Space.h"
#include "Spaces/L2Space.h"
#include "Spaces/ProductSpace.h"
#include "Systems/MaterialStateProvider.h"
#include "Constraints/AffineConstraints.h"
#include "Elements/LagrangeElement.h"
#include "Basis/LagrangeBasis.h"
#include "Basis/NodeOrderingConventions.h"
#include "Geometry/MappingFactory.h"
#include "Interfaces/GeneratedActiveBoundaryDomain.h"
#include "Mesh/Mesh.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <memory>
#include <numeric>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace svmp {
namespace FE {
namespace assembly {
namespace test {

class ScopedStandardAssemblerEnvVar final {
public:
    ScopedStandardAssemblerEnvVar(const char* key, const char* value) : key_(key)
    {
        if (const char* current = std::getenv(key); current != nullptr) {
            prior_ = std::string(current);
        }
        ::setenv(key_.c_str(), value, 1);
    }

    ~ScopedStandardAssemblerEnvVar()
    {
        if (prior_) {
            ::setenv(key_.c_str(), prior_->c_str(), 1);
        } else {
            ::unsetenv(key_.c_str());
        }
    }

    ScopedStandardAssemblerEnvVar(const ScopedStandardAssemblerEnvVar&) = delete;
    ScopedStandardAssemblerEnvVar& operator=(const ScopedStandardAssemblerEnvVar&) = delete;

private:
    std::string key_;
    std::optional<std::string> prior_;
};

// ============================================================================
// Mock Classes for Testing
// ============================================================================

/**
 * @brief Simple mock mesh for testing assembly
 *
 * Creates a 2-element mesh (two tetrahedra sharing a face)
 */
class MockMeshAccess : public IMeshAccess {
public:
    MockMeshAccess() {
        // Define a simple 2-element mesh
        // 5 vertices forming 2 tetrahedra
        nodes_ = {
            {0.0, 0.0, 0.0},  // 0
            {1.0, 0.0, 0.0},  // 1
            {0.0, 1.0, 0.0},  // 2
            {0.0, 0.0, 1.0},  // 3
            {1.0, 1.0, 1.0}   // 4
        };

        // Cell 0: nodes 0,1,2,3
        // Cell 1: nodes 1,2,3,4
        cells_ = {
            {0, 1, 2, 3},
            {1, 2, 3, 4}
        };

        cell_types_ = {ElementType::Tetra4, ElementType::Tetra4};
    }

    [[nodiscard]] GlobalIndex numCells() const override { return 2; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 2; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 4; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 1; }
    [[nodiscard]] int dimension() const override { return 3; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return true; }

    [[nodiscard]] ElementType getCellType(GlobalIndex cell_id) const override {
        return cell_types_[static_cast<std::size_t>(cell_id)];
    }

    void getCellNodes(GlobalIndex cell_id, std::vector<GlobalIndex>& nodes) const override {
        const auto& cell = cells_[static_cast<std::size_t>(cell_id)];
        nodes.assign(cell.begin(), cell.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override {
        return nodes_[static_cast<std::size_t>(node_id)];
    }

    void getCellCoordinates(GlobalIndex cell_id,
                           std::vector<std::array<Real, 3>>& coords) const override {
        const auto& cell = cells_[static_cast<std::size_t>(cell_id)];
        coords.resize(cell.size());
        for (std::size_t i = 0; i < cell.size(); ++i) {
            coords[i] = nodes_[cell[i]];
        }
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex /*face_id*/,
                                               GlobalIndex /*cell_id*/) const override {
        return 0;  // Simplified
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override {
        return 1;
    }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex /*face_id*/) const override {
        return {0, 1};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override {
        for (GlobalIndex i = 0; i < numCells(); ++i) {
            callback(i);
        }
    }

    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override {
        forEachCell(callback);
    }

    void forEachBoundaryFace(int /*marker*/,
                            std::function<void(GlobalIndex, GlobalIndex)> callback) const override {
        // Boundary faces on cell 0: faces 0,1,2 (face 3 is shared)
        callback(0, 0);  // face 0, cell 0
        callback(1, 0);  // face 1, cell 0
        callback(2, 0);  // face 2, cell 0
        // Boundary faces on cell 1: face 0 (face 1,2,3 shared with cell 0)
        callback(3, 1);  // face 0, cell 1
    }

    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> callback) const override {
        // Face 4: shared between cell 0 (face 3) and cell 1 (face 3)
        callback(4, 0, 1);
    }

private:
    std::vector<std::array<Real, 3>> nodes_;
    std::vector<std::vector<GlobalIndex>> cells_;
    std::vector<ElementType> cell_types_;
};

class CountingMockMeshAccess : public MockMeshAccess {
public:
    void getCellCoordinates(GlobalIndex cell_id,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        ++cell_coordinate_calls_;
        MockMeshAccess::getCellCoordinates(cell_id, coords);
    }

    [[nodiscard]] int cellCoordinateCalls() const noexcept { return cell_coordinate_calls_; }

private:
    mutable int cell_coordinate_calls_{0};
};

class BackgroundMeasureMockMeshAccess final : public MockMeshAccess {
public:
    [[nodiscard]] LocalIndex getLocalFaceIndex(
        GlobalIndex face_id,
        GlobalIndex cell_id) const override
    {
        if (face_id == GlobalIndex{17} &&
            cell_id == GlobalIndex{0}) {
            return LocalIndex{2};
        }
        return INVALID_LOCAL_INDEX;
    }
};

TEST(BackgroundEntityMeasures, UnitTetraUsesBackgroundCellAndParentFace)
{
    BackgroundMeasureMockMeshAccess mesh;
    const auto measures = computeBackgroundEntityMeasures(
        mesh,
        /*cell_id=*/0,
        /*parent_face_id=*/17,
        /*test_polynomial_order=*/1,
        /*trial_polynomial_order=*/1);

    EXPECT_NEAR(
        measures.cell_diameter,
        std::sqrt(Real{2.0}),
        Real{1.0e-14});
    EXPECT_NEAR(
        measures.physical_cell_measure,
        Real{1.0} / Real{6.0},
        Real{1.0e-14});
    EXPECT_NEAR(
        measures.physical_parent_face_measure,
        std::sqrt(Real{3.0}) / Real{2.0},
        Real{1.0e-14});
    EXPECT_NEAR(
        measures.h_normal,
        Real{2.0} /
            (Real{3.0} * std::sqrt(Real{3.0})),
        Real{1.0e-14});
}

/**
 * @brief Single non-affine Quad4 mesh for Hessian transform regression tests
 */
class SingleQuadMeshAccess final : public IMeshAccess {
public:
    SingleQuadMeshAccess()
    {
        nodes_ = {
            {0.0, 0.0, 0.0},  // 0
            {1.0, 0.0, 0.0},  // 1
            {1.0, 1.0, 0.0},  // 2
            {0.0, 2.0, 0.0},  // 3 (non-parallelogram)
        };
        current_nodes_ = nodes_;
        cell_ = {0, 1, 2, 3};
    }

    [[nodiscard]] GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return true; }

    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override
    {
        return ElementType::Quad4;
    }

    void getCellNodes(GlobalIndex /*cell_id*/, std::vector<GlobalIndex>& nodes) const override
    {
        nodes.assign(cell_.begin(), cell_.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex /*cell_id*/,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        getCellCoordinatesForNodes(nodes_, coords);
    }

    [[nodiscard]] bool supportsCoordinateFrame(CoordinateFrame frame) const noexcept override
    {
        return frame == CoordinateFrame::Active ||
               frame == CoordinateFrame::Reference ||
               frame == CoordinateFrame::Current;
    }

    void getCellCoordinates(GlobalIndex /*cell_id*/,
                            CoordinateFrame frame,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        getCellCoordinatesForNodes(frame == CoordinateFrame::Current ? current_nodes_ : nodes_,
                                   coords);
    }

    void setCurrentNodes(std::vector<std::array<Real, 3>> nodes)
    {
        current_nodes_ = std::move(nodes);
    }

    [[nodiscard]] const std::vector<std::array<Real, 3>>& referenceNodes() const noexcept
    {
        return nodes_;
    }

private:
    void getCellCoordinatesForNodes(const std::vector<std::array<Real, 3>>& nodes,
                                    std::vector<std::array<Real, 3>>& coords) const
    {
        coords.resize(cell_.size());
        for (std::size_t i = 0; i < cell_.size(); ++i) {
            coords[i] = nodes.at(static_cast<std::size_t>(cell_[i]));
        }
    }

public:

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex /*face_id*/,
                                               GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override { return -1; }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachBoundaryFace(int /*marker*/,
                             std::function<void(GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

private:
    std::vector<std::array<Real, 3>> nodes_{};
    std::vector<std::array<Real, 3>> current_nodes_{};
    std::array<GlobalIndex, 4> cell_{};
};

class AffineSingleQuadMeshAccess final : public IMeshAccess {
public:
    AffineSingleQuadMeshAccess()
    {
        nodes_ = {
            {0.0, 0.0, 0.0},
            {2.0, 0.0, 0.0},
            {2.0, 1.0, 0.0},
            {0.0, 1.0, 0.0},
        };
        cell_ = {0, 1, 2, 3};
    }

    explicit AffineSingleQuadMeshAccess(
        std::array<std::array<Real, 3>, 4> nodes)
        : nodes_(nodes.begin(), nodes.end())
    {
        cell_ = {0, 1, 2, 3};
    }

    [[nodiscard]] GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return true; }
    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override { return ElementType::Quad4; }

    void getCellNodes(GlobalIndex /*cell_id*/, std::vector<GlobalIndex>& nodes) const override
    {
        nodes.assign(cell_.begin(), cell_.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex /*cell_id*/,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        coords.resize(cell_.size());
        for (std::size_t i = 0; i < cell_.size(); ++i) {
            coords[i] = nodes_.at(static_cast<std::size_t>(cell_[i]));
        }
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex /*face_id*/,
                                               GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override { return -1; }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }

    void forEachBoundaryFace(int /*marker*/,
                             std::function<void(GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

private:
    std::vector<std::array<Real, 3>> nodes_{};
    std::array<GlobalIndex, 4> cell_{};
};

/**
 * @brief Kernel used to validate physical basis Hessians for non-affine mappings
 */
class BasisHessianTransformKernel final : public LinearFormKernel {
public:
    BasisHessianTransformKernel(std::shared_ptr<geometry::GeometryMapping> mapping,
                                const basis::BasisFunction& basis,
                                LocalIndex basis_index,
                                LocalIndex q_index,
                                Real eps,
                                Real tol)
        : mapping_(std::move(mapping)),
          basis_(&basis),
          basis_index_(basis_index),
          q_index_(q_index),
          eps_(eps),
          tol_(tol)
    {
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::Standard | RequiredData::BasisHessians | RequiredData::QuadraturePoints;
    }

    void computeCell(const AssemblyContext& ctx, KernelOutput& out) override
    {
        const auto n_test = ctx.numTestDofs();
        out.reserve(n_test, ctx.numTrialDofs(), /*need_matrix=*/false, /*need_vector=*/true);

        const auto n_qpts = ctx.numQuadraturePoints();
        ASSERT_GT(n_qpts, 0);
        ASSERT_LT(q_index_, n_qpts);
        ASSERT_NE(mapping_.get(), nullptr);
        ASSERT_NE(basis_, nullptr);

        const int dim = mapping_->dimension();
        ASSERT_EQ(dim, 2);

        const auto xi_arr = ctx.quadraturePoint(q_index_);
        const math::Vector<Real, 3> xi{xi_arr[0], xi_arr[1], xi_arr[2]};

        const auto x_arr = ctx.physicalPoint(q_index_);
        const math::Vector<Real, 3> x0{x_arr[0], x_arr[1], x_arr[2]};

        std::vector<basis::Gradient> grads;
        grads.reserve(static_cast<std::size_t>(n_test));

        auto grad_phys_at = [&](const math::Vector<Real, 3>& xi_eval) -> math::Vector<Real, 3> {
            basis_->evaluate_gradients(xi_eval, grads);
            if (grads.size() <= static_cast<std::size_t>(basis_index_)) {
                ADD_FAILURE() << "BasisHessianTransformKernel: basis gradient index out of range";
                return {};
            }
            return mapping_->transform_gradient(grads[static_cast<std::size_t>(basis_index_)], xi_eval);
        };

        const auto H_ctx = ctx.physicalHessian(basis_index_, q_index_);

        // Compute Hessian via finite differences of the physical gradient.
        math::Matrix<Real, 3, 3> H_fd{};
        for (int c = 0; c < dim; ++c) {
            auto x_plus = x0;
            auto x_minus = x0;
            x_plus[static_cast<std::size_t>(c)] += eps_;
            x_minus[static_cast<std::size_t>(c)] -= eps_;

            const auto xi_plus = mapping_->map_to_reference(x_plus, xi);
            const auto xi_minus = mapping_->map_to_reference(x_minus, xi);

            const auto g_plus = grad_phys_at(xi_plus);
            const auto g_minus = grad_phys_at(xi_minus);

            for (int r = 0; r < dim; ++r) {
                H_fd(static_cast<std::size_t>(r), static_cast<std::size_t>(c)) =
                    (g_plus[static_cast<std::size_t>(r)] - g_minus[static_cast<std::size_t>(r)]) / (2.0 * eps_);
            }
        }

        for (int r = 0; r < dim; ++r) {
            for (int c = 0; c < dim; ++c) {
                EXPECT_NEAR(H_ctx[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)],
                            H_fd(static_cast<std::size_t>(r), static_cast<std::size_t>(c)),
                            tol_);
            }
        }

        // Populate output with zeros (this kernel is used for verification only).
        for (LocalIndex i = 0; i < n_test; ++i) {
            out.vectorEntry(i) = 0.0;
        }
    }

    [[nodiscard]] std::string name() const override { return "BasisHessianTransformKernel"; }

private:
    std::shared_ptr<geometry::GeometryMapping> mapping_{};
    const basis::BasisFunction* basis_{nullptr};
    LocalIndex basis_index_{0};
    LocalIndex q_index_{0};
    Real eps_{1e-6};
    Real tol_{1e-6};
};

/**
 * @brief Simple dense storage for testing global system assembly
 */
class TestDenseSystemView : public GlobalSystemView {
public:
    explicit TestDenseSystemView(GlobalIndex n)
        : n_(n), matrix_(n * n, 0.0), vector_(n, 0.0) {}

    // Square matrix addMatrixEntries (same row and col dofs)
    void addMatrixEntries(std::span<const GlobalIndex> dofs,
                          std::span<const Real> local_matrix,
                          AddMode mode = AddMode::Add) override {
        addMatrixEntries(dofs, dofs, local_matrix, mode);
    }

    // Rectangular matrix addMatrixEntries
    void addMatrixEntries(std::span<const GlobalIndex> row_dofs,
                          std::span<const GlobalIndex> col_dofs,
                          std::span<const Real> local_matrix,
                          AddMode mode = AddMode::Add) override {
        std::size_t k = 0;
        for (std::size_t i = 0; i < row_dofs.size(); ++i) {
            for (std::size_t j = 0; j < col_dofs.size(); ++j) {
                if (mode == AddMode::Add) {
                    matrix_[row_dofs[i] * n_ + col_dofs[j]] += local_matrix[k];
                } else {
                    matrix_[row_dofs[i] * n_ + col_dofs[j]] = local_matrix[k];
                }
                ++k;
            }
        }
    }

    void addMatrixEntry(GlobalIndex row, GlobalIndex col, Real value,
                        AddMode mode = AddMode::Add) override {
        if (mode == AddMode::Add) {
            matrix_[row * n_ + col] += value;
        } else {
            matrix_[row * n_ + col] = value;
        }
    }

    void setDiagonal(std::span<const GlobalIndex> dofs,
                     std::span<const Real> values) override {
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            matrix_[dofs[i] * n_ + dofs[i]] = values[i];
        }
    }

    void setDiagonal(GlobalIndex dof, Real value) override {
        matrix_[dof * n_ + dof] = value;
    }

    void zeroRows(std::span<const GlobalIndex> rows, bool set_diagonal = true) override {
        for (auto row : rows) {
            for (GlobalIndex col = 0; col < n_; ++col) {
                matrix_[row * n_ + col] = 0.0;
            }
            if (set_diagonal) {
                matrix_[row * n_ + row] = 1.0;
            }
        }
    }

    void addVectorEntries(std::span<const GlobalIndex> dofs,
                          std::span<const Real> local_vector,
                          AddMode mode = AddMode::Add) override {
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            if (mode == AddMode::Add) {
                vector_[dofs[i]] += local_vector[i];
            } else {
                vector_[dofs[i]] = local_vector[i];
            }
        }
    }

    void addVectorEntry(GlobalIndex dof, Real value, AddMode mode = AddMode::Add) override {
        if (mode == AddMode::Add) {
            vector_[dof] += value;
        } else {
            vector_[dof] = value;
        }
    }

    void setVectorEntries(std::span<const GlobalIndex> dofs,
                          std::span<const Real> values) override {
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            vector_[dofs[i]] = values[i];
        }
    }

    void zeroVectorEntries(std::span<const GlobalIndex> dofs) override {
        for (auto dof : dofs) {
            vector_[dof] = 0.0;
        }
    }

    [[nodiscard]] Real getMatrixEntry(GlobalIndex row, GlobalIndex col) const override {
        return matrix_[row * n_ + col];
    }

    [[nodiscard]] Real getVectorEntry(GlobalIndex dof) const override {
        return vector_[dof];
    }

    [[nodiscard]] GlobalIndex numRows() const noexcept override { return n_; }
    [[nodiscard]] GlobalIndex numCols() const noexcept override { return n_; }

    void beginAssemblyPhase() override { phase_ = AssemblyPhase::Building; }
    void endAssemblyPhase() override { phase_ = AssemblyPhase::Flushing; }
    void finalizeAssembly() override { phase_ = AssemblyPhase::Finalized; finalized_ = true; }

    [[nodiscard]] AssemblyPhase getPhase() const noexcept override { return phase_; }

    [[nodiscard]] bool hasMatrix() const noexcept override { return true; }
    [[nodiscard]] bool hasVector() const noexcept override { return true; }

    [[nodiscard]] std::string backendName() const override { return "TestDenseSystem"; }

    void zero() override {
        std::fill(matrix_.begin(), matrix_.end(), 0.0);
        std::fill(vector_.begin(), vector_.end(), 0.0);
    }

    // Test accessors
    const std::vector<Real>& matrix() const { return matrix_; }
    const std::vector<Real>& vectorData() const { return vector_; }
    bool isFinalized() const { return finalized_; }

private:
    GlobalIndex n_;
    std::vector<Real> matrix_;
    std::vector<Real> vector_;
    AssemblyPhase phase_{AssemblyPhase::NotStarted};
    bool finalized_{false};
};

class TrackingLayoutSystemView final : public TestDenseSystemView {
public:
    explicit TrackingLayoutSystemView(GlobalIndex n) : TestDenseSystemView(n) {}

    [[nodiscard]] const void* matrixLayoutHandle() const noexcept override { return this; }
    [[nodiscard]] const void* vectorLayoutHandle() const noexcept override { return this; }
    [[nodiscard]] std::uint64_t matrixLayoutRevision() const noexcept override { return matrix_revision_; }
    [[nodiscard]] std::uint64_t vectorLayoutRevision() const noexcept override { return vector_revision_; }

    void bumpMatrixLayoutRevision() noexcept { ++matrix_revision_; }
    void bumpVectorLayoutRevision() noexcept { ++vector_revision_; }

    void resolveVectorEntries(std::span<const GlobalIndex> dofs,
                              std::span<GlobalIndex> resolved) const override
    {
        ++vector_resolve_calls_;
        GlobalSystemView::resolveVectorEntries(dofs, resolved);
    }

    void resolveMatrixEntries(std::span<const GlobalIndex> row_dofs,
                              std::span<const GlobalIndex> col_dofs,
                              std::span<GlobalIndex> resolved) const override
    {
        ++matrix_resolve_calls_;
        GlobalSystemView::resolveMatrixEntries(row_dofs, col_dofs, resolved);
    }

    [[nodiscard]] int matrixResolveCalls() const noexcept { return matrix_resolve_calls_; }
    [[nodiscard]] int vectorResolveCalls() const noexcept { return vector_resolve_calls_; }

private:
    std::uint64_t matrix_revision_{0};
    std::uint64_t vector_revision_{0};
    mutable int matrix_resolve_calls_{0};
    mutable int vector_resolve_calls_{0};
};

/**
 * @brief Create a configured DofMap for testing
 *
 * Sets up a DofMap for a 2-cell mesh with 5 total DOFs:
 * - Cell 0: nodes 0,1,2,3 -> DOFs 0,1,2,3
 * - Cell 1: nodes 1,2,3,4 -> DOFs 1,2,3,4
 */
inline dofs::DofMap createTestDofMap() {
    dofs::DofMap dof_map(2, 5, 4);  // 2 cells, 5 total DOFs, 4 DOFs per cell

    std::vector<GlobalIndex> cell0_dofs = {0, 1, 2, 3};
    std::vector<GlobalIndex> cell1_dofs = {1, 2, 3, 4};

    dof_map.setCellDofs(0, cell0_dofs);
    dof_map.setCellDofs(1, cell1_dofs);
    dof_map.setNumDofs(5);
    dof_map.setNumLocalDofs(5);
    dof_map.finalize();

    return dof_map;
}

inline dofs::DofMap createSingleCellDofMap(GlobalIndex n_dofs)
{
    dofs::DofMap dof_map(1, n_dofs, static_cast<LocalIndex>(n_dofs));
    std::vector<GlobalIndex> cell_dofs(static_cast<std::size_t>(n_dofs));
    std::iota(cell_dofs.begin(), cell_dofs.end(), GlobalIndex{0});
    dof_map.setCellDofs(0, cell_dofs);
    dof_map.setNumDofs(n_dofs);
    dof_map.setNumLocalDofs(n_dofs);
    dof_map.finalize();
    return dof_map;
}

inline dofs::DofMap createTwoCellDisjointDofMap(GlobalIndex dofs_per_cell)
{
    dofs::DofMap dof_map(2, 2 * dofs_per_cell, static_cast<LocalIndex>(dofs_per_cell));
    std::vector<GlobalIndex> cell0(static_cast<std::size_t>(dofs_per_cell));
    std::vector<GlobalIndex> cell1(static_cast<std::size_t>(dofs_per_cell));
    std::iota(cell0.begin(), cell0.end(), GlobalIndex{0});
    std::iota(cell1.begin(), cell1.end(), dofs_per_cell);
    dof_map.setCellDofs(0, cell0);
    dof_map.setCellDofs(1, cell1);
    dof_map.setNumDofs(2 * dofs_per_cell);
    dof_map.setNumLocalDofs(2 * dofs_per_cell);
    dof_map.finalize();
    return dof_map;
}

inline void expectDenseSystemNear(const TestDenseSystemView& actual,
                                  const TestDenseSystemView& expected,
                                  Real tol,
                                  const char* label)
{
    ASSERT_EQ(actual.matrix().size(), expected.matrix().size()) << label;
    ASSERT_EQ(actual.vectorData().size(), expected.vectorData().size()) << label;

    for (std::size_t i = 0; i < actual.matrix().size(); ++i) {
        EXPECT_NEAR(actual.matrix()[i], expected.matrix()[i], tol)
            << label << " matrix[" << i << "]";
    }
    for (std::size_t i = 0; i < actual.vectorData().size(); ++i) {
        EXPECT_NEAR(actual.vectorData()[i], expected.vectorData()[i], tol)
            << label << " vector[" << i << "]";
    }
}

/**
 * @brief Identity kernel for testing - produces identity matrix contributions
 */
class IdentityKernel : public AssemblyKernel {
public:
    IdentityKernel() : AssemblyKernel() {}

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override {
        const auto n = ctx.numTestDofs();
        output.local_matrix.resize(n * n, 0.0);
        output.local_vector.resize(n, 0.0);

        // Identity matrix
        for (LocalIndex i = 0; i < n; ++i) {
            output.local_matrix[i * n + i] = 1.0;
            output.local_vector[i] = 1.0;
        }

        output.has_matrix = true;
        output.has_vector = true;
    }

    [[nodiscard]] RequiredData getRequiredData() const override {
        return RequiredData::None;
    }
};

class BatchedIdentityKernel final : public AssemblyKernel {
public:
    [[nodiscard]] bool supportsCellBatch() const noexcept override { return true; }

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        ++compute_cell_calls_;
        fillOutput(ctx, output);
    }

    void computeCellBatch(std::span<const AssemblyContext* const> contexts,
                          std::span<KernelOutput> outputs) override
    {
        EXPECT_EQ(contexts.size(), outputs.size());
        ++compute_batch_calls_;
        for (std::size_t idx = 0; idx < contexts.size(); ++idx) {
            ASSERT_NE(contexts[idx], nullptr);
            fillOutput(*contexts[idx], outputs[idx]);
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override { return RequiredData::None; }
    [[nodiscard]] int computeCellCalls() const noexcept { return compute_cell_calls_; }
    [[nodiscard]] int computeCellBatchCalls() const noexcept { return compute_batch_calls_; }

private:
    static void fillOutput(const AssemblyContext& ctx, KernelOutput& output)
    {
        const auto n = ctx.numTestDofs();
        output.local_matrix.resize(static_cast<std::size_t>(n * n), 0.0);
        output.local_vector.resize(static_cast<std::size_t>(n), 0.0);
        for (LocalIndex i = 0; i < n; ++i) {
            output.local_matrix[static_cast<std::size_t>(i * n + i)] = 1.0;
            output.local_vector[static_cast<std::size_t>(i)] = 1.0;
        }
        output.has_matrix = true;
        output.has_vector = true;
    }

    int compute_cell_calls_{0};
    int compute_batch_calls_{0};
};

class NonBatchedIdentityKernel final : public AssemblyKernel {
public:
    [[nodiscard]] bool supportsCellBatch() const noexcept override { return false; }

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        ++compute_cell_calls_;
        fillOutput(ctx, output);
    }

    void computeCellBatch(std::span<const AssemblyContext* const> contexts,
                          std::span<KernelOutput> outputs) override
    {
        EXPECT_EQ(contexts.size(), outputs.size());
        ++compute_batch_calls_;
        for (std::size_t idx = 0; idx < contexts.size(); ++idx) {
            ASSERT_NE(contexts[idx], nullptr);
            fillOutput(*contexts[idx], outputs[idx]);
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override { return RequiredData::None; }
    [[nodiscard]] int computeCellCalls() const noexcept { return compute_cell_calls_; }
    [[nodiscard]] int computeCellBatchCalls() const noexcept { return compute_batch_calls_; }

private:
    static void fillOutput(const AssemblyContext& ctx, KernelOutput& output)
    {
        const auto n = ctx.numTestDofs();
        output.local_matrix.resize(static_cast<std::size_t>(n * n), 0.0);
        output.local_vector.resize(static_cast<std::size_t>(n), 0.0);
        for (LocalIndex i = 0; i < n; ++i) {
            output.local_matrix[static_cast<std::size_t>(i * n + i)] = 1.0;
            output.local_vector[static_cast<std::size_t>(i)] = 1.0;
        }
        output.has_matrix = true;
        output.has_vector = true;
    }

    int compute_cell_calls_{0};
    int compute_batch_calls_{0};
};

/**
 * @brief Mass matrix kernel - computes local mass matrix
 * M_ij = integral(phi_i * phi_j)
 */
class MassKernel : public AssemblyKernel {
public:
    MassKernel() : AssemblyKernel() {}

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override {
        const auto n_dofs = ctx.numTestDofs();
        const auto n_qpts = ctx.numQuadraturePoints();

        output.local_matrix.resize(n_dofs * n_dofs, 0.0);
        output.local_vector.resize(n_dofs, 0.0);

        // Compute mass matrix
        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const Real w = ctx.integrationWeight(q);

            for (LocalIndex i = 0; i < n_dofs; ++i) {
                const Real phi_i = ctx.basisValue(i, q);

                for (LocalIndex j = 0; j < n_dofs; ++j) {
                    const Real phi_j = ctx.basisValue(j, q);
                    output.local_matrix[i * n_dofs + j] += w * phi_i * phi_j;
                }

                // RHS: integral(f * phi_i) with f=1
                output.local_vector[i] += w * phi_i;
            }
        }

        output.has_matrix = true;
        output.has_vector = true;
    }

    [[nodiscard]] RequiredData getRequiredData() const override {
        return RequiredData::BasisValues | RequiredData::IntegrationWeights;
    }
};

class CountingMassKernel final : public MassKernel {
public:
    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        ++compute_cell_calls_;
        MassKernel::computeCell(ctx, output);
    }

    [[nodiscard]] int computeCellCalls() const noexcept
    {
        return compute_cell_calls_;
    }

private:
    int compute_cell_calls_{0};
};

class CountingDiameterMassKernel final : public MassKernel {
public:
    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        ++compute_cell_calls_;
        MassKernel::computeCell(ctx, output);
        const Real diameter = ctx.cellDiameter();
        for (auto& value : output.local_matrix) {
            value *= diameter;
        }
        for (auto& value : output.local_vector) {
            value *= diameter;
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return MassKernel::getRequiredData() |
               RequiredData::EntityMeasures;
    }

    [[nodiscard]] int computeCellCalls() const noexcept
    {
        return compute_cell_calls_;
    }

private:
    int compute_cell_calls_{0};
};

/**
 * @brief Stiffness matrix kernel - computes local stiffness matrix
 * K_ij = integral(grad(phi_i) . grad(phi_j))
 */
class StiffnessKernel : public AssemblyKernel {
public:
    StiffnessKernel() : AssemblyKernel() {}

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override {
        const auto n_dofs = ctx.numTestDofs();
        const auto n_qpts = ctx.numQuadraturePoints();

        output.local_matrix.resize(n_dofs * n_dofs, 0.0);
        output.local_vector.resize(n_dofs, 0.0);

        // Compute stiffness matrix
        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const Real w = ctx.integrationWeight(q);

            for (LocalIndex i = 0; i < n_dofs; ++i) {
                const auto grad_i = ctx.physicalGradient(i, q);

                for (LocalIndex j = 0; j < n_dofs; ++j) {
                    const auto grad_j = ctx.physicalGradient(j, q);

                    // Dot product of gradients
                    Real dot = 0.0;
                    for (int d = 0; d < 3; ++d) {
                        dot += grad_i[d] * grad_j[d];
                    }
                    output.local_matrix[i * n_dofs + j] += w * dot;
                }
            }
        }

        output.has_matrix = true;
        output.has_vector = false;
    }

    [[nodiscard]] RequiredData getRequiredData() const override {
        return RequiredData::PhysicalGradients | RequiredData::IntegrationWeights;
    }
};

class HDivVectorBasisProbeKernel : public AssemblyKernel {
public:
    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        const auto n_dofs = ctx.numTestDofs();
        const auto n_qpts = ctx.numQuadraturePoints();

        output.local_matrix.assign(static_cast<std::size_t>(n_dofs * n_dofs), 0.0);
        output.local_vector.assign(static_cast<std::size_t>(n_dofs), 0.0);

        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const Real w = ctx.integrationWeight(q);
            for (LocalIndex i = 0; i < n_dofs; ++i) {
                const auto vi = ctx.basisVectorValue(i, q);
                const auto Ji = ctx.basisVectorJacobian(i, q);
                const Real div_i = ctx.basisDivergence(i, q);
                output.local_vector[static_cast<std::size_t>(i)] +=
                    w * (vi[0] + Real{0.5} * vi[1] + Real{0.25} * vi[2] + div_i + Ji[0][0]);

                for (LocalIndex j = 0; j < n_dofs; ++j) {
                    const auto vj = ctx.basisVectorValue(j, q);
                    const auto Jj = ctx.basisVectorJacobian(j, q);
                    const Real div_j = ctx.basisDivergence(j, q);
                    Real dot_v = 0.0;
                    Real dot_J = 0.0;
                    for (int r = 0; r < 3; ++r) {
                        dot_v += vi[static_cast<std::size_t>(r)] * vj[static_cast<std::size_t>(r)];
                        for (int c = 0; c < 3; ++c) {
                            dot_J += Ji[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] *
                                     Jj[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)];
                        }
                    }
                    output.local_matrix[static_cast<std::size_t>(i * n_dofs + j)] +=
                        w * (dot_v + div_i * div_j + Real{0.1} * dot_J);
                }
            }
        }

        output.has_matrix = true;
        output.has_vector = true;
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::BasisValues |
               RequiredData::PhysicalGradients |
               RequiredData::BasisDivergences |
               RequiredData::IntegrationWeights;
    }
};

class RequestEchoKernel final : public AssemblyKernel {
public:
    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        const bool want_matrix = output.has_matrix || !output.local_matrix.empty();
        const bool want_vector = output.has_vector || !output.local_vector.empty();

        if (want_matrix && want_vector) {
            ++matrix_vector_calls_;
        } else if (want_matrix) {
            ++matrix_only_calls_;
        } else if (want_vector) {
            ++vector_only_calls_;
        }

        const auto n_test = ctx.numTestDofs();
        const auto n_trial = ctx.numTrialDofs();
        output.reserve(n_test, n_trial, want_matrix, want_vector);

        if (want_matrix) {
            for (LocalIndex i = 0; i < n_test; ++i) {
                for (LocalIndex j = 0; j < n_trial; ++j) {
                    output.matrixEntry(i, j) = (i == j) ? Real(2.0) : Real(0.0);
                }
            }
        }
        if (want_vector) {
            for (LocalIndex i = 0; i < n_test; ++i) {
                output.vectorEntry(i) = Real(3.0);
            }
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override { return RequiredData::None; }

    [[nodiscard]] int matrixOnlyCalls() const noexcept { return matrix_only_calls_; }
    [[nodiscard]] int vectorOnlyCalls() const noexcept { return vector_only_calls_; }
    [[nodiscard]] int matrixVectorCalls() const noexcept { return matrix_vector_calls_; }

private:
    int matrix_only_calls_{0};
    int vector_only_calls_{0};
    int matrix_vector_calls_{0};
};

class BatchedRequestSensitiveKernel final : public AssemblyKernel {
public:
    BatchedRequestSensitiveKernel(bool can_matrix,
                                  bool can_vector,
                                  Real matrix_value,
                                  Real vector_value)
        : can_matrix_(can_matrix),
          can_vector_(can_vector),
          matrix_value_(matrix_value),
          vector_value_(vector_value)
    {
    }

    [[nodiscard]] bool supportsCellBatch() const noexcept override { return true; }

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        fillOutput(ctx, output);
    }

    void computeCellBatch(std::span<const AssemblyContext* const> contexts,
                          std::span<KernelOutput> outputs) override
    {
        EXPECT_EQ(contexts.size(), outputs.size());
        for (std::size_t slot = 0; slot < contexts.size(); ++slot) {
            ASSERT_NE(contexts[slot], nullptr);
            fillOutput(*contexts[slot], outputs[slot]);
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override { return RequiredData::None; }

    [[nodiscard]] int matrixOnlyOutputs() const noexcept { return matrix_only_outputs_; }
    [[nodiscard]] int vectorOnlyOutputs() const noexcept { return vector_only_outputs_; }
    [[nodiscard]] int matrixVectorOutputs() const noexcept { return matrix_vector_outputs_; }

private:
    void fillOutput(const AssemblyContext& ctx, KernelOutput& output)
    {
        bool want_matrix = output.has_matrix || !output.local_matrix.empty();
        bool want_vector = output.has_vector || !output.local_vector.empty();
        if (!want_matrix && !want_vector) {
            want_matrix = can_matrix_;
            want_vector = can_vector_;
        }
        want_matrix = can_matrix_ && want_matrix;
        want_vector = can_vector_ && want_vector;

        if (want_matrix && want_vector) {
            ++matrix_vector_outputs_;
        } else if (want_matrix) {
            ++matrix_only_outputs_;
        } else if (want_vector) {
            ++vector_only_outputs_;
        }

        const auto n_test = ctx.numTestDofs();
        const auto n_trial = ctx.numTrialDofs();
        output.reserve(n_test, n_trial, want_matrix, want_vector);

        if (want_matrix) {
            for (LocalIndex i = 0; i < n_test; ++i) {
                for (LocalIndex j = 0; j < n_trial; ++j) {
                    output.matrixEntry(i, j) = (i == j) ? matrix_value_ : Real{0.0};
                }
            }
        }
        if (want_vector) {
            for (LocalIndex i = 0; i < n_test; ++i) {
                output.vectorEntry(i) = vector_value_;
            }
        }
    }

    bool can_matrix_{false};
    bool can_vector_{false};
    Real matrix_value_{0.0};
    Real vector_value_{0.0};
    int matrix_only_outputs_{0};
    int vector_only_outputs_{0};
    int matrix_vector_outputs_{0};
};

class RectangularMassKernel final : public AssemblyKernel {
public:
    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        const auto n_test = ctx.numTestDofs();
        const auto n_trial = ctx.numTrialDofs();
        const auto n_qpts = ctx.numQuadraturePoints();

        output.reserve(n_test, n_trial, /*need_matrix=*/true, /*need_vector=*/true);

        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const Real w = ctx.integrationWeight(q);
            for (LocalIndex i = 0; i < n_test; ++i) {
                const Real phi_i = ctx.basisValue(i, q);
                for (LocalIndex j = 0; j < n_trial; ++j) {
                    const Real psi_j = ctx.trialBasisValue(j, q);
                    output.local_matrix[static_cast<std::size_t>(i * n_trial + j)] +=
                        w * phi_i * psi_j;
                }
                output.local_vector[static_cast<std::size_t>(i)] += w * phi_i;
            }
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::BasisValues | RequiredData::IntegrationWeights;
    }
};

class RectangularStiffnessKernel final : public AssemblyKernel {
public:
    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        const auto n_test = ctx.numTestDofs();
        const auto n_trial = ctx.numTrialDofs();
        const auto n_qpts = ctx.numQuadraturePoints();

        output.reserve(n_test, n_trial, /*need_matrix=*/true, /*need_vector=*/true);

        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const Real w = ctx.integrationWeight(q);
            for (LocalIndex i = 0; i < n_test; ++i) {
                const auto grad_i = ctx.physicalGradient(i, q);
                Real rhs_coeff = 0.0;
                for (int d = 0; d < 3; ++d) {
                    rhs_coeff += grad_i[static_cast<std::size_t>(d)];
                }
                output.local_vector[static_cast<std::size_t>(i)] += w * rhs_coeff;

                for (LocalIndex j = 0; j < n_trial; ++j) {
                    const auto grad_j = ctx.trialPhysicalGradient(j, q);
                    Real dot = 0.0;
                    for (int d = 0; d < 3; ++d) {
                        dot += grad_i[static_cast<std::size_t>(d)] *
                               grad_j[static_cast<std::size_t>(d)];
                    }
                    output.local_matrix[static_cast<std::size_t>(i * n_trial + j)] += w * dot;
                }
            }
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::PhysicalGradients | RequiredData::IntegrationWeights;
    }
};

class FieldAwareKernel final : public AssemblyKernel {
public:
    FieldAwareKernel(FieldId scalar_field, FieldId vector_field)
        : scalar_field_(scalar_field)
        , vector_field_(vector_field)
    {
    }

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        const auto n_test = ctx.numTestDofs();
        const auto n_trial = ctx.numTrialDofs();
        const auto n_qpts = ctx.numQuadraturePoints();

        output.reserve(n_test, n_trial, /*need_matrix=*/true, /*need_vector=*/true);

        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const Real w = ctx.integrationWeight(q);
            const Real scalar = ctx.fieldValue(scalar_field_, q);
            const auto scalar_grad = ctx.fieldGradient(scalar_field_, q);
            const auto vec = ctx.fieldVectorValue(vector_field_, q);
            const auto vec_jac = ctx.fieldJacobian(vector_field_, q);
            const Real scalar_prev1 = ctx.fieldPreviousValue(scalar_field_, q, 1);
            const Real scalar_prev2 = ctx.fieldPreviousValue(scalar_field_, q, 2);
            const auto vec_prev1 = ctx.fieldPreviousVectorValue(vector_field_, q, 1);
            const auto vec_prev2 = ctx.fieldPreviousVectorValue(vector_field_, q, 2);

            const Real mass_coeff =
                Real(0.50) * scalar +
                Real(0.10) * (scalar_grad[0] + Real(0.5) * scalar_grad[1]) +
                Real(0.05) * (vec[0] - Real(1.5) * vec[1]) +
                Real(0.03) * (vec_jac[0][0] + Real(0.75) * vec_jac[1][1]) +
                Real(0.125) * scalar_prev1 -
                Real(0.0625) * scalar_prev2 +
                Real(0.04) * vec_prev1[0] -
                Real(0.015) * vec_prev2[1];

            const Real rhs_coeff =
                scalar -
                Real(0.25) * scalar_prev1 +
                Real(0.10) * scalar_prev2 +
                Real(0.2) * vec[0] +
                Real(0.05) * vec_prev1[1] -
                Real(0.03) * vec_prev2[0];

            for (LocalIndex i = 0; i < n_test; ++i) {
                const Real phi_i = ctx.basisValue(i, q);
                const auto grad_i = ctx.physicalGradient(i, q);
                output.local_vector[static_cast<std::size_t>(i)] +=
                    w * phi_i * rhs_coeff;

                for (LocalIndex j = 0; j < n_trial; ++j) {
                    const Real psi_j = ctx.trialBasisValue(j, q);
                    const auto grad_j = ctx.trialPhysicalGradient(j, q);
                    Real grad_dot = 0.0;
                    for (int d = 0; d < 3; ++d) {
                        grad_dot += grad_i[static_cast<std::size_t>(d)] *
                                    grad_j[static_cast<std::size_t>(d)];
                    }

                    output.local_matrix[static_cast<std::size_t>(i * n_trial + j)] +=
                        w * (mass_coeff * phi_i * psi_j + Real(0.2) * grad_dot);
                }
            }
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::BasisValues |
               RequiredData::PhysicalGradients |
               RequiredData::IntegrationWeights;
    }

    [[nodiscard]] std::vector<FieldRequirement> fieldRequirements() const override
    {
        return {
            FieldRequirement{
                scalar_field_,
                RequiredData::SolutionValues | RequiredData::SolutionGradients},
            FieldRequirement{
                vector_field_,
                RequiredData::SolutionValues | RequiredData::SolutionGradients},
        };
    }

private:
    FieldId scalar_field_{INVALID_FIELD_ID};
    FieldId vector_field_{INVALID_FIELD_ID};
};

class BasisHessianEnergyKernel final : public AssemblyKernel {
public:
    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        const auto n_test = ctx.numTestDofs();
        const auto n_trial = ctx.numTrialDofs();
        const auto n_qpts = ctx.numQuadraturePoints();

        output.reserve(n_test, n_trial, /*need_matrix=*/true, /*need_vector=*/true);

        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const Real w = ctx.integrationWeight(q);
            for (LocalIndex i = 0; i < n_test; ++i) {
                const Real phi_i = ctx.basisValue(i, q);
                const auto Hi = ctx.physicalHessian(i, q);
                const Real trace_i = Hi[0][0] + Hi[1][1] + Hi[2][2];
                output.local_vector[static_cast<std::size_t>(i)] +=
                    w * phi_i * (Real(0.3) + trace_i);

                for (LocalIndex j = 0; j < n_trial; ++j) {
                    const Real psi_j = ctx.trialBasisValue(j, q);
                    const auto Hj = ctx.trialPhysicalHessian(j, q);
                    Real hdot = 0.0;
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            hdot += Hi[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] *
                                    Hj[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)];
                        }
                    }
                    output.local_matrix[static_cast<std::size_t>(i * n_trial + j)] +=
                        w * (phi_i * psi_j + Real(0.05) * hdot);
                }
            }
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::BasisValues |
               RequiredData::BasisHessians |
               RequiredData::IntegrationWeights;
    }
};

class FieldFullDerivativeKernel final : public AssemblyKernel {
public:
    FieldFullDerivativeKernel(FieldId scalar_field, FieldId vector_field)
        : scalar_field_(scalar_field)
        , vector_field_(vector_field)
    {
    }

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        const auto n_test = ctx.numTestDofs();
        const auto n_trial = ctx.numTrialDofs();
        const auto n_qpts = ctx.numQuadraturePoints();

        output.reserve(n_test, n_trial, /*need_matrix=*/true, /*need_vector=*/true);

        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const Real w = ctx.integrationWeight(q);
            const Real scalar = ctx.fieldValue(scalar_field_, q);
            const auto scalar_grad = ctx.fieldGradient(scalar_field_, q);
            const auto scalar_hess = ctx.fieldHessian(scalar_field_, q);
            const Real scalar_lap = ctx.fieldLaplacian(scalar_field_, q);
            const auto vec = ctx.fieldVectorValue(vector_field_, q);
            const auto vec_jac = ctx.fieldJacobian(vector_field_, q);
            const auto vec_hess0 = ctx.fieldComponentHessian(vector_field_, q, 0);
            const Real vec_lap1 = ctx.fieldComponentLaplacian(vector_field_, q, 1);

            const Real field_coeff =
                Real(0.40) * scalar +
                Real(0.07) * scalar_grad[0] -
                Real(0.03) * scalar_grad[1] +
                Real(0.05) * (scalar_hess[0][0] + Real(0.5) * scalar_hess[1][1]) +
                Real(0.02) * scalar_lap +
                Real(0.09) * vec[0] -
                Real(0.04) * vec[1] +
                Real(0.015) * (vec_jac[0][0] - vec_jac[1][1]) +
                Real(0.01) * (vec_hess0[0][0] + vec_hess0[0][1]) -
                Real(0.006) * vec_lap1;

            for (LocalIndex i = 0; i < n_test; ++i) {
                const Real phi_i = ctx.basisValue(i, q);
                output.local_vector[static_cast<std::size_t>(i)] +=
                    w * phi_i * field_coeff;

                for (LocalIndex j = 0; j < n_trial; ++j) {
                    const Real psi_j = ctx.trialBasisValue(j, q);
                    output.local_matrix[static_cast<std::size_t>(i * n_trial + j)] +=
                        w * phi_i * psi_j * (Real(1.0) + field_coeff);
                }
            }
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::BasisValues | RequiredData::IntegrationWeights;
    }

    [[nodiscard]] std::vector<FieldRequirement> fieldRequirements() const override
    {
        const auto all_derivatives =
            RequiredData::SolutionValues |
            RequiredData::SolutionGradients |
            RequiredData::SolutionHessians |
            RequiredData::SolutionLaplacians;
        return {
            FieldRequirement{scalar_field_, all_derivatives},
            FieldRequirement{vector_field_, all_derivatives},
        };
    }

private:
    FieldId scalar_field_{INVALID_FIELD_ID};
    FieldId vector_field_{INVALID_FIELD_ID};
};

class MovingDomainProbeKernel final : public AssemblyKernel {
public:
    MovingDomainProbeKernel(FieldId displacement_field, FieldId velocity_field)
        : displacement_field_(displacement_field)
        , velocity_field_(velocity_field)
    {
    }

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        const auto n_test = ctx.numTestDofs();
        output.reserve(n_test, ctx.numTrialDofs(), /*need_matrix=*/false, /*need_vector=*/true);

        qpts_seen = ctx.numQuadraturePoints();
        sum_delta_x = 0.0;
        sum_displacement_x = 0.0;
        sum_velocity_y = 0.0;
        max_measure_delta = 0.0;
        first_transform_00 = 0.0;
        output_value = 0.0;

        for (LocalIndex q = 0; q < qpts_seen; ++q) {
            const auto X = ctx.referencePhysicalPoint(q);
            const auto x = ctx.currentPhysicalPoint(q);
            const auto d = ctx.meshDisplacement(q);
            const auto v = ctx.meshVelocity(q);
            const auto F = ctx.configurationTransform(q);
            const auto J_ref = ctx.referenceJacobian(q);
            const auto J_cur = ctx.currentJacobian(q);
            const Real measure_delta = std::abs(ctx.currentMeasure(q) - ctx.referenceMeasure(q));

            sum_delta_x += x[0] - X[0];
            sum_displacement_x += d[0];
            sum_velocity_y += v[1];
            max_measure_delta = std::max(max_measure_delta, measure_delta);
            if (q == 0) {
                first_transform_00 = F[0][0];
            }

            output_value += ctx.integrationWeight(q) *
                            (x[0] - X[0] + d[0] + v[1] +
                             F[0][0] + J_cur[0][0] - J_ref[0][0]);
        }

        if (n_test > 0) {
            output.vectorEntry(0) = output_value;
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::IntegrationWeights |
               RequiredData::ReferencePhysicalPoints |
               RequiredData::CurrentPhysicalPoints |
               RequiredData::ReferenceJacobians |
               RequiredData::CurrentJacobians |
               RequiredData::ReferenceMeasures |
               RequiredData::CurrentMeasures |
               RequiredData::ConfigurationTransforms |
               RequiredData::MeshDisplacement |
               RequiredData::MeshVelocity;
    }

    [[nodiscard]] std::vector<FieldRequirement> fieldRequirements() const override
    {
        return {
            FieldRequirement{displacement_field_, RequiredData::SolutionValues},
            FieldRequirement{velocity_field_, RequiredData::SolutionValues},
        };
    }

    LocalIndex qpts_seen{0};
    Real sum_delta_x{0.0};
    Real sum_displacement_x{0.0};
    Real sum_velocity_y{0.0};
    Real max_measure_delta{0.0};
    Real first_transform_00{0.0};
    Real output_value{0.0};

private:
    FieldId displacement_field_{INVALID_FIELD_ID};
    FieldId velocity_field_{INVALID_FIELD_ID};
};

inline AssemblyResult assembleDiagonalMonolithic(
    StandardAssembler& assembler,
    const IMeshAccess& mesh,
    const spaces::FunctionSpace& space,
    const dofs::DofMap& dof_map,
    const std::vector<std::shared_ptr<AssemblyKernel>>& kernels,
    TestDenseSystemView& output)
{
    std::vector<forms::MonolithicCellKernel::BlockSpec> blocks;
    blocks.reserve(kernels.size());
    const auto block_size = static_cast<GlobalIndex>(space.dofs_per_element());

    for (std::size_t bi = 0; bi < kernels.size(); ++bi) {
        const auto offset = static_cast<GlobalIndex>(bi) * block_size;
        blocks.push_back(forms::MonolithicCellKernel::BlockSpec{
            .test_field = static_cast<FieldId>(2000 + static_cast<int>(bi)),
            .trial_field = static_cast<FieldId>(2000 + static_cast<int>(bi)),
            .want_matrix = true,
            .want_vector = true,
            .fallback_kernel = kernels[bi],
            .test_space = &space,
            .trial_space = &space,
            .row_dof_map = &dof_map,
            .col_dof_map = &dof_map,
            .row_dof_offset = offset,
            .col_dof_offset = offset,
        });
    }

    forms::MonolithicCellKernel monolithic_kernel(
        std::move(blocks),
        std::shared_ptr<forms::jit::JITCompiler>{},
        forms::JITOptions{});
    monolithic_kernel.setResolved();

    const FusedCellTerm parent_term{
        .test_space = &space,
        .trial_space = &space,
        .kernel = &monolithic_kernel,
        .row_dof_map = &dof_map,
        .col_dof_map = &dof_map,
        .row_dof_offset = 0,
        .col_dof_offset = 0,
        .matrix_view = &output,
        .vector_view = &output,
        .assemble_matrix = true,
        .assemble_vector = true,
    };

    return assembler.assembleCellsFused(
        mesh, std::span<const FusedCellTerm>(&parent_term, 1));
}

// Forward declaration for mock element
class MockElement;

/**
 * @brief Mock function space for testing
 */
class MockFunctionSpace : public spaces::FunctionSpace {
public:
    MockFunctionSpace();
    ~MockFunctionSpace() override = default;

    // Pure virtual method implementations from FunctionSpace
    [[nodiscard]] spaces::SpaceType space_type() const noexcept override {
        return spaces::SpaceType::H1;
    }

    [[nodiscard]] FieldType field_type() const noexcept override {
        return FieldType::Scalar;
    }

    [[nodiscard]] Continuity continuity() const noexcept override {
        return Continuity::C0;
    }

    [[nodiscard]] int value_dimension() const noexcept override {
        return 1;
    }

    [[nodiscard]] int topological_dimension() const noexcept override {
        return 3;
    }

    [[nodiscard]] int polynomial_order() const noexcept override {
        return 1;
    }

    [[nodiscard]] ElementType element_type() const noexcept override {
        return ElementType::Tetra4;
    }

    [[nodiscard]] const elements::Element& element() const noexcept override;

    [[nodiscard]] std::shared_ptr<const elements::Element> element_ptr() const noexcept override;

    const elements::Element& getElement(ElementType type, GlobalIndex /*cell_id*/) const noexcept override;

private:
    std::shared_ptr<MockElement> mock_element_;
};

// Inner mock basis class
class MockBasis : public basis::BasisFunction {
public:
    [[nodiscard]] BasisType basis_type() const noexcept override {
        return BasisType::Lagrange;
    }

    [[nodiscard]] ElementType element_type() const noexcept override {
        return ElementType::Tetra4;
    }

    [[nodiscard]] int dimension() const noexcept override { return 3; }
    [[nodiscard]] int order() const noexcept override { return 1; }
    [[nodiscard]] std::size_t size() const noexcept override { return 4; }

    void evaluate_values(const math::Vector<Real, 3>& xi,
                        std::vector<Real>& values) const override {
        // Linear Lagrange basis on reference tetrahedron
        // phi_0 = 1 - xi - eta - zeta
        // phi_1 = xi
        // phi_2 = eta
        // phi_3 = zeta
        values.resize(4);
        values[0] = 1.0 - xi[0] - xi[1] - xi[2];
        values[1] = xi[0];
        values[2] = xi[1];
        values[3] = xi[2];
    }

    void evaluate_gradients(const math::Vector<Real, 3>& /*xi*/,
                           std::vector<basis::Gradient>& gradients) const override {
        // Constant gradients for linear basis
        gradients.resize(4);
        gradients[0] = {-1.0, -1.0, -1.0};
        gradients[1] = { 1.0,  0.0,  0.0};
        gradients[2] = { 0.0,  1.0,  0.0};
        gradients[3] = { 0.0,  0.0,  1.0};
    }
};

// Inner mock element class
class MockElement : public elements::Element {
public:
    explicit MockElement(ElementType type = ElementType::Tetra4) : type_(type) {
        // Create a simple Lagrange basis for Tetra4
        basis_ = std::make_shared<MockBasis>();
        // Note: In tests, quadrature may not be fully used
        // quad_ = quadrature::QuadratureFactory::create(type, 2);
    }

    [[nodiscard]] elements::ElementInfo info() const noexcept override {
        return {type_, FieldType::Scalar, Continuity::C0, 1};
    }

    [[nodiscard]] int dimension() const noexcept override { return 3; }
    [[nodiscard]] std::size_t num_dofs() const noexcept override { return 4; }
    [[nodiscard]] std::size_t num_nodes() const noexcept override { return 4; }

    [[nodiscard]] const basis::BasisFunction& basis() const noexcept override {
        return *basis_;
    }

    [[nodiscard]] std::shared_ptr<const basis::BasisFunction> basis_ptr() const noexcept override {
        return basis_;
    }

    [[nodiscard]] std::shared_ptr<const quadrature::QuadratureRule> quadrature() const noexcept override {
        return quad_;
    }

private:
    ElementType type_;
    std::shared_ptr<basis::BasisFunction> basis_;
    std::shared_ptr<const quadrature::QuadratureRule> quad_;
};

// MockFunctionSpace implementation
MockFunctionSpace::MockFunctionSpace()
    : spaces::FunctionSpace(), mock_element_(std::make_shared<MockElement>()) {}

const elements::Element& MockFunctionSpace::element() const noexcept {
    return *mock_element_;
}

std::shared_ptr<const elements::Element> MockFunctionSpace::element_ptr() const noexcept {
    return mock_element_;
}

const elements::Element& MockFunctionSpace::getElement(ElementType /*type*/, GlobalIndex /*cell_id*/) const noexcept {
    return *mock_element_;
}

// ============================================================================
// StandardAssembler Tests
// ============================================================================

class StandardAssemblerTest : public ::testing::Test {
protected:
    void SetUp() override {
        mesh_ = std::make_unique<MockMeshAccess>();
        dof_map_ = createTestDofMap();
        space_ = std::make_unique<MockFunctionSpace>();
        system_ = std::make_unique<TestDenseSystemView>(5);

        assembler_ = std::make_unique<StandardAssembler>();
        assembler_->setDofMap(dof_map_);
    }

    std::unique_ptr<MockMeshAccess> mesh_;
    dofs::DofMap dof_map_;
    std::unique_ptr<MockFunctionSpace> space_;
    std::unique_ptr<TestDenseSystemView> system_;
    std::unique_ptr<StandardAssembler> assembler_;
};

// ============================================================================
// Face Assembly Coverage Tests
// ============================================================================

/**
 * @brief Minimal single-cell tetra mesh exposing one boundary face.
 *
 * The boundary face is reported as local_face_id on cell 0.
 */
class SingleTetraBoundaryMeshAccess : public IMeshAccess {
public:
    explicit SingleTetraBoundaryMeshAccess(LocalIndex local_face_id = 0)
        : local_face_id_(local_face_id)
    {
        // Reference tetra vertices: (0,0,0), (1,0,0), (0,1,0), (0,0,1)
        nodes_ = {
            {0.0, 0.0, 0.0},  // 0
            {1.0, 0.0, 0.0},  // 1
            {0.0, 1.0, 0.0},  // 2
            {0.0, 0.0, 1.0}   // 3
        };
        cell_ = {0, 1, 2, 3};
    }

    [[nodiscard]] GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 1; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return true; }

    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override {
        return ElementType::Tetra4;
    }

    void getCellNodes(GlobalIndex /*cell_id*/, std::vector<GlobalIndex>& nodes) const override {
        nodes.assign(cell_.begin(), cell_.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override {
        return nodes_[static_cast<std::size_t>(node_id)];
    }

    void getCellCoordinates(GlobalIndex /*cell_id*/,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        coords.resize(cell_.size());
        for (std::size_t i = 0; i < cell_.size(); ++i) {
            coords[i] = nodes_[static_cast<std::size_t>(cell_[i])];
        }
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex /*face_id*/,
                                               GlobalIndex /*cell_id*/) const override
    {
        return local_face_id_;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override {
        return 1;
    }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex /*face_id*/) const override
    {
        return {-1, -1};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override {
        callback(0);
    }

    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override {
        callback(0);
    }

    void forEachBoundaryFace(int marker,
                             std::function<void(GlobalIndex, GlobalIndex)> callback) const override
    {
        if (marker == 1) {
            callback(0, 0);
        }
    }

    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

private:
    LocalIndex local_face_id_{0};
    std::vector<std::array<Real, 3>> nodes_;
    std::array<GlobalIndex, 4> cell_{};
};

class MovingTetraBoundaryMeshAccess : public IMeshAccess {
public:
    MovingTetraBoundaryMeshAccess()
    {
        reference_nodes_ = {
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{1.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 1.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 1.0}
        };
        current_nodes_ = {
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{2.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 3.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 1.0}
        };
        cell_ = {0, 1, 2, 3};
    }

    [[nodiscard]] GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 1; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return true; }
    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override { return ElementType::Tetra4; }

    void getCellNodes(GlobalIndex /*cell_id*/, std::vector<GlobalIndex>& nodes) const override
    {
        nodes.assign(cell_.begin(), cell_.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return current_nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex /*cell_id*/,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        coords = current_nodes_;
    }

    [[nodiscard]] bool supportsCoordinateFrame(CoordinateFrame frame) const override
    {
        return frame == CoordinateFrame::Active ||
               frame == CoordinateFrame::Reference ||
               frame == CoordinateFrame::Current;
    }

    void getCellCoordinates(GlobalIndex /*cell_id*/,
                            CoordinateFrame frame,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        coords = (frame == CoordinateFrame::Reference) ? reference_nodes_ : current_nodes_;
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex /*face_id*/,
                                               GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override { return 1; }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex /*face_id*/) const override
    {
        return {-1, -1};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }

    void forEachBoundaryFace(int marker,
                             std::function<void(GlobalIndex, GlobalIndex)> callback) const override
    {
        if (marker == 1) {
            callback(0, 0);
        }
    }

    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override {}

private:
    std::vector<std::array<Real, 3>> reference_nodes_{};
    std::vector<std::array<Real, 3>> current_nodes_{};
    std::array<GlobalIndex, 4> cell_{};
};

/**
 * @brief Two stacked Hex8 cells sharing one interior face at z=1.
 *
 * Cell 0: z in [-1,1], interior face is local face 1 (z=+1).
 * Cell 1: z in [1,3], interior face is local face 0 (z=-1).
 */
class TwoHexStackedMeshAccess : public IMeshAccess {
public:
    TwoHexStackedMeshAccess()
    {
        // Cell 0 nodes (Hex8 node ordering)
        // Bottom z=-1
        nodes_.push_back({-1.0, -1.0, -1.0});  // 0
        nodes_.push_back({ 1.0, -1.0, -1.0});  // 1
        nodes_.push_back({ 1.0,  1.0, -1.0});  // 2
        nodes_.push_back({-1.0,  1.0, -1.0});  // 3
        // Top z=+1
        nodes_.push_back({-1.0, -1.0,  1.0});  // 4  (shared)
        nodes_.push_back({ 1.0, -1.0,  1.0});  // 5  (shared)
        nodes_.push_back({ 1.0,  1.0,  1.0});  // 6  (shared)
        nodes_.push_back({-1.0,  1.0,  1.0});  // 7  (shared)

        // Cell 1 top nodes (z=+3)
        nodes_.push_back({-1.0, -1.0,  3.0});  // 8
        nodes_.push_back({ 1.0, -1.0,  3.0});  // 9
        nodes_.push_back({ 1.0,  1.0,  3.0});  // 10
        nodes_.push_back({-1.0,  1.0,  3.0});  // 11

        cells_.push_back({0, 1, 2, 3, 4, 5, 6, 7});        // Cell 0
        cells_.push_back({4, 5, 6, 7, 8, 9, 10, 11});      // Cell 1
    }

    [[nodiscard]] GlobalIndex numCells() const override { return 2; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 2; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 1; }
    [[nodiscard]] int dimension() const override { return 3; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return true; }

    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override {
        return ElementType::Hex8;
    }

    void getCellNodes(GlobalIndex cell_id, std::vector<GlobalIndex>& nodes) const override {
        const auto& cell = cells_[static_cast<std::size_t>(cell_id)];
        nodes.assign(cell.begin(), cell.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override {
        return nodes_[static_cast<std::size_t>(node_id)];
    }

    void getCellCoordinates(GlobalIndex cell_id,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        const auto& cell = cells_[static_cast<std::size_t>(cell_id)];
        coords.resize(cell.size());
        for (std::size_t i = 0; i < cell.size(); ++i) {
            coords[i] = nodes_[static_cast<std::size_t>(cell[i])];
        }
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex face_id,
                                               GlobalIndex cell_id) const override
    {
        if (face_id != 0) {
            return 0;
        }
        return (cell_id == 0) ? 1 : 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override {
        return 0;
    }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex /*face_id*/) const override
    {
        return {0, 1};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override {
        callback(0);
        callback(1);
    }

    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override {
        forEachCell(std::move(callback));
    }

    void forEachBoundaryFace(int /*marker*/,
                             std::function<void(GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> callback) const override
    {
        callback(0, 0, 1);
    }

private:
    std::vector<std::array<Real, 3>> nodes_;
    std::vector<std::array<GlobalIndex, 8>> cells_;
};

class HexFunctionSpace : public spaces::FunctionSpace {
public:
    HexFunctionSpace()
        : element_(std::make_shared<elements::LagrangeElement>(ElementType::Hex8, 1))
    {
    }

    [[nodiscard]] spaces::SpaceType space_type() const noexcept override {
        return spaces::SpaceType::H1;
    }
    [[nodiscard]] FieldType field_type() const noexcept override { return FieldType::Scalar; }
    [[nodiscard]] Continuity continuity() const noexcept override { return Continuity::C0; }
    [[nodiscard]] int value_dimension() const noexcept override { return 1; }
    [[nodiscard]] int topological_dimension() const noexcept override { return 3; }
    [[nodiscard]] int polynomial_order() const noexcept override { return 1; }
    [[nodiscard]] ElementType element_type() const noexcept override { return ElementType::Hex8; }

    [[nodiscard]] const elements::Element& element() const noexcept override { return *element_; }
    [[nodiscard]] std::shared_ptr<const elements::Element> element_ptr() const noexcept override {
        return element_;
    }

private:
    std::shared_ptr<elements::Element> element_;
};

/**
 * @brief Boundary face kernel that records face quadrature diagnostics into the local vector.
 *
 * local_vector[0] = sum_q integrationWeight(q)   (face measure in physical space)
 * local_vector[1] = max_q |quadraturePoint(q).z - expected_z|
 * local_vector[2] = avg_q normal(q).z
 */
class BoundaryFaceDiagnosticsKernel : public AssemblyKernel {
public:
    [[nodiscard]] RequiredData getRequiredData() const override {
        return RequiredData::QuadraturePoints | RequiredData::IntegrationWeights |
               RequiredData::Normals;
    }

    void computeCell(const AssemblyContext& /*ctx*/, KernelOutput& /*output*/) override {
        // Not used in these tests
    }

    [[nodiscard]] bool hasBoundaryFace() const noexcept override { return true; }

    void computeBoundaryFace(const AssemblyContext& ctx,
                             int /*boundary_marker*/,
                             KernelOutput& output) override
    {
        const auto n = ctx.numTestDofs();
        output.local_vector.assign(static_cast<std::size_t>(n), 0.0);
        output.has_vector = true;
        output.has_matrix = false;
        output.n_test_dofs = n;
        output.n_trial_dofs = n;

        const LocalIndex n_qpts = ctx.numQuadraturePoints();
        if (n_qpts == 0) {
            output.local_vector[0] = -1.0;  // Sentinel for missing quadrature
            return;
        }

        Real sum_w = 0.0;
        Real max_abs_dev = 0.0;
        Real avg_nz = 0.0;

        for (LocalIndex q = 0; q < n_qpts; ++q) {
            sum_w += ctx.integrationWeight(q);
            const auto xi = ctx.quadraturePoint(q);
            max_abs_dev = std::max(max_abs_dev, std::abs(xi[2] - Real(0)));
            const auto nrm = ctx.normal(q);
            avg_nz += nrm[2];
        }

        avg_nz /= static_cast<Real>(n_qpts);

        output.local_vector[0] = sum_w;
        if (n > 1) output.local_vector[1] = max_abs_dev;
        if (n > 2) output.local_vector[2] = avg_nz;
    }
};

// Samples a non-primary scalar field on boundary faces and compares it with
// the affine function whose P1 interpolant the field holds.
class BoundaryFaceFieldSamplingKernel final : public AssemblyKernel {
public:
    explicit BoundaryFaceFieldSamplingKernel(FieldId field) : field_(field) {}

    [[nodiscard]] RequiredData getRequiredData() const override {
        return RequiredData::PhysicalPoints | RequiredData::IntegrationWeights;
    }

    [[nodiscard]] std::vector<FieldRequirement> fieldRequirements() const override {
        return {FieldRequirement{field_, RequiredData::SolutionValues}};
    }

    void computeCell(const AssemblyContext& /*ctx*/, KernelOutput& /*output*/) override {}

    [[nodiscard]] bool hasBoundaryFace() const noexcept override { return true; }

    void computeBoundaryFace(const AssemblyContext& ctx,
                             int /*boundary_marker*/,
                             KernelOutput& output) override
    {
        const auto n = ctx.numTestDofs();
        output.local_vector.assign(static_cast<std::size_t>(n), 0.0);
        output.has_vector = true;
        output.has_matrix = false;
        output.n_test_dofs = n;
        output.n_trial_dofs = n;
        for (LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
            const auto x = ctx.physicalPoint(q);
            const Real expected = x[0] + Real{2.0} * x[1] + Real{3.0} * x[2];
            const Real value = ctx.fieldValue(field_, q);
            max_error = std::max(max_error, std::abs(value - expected));
            ++samples;
            output.local_vector[0] += ctx.integrationWeight(q) * value;
        }
    }

    FieldId field_{INVALID_FIELD_ID};
    Real max_error{0.0};
    int samples{0};
};

class CutInterfaceDiagnosticsKernel : public AssemblyKernel {
public:
    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::QuadraturePoints |
               RequiredData::IntegrationWeights |
               RequiredData::Normals;
    }

    void computeCell(const AssemblyContext& /*ctx*/, KernelOutput& /*output*/) override {}

    [[nodiscard]] bool hasInterfaceFace() const noexcept override { return true; }

    void computeInterfaceFace(const AssemblyContext& ctx_minus,
                              const AssemblyContext& /*ctx_plus*/,
                              int /*interface_marker*/,
                              KernelOutput& output_minus,
                              KernelOutput& output_plus,
                              KernelOutput& coupling_mp,
                              KernelOutput& coupling_pm) override
    {
        const auto n = ctx_minus.numTestDofs();
        output_minus.reserve(n, ctx_minus.numTrialDofs(), /*need_matrix=*/false, /*need_vector=*/true);
        output_plus.reserve(n, ctx_minus.numTrialDofs(), /*need_matrix=*/false, /*need_vector=*/false);
        coupling_mp.reserve(n, ctx_minus.numTrialDofs(), /*need_matrix=*/false, /*need_vector=*/false);
        coupling_pm.reserve(n, ctx_minus.numTrialDofs(), /*need_matrix=*/false, /*need_vector=*/false);

        Real sum_w = 0.0;
        Real max_plane_residual = 0.0;
        std::array<Real, 3> avg_normal{{0.0, 0.0, 0.0}};
        const auto n_qpts = ctx_minus.numQuadraturePoints();
        for (LocalIndex q = 0; q < n_qpts; ++q) {
            sum_w += ctx_minus.integrationWeight(q);
            const auto xi = ctx_minus.quadraturePoint(q);
            max_plane_residual =
                std::max(max_plane_residual, std::abs(xi[0] + xi[1] + xi[2] - Real{0.5}));
            const auto normal = ctx_minus.normal(q);
            avg_normal[0] += normal[0];
            avg_normal[1] += normal[1];
            avg_normal[2] += normal[2];
        }
        if (n_qpts > 0) {
            avg_normal[0] /= static_cast<Real>(n_qpts);
            avg_normal[1] /= static_cast<Real>(n_qpts);
            avg_normal[2] /= static_cast<Real>(n_qpts);
        }

        output_minus.local_vector[0] = sum_w;
        if (n > 1) output_minus.local_vector[1] = max_plane_residual;
        if (n > 2) output_minus.local_vector[2] = avg_normal[0];
        if (n > 3) output_minus.local_vector[3] = avg_normal[1];
    }
};

class CutInterfaceMeasureKernel final : public AssemblyKernel {
public:
    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::IntegrationWeights;
    }

    void computeCell(const AssemblyContext&, KernelOutput&) override {}

    [[nodiscard]] bool hasInterfaceFace() const noexcept override { return true; }

    void computeInterfaceFace(const AssemblyContext& ctx_minus,
                              const AssemblyContext&,
                              int,
                              KernelOutput& output_minus,
                              KernelOutput& output_plus,
                              KernelOutput& coupling_mp,
                              KernelOutput& coupling_pm) override
    {
        const auto n_test = ctx_minus.numTestDofs();
        const auto n_trial = ctx_minus.numTrialDofs();
        output_minus.reserve(n_test, n_trial, false, true);
        output_plus.reserve(n_test, n_trial, false, false);
        coupling_mp.reserve(n_test, n_trial, false, false);
        coupling_pm.reserve(n_test, n_trial, false, false);
        for (LocalIndex q = 0; q < ctx_minus.numQuadraturePoints(); ++q) {
            output_minus.vectorEntry(0) += ctx_minus.integrationWeight(q);
        }
    }
};

class CutInterfaceEntityMeasuresKernel final : public AssemblyKernel {
public:
    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::EntityMeasures;
    }

    void computeCell(const AssemblyContext&, KernelOutput&) override {}

    [[nodiscard]] bool hasInterfaceFace() const noexcept override { return true; }

    void computeInterfaceFace(const AssemblyContext& ctx_minus,
                              const AssemblyContext&,
                              int,
                              KernelOutput& output_minus,
                              KernelOutput& output_plus,
                              KernelOutput& coupling_mp,
                              KernelOutput& coupling_pm) override
    {
        const auto n_test = ctx_minus.numTestDofs();
        const auto n_trial = ctx_minus.numTrialDofs();
        output_minus.reserve(n_test, n_trial, false, true);
        output_plus.reserve(n_test, n_trial, false, false);
        coupling_mp.reserve(n_test, n_trial, false, false);
        coupling_pm.reserve(n_test, n_trial, false, false);

        output_minus.vectorEntry(0) = ctx_minus.cellDiameter();
        output_minus.vectorEntry(1) = ctx_minus.cellVolume();
        output_minus.vectorEntry(2) = ctx_minus.facetArea();
        output_minus.vectorEntry(3) =
            Real{2.0} * ctx_minus.cellVolume() /
            ctx_minus.facetArea();
    }
};

class CutInterfaceBasisLoadKernel : public AssemblyKernel {
public:
    explicit CutInterfaceBasisLoadKernel(Real load) : load_(load) {}

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::BasisValues | RequiredData::IntegrationWeights;
    }

    void computeCell(const AssemblyContext& /*ctx*/, KernelOutput& /*output*/) override {}

    [[nodiscard]] bool hasInterfaceFace() const noexcept override { return true; }

    void computeInterfaceFace(const AssemblyContext& ctx_minus,
                              const AssemblyContext& /*ctx_plus*/,
                              int /*interface_marker*/,
                              KernelOutput& output_minus,
                              KernelOutput& output_plus,
                              KernelOutput& coupling_mp,
                              KernelOutput& coupling_pm) override
    {
        const auto n_test = ctx_minus.numTestDofs();
        const auto n_trial = ctx_minus.numTrialDofs();
        output_minus.reserve(n_test, n_trial, /*need_matrix=*/false, /*need_vector=*/true);
        output_plus.reserve(n_test, n_trial, /*need_matrix=*/false, /*need_vector=*/false);
        coupling_mp.reserve(n_test, n_trial, /*need_matrix=*/false, /*need_vector=*/false);
        coupling_pm.reserve(n_test, n_trial, /*need_matrix=*/false, /*need_vector=*/false);

        for (LocalIndex q = 0; q < ctx_minus.numQuadraturePoints(); ++q) {
            const Real w = ctx_minus.integrationWeight(q);
            for (LocalIndex i = 0; i < n_test; ++i) {
                output_minus.vectorEntry(i) += load_ * w * ctx_minus.basisValue(i, q);
            }
        }
    }

private:
    Real load_{0.0};
};

class CutInterfaceMaterialStateCounterKernel : public AssemblyKernel {
public:
    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::MaterialState;
    }

    [[nodiscard]] MaterialStateSpec materialStateSpec() const noexcept override
    {
        return MaterialStateSpec{sizeof(int), alignof(int)};
    }

    void computeCell(const AssemblyContext& /*ctx*/, KernelOutput& /*output*/) override {}

    [[nodiscard]] bool hasInterfaceFace() const noexcept override { return true; }

    void computeInterfaceFace(const AssemblyContext& ctx_minus,
                              const AssemblyContext& /*ctx_plus*/,
                              int /*interface_marker*/,
                              KernelOutput& output_minus,
                              KernelOutput& output_plus,
                              KernelOutput& coupling_mp,
                              KernelOutput& coupling_pm) override
    {
        output_minus.reserve(ctx_minus.numTestDofs(),
                             ctx_minus.numTrialDofs(),
                             /*need_matrix=*/false,
                             /*need_vector=*/false);
        output_plus.reserve(ctx_minus.numTestDofs(),
                            ctx_minus.numTrialDofs(),
                            /*need_matrix=*/false,
                            /*need_vector=*/false);
        coupling_mp.reserve(ctx_minus.numTestDofs(),
                            ctx_minus.numTrialDofs(),
                            /*need_matrix=*/false,
                            /*need_vector=*/false);
        coupling_pm.reserve(ctx_minus.numTestDofs(),
                            ctx_minus.numTrialDofs(),
                            /*need_matrix=*/false,
                            /*need_vector=*/false);

        last_values.clear();
        last_values.reserve(static_cast<std::size_t>(ctx_minus.numQuadraturePoints()));
        for (LocalIndex q = 0; q < ctx_minus.numQuadraturePoints(); ++q) {
            auto state = ctx_minus.materialStateWork(q);
            auto* counter = reinterpret_cast<int*>(state.data());
            *counter += 1;
            last_values.push_back(*counter);
        }
    }

    mutable std::vector<int> last_values{};
};

class TwoSidedGeneratedInterfaceDispatchKernel final : public AssemblyKernel {
public:
    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::IntegrationWeights;
    }

    void computeCell(const AssemblyContext& /*ctx*/, KernelOutput& /*output*/) override {}

    [[nodiscard]] bool hasInterfaceFace() const noexcept override { return true; }
    [[nodiscard]] bool requiresTwoSidedInterfaceFace() const noexcept override { return true; }

    void computeInterfaceFace(const AssemblyContext& ctx_minus,
                              const AssemblyContext& ctx_plus,
                              int interface_marker,
                              KernelOutput& output_minus,
                              KernelOutput& output_plus,
                              KernelOutput& coupling_mp,
                              KernelOutput& coupling_pm) override
    {
        ++calls;
        observed_marker = interface_marker;
        minus_cell = ctx_minus.cellId();
        plus_cell = ctx_plus.cellId();
        minus_qpts = ctx_minus.numQuadraturePoints();
        plus_qpts = ctx_plus.numQuadraturePoints();
        minus_measure = Real{0.0};
        plus_measure = Real{0.0};
        for (LocalIndex q = 0; q < minus_qpts; ++q) {
            minus_measure += ctx_minus.integrationWeight(q);
        }
        for (LocalIndex q = 0; q < plus_qpts; ++q) {
            plus_measure += ctx_plus.integrationWeight(q);
        }

        const auto n_test_minus = ctx_minus.numTestDofs();
        const auto n_trial_minus = ctx_minus.numTrialDofs();
        const auto n_test_plus = ctx_plus.numTestDofs();
        const auto n_trial_plus = ctx_plus.numTrialDofs();
        output_minus.reserve(n_test_minus, n_trial_minus, /*need_matrix=*/true, /*need_vector=*/true);
        output_plus.reserve(n_test_plus, n_trial_plus, /*need_matrix=*/true, /*need_vector=*/true);
        coupling_mp.reserve(n_test_minus, n_trial_plus, /*need_matrix=*/true, /*need_vector=*/false);
        coupling_pm.reserve(n_test_plus, n_trial_minus, /*need_matrix=*/true, /*need_vector=*/false);
        output_minus.clear();
        output_plus.clear();
        coupling_mp.clear();
        coupling_pm.clear();

        output_minus.vectorEntry(0) += Real{1.0};
        output_plus.vectorEntry(1) += Real{2.0};
        output_minus.matrixEntry(0, 0) += Real{10.0};
        output_plus.matrixEntry(1, 1) += Real{20.0};
        coupling_mp.matrixEntry(2, 3) += Real{30.0};
        coupling_pm.matrixEntry(3, 2) += Real{40.0};
    }

    int calls{0};
    int observed_marker{-1};
    GlobalIndex minus_cell{-1};
    GlobalIndex plus_cell{-1};
    LocalIndex minus_qpts{0};
    LocalIndex plus_qpts{0};
    Real minus_measure{0.0};
    Real plus_measure{0.0};
};

class SideSpecificGeneratedInterfaceFieldKernel final : public AssemblyKernel {
public:
    SideSpecificGeneratedInterfaceFieldKernel(FieldId minus_field, FieldId plus_field)
        : minus_field_(minus_field), plus_field_(plus_field)
    {
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::IntegrationWeights;
    }

    [[nodiscard]] std::vector<FieldRequirement> fieldRequirements() const override
    {
        return {
            FieldRequirement{
                minus_field_,
                RequiredData::SolutionValues,
                FieldEvaluationSide::Minus},
            FieldRequirement{
                plus_field_,
                RequiredData::SolutionValues,
                FieldEvaluationSide::Plus},
        };
    }

    void computeCell(const AssemblyContext& /*ctx*/, KernelOutput& /*output*/) override {}

    [[nodiscard]] bool hasInterfaceFace() const noexcept override { return true; }
    [[nodiscard]] bool requiresTwoSidedInterfaceFace() const noexcept override { return true; }

    void computeInterfaceFace(const AssemblyContext& ctx_minus,
                              const AssemblyContext& ctx_plus,
                              int interface_marker,
                              KernelOutput& output_minus,
                              KernelOutput& output_plus,
                              KernelOutput& coupling_mp,
                              KernelOutput& coupling_pm) override
    {
        ++calls;
        observed_marker = interface_marker;
        minus_has_minus = ctx_minus.hasFieldSolutionData(minus_field_);
        minus_has_plus = ctx_minus.hasFieldSolutionData(plus_field_);
        plus_has_minus = ctx_plus.hasFieldSolutionData(minus_field_);
        plus_has_plus = ctx_plus.hasFieldSolutionData(plus_field_);
        minus_value_sum = Real{0.0};
        plus_value_sum = Real{0.0};
        minus_measure = Real{0.0};
        plus_measure = Real{0.0};
        for (LocalIndex q = 0; q < ctx_minus.numQuadraturePoints(); ++q) {
            const auto w = ctx_minus.integrationWeight(q);
            minus_measure += w;
            minus_value_sum += w * ctx_minus.fieldValue(minus_field_, q);
        }
        for (LocalIndex q = 0; q < ctx_plus.numQuadraturePoints(); ++q) {
            const auto w = ctx_plus.integrationWeight(q);
            plus_measure += w;
            plus_value_sum += w * ctx_plus.fieldValue(plus_field_, q);
        }

        output_minus.reserve(ctx_minus.numTestDofs(),
                             ctx_minus.numTrialDofs(),
                             /*need_matrix=*/false,
                             /*need_vector=*/true);
        output_plus.reserve(ctx_plus.numTestDofs(),
                            ctx_plus.numTrialDofs(),
                            /*need_matrix=*/false,
                            /*need_vector=*/true);
        coupling_mp.reserve(ctx_minus.numTestDofs(),
                            ctx_plus.numTrialDofs(),
                            /*need_matrix=*/false,
                            /*need_vector=*/false);
        coupling_pm.reserve(ctx_plus.numTestDofs(),
                            ctx_minus.numTrialDofs(),
                            /*need_matrix=*/false,
                            /*need_vector=*/false);
        output_minus.clear();
        output_plus.clear();
        coupling_mp.clear();
        coupling_pm.clear();
        output_minus.vectorEntry(0) += minus_value_sum;
        output_plus.vectorEntry(1) += plus_value_sum;
    }

    FieldId minus_field_{INVALID_FIELD_ID};
    FieldId plus_field_{INVALID_FIELD_ID};
    int calls{0};
    int observed_marker{-1};
    bool minus_has_minus{false};
    bool minus_has_plus{false};
    bool plus_has_minus{false};
    bool plus_has_plus{false};
    Real minus_measure{0.0};
    Real plus_measure{0.0};
    Real minus_value_sum{0.0};
    Real plus_value_sum{0.0};
};

/**
 * @brief Boundary face kernel that records only the physical face measure.
 *
 * local_vector[0] = sum_q integrationWeight(q)
 */
class BoundaryFaceMeasureKernel : public AssemblyKernel {
public:
    [[nodiscard]] RequiredData getRequiredData() const override {
        return RequiredData::IntegrationWeights;
    }

    void computeCell(const AssemblyContext& /*ctx*/, KernelOutput& /*output*/) override {}

    [[nodiscard]] bool hasBoundaryFace() const noexcept override { return true; }

    void computeBoundaryFace(const AssemblyContext& ctx,
                             int /*boundary_marker*/,
                             KernelOutput& output) override
    {
        const auto n = ctx.numTestDofs();
        output.local_vector.assign(static_cast<std::size_t>(n), 0.0);
        output.has_vector = true;
        output.has_matrix = false;
        output.n_test_dofs = n;
        output.n_trial_dofs = n;

        Real sum_w = 0.0;
        const LocalIndex n_qpts = ctx.numQuadraturePoints();
        for (LocalIndex q = 0; q < n_qpts; ++q) {
            sum_w += ctx.integrationWeight(q);
        }

        if (n > 0) {
            output.local_vector[0] = sum_w;
        }
    }
};

class MovingBoundaryFaceFrameProbeKernel : public AssemblyKernel {
public:
    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::IntegrationWeights |
               RequiredData::ReferencePhysicalPoints |
               RequiredData::CurrentPhysicalPoints |
               RequiredData::ReferenceMeasures |
               RequiredData::CurrentMeasures |
               RequiredData::ReferenceNormals |
               RequiredData::CurrentNormals |
               RequiredData::SurfaceJacobians |
               RequiredData::ConfigurationTransforms;
    }

    void computeCell(const AssemblyContext& /*ctx*/, KernelOutput& /*output*/) override {}

    [[nodiscard]] bool hasBoundaryFace() const noexcept override { return true; }

    void computeBoundaryFace(const AssemblyContext& ctx,
                             int /*boundary_marker*/,
                             KernelOutput& output) override
    {
        const auto n = ctx.numTestDofs();
        output.local_vector.assign(static_cast<std::size_t>(n), 0.0);
        output.has_vector = true;
        output.has_matrix = false;
        output.n_test_dofs = n;
        output.n_trial_dofs = n;

        active_area = 0.0;
        reference_area = 0.0;
        current_area = 0.0;
        max_coordinate_error = 0.0;
        max_normal_delta = 0.0;
        first_F00 = 0.0;
        first_surface_tangent_x = 0.0;

        for (LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
            const Real w = ctx.quadratureWeight(q);
            active_area += ctx.integrationWeight(q);
            reference_area += w * ctx.referenceMeasure(q);
            current_area += w * ctx.currentMeasure(q);

            const auto X = ctx.referencePhysicalPoint(q);
            const auto x = ctx.currentPhysicalPoint(q);
            max_coordinate_error = std::max({
                max_coordinate_error,
                std::abs(x[0] - Real(2) * X[0]),
                std::abs(x[1] - Real(3) * X[1]),
                std::abs(x[2] - X[2])
            });

            const auto N = ctx.referenceNormal(q);
            const auto n_cur = ctx.currentNormal(q);
            max_normal_delta = std::max({
                max_normal_delta,
                std::abs(n_cur[0] - N[0]),
                std::abs(n_cur[1] - N[1]),
                std::abs(n_cur[2] - N[2])
            });

            if (q == 0) {
                const auto F = ctx.configurationTransform(q);
                const auto Js = ctx.surfaceJacobian(q);
                first_F00 = F[0][0];
                first_surface_tangent_x = Js[0][0];
            }
        }

        if (n > 0) {
            output.local_vector[0] = active_area;
        }
    }

    Real active_area{0.0};
    Real reference_area{0.0};
    Real current_area{0.0};
    Real max_coordinate_error{0.0};
    Real max_normal_delta{0.0};
    Real first_F00{0.0};
    Real first_surface_tangent_x{0.0};
};

class InteriorFaceDiagnosticsKernel : public AssemblyKernel {
public:
    [[nodiscard]] RequiredData getRequiredData() const override {
        return RequiredData::IntegrationWeights | RequiredData::PhysicalPoints |
               RequiredData::Normals;
    }

    void computeCell(const AssemblyContext& /*ctx*/, KernelOutput& /*output*/) override {
        // Not used in these tests
    }

    [[nodiscard]] bool hasInteriorFace() const noexcept override { return true; }

    void computeInteriorFace(
        const AssemblyContext& ctx_minus,
        const AssemblyContext& ctx_plus,
        KernelOutput& output_minus,
        KernelOutput& output_plus,
        KernelOutput& coupling_minus_plus,
        KernelOutput& coupling_plus_minus) override
    {
        const LocalIndex n_minus = ctx_minus.numTestDofs();
        const LocalIndex n_plus = ctx_plus.numTestDofs();

        output_minus.local_vector.assign(static_cast<std::size_t>(n_minus), 0.0);
        output_plus.local_vector.assign(static_cast<std::size_t>(n_plus), 0.0);
        output_minus.has_vector = true;
        output_plus.has_vector = true;
        output_minus.has_matrix = false;
        output_plus.has_matrix = false;

        coupling_minus_plus.local_matrix.clear();
        coupling_plus_minus.local_matrix.clear();
        coupling_minus_plus.has_matrix = false;
        coupling_plus_minus.has_matrix = false;
        coupling_minus_plus.has_vector = false;
        coupling_plus_minus.has_vector = false;

        const LocalIndex n_qpts = ctx_minus.numQuadraturePoints();
        if (n_qpts == 0 || ctx_plus.numQuadraturePoints() == 0) {
            output_minus.local_vector[0] = -1.0;
            output_plus.local_vector[0] = -1.0;
            return;
        }

        Real sum_w_minus = 0.0;
        Real sum_w_plus = 0.0;
        Real avg_dot = 0.0;
        Real max_phys_dev = 0.0;

        for (LocalIndex q = 0; q < n_qpts; ++q) {
            sum_w_minus += ctx_minus.integrationWeight(q);
            sum_w_plus += ctx_plus.integrationWeight(q);

            const auto n0 = ctx_minus.normal(q);
            const auto n1 = ctx_plus.normal(q);
            avg_dot += n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2];

            const auto x0 = ctx_minus.physicalPoint(q);
            const auto x1 = ctx_plus.physicalPoint(q);
            max_phys_dev = std::max({
                max_phys_dev,
                std::abs(x0[0] - x1[0]),
                std::abs(x0[1] - x1[1]),
                std::abs(x0[2] - x1[2])
            });
        }

        avg_dot /= static_cast<Real>(n_qpts);

        // Pack diagnostics into the first few local DOFs
        output_minus.local_vector[0] = sum_w_minus;
        if (n_minus > 1) output_minus.local_vector[1] = sum_w_plus;
        if (n_minus > 2) output_minus.local_vector[2] = avg_dot;
        if (n_minus > 3) output_minus.local_vector[3] = max_phys_dev;

        output_plus.local_vector[0] = sum_w_plus;
        if (n_plus > 1) output_plus.local_vector[1] = sum_w_minus;
        if (n_plus > 2) output_plus.local_vector[2] = avg_dot;
        if (n_plus > 3) output_plus.local_vector[3] = max_phys_dev;
    }
};

/**
 * @brief Minimal single-cell Triangle3 mesh exposing one boundary edge.
 *
 * Edge 0 is reported as local_face_id=0 on cell 0.
 * The physical coordinates match the Triangle3 reference element:
 *   (0,0), (1,0), (0,1) so the boundary edge length is 1.
 */
class SingleTriangleBoundaryMeshAccess : public IMeshAccess {
public:
    explicit SingleTriangleBoundaryMeshAccess(LocalIndex local_face_id,
                                               std::array<Real, 3> third_node = {0, 1, 0},
                                               int spatial_dimension = 2)
        : local_face_id_(local_face_id), spatial_dimension_(spatial_dimension)
    {
        nodes_ = {
            {0.0, 0.0, 0.0}, // 0
            {1.0, 0.0, 0.0}, // 1
            third_node
        };
        cell_nodes_ = {0, 1, 2};
    }

    [[nodiscard]] GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 1; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return spatial_dimension_; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex cell_id) const override { return cell_id == 0; }
    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override { return ElementType::Triangle3; }

    void getCellNodes(GlobalIndex /*cell_id*/, std::vector<GlobalIndex>& nodes) const override { nodes = cell_nodes_; }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex /*cell_id*/, std::vector<std::array<Real, 3>>& coords) const override
    {
        coords = {nodes_[0], nodes_[1], nodes_[2]};
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex face_id, GlobalIndex /*cell_id*/) const override
    {
        // Single boundary edge, configurable local edge id.
        if (face_id != 0) {
            throw std::runtime_error("SingleTriangleBoundaryMeshAccess: unknown face id");
        }
        return local_face_id_;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex face_id) const override
    {
        return (face_id == 0) ? 1 : -1;
    }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex /*face_id*/) const override
    {
        return {static_cast<GlobalIndex>(-1), static_cast<GlobalIndex>(-1)};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }

    void forEachBoundaryFace(int marker, std::function<void(GlobalIndex, GlobalIndex)> callback) const override
    {
        if (marker == 1) {
            callback(0, 0);
        }
    }

    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override {}

private:
    LocalIndex local_face_id_{0};
    int spatial_dimension_;
    std::vector<std::array<Real, 3>> nodes_{};
    std::vector<GlobalIndex> cell_nodes_{};
};

/**
 * @brief Minimal single-cell Wedge6 mesh exposing one boundary face.
 *
 * The physical coordinates match the Wedge6 reference element:
 *   bottom: (0,0,-1), (1,0,-1), (0,1,-1)
 *   top:    (0,0,+1), (1,0,+1), (0,1,+1)
 */
class SingleWedgeBoundaryMeshAccess : public IMeshAccess {
public:
    explicit SingleWedgeBoundaryMeshAccess(LocalIndex local_face_id)
        : local_face_id_(local_face_id)
    {
        nodes_ = {
            {0.0, 0.0, -1.0}, // 0
            {1.0, 0.0, -1.0}, // 1
            {0.0, 1.0, -1.0}, // 2
            {0.0, 0.0, 1.0},  // 3
            {1.0, 0.0, 1.0},  // 4
            {0.0, 1.0, 1.0}   // 5
        };
        cell_nodes_ = {0, 1, 2, 3, 4, 5};
    }

    [[nodiscard]] GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 1; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex cell_id) const override { return cell_id == 0; }
    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override { return ElementType::Wedge6; }

    void getCellNodes(GlobalIndex /*cell_id*/, std::vector<GlobalIndex>& nodes) const override { nodes = cell_nodes_; }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex /*cell_id*/, std::vector<std::array<Real, 3>>& coords) const override
    {
        coords = {nodes_[0], nodes_[1], nodes_[2], nodes_[3], nodes_[4], nodes_[5]};
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex face_id, GlobalIndex /*cell_id*/) const override
    {
        if (face_id != 0) {
            throw std::runtime_error("SingleWedgeBoundaryMeshAccess: unknown face id");
        }
        return local_face_id_;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex face_id) const override
    {
        return (face_id == 0) ? 1 : -1;
    }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex /*face_id*/) const override
    {
        return {static_cast<GlobalIndex>(-1), static_cast<GlobalIndex>(-1)};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }

    void forEachBoundaryFace(int marker, std::function<void(GlobalIndex, GlobalIndex)> callback) const override
    {
        if (marker == 1) {
            callback(0, 0);
        }
    }

    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override {}

private:
    LocalIndex local_face_id_{0};
    std::vector<std::array<Real, 3>> nodes_{};
    std::vector<GlobalIndex> cell_nodes_{};
};

/**
 * @brief Minimal single-cell Pyramid5 mesh exposing one boundary face.
 *
 * The physical coordinates match the Pyramid5 reference element:
 *   base: (-1,-1,0), (1,-1,0), (1,1,0), (-1,1,0)
 *   apex: (0,0,1)
 */
class SinglePyramidBoundaryMeshAccess : public IMeshAccess {
public:
    explicit SinglePyramidBoundaryMeshAccess(LocalIndex local_face_id)
        : local_face_id_(local_face_id)
    {
        nodes_ = {
            {-1.0, -1.0, 0.0}, // 0
            {1.0, -1.0, 0.0},  // 1
            {1.0, 1.0, 0.0},   // 2
            {-1.0, 1.0, 0.0},  // 3
            {0.0, 0.0, 1.0}    // 4
        };
        cell_nodes_ = {0, 1, 2, 3, 4};
    }

    [[nodiscard]] GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 1; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex cell_id) const override { return cell_id == 0; }
    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override { return ElementType::Pyramid5; }

    void getCellNodes(GlobalIndex /*cell_id*/, std::vector<GlobalIndex>& nodes) const override { nodes = cell_nodes_; }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex /*cell_id*/, std::vector<std::array<Real, 3>>& coords) const override
    {
        coords = {nodes_[0], nodes_[1], nodes_[2], nodes_[3], nodes_[4]};
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex face_id, GlobalIndex /*cell_id*/) const override
    {
        if (face_id != 0) {
            throw std::runtime_error("SinglePyramidBoundaryMeshAccess: unknown face id");
        }
        return local_face_id_;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex face_id) const override
    {
        return (face_id == 0) ? 1 : -1;
    }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex /*face_id*/) const override
    {
        return {static_cast<GlobalIndex>(-1), static_cast<GlobalIndex>(-1)};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }

    void forEachBoundaryFace(int marker, std::function<void(GlobalIndex, GlobalIndex)> callback) const override
    {
        if (marker == 1) {
            callback(0, 0);
        }
    }

    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override {}

private:
    LocalIndex local_face_id_{0};
    std::vector<std::array<Real, 3>> nodes_{};
    std::vector<GlobalIndex> cell_nodes_{};
};

TEST(StandardAssemblerFaces, BoundaryFaceUsesFaceQuadratureAndNormals) {
    SingleTetraBoundaryMeshAccess mesh(/*local_face_id=*/0);

    // One tetra cell, 4 DOFs
    dofs::DofMap dof_map(1, 4, 4);
    dof_map.setCellDofs(0, std::vector<GlobalIndex>{0, 1, 2, 3});
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);
    dof_map.finalize();

    MockFunctionSpace space;
    DenseVectorView rhs(4);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    BoundaryFaceDiagnosticsKernel kernel;

    auto result = assembler.assembleBoundaryFaces(mesh, 1, space, kernel, nullptr, &rhs);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.boundary_faces_assembled, 1);

    // Face 0 of reference tetra lies on z=0 and has area 0.5
    EXPECT_NEAR(rhs.getVectorEntry(0), 0.5, 1e-12);         // sum of integration weights
    EXPECT_NEAR(rhs.getVectorEntry(1), 0.0, 1e-12);         // max |xi.z|
    EXPECT_NEAR(rhs.getVectorEntry(2), -1.0, 1e-12);        // avg normal z component
}

TEST(StandardAssemblerFaces, BoundaryFacesSampleNonPrimaryFieldsAtMappedPoints) {
    // Field bases on a face must be evaluated at the face-to-cell mapped
    // points (context.quadraturePoints()), not at the canonical points of
    // the face rule. Faces 1-3 of the reference tetrahedron expose any
    // mix-up; the field interpolates f = x + 2y + 3z exactly.
    constexpr FieldId kField = 403;
    for (LocalIndex face = 0; face < 4; ++face) {
        SingleTetraBoundaryMeshAccess mesh(face);
        dofs::DofMap dof_map(1, 4, 4);
        dof_map.setCellDofs(0, std::vector<GlobalIndex>{0, 1, 2, 3});
        dof_map.setNumDofs(4);
        dof_map.setNumLocalDofs(4);
        dof_map.finalize();

        spaces::H1Space space(ElementType::Tetra4, /*order=*/1);
        std::array<FieldSolutionAccess, 1> field_access = {{
            FieldSolutionAccess{
                .field = kField,
                .space = &space,
                .dof_map = &dof_map,
                .dof_offset = 4,
            },
        }};
        // Primary unknowns, then the field's P1 values at the vertices
        // (0,0,0), (1,0,0), (0,1,0), (0,0,1).
        const std::vector<Real> solution{
            Real{0.0}, Real{0.0}, Real{0.0}, Real{0.0},
            Real{0.0}, Real{1.0}, Real{2.0}, Real{3.0}};

        DenseVectorView rhs(4);
        StandardAssembler assembler;
        assembler.setDofMap(dof_map);
        assembler.setFieldSolutionAccess(field_access);
        assembler.setCurrentSolution(solution);
        assembler.initialize();

        BoundaryFaceFieldSamplingKernel kernel(kField);
        const auto result = assembler.assembleBoundaryFaces(mesh, 1, space, kernel, nullptr, &rhs);
        ASSERT_TRUE(result.success) << "face " << face;
        EXPECT_EQ(result.boundary_faces_assembled, 1) << "face " << face;
        EXPECT_GT(kernel.samples, 0) << "face " << face;
        EXPECT_LT(kernel.max_error, Real{1.0e-14}) << "face " << face;
    }
}

// Records how a non-primary field is sampled on a boundary face: it must be
// evaluated at the face-to-cell mapped points context.quadraturePoints(),
// not at the canonical points of the face rule.
class FaceFieldSamplingProbeKernel final : public AssemblyKernel {
public:
    explicit FaceFieldSamplingProbeKernel(FieldId field) : field_(field) {}

    [[nodiscard]] static Real exact(const AssemblyContext::Point3D& x)
    {
        return Real{1.0} + Real{2.0} * x[0] + Real{3.0} * x[1] + Real{5.0} * x[2] +
               x[0] * x[1];
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::QuadraturePoints | RequiredData::IntegrationWeights;
    }

    [[nodiscard]] std::vector<FieldRequirement> fieldRequirements() const override
    {
        return {FieldRequirement{field_,
                                 RequiredData::SolutionValues | RequiredData::SolutionGradients}};
    }

    void computeCell(const AssemblyContext& /*ctx*/, KernelOutput& /*output*/) override {}

    [[nodiscard]] bool hasBoundaryFace() const noexcept override { return true; }

    void computeBoundaryFace(const AssemblyContext& ctx,
                             int /*boundary_marker*/,
                             KernelOutput& output) override
    {
        const auto n = ctx.numTestDofs();
        output.local_vector.assign(static_cast<std::size_t>(n), 0.0);
        output.has_vector = true;
        output.has_matrix = false;
        output.n_test_dofs = n;
        output.n_trial_dofs = n;
        for (LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
            const auto x = ctx.quadraturePoint(q);
            const auto g = ctx.fieldGradient(field_, q);
            max_value_error = std::max(max_value_error,
                                       std::abs(ctx.fieldValue(field_, q) - exact(x)));
            max_gradient_error = std::max(
                {max_gradient_error,
                 std::abs(g[0] - (Real{2.0} + x[1])),
                 std::abs(g[1] - (Real{3.0} + x[0])),
                 std::abs(g[2] - Real{5.0})});
            max_abs_z = std::max(max_abs_z, std::abs(x[2]));
            ++samples;
        }
    }

    Real max_value_error{0.0};
    Real max_gradient_error{0.0};
    Real max_abs_z{0.0};
    int samples{0};

private:
    FieldId field_{INVALID_FIELD_ID};
};

TEST(StandardAssemblerFaces, BoundaryFaceSamplesQuadraticFieldGradientsAtMappedPoints) {
    constexpr FieldId kField = 403;
    spaces::H1Space field_space(ElementType::Tetra4, /*order=*/2);
    const auto n_field = static_cast<GlobalIndex>(field_space.dofs_per_element());
    const auto* lagrange = dynamic_cast<const basis::LagrangeBasis*>(
        &field_space.getElement(ElementType::Tetra4, 0).basis());
    ASSERT_NE(lagrange, nullptr);
    ASSERT_EQ(lagrange->nodes().size(), static_cast<std::size_t>(n_field));

    dofs::DofMap dof_map(1, 4, 4);
    dof_map.setCellDofs(0, std::vector<GlobalIndex>{0, 1, 2, 3});
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);
    dof_map.finalize();
    auto field_map = createSingleCellDofMap(n_field);

    // The quadratic field is represented exactly by its P2 interpolant.
    std::vector<Real> solution(static_cast<std::size_t>(4 + n_field), Real{0.0});
    for (std::size_t i = 0; i < lagrange->nodes().size(); ++i) {
        const auto& node = lagrange->nodes()[i];
        solution[4u + i] = FaceFieldSamplingProbeKernel::exact({node[0], node[1], node[2]});
    }
    std::array<FieldSolutionAccess, 1> field_access = {{
        FieldSolutionAccess{
            .field = kField,
            .space = &field_space,
            .dof_map = &field_map,
            .dof_offset = 4,
        },
    }};

    MockFunctionSpace space;
    for (LocalIndex local_face = 0; local_face < 4; ++local_face) {
        SingleTetraBoundaryMeshAccess mesh(local_face);
        DenseVectorView rhs(4);
        StandardAssembler assembler;
        assembler.setDofMap(dof_map);
        assembler.setFieldSolutionAccess(field_access);
        assembler.setCurrentSolution(solution);
        assembler.initialize();

        FaceFieldSamplingProbeKernel kernel(kField);
        const auto result =
            assembler.assembleBoundaryFaces(mesh, /*marker=*/1, space, kernel, nullptr, &rhs);
        ASSERT_TRUE(result.success) << "local face " << local_face;
        EXPECT_EQ(result.boundary_faces_assembled, 1) << "local face " << local_face;
        EXPECT_GT(kernel.samples, 0) << "local face " << local_face;
        EXPECT_LT(kernel.max_value_error, 1e-12) << "local face " << local_face;
        EXPECT_LT(kernel.max_gradient_error, 1e-11) << "local face " << local_face;
        if (local_face != 0) {
            // Off the z = 0 face the mapped points differ from the canonical
            // face-rule points, so a canonical-point sample would be caught.
            EXPECT_GT(kernel.max_abs_z, 0.05) << "local face " << local_face;
        }
    }
}

TEST(StandardAssemblerMovingDomain, BoundaryFacePreparesReferenceAndCurrentGeometry) {
    MovingTetraBoundaryMeshAccess mesh;

    dofs::DofMap dof_map(1, 4, 4);
    dof_map.setCellDofs(0, std::vector<GlobalIndex>{0, 1, 2, 3});
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);
    dof_map.finalize();

    MockFunctionSpace space;
    DenseVectorView rhs(4);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    MovingBoundaryFaceFrameProbeKernel kernel;
    auto result = assembler.assembleBoundaryFaces(mesh, 1, space, kernel, nullptr, &rhs);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.boundary_faces_assembled, 1);

    EXPECT_NEAR(kernel.reference_area, 0.5, 1e-12);
    EXPECT_NEAR(kernel.current_area, 3.0, 1e-12);
    EXPECT_NEAR(kernel.active_area, 3.0, 1e-12);
    EXPECT_NEAR(kernel.max_coordinate_error, 0.0, 1e-12);
    EXPECT_NEAR(kernel.max_normal_delta, 0.0, 1e-12);
    EXPECT_NEAR(kernel.first_F00, 2.0, 1e-12);
    EXPECT_NEAR(kernel.first_surface_tangent_x, 2.0, 1e-8);
    EXPECT_NEAR(rhs.getVectorEntry(0), 3.0, 1e-12);
}

TEST(StandardAssemblerFaces, Tetra3D_ObliqueFace2MeasureMatchesPhysicalArea) {
    SingleTetraBoundaryMeshAccess mesh(/*local_face_id=*/2);

    // One tetra cell, 4 DOFs
    dofs::DofMap dof_map(1, 4, 4);
    dof_map.setCellDofs(0, std::vector<GlobalIndex>{0, 1, 2, 3});
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);
    dof_map.finalize();

    MockFunctionSpace space;
    DenseVectorView rhs(4);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    BoundaryFaceMeasureKernel kernel;

    auto result = assembler.assembleBoundaryFaces(mesh, 1, space, kernel, nullptr, &rhs);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.boundary_faces_assembled, 1);

    // Face 2 of the reference tetra is the oblique triangle (1,0,0)-(0,1,0)-(0,0,1),
    // with area sqrt(3)/2.
    EXPECT_NEAR(rhs.getVectorEntry(0), std::sqrt(3.0) / 2.0, 1e-12);
}

TEST(StandardAssemblerFaces, Triangle2D_BoundaryEdge0MeasureMatchesPhysicalLength) {
    SingleTriangleBoundaryMeshAccess mesh(/*local_face_id=*/0);

    // One Triangle3 cell, 3 DOFs.
    dofs::DofMap dof_map(1, 3, 3);
    dof_map.setCellDofs(0, std::vector<GlobalIndex>{0, 1, 2});
    dof_map.setNumDofs(3);
    dof_map.setNumLocalDofs(3);
    dof_map.finalize();

    spaces::H1Space space(ElementType::Triangle3, 1);
    DenseVectorView rhs(3);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    BoundaryFaceDiagnosticsKernel kernel;

    auto result = assembler.assembleBoundaryFaces(mesh, /*marker=*/1, space, kernel, nullptr, &rhs);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.boundary_faces_assembled, 1);

    // Edge 0 is (0,0)-(1,0): physical length is 1.
    EXPECT_NEAR(rhs.getVectorEntry(0), 1.0, 1e-12);
    EXPECT_NEAR(rhs.getVectorEntry(1), 0.0, 1e-12);
    EXPECT_NEAR(rhs.getVectorEntry(2), 0.0, 1e-12);
}

TEST(StandardAssemblerFaces, EmbeddedPiolaCellAndEdgeMassAreInvariantUnderRotation)
{
    const SingleTriangleBoundaryMeshAccess xy(1), xz(1, {0, 0, 1}, 3);
    for (const auto family : {spaces::SpaceType::HDiv, spaces::SpaceType::HCurl}) {
        const auto space = spaces::Space(family, xz, 0);
        ASSERT_EQ(space->topological_dimension(), 2);
        ASSERT_EQ(space->value_dimension(), 3);
        SCOPED_TRACE(space->continuity() == Continuity::H_div ? "H(div)" : "H(curl)");
        const auto u = forms::FormExpr::trialFunction(*space, "u");
        const auto v = forms::FormExpr::testFunction(*space, "v");
        const auto mass = inner(u, v);
        const auto n = space->dofs_per_element();
        auto dofs = createSingleCellDofMap(n);
        const auto flat = spaces::Space(family, ElementType::Triangle3, 0);
        forms::FormCompiler planar_compiler;
        forms::FormKernel planar_kernel(planar_compiler.compileBilinear(
            inner(forms::FormExpr::trialFunction(*flat), forms::FormExpr::testFunction(*flat)).dx()));
        StandardAssembler planar_assembler;
        planar_assembler.setDofMap(dofs);
        DenseMatrixView invalid(n);
        EXPECT_THROW((void)planar_assembler.assembleMatrix(xz, *flat, *flat, planar_kernel, invalid), FEException);
        for (bool boundary : {false, true}) {
            SCOPED_TRACE(boundary ? "edge" : "cell");
            forms::FormCompiler compiler;
            auto kernel = std::make_shared<forms::FormKernel>(
                compiler.compileBilinear(boundary ? mass.ds(1) : mass.dx()));
            auto assemble = [&](const IMeshAccess& mesh, AssemblyKernel& evaluator) {
                StandardAssembler assembler;
                assembler.setDofMap(dofs);
                DenseMatrixView matrix(n);
                const auto result = boundary
                    ? assembler.assembleBoundaryFaces(mesh, 1, *space, evaluator, &matrix, nullptr)
                    : assembler.assembleMatrix(mesh, *space, *space, evaluator, matrix);
                EXPECT_TRUE(result.success);
                return matrix;
            };
            const auto planar = assemble(xy, *kernel);
            const auto rotated = assemble(xz, *kernel);
#if SVMP_FE_ENABLE_LLVM_JIT
            forms::JITOptions options;
            options.enable = true;
            const auto code = forms::jit::JITCompiler::getOrCreate(options)->compile(kernel->ir());
            ASSERT_TRUE(code.ok) << code.message;
            ASSERT_EQ(code.kernels.size(), 1u);
            EXPECT_EQ(code.kernels.front().domain,
                      boundary ? forms::IntegralDomain::Boundary : forms::IntegralDomain::Cell);
            EXPECT_NE(code.kernels.front().address, 0u);
            forms::jit::JITKernelWrapper compiled(kernel, options);
            compiled.ensureCompiled();
            ASSERT_TRUE(compiled.isJITReady());
            const auto rotated_jit = assemble(xz, compiled);
#endif
            for (LocalIndex i = 0; i < n; ++i) {
                EXPECT_GT(planar.getMatrixEntry(i, i), 0);
                for (LocalIndex j = 0; j < n; ++j) {
                    EXPECT_NEAR(rotated.getMatrixEntry(i, j), planar.getMatrixEntry(i, j), 1e-12);
#if SVMP_FE_ENABLE_LLVM_JIT
                    EXPECT_NEAR(rotated_jit.getMatrixEntry(i, j), planar.getMatrixEntry(i, j), 1e-12);
#endif
                }
            }
        }
    }
}

TEST(StandardAssemblerFaces, Triangle2D_BoundaryEdge1MeasureMatchesPhysicalLength) {
    SingleTriangleBoundaryMeshAccess mesh(/*local_face_id=*/1);

    // One Triangle3 cell, 3 DOFs.
    dofs::DofMap dof_map(1, 3, 3);
    dof_map.setCellDofs(0, std::vector<GlobalIndex>{0, 1, 2});
    dof_map.setNumDofs(3);
    dof_map.setNumLocalDofs(3);
    dof_map.finalize();

    spaces::H1Space space(ElementType::Triangle3, 1);
    DenseVectorView rhs(3);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    BoundaryFaceDiagnosticsKernel kernel;

    auto result = assembler.assembleBoundaryFaces(mesh, /*marker=*/1, space, kernel, nullptr, &rhs);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.boundary_faces_assembled, 1);

    // Edge 1 is (1,0)-(0,1): physical length is sqrt(2).
    EXPECT_NEAR(rhs.getVectorEntry(0), std::sqrt(2.0), 1e-12);
    EXPECT_NEAR(rhs.getVectorEntry(1), 0.0, 1e-12);
    EXPECT_NEAR(rhs.getVectorEntry(2), 0.0, 1e-12);
}

TEST(StandardAssemblerFaces, Wedge3D_QuadFace2MeasureMatchesPhysicalArea) {
    SingleWedgeBoundaryMeshAccess mesh(/*local_face_id=*/2);

    dofs::DofMap dof_map(1, 6, 6);
    dof_map.setCellDofs(0, std::vector<GlobalIndex>{0, 1, 2, 3, 4, 5});
    dof_map.setNumDofs(6);
    dof_map.setNumLocalDofs(6);
    dof_map.finalize();

    spaces::H1Space space(ElementType::Wedge6, 1);
    DenseVectorView rhs(6);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    BoundaryFaceMeasureKernel kernel;

    auto result = assembler.assembleBoundaryFaces(mesh, /*marker=*/1, space, kernel, nullptr, &rhs);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.boundary_faces_assembled, 1);

    // Wedge face 2: rectangle with sides 1 (x) and 2 (z), area 2.
    EXPECT_NEAR(rhs.getVectorEntry(0), 2.0, 1e-12);
}

TEST(StandardAssemblerFaces, Wedge3D_ObliqueQuadFace3MeasureMatchesPhysicalArea) {
    SingleWedgeBoundaryMeshAccess mesh(/*local_face_id=*/3);

    dofs::DofMap dof_map(1, 6, 6);
    dof_map.setCellDofs(0, std::vector<GlobalIndex>{0, 1, 2, 3, 4, 5});
    dof_map.setNumDofs(6);
    dof_map.setNumLocalDofs(6);
    dof_map.finalize();

    spaces::H1Space space(ElementType::Wedge6, 1);
    DenseVectorView rhs(6);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    BoundaryFaceMeasureKernel kernel;

    auto result = assembler.assembleBoundaryFaces(mesh, /*marker=*/1, space, kernel, nullptr, &rhs);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.boundary_faces_assembled, 1);

    // Wedge face 3: rectangle with sides sqrt(2) (in x-y) and 2 (z), area 2*sqrt(2).
    EXPECT_NEAR(rhs.getVectorEntry(0), 2.0 * std::sqrt(2.0), 1e-12);
}

TEST(StandardAssemblerFaces, Pyramid3D_TriFace1MeasureMatchesPhysicalArea) {
    SinglePyramidBoundaryMeshAccess mesh(/*local_face_id=*/1);

    dofs::DofMap dof_map(1, 5, 5);
    dof_map.setCellDofs(0, std::vector<GlobalIndex>{0, 1, 2, 3, 4});
    dof_map.setNumDofs(5);
    dof_map.setNumLocalDofs(5);
    dof_map.finalize();

    spaces::H1Space space(ElementType::Pyramid5, 1);
    DenseVectorView rhs(5);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    BoundaryFaceMeasureKernel kernel;

    auto result = assembler.assembleBoundaryFaces(mesh, /*marker=*/1, space, kernel, nullptr, &rhs);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.boundary_faces_assembled, 1);

    // Pyramid face 1: triangle (-1,-1,0)-(1,-1,0)-(0,0,1), area sqrt(2).
    EXPECT_NEAR(rhs.getVectorEntry(0), std::sqrt(2.0), 1e-12);
}

TEST(StandardAssemblerFaces, InteriorFacePreparesBothSidesConsistently) {
    TwoHexStackedMeshAccess mesh;

    // Two Hex8 cells, 16 DOFs (no shared DOFs to isolate contributions)
    dofs::DofMap dof_map(2, 16, 8);
    dof_map.setCellDofs(0, std::vector<GlobalIndex>{0, 1, 2, 3, 4, 5, 6, 7});
    dof_map.setCellDofs(1, std::vector<GlobalIndex>{8, 9, 10, 11, 12, 13, 14, 15});
    dof_map.setNumDofs(16);
    dof_map.setNumLocalDofs(16);
    dof_map.finalize();

    HexFunctionSpace space;
    DenseSystemView system(16);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    InteriorFaceDiagnosticsKernel kernel;

    auto result = assembler.assembleInteriorFaces(mesh, space, space, kernel, system, &system);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.interior_faces_assembled, 1);

    // Interior face is the shared square at z=1 with area 4; normals should oppose.
    EXPECT_NEAR(system.getVectorEntry(0), 4.0, 1e-12);       // sum_w_minus
    EXPECT_NEAR(system.getVectorEntry(1), 4.0, 1e-12);       // sum_w_plus
    EXPECT_NEAR(system.getVectorEntry(2), -1.0, 1e-12);      // avg dot(n_minus, n_plus)
    EXPECT_NEAR(system.getVectorEntry(3), 0.0, 1e-12);       // max physical point mismatch

    EXPECT_NEAR(system.getVectorEntry(8), 4.0, 1e-12);       // sum_w_plus (plus-side vector)
    EXPECT_NEAR(system.getVectorEntry(9), 4.0, 1e-12);       // sum_w_minus
    EXPECT_NEAR(system.getVectorEntry(10), -1.0, 1e-12);
    EXPECT_NEAR(system.getVectorEntry(11), 0.0, 1e-12);
}

/// Records the quadrature of both sides of each interior face: the point
/// counts and the largest distance between the physical points of the two
/// sides.
class InteriorFaceRuleProbeKernel final : public AssemblyKernel {
public:
    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::IntegrationWeights | RequiredData::PhysicalPoints;
    }
    void computeCell(const AssemblyContext& /*ctx*/, KernelOutput& /*output*/) override {}
    [[nodiscard]] bool hasInteriorFace() const noexcept override { return true; }

    void computeInteriorFace(const AssemblyContext& ctx_minus,
                             const AssemblyContext& ctx_plus,
                             KernelOutput& output_minus,
                             KernelOutput& output_plus,
                             KernelOutput& coupling_minus_plus,
                             KernelOutput& coupling_plus_minus) override
    {
        n_minus = ctx_minus.numQuadraturePoints();
        n_plus = ctx_plus.numQuadraturePoints();
        max_point_distance = 0.0;
        for (LocalIndex q = 0; q < std::min(n_minus, n_plus); ++q) {
            const auto a = ctx_minus.physicalPoint(q);
            const auto b = ctx_plus.physicalPoint(q);
            max_point_distance =
                std::max({max_point_distance, std::abs(a[0] - b[0]), std::abs(a[1] - b[1]), std::abs(a[2] - b[2])});
        }
        for (auto* output : {&output_minus, &output_plus, &coupling_minus_plus, &coupling_plus_minus}) {
            output->local_matrix.clear();
            output->local_vector.clear();
            output->has_matrix = false;
            output->has_vector = false;
        }
    }

    LocalIndex n_minus{0};
    LocalIndex n_plus{0};
    Real max_point_distance{-1.0};
};

// The two sides of an interior face between a Q1 and a Q3 hexahedron (a space
// whose order depends on the cell) integrate with one rule: the same number of
// points at the same physical points, so a kernel that loops over the minus
// points may read the plus side at the same index.
TEST(StandardAssemblerFaces, InteriorFaceSidesShareOneRuleAcrossOrders)
{
    TwoHexStackedMeshAccess mesh;
    spaces::AdaptiveSpace space;
    space.add_level(1, std::make_shared<spaces::L2Space>(ElementType::Hex8, 1));
    space.add_level(3, std::make_shared<spaces::L2Space>(ElementType::Hex8, 3));
    space.resize_element_orders(2);
    space.set_element_order(0, 1);
    space.set_element_order(1, 3);
    const auto n0 = static_cast<GlobalIndex>(space.dofs_per_element(0));
    const auto n1 = static_cast<GlobalIndex>(space.dofs_per_element(1));
    dofs::DofMap dof_map(2, n0 + n1, static_cast<LocalIndex>(std::max(n0, n1)));
    std::vector<GlobalIndex> cell0(static_cast<std::size_t>(n0));
    std::vector<GlobalIndex> cell1(static_cast<std::size_t>(n1));
    std::iota(cell0.begin(), cell0.end(), GlobalIndex{0});
    std::iota(cell1.begin(), cell1.end(), n0);
    dof_map.setCellDofs(0, cell0);
    dof_map.setCellDofs(1, cell1);
    dof_map.setNumDofs(n0 + n1);
    dof_map.setNumLocalDofs(n0 + n1);
    dof_map.finalize();

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    InteriorFaceRuleProbeKernel kernel;
    DenseSystemView system(n0 + n1);
    EXPECT_TRUE(assembler.assembleInteriorFaces(mesh, space, space, kernel, system, &system).success);
    EXPECT_GT(kernel.n_minus, 0);
    EXPECT_EQ(kernel.n_minus, kernel.n_plus);
    EXPECT_NEAR(kernel.max_point_distance, 0.0, 1e-12);
}

TEST(StandardAssemblerFaces,
     InteriorStabilizationRejectsOrphanSnapshotMetadata) {
    TwoHexStackedMeshAccess mesh;
    dofs::DofMap dof_map(2, 16, 8);
    dof_map.setCellDofs(
        0, std::vector<GlobalIndex>{0, 1, 2, 3, 4, 5, 6, 7});
    dof_map.setCellDofs(
        1, std::vector<GlobalIndex>{8, 9, 10, 11, 12, 13, 14, 15});
    dof_map.setNumDofs(16);
    dof_map.setNumLocalDofs(16);
    dof_map.finalize();

    CutCellAssemblyMetadata metadata;
    metadata.cell = 0;
    metadata.parent_entity = 0;
    metadata.volume_fraction = Real{0.5};
    metadata.level_set_snapshot_revision_key = 91u;
    geometry::CutQuadratureRule rule;
    rule.kind = geometry::CutQuadratureKind::Volume;
    rule.side = geometry::CutIntegrationSide::Negative;
    rule.provenance.parent_entity = 0;
    rule.provenance.marker = 18;
    rule.provenance.level_set_snapshot_revision_key = 91u;
    CutIntegrationContext orphan;
    orphan.addVolumeRule(std::move(metadata), std::move(rule));

    HexFunctionSpace space;
    DenseSystemView system(16);
    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.setCutIntegrationContext(&orphan);
    assembler.initialize();
    InteriorFaceDiagnosticsKernel kernel;

    EXPECT_THROW(
        (void)assembler.assembleInteriorFaces(
            mesh, space, space, kernel, system, &system),
        std::invalid_argument);
    RecordProperty(
        "standard_assembler_stabilization_snapshot_rejection_count", 1);
}

TEST_F(StandardAssemblerTest, DefaultConstruction) {
    StandardAssembler assembler;
    EXPECT_EQ(assembler.name(), "StandardAssembler");
    EXPECT_FALSE(assembler.isConfigured());
    EXPECT_TRUE(assembler.supportsRectangular());
    EXPECT_TRUE(assembler.supportsDG());
    EXPECT_FALSE(assembler.isThreadSafe());
}

TEST_F(StandardAssemblerTest, Configuration) {
    StandardAssembler assembler;
    EXPECT_FALSE(assembler.isConfigured());

    assembler.setDofMap(dof_map_);
    EXPECT_TRUE(assembler.isConfigured());
}

TEST_F(StandardAssemblerTest, SetOptions) {
    AssemblyOptions options;
    options.deterministic = true;
    options.verbose = true;
    options.use_constraints = false;

    assembler_->setOptions(options);

    const auto& opts = assembler_->getOptions();
    EXPECT_TRUE(opts.deterministic);
    EXPECT_TRUE(opts.verbose);
    EXPECT_FALSE(opts.use_constraints);
}

TEST_F(StandardAssemblerTest, ReverseScatterPolicyIsPreserved)
{
    AssemblyOptions options;
    options.ghost_policy = GhostPolicy::ReverseScatter;

    assembler_->setOptions(options);

    const auto& opts = assembler_->getOptions();
    EXPECT_EQ(opts.ghost_policy, GhostPolicy::ReverseScatter);
}

TEST_F(StandardAssemblerTest, InitializeWithoutConfig) {
    StandardAssembler assembler;
    EXPECT_THROW(assembler.initialize(), std::runtime_error);
}

TEST_F(StandardAssemblerTest, Initialize) {
    EXPECT_NO_THROW(assembler_->initialize());
}

TEST_F(StandardAssemblerTest, AssembleMatrixIdentity) {
    assembler_->initialize();

    IdentityKernel kernel;
    auto result = assembler_->assembleMatrix(*mesh_, *space_, *space_, kernel, *system_);

    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 2);
    EXPECT_GT(result.matrix_entries_inserted, 0);

    // Verify some diagonal entries
    // Cell 0 contributes to DOFs 0,1,2,3
    // Cell 1 contributes to DOFs 1,2,3,4
    // DOFs 1,2,3 get contributions from both cells
}

TEST_F(StandardAssemblerTest, AssembleVectorIdentity) {
    assembler_->initialize();

    IdentityKernel kernel;
    auto result = assembler_->assembleVector(*mesh_, *space_, kernel, *system_);

    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 2);
    EXPECT_GT(result.vector_entries_inserted, 0);

    // All DOFs should have received contributions
    for (GlobalIndex i = 0; i < 5; ++i) {
        EXPECT_GE(system_->getVectorEntry(i), 0.0);
    }
}

TEST_F(StandardAssemblerTest, AssembleBoth) {
    assembler_->initialize();

    IdentityKernel kernel;
    auto result = assembler_->assembleBoth(*mesh_, *space_, *space_, kernel, *system_, *system_);

    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 2);
    EXPECT_GT(result.matrix_entries_inserted, 0);
    EXPECT_GT(result.vector_entries_inserted, 0);
}

TEST_F(StandardAssemblerTest, AssembleBothRequestsVectorAfterMatrixOnlyAssembly)
{
    assembler_->initialize();

    RequestEchoKernel kernel;
    auto matrix_result = assembler_->assembleMatrix(*mesh_, *space_, *space_, kernel, *system_);
    ASSERT_TRUE(matrix_result.success);
    EXPECT_EQ(kernel.matrixOnlyCalls(), 2);

    system_->zero();
    auto both_result = assembler_->assembleBoth(*mesh_, *space_, *space_, kernel, *system_, *system_);
    ASSERT_TRUE(both_result.success);
    EXPECT_EQ(kernel.matrixVectorCalls(), 2);
    EXPECT_GT(both_result.vector_entries_inserted, 0);

    Real vector_l1 = 0.0;
    for (Real value : system_->vectorData()) {
        vector_l1 += std::abs(value);
    }
    EXPECT_GT(vector_l1, 0.0);
}

TEST_F(StandardAssemblerTest, UsesBatchedCellPathWhenEnabled)
{
    assembler_->initialize();

    AssemblyOptions options = assembler_->getOptions();
    options.use_batching = true;
    options.batch_size = 8;
    assembler_->setOptions(options);

    BatchedIdentityKernel kernel;
    auto result = assembler_->assembleBoth(*mesh_, *space_, *space_, kernel, *system_, *system_);

    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 2);
    EXPECT_EQ(kernel.computeCellCalls(), 0);
    EXPECT_EQ(kernel.computeCellBatchCalls(), 1);
}

TEST_F(StandardAssemblerTest, FusedBatchRefreshesVectorRequestAfterMatrixOnlyTerm)
{
    assembler_->initialize();

    AssemblyOptions options = assembler_->getOptions();
    options.use_batching = true;
    options.batch_size = 8;
    assembler_->setOptions(options);

    BatchedRequestSensitiveKernel matrix_vector_kernel(
        /*can_matrix=*/true, /*can_vector=*/true, Real{2.0}, Real{3.0});
    BatchedRequestSensitiveKernel matrix_only_kernel(
        /*can_matrix=*/true, /*can_vector=*/false, Real{5.0}, Real{0.0});

    const std::array<FusedCellTerm, 2> initial_terms = {{
        FusedCellTerm{
            .test_space = space_.get(),
            .trial_space = space_.get(),
            .kernel = &matrix_vector_kernel,
            .row_dof_map = &dof_map_,
            .col_dof_map = &dof_map_,
            .row_dof_offset = 0,
            .col_dof_offset = 0,
            .matrix_view = system_.get(),
            .vector_view = system_.get(),
            .assemble_matrix = true,
            .assemble_vector = true,
        },
        FusedCellTerm{
            .test_space = space_.get(),
            .trial_space = space_.get(),
            .kernel = &matrix_only_kernel,
            .row_dof_map = &dof_map_,
            .col_dof_map = &dof_map_,
            .row_dof_offset = 0,
            .col_dof_offset = 0,
            .matrix_view = system_.get(),
            .vector_view = nullptr,
            .assemble_matrix = true,
            .assemble_vector = false,
        },
    }};

    const auto initial_result = assembler_->assembleCellsFused(
        *mesh_, std::span<const FusedCellTerm>(initial_terms));
    ASSERT_TRUE(initial_result.success);
    EXPECT_EQ(matrix_vector_kernel.matrixVectorOutputs(), 2);
    EXPECT_EQ(matrix_only_kernel.matrixOnlyOutputs(), 2);

    system_->zero();
    BatchedRequestSensitiveKernel vector_kernel(
        /*can_matrix=*/true, /*can_vector=*/true, Real{11.0}, Real{7.0});
    const FusedCellTerm vector_term{
        .test_space = space_.get(),
        .trial_space = space_.get(),
        .kernel = &vector_kernel,
        .row_dof_map = &dof_map_,
        .col_dof_map = &dof_map_,
        .row_dof_offset = 0,
        .col_dof_offset = 0,
        .matrix_view = nullptr,
        .vector_view = system_.get(),
        .assemble_matrix = false,
        .assemble_vector = true,
    };

    const auto vector_result = assembler_->assembleCellsFused(
        *mesh_, std::span<const FusedCellTerm>(&vector_term, 1));
    ASSERT_TRUE(vector_result.success);
    EXPECT_EQ(vector_kernel.vectorOnlyOutputs(), 2);
    EXPECT_EQ(vector_kernel.matrixOnlyOutputs(), 0);
    EXPECT_EQ(vector_result.vector_entries_inserted, 8);

    EXPECT_DOUBLE_EQ(system_->getVectorEntry(0), Real{7.0});
    EXPECT_DOUBLE_EQ(system_->getVectorEntry(1), Real{14.0});
    EXPECT_DOUBLE_EQ(system_->getVectorEntry(2), Real{14.0});
    EXPECT_DOUBLE_EQ(system_->getVectorEntry(3), Real{14.0});
    EXPECT_DOUBLE_EQ(system_->getVectorEntry(4), Real{7.0});
}

TEST_F(StandardAssemblerTest, FallsBackToScalarCellPathWhenBatchingDisabled)
{
    assembler_->initialize();

    AssemblyOptions options = assembler_->getOptions();
    options.use_batching = false;
    options.batch_size = 8;
    assembler_->setOptions(options);

    BatchedIdentityKernel kernel;
    auto result = assembler_->assembleBoth(*mesh_, *space_, *space_, kernel, *system_, *system_);

    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 2);
    EXPECT_EQ(kernel.computeCellCalls(), 2);
    EXPECT_EQ(kernel.computeCellBatchCalls(), 0);
}

TEST_F(StandardAssemblerTest, FallsBackToScalarWhenKernelDoesNotSupportBatch)
{
    assembler_->initialize();

    AssemblyOptions options = assembler_->getOptions();
    options.use_batching = true;
    options.batch_size = 8;
    assembler_->setOptions(options);

    NonBatchedIdentityKernel kernel;
    auto result = assembler_->assembleBoth(*mesh_, *space_, *space_, kernel, *system_, *system_);

    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 2);
    EXPECT_EQ(kernel.computeCellCalls(), 2);
    EXPECT_EQ(kernel.computeCellBatchCalls(), 0);
}

TEST_F(StandardAssemblerTest, Finalize) {
    assembler_->initialize();

    IdentityKernel kernel;
    assembler_->assembleMatrix(*mesh_, *space_, *space_, kernel, *system_);
    assembler_->finalize(system_.get(), nullptr);

    EXPECT_TRUE(system_->isFinalized());
}

TEST_F(StandardAssemblerTest, Reset) {
    assembler_->initialize();

    IdentityKernel kernel;
    assembler_->assembleMatrix(*mesh_, *space_, *space_, kernel, *system_);

    assembler_->reset();

    // After reset, should need to initialize again
    // The assembler preserves configuration but clears internal state
}

TEST_F(StandardAssemblerTest, TimingReport) {
    assembler_->initialize();

    IdentityKernel kernel;
    auto result = assembler_->assembleMatrix(*mesh_, *space_, *space_, kernel, *system_);

    EXPECT_GE(result.elapsed_time_seconds, 0.0);
}

// ============================================================================
// Assembly Correctness Tests
// ============================================================================

TEST_F(StandardAssemblerTest, MatrixSymmetry) {
    assembler_->initialize();

    IdentityKernel kernel;
    assembler_->assembleMatrix(*mesh_, *space_, *space_, kernel, *system_);

    // Identity kernel produces symmetric contributions
    const auto& mat = system_->matrix();
    for (GlobalIndex i = 0; i < 5; ++i) {
        for (GlobalIndex j = i + 1; j < 5; ++j) {
            EXPECT_NEAR(mat[i * 5 + j], mat[j * 5 + i], 1e-12)
                << "Matrix not symmetric at (" << i << "," << j << ")";
        }
    }
}

TEST_F(StandardAssemblerTest, SharedDofsReceiveMultipleContributions) {
    assembler_->initialize();

    IdentityKernel kernel;
    assembler_->assembleMatrix(*mesh_, *space_, *space_, kernel, *system_);

    // DOFs 1,2,3 are shared between cells 0 and 1
    // They should receive contributions from both cells
    // DOF 0 and DOF 4 are only in one cell each
    const auto& mat = system_->matrix();

    // Diagonal of DOF 0: only cell 0 contributes -> 1.0
    EXPECT_NEAR(mat[0 * 5 + 0], 1.0, 1e-12);

    // Diagonal of DOF 4: only cell 1 contributes -> 1.0
    EXPECT_NEAR(mat[4 * 5 + 4], 1.0, 1e-12);

    // Diagonal of DOF 1,2,3: both cells contribute -> 2.0
    EXPECT_NEAR(mat[1 * 5 + 1], 2.0, 1e-12);
    EXPECT_NEAR(mat[2 * 5 + 2], 2.0, 1e-12);
    EXPECT_NEAR(mat[3 * 5 + 3], 2.0, 1e-12);
}

TEST(StandardAssemblerHessianTest, PhysicalBasisHessiansMatchFiniteDifferenceGradient_NonAffineQuad)
{
    // Regression: for non-affine mappings, the physical Hessian transform must
    // include the inverse-mapping Hessian term (chain rule).
    SingleQuadMeshAccess mesh;
    spaces::H1Space space(ElementType::Quad4, 1);

    dofs::DofMap dof_map(1, /*num_dofs=*/4, /*max_dofs_per_cell=*/4);
    std::vector<GlobalIndex> cell_dofs = {0, 1, 2, 3};
    dof_map.setCellDofs(0, cell_dofs);
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);
    dof_map.finalize();

    // Create a mapping consistent with StandardAssembler's Quad4 geometry selection.
    std::vector<std::array<Real, 3>> coords;
    mesh.getCellCoordinates(0, coords);
    std::vector<math::Vector<Real, 3>> nodes;
    nodes.reserve(coords.size());
    for (const auto& c : coords) {
        nodes.push_back(math::Vector<Real, 3>{c[0], c[1], c[2]});
    }

    geometry::MappingRequest req;
    req.element_type = ElementType::Quad4;
    req.geometry_order = 1;
    req.use_affine = true;
    auto mapping = geometry::MappingFactory::create(req, nodes);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);

    DenseVectorView vec(4);
    vec.zero();

    BasisHessianTransformKernel kernel(mapping, space.element().basis(),
                                       /*basis_index=*/0,
                                       /*q_index=*/0,
                                       /*eps=*/1e-6,
                                       /*tol=*/5e-5);

    const auto result = assembler.assembleVector(mesh, space, kernel, vec);
    EXPECT_TRUE(result.success);
}

namespace {

std::shared_ptr<Mesh> singleCellMesh(
    int spatial_dim, CellShape shape, const std::vector<real_t>& coordinates)
{
    auto base = std::make_shared<MeshBase>();
    const auto count = static_cast<offset_t>(coordinates.size() / spatial_dim);
    std::vector<index_t> nodes(count);
    std::iota(nodes.begin(), nodes.end(), index_t{0});
    base->build_from_arrays(spatial_dim, coordinates, {0, count}, nodes, {shape});
    base->finalize();
    return create_mesh(std::move(base));
}

void checkAffineP1Cell(int spatial_dim, CellShape shape, const std::vector<real_t>& coordinates,
                       Real measure, const std::vector<std::array<Real, 3>>& gradients)
{
    const auto mesh = singleCellMesh(spatial_dim, shape, coordinates);
    MeshAccess access(*mesh);
    spaces::H1Space space(access.getCellType(0), 1);
    const auto n = static_cast<GlobalIndex>(space.dofs_per_element());
    auto dofs = createSingleCellDofMap(n);
    StandardAssembler assembler;
    assembler.setDofMap(dofs);
    DenseMatrixView stiffness(n);
    DenseVectorView load(n);
    PoissonKernel poisson(1.0);
    ASSERT_TRUE(assembler.assembleBoth(access, space, space, poisson, stiffness, load).success);
    for (GlobalIndex i = 0; i < n; ++i) {
        EXPECT_NEAR(load.getVectorEntry(i), measure / n, 1e-12);
        for (GlobalIndex j = 0; j < n; ++j) {
            const auto dot = std::inner_product(gradients[i].begin(), gradients[i].end(),
                                                gradients[j].begin(), Real{0});
            EXPECT_NEAR(stiffness.getMatrixEntry(i, j), measure * dot, 1e-12);
        }
    }

    // The individual Cartesian derivatives also distinguish a tangential
    // gradient from a rotated vector with the same inner products.
    forms::FormCompiler compiler;
    const auto v = forms::TestFunction(space, "v");
    for (int d = 0; d < spatial_dim; ++d) {
        forms::FormKernel derivative(compiler.compileLinear(forms::grad(v).component(d).dx()));
        DenseVectorView result(n);
        ASSERT_TRUE(assembler.assembleVector(access, space, derivative, result).success);
        for (GlobalIndex i = 0; i < n; ++i) {
            EXPECT_NEAR(result.getVectorEntry(i), measure * gradients[i][d], 1e-12);
        }
    }
}

} // namespace

TEST(StandardAssemblerEmbedded, TiltedSegments)
{
    checkAffineP1Cell(2, {CellFamily::Line, 2, 1}, {-1, -2, 1, 2}, 2 * std::sqrt(5.0),
                      {{-0.1, -0.2, 0}, {0.1, 0.2, 0}});
    checkAffineP1Cell(3, {CellFamily::Line, 2, 1}, {-1, -2, -3, 1, 2, 3}, 2 * std::sqrt(14.0),
                      {{-1./28, -2./28, -3./28}, {1./28, 2./28, 3./28}});
}

TEST(StandardAssemblerEmbedded, TiltedTriangle)
{
    checkAffineP1Cell(3, {CellFamily::Triangle, 3, 1}, {0, 0, 0, 1, 2, 3, 0, 1, 2},
                      std::sqrt(6.0) / 2,
                      {{0.5, 0, -0.5}, {5./6, 2./6, -1./6}, {-8./6, -2./6, 4./6}});
}

TEST(StandardAssemblerEmbedded, FullDimensionalTriangle)
{
    checkAffineP1Cell(2, {CellFamily::Triangle, 3, 1}, {0, 0, 1, 2, 0, 1}, 0.5,
                      {{1, -1, 0}, {1, 0, 0}, {-2, 1, 0}});
}

TEST(StandardAssemblerEmbedded, CurvedQuadraticLineWithLinearField)
{
    // x(s) = (s, s^2/4, s), -1 <= s <= 1. The length integrates
    // sqrt(2 + s^2/4) and the two diagonal stiffnesses integrate its reciprocal / 4.
    const auto mesh = singleCellMesh(3, {CellFamily::Line, 2, 2},
                                     {-1, 0.25, -1, 1, 0.25, 1, 0, 0, 0});
    MeshAccess access(*mesh);
    spaces::H1Space space(ElementType::Line2, 1);
    auto dofs = createSingleCellDofMap(2);
    StandardAssembler assembler;
    assembler.setDofMap(dofs);
    PoissonKernel poisson(1.0);
    poisson.setCellRuleSpace(std::make_shared<spaces::H1Space>(ElementType::Line2, 10));
    DenseMatrixView stiffness(2);
    DenseVectorView load(2);
    ASSERT_TRUE(assembler.assembleBoth(access, space, space, poisson, stiffness, load).success);
    const Real a = std::asinh(1 / std::sqrt(8.0));
    for (GlobalIndex i = 0; i < 2; ++i) {
        EXPECT_NEAR(load.getVectorEntry(i), (1.5 + 4 * a) / 2, 1e-12);
        EXPECT_NEAR(stiffness.getMatrixEntry(i, i), a, 1e-12);
        EXPECT_NEAR(stiffness.getMatrixEntry(i, 1 - i), -a, 1e-12);
    }
}

TEST(StandardAssemblerEmbedded, CurvedQuadraticSurfaceWithBilinearField)
{
    // (s,t,s^2/4) has area density sqrt(1+s^2/4). The energy of u=x=s
    // integrates the reciprocal density on [-1,1]^2.
    const auto mesh = singleCellMesh(3, {CellFamily::Quad, 4, 2},
        {-1, -1, 0.25, 1, -1, 0.25, 1, 1, 0.25, -1, 1, 0.25,
          0, -1, 0,    1,  0, 0.25, 0, 1, 0,    -1, 0, 0.25, 0, 0, 0});
    MeshAccess access(*mesh);
    spaces::H1Space space(ElementType::Quad4, 1);
    auto dofs = createSingleCellDofMap(4);
    StandardAssembler assembler;
    assembler.setDofMap(dofs);
    PoissonKernel poisson(1.0);
    poisson.setCellRuleSpace(std::make_shared<spaces::H1Space>(ElementType::Quad4, 10));
    DenseMatrixView stiffness(4);
    DenseVectorView load(4);
    ASSERT_TRUE(assembler.assembleBoth(access, space, space, poisson, stiffness, load).success);
    const Real a = std::asinh(0.5);
    const std::array<Real, 4> x{-1, 1, 1, -1};
    Real energy = 0;
    for (GlobalIndex i = 0; i < 4; ++i) {
        EXPECT_NEAR(load.getVectorEntry(i), (std::sqrt(1.25) + 2 * a) / 2, 1e-12);
        for (GlobalIndex j = 0; j < 4; ++j) {
            energy += x[i] * stiffness.getMatrixEntry(i, j) * x[j];
        }
    }
    EXPECT_NEAR(energy, 8 * a, 1e-12);
}

TEST(StandardAssemblerEmbedded, MovingTriangleReferenceAndCurrentArea)
{
    const auto mesh = singleCellMesh(3, {CellFamily::Triangle, 3, 1},
                                     {0, 0, 0, 1, 0, 0, 0, 1, 0});
    mesh->base().set_current_coords({0, 0, 0, 1, 2, 3, 0, 1, 2});
    mesh->base().use_current_configuration();
    MeshAccess access(*mesh);
    spaces::H1Space space(ElementType::Triangle3, 1);
    auto dofs = createSingleCellDofMap(3);
    StandardAssembler assembler;
    assembler.setDofMap(dofs);
    const auto v = forms::TestFunction(space, "v");
    forms::FormCompiler compiler;
    forms::FormKernel reference_area(compiler.compileLinear(
        (v * forms::referenceMeasure() / forms::currentMeasure()).dx()));
    DenseVectorView reference(3);
    ASSERT_TRUE(assembler.assembleVector(access, space, reference_area, reference).success);
    SourceKernel source(1.0);
    DenseVectorView current(3);
    ASSERT_TRUE(assembler.assembleVector(access, space, source, current).success);
    for (GlobalIndex i = 0; i < 3; ++i) {
        EXPECT_NEAR(reference.getVectorEntry(i), 1./6, 1e-12);
        EXPECT_NEAR(current.getVectorEntry(i), std::sqrt(6.0) / 6, 1e-12);
    }
}

namespace {

template<class Container = forms::MixedBlockKernelSet>
void checkMixedBlockIntegrals(int spatial_dim, CellShape shape,
                              const std::vector<std::array<Real, 2>>& vertices,
                              const std::vector<Real>& expected_load,
                              const std::vector<Real>& expected_derivative,
                              const std::vector<Real>& expected_hessian,
                              bool moving_surface = false, int threads = 2,
                              std::vector<Real>* assembled_vector = nullptr)
{
    // Each cell is translated in y and has its own DOFs; with more than one
    // OpenMP thread the mixed-block path computes its batches on threads.
    // `assembled_vector`, when given, receives the assembled global vector.
    constexpr GlobalIndex cells = 256;
    const auto n = static_cast<LocalIndex>(vertices.size());
    const GlobalIndex count = cells * n;
    auto base = std::make_shared<MeshBase>();
    std::vector<real_t> coords;
    std::vector<Real> y;
    std::vector<index_t> nodes(count);
    std::vector<offset_t> offsets{0};
    std::iota(nodes.begin(), nodes.end(), index_t{0});
    dofs::DofMap dofs(cells, count, n);
    for (GlobalIndex c = 0; c < cells; ++c) {
        std::vector<GlobalIndex> local(n);
        std::iota(local.begin(), local.end(), c * n);
        dofs.setCellDofs(c, local);
        offsets.push_back(static_cast<offset_t>((c + 1) * n));
        for (const auto& [x, local_y] : vertices) {
            coords.push_back(x);
            coords.push_back(local_y + 4 * c);
            if (spatial_dim == 3) coords.push_back(x);
            y.push_back(local_y);
        }
    }
    dofs.setNumDofs(count);
    dofs.setNumLocalDofs(count);
    dofs.finalize();
    base->build_from_arrays(spatial_dim, coords, offsets, nodes, std::vector<CellShape>(cells, shape));
    if (moving_surface) {
        // Take the tilted z=x surface to z=2x. Its area changes by sqrt(5/2).
        auto current = coords;
        for (std::size_t i = 2; i < current.size(); i += 3) current[i] *= 2;
        base->set_current_coords(current);
        base->use_current_configuration();
    }
    base->finalize();
    const auto mesh = create_mesh(std::move(base));
    MeshAccess access(*mesh);
    spaces::H1Space space(access.getCellType(0), 1);

    forms::FormCompiler compiler;
    const auto v = forms::TestFunction(space, "v");
    const int direction = spatial_dim == 3 ? 2 : 0;
    const auto w = forms::FormExpr::constant(1) + 0.5 * forms::x().component(0);
    const auto y_field = forms::FormExpr::discreteField(17, space, "y");
    const auto x_squared = forms::x().component(0) * forms::x().component(0);
    const auto load_factor = moving_surface
        ? (forms::FormExpr::constant(1) + x_squared * x_squared) *
              forms::referenceMeasure() / forms::currentMeasure()
        : forms::grad(y_field).component(1);
    const std::array<std::shared_ptr<AssemblyKernel>, 4> kernels{
        std::make_shared<SourceKernel>(1.0),
        std::make_shared<forms::FormKernel>(
            compiler.compileLinear(forms::grad(v).component(direction).dx())),
        std::make_shared<forms::FormKernel>(
            compiler.compileLinear((w * forms::hessian(v).component(direction, 1)).dx())),
        std::make_shared<forms::FormKernel>(
            compiler.compileLinear((v * load_factor).dx()))};
    std::vector<typename Container::BlockSpec> blocks;
    for (std::size_t field = 0; field < kernels.size(); ++field) {
        typename Container::BlockSpec block;
        block.test_field = block.trial_field = static_cast<FieldId>(field);
        block.want_vector = true;
        block.fallback_kernel = kernels[field];
        block.test_space = block.trial_space = &space;
        block.row_dof_map = block.col_dof_map = &dofs;
        block.row_dof_offset = block.col_dof_offset = field * count;
        blocks.push_back(std::move(block));
    }
    Container mixed(std::move(blocks), nullptr, {});
    mixed.setResolved();
    if (moving_surface) {
        mixed.setCellRuleSpace(std::make_shared<spaces::H1Space>(ElementType::Triangle3, 4));
    }
    struct ResolvedVector : DenseVectorView {
        using DenseVectorView::DenseVectorView;
        const void* vectorLayoutHandle() const noexcept override { return this; }
    };
    ResolvedVector result(kernels.size() * count);
    FusedCellTerm term{.test_space = &space, .trial_space = &space, .kernel = &mixed,
                       .row_dof_map = &dofs, .col_dof_map = &dofs, .vector_view = &result,
                       .assemble_matrix = false, .assemble_vector = true};
    AssemblyOptions options;
    options.use_batching = true;
    options.batch_size = 8;
    StandardAssembler assembler(options);
    assembler.setDofMap(dofs);
    const FieldSolutionAccess field{.field = 17, .space = &space, .dof_map = &dofs,
        .coefficient_source = FieldSolutionAccess::CoefficientSource::PrescribedData,
        .prescribed_coefficients = y};
    assembler.setFieldSolutionAccess(std::span(&field, 1));
#ifdef _OPENMP
    const int previous_threads = omp_get_max_threads();
    omp_set_num_threads(threads);
#endif
    const auto assembled = assembler.assembleCellsFused(access, std::span(&term, 1));
#ifdef _OPENMP
    omp_set_num_threads(previous_threads);
#endif
    ASSERT_TRUE(assembled.success);
    if (assembled_vector != nullptr) {
        assembled_vector->resize(kernels.size() * static_cast<std::size_t>(count));
        for (std::size_t k = 0; k < assembled_vector->size(); ++k) {
            (*assembled_vector)[k] = result.getVectorEntry(static_cast<GlobalIndex>(k));
        }
    }
    std::array<Real, 4> max_error{};
    for (GlobalIndex i = 0; i < count; ++i) {
        // On the reference triangle the x^4 moments are 1/35 of its area
        // at the x=1 vertex and 3/35 at each of the other two vertices.
        const Real frame_load = moving_surface
            ? expected_load[i % n] * std::sqrt(2./5) * (i % n == 1 ? 38./35 : 44./35)
            : expected_load[i % n];
        const std::array<Real, 4> expected{expected_load[i % n], expected_derivative[i % n],
                                           expected_hessian[i % n], frame_load};
        for (std::size_t field = 0; field < kernels.size(); ++field) {
            const Real value = result.getVectorEntry(field * count + i);
            ASSERT_TRUE(std::isfinite(value));
            max_error[field] = std::max(max_error[field], std::abs(value - expected[field]));
        }
    }
    EXPECT_LT(max_error[0], 1e-11) << "constant source";
    EXPECT_LT(max_error[1], 1e-11) << "weak first derivative";
    EXPECT_LT(max_error[2], 1e-11) << "weighted mixed second derivative";
    EXPECT_LT(max_error[3], 1e-11) << (moving_surface ? "reference area" : "gradient of interpolated y");
}

} // namespace

TEST(StandardAssemblerEmbedded, ColoredMixedBlocksOnTiltedTriangles)
{
    const Real scale = std::sqrt(2.0);
    checkMixedBlockIntegrals(3, {CellFamily::Triangle, 3, 1}, {{-1, -1}, {1, -1}, {-1, 1}},
                             {2 * scale / 3, 2 * scale / 3, 2 * scale / 3},
                             {-1 / scale, 1 / scale, 0}, {0, 0, 0});
}

TEST(StandardAssemblerEmbedded, MixedBlocksIntegrateMovingReferenceAndCurrentTriangles)
{
    const Real stretch = std::sqrt(5.0);
    for (int threads : {1, 2}) {
        SCOPED_TRACE(threads);
        checkMixedBlockIntegrals(3, {CellFamily::Triangle, 3, 1}, {{-1, -1}, {1, -1}, {-1, 1}},
                                 {2 * stretch / 3, 2 * stretch / 3, 2 * stretch / 3},
                                 {-2 / stretch, 2 / stretch, 0}, {0, 0, 0}, true, threads);
        checkMixedBlockIntegrals<forms::MonolithicCellKernel>(
            3, {CellFamily::Triangle, 3, 1}, {{-1, -1}, {1, -1}, {-1, 1}},
            {2 * stretch / 3, 2 * stretch / 3, 2 * stretch / 3},
            {-2 / stretch, 2 / stretch, 0}, {0, 0, 0}, true, threads);
    }
}

TEST(StandardAssemblerEmbedded, MixedBlocksOnNonAffineTrapezoids)
{
    // x=s, y=t*(1+s/2): det(dx/d(s,t)) varies even though the geometry is Q1.
    // Setting z=x stretches area by sqrt(2) and splits the x derivative between x and z.
    for (int spatial_dim : {2, 3}) {
        SCOPED_TRACE(spatial_dim);
        const Real scale = spatial_dim == 3 ? std::sqrt(2.0) : 1.0;
        checkMixedBlockIntegrals(spatial_dim, {CellFamily::Quad, 4, 1},
                                 {{-1, -0.5}, {1, -1.5}, {1, 1.5}, {-1, 0.5}},
                                 {5 * scale / 6, 7 * scale / 6, 7 * scale / 6, 5 * scale / 6},
                                 {-1 / scale, 1 / scale, 1 / scale, -1 / scale},
                                 {1.5 / scale, -0.5 / scale, 0.5 / scale, -1.5 / scale});
    }
}

TEST(StandardAssemblerFaces, FieldGradientUsesEachSidesOwnMappingOnMixedAffineFacets)
{
    // The trapezoid x=s, y=t*(1+s/2) and a rectangle share the edge x=1.
    // The interpolated field Y=y has Cartesian gradient (0,1) on both sides.
    const std::vector<real_t> xy{-1,-0.5, 1,-1.5, 1,1.5, -1,0.5, 2,-1.5, 2,1.5};
    for (bool trapezoid_first : {true, false}) {
        SCOPED_TRACE(trapezoid_first);
        const std::vector<index_t> nodes = trapezoid_first
            ? std::vector<index_t>{0,1,2,3, 1,4,5,2}
            : std::vector<index_t>{1,4,5,2, 0,1,2,3};
        auto base = std::make_shared<MeshBase>();
        base->build_from_arrays(2, xy, {0,4,8}, nodes, std::vector<CellShape>(2, {CellFamily::Quad,4,1}));
        base->finalize();
        const auto mesh = create_mesh(std::move(base));
        MeshAccess access(*mesh);
        ASSERT_EQ(access.numInteriorFaces(), 1);
        spaces::H1Space space(ElementType::Quad4, 1);
        auto dofs = createTwoCellDisjointDofMap(4);
        std::vector<Real> y;
        for (const auto node : nodes) y.push_back(xy[2 * node + 1]);
        const FieldSolutionAccess field{.field = 17, .space = &space, .dof_map = &dofs,
            .coefficient_source = FieldSolutionAccess::CoefficientSource::PrescribedData,
            .prescribed_coefficients = y};
        struct FieldDerivativeLoad final : AssemblyKernel {
            RequiredData getRequiredData() const override {
                return RequiredData::BasisValues | RequiredData::IntegrationWeights;
            }
            std::vector<FieldRequirement> fieldRequirements() const override {
                return {{17, RequiredData::SolutionGradients}};
            }
            bool hasInteriorFace() const noexcept override { return true; }
            void computeCell(const AssemblyContext&, KernelOutput&) override {}
            void computeInteriorFace(const AssemblyContext& minus, const AssemblyContext& plus,
                                     KernelOutput& minus_out, KernelOutput& plus_out,
                                     KernelOutput&, KernelOutput&) override {
                const auto integrate = [](const AssemblyContext& ctx, KernelOutput& out) {
                    out.reserve(ctx.numTestDofs(), ctx.numTrialDofs(), false, true);
                    for (LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
                        const auto derivative = ctx.fieldGradient(17, q);
                        for (LocalIndex i = 0; i < ctx.numTestDofs(); ++i) {
                            out.vectorEntry(i) += (derivative[0] + derivative[1]) *
                                ctx.basisValue(i, q) * ctx.integrationWeight(q);
                        }
                    }
                };
                integrate(minus, minus_out);
                integrate(plus, plus_out);
            }
        } kernel;
        StandardAssembler assembler;
        assembler.setDofMap(dofs);
        assembler.setFieldSolutionAccess(std::span(&field, 1));
        TestDenseSystemView output(8);
        const auto result = assembler.assembleInteriorFaces(access, space, space, kernel, output, &output);
        ASSERT_EQ(result.interior_faces_assembled, 1);
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            EXPECT_NEAR(output.getVectorEntry(i), nodes[i] == 1 || nodes[i] == 2 ? 1.5 : 0, 1e-12);
        }
    }
}

// ============================================================================
// StandardAssembler Edge Case Tests
// ============================================================================

namespace {

class EmptyMeshAccess final : public IMeshAccess {
public:
    [[nodiscard]] GlobalIndex numCells() const override { return 0; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 0; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return false; }
    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override { return ElementType::Unknown; }

    void getCellNodes(GlobalIndex /*cell_id*/, std::vector<GlobalIndex>& nodes) const override { nodes.clear(); }
    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex /*node_id*/) const override { return {0.0, 0.0, 0.0}; }
    void getCellCoordinates(GlobalIndex /*cell_id*/, std::vector<std::array<Real, 3>>& coords) const override { coords.clear(); }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex /*face_id*/,
                                               GlobalIndex /*cell_id*/) const override {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override { return 0; }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex /*face_id*/) const override {
        return {-1, -1};
    }

    void forEachCell(std::function<void(GlobalIndex)> /*callback*/) const override {}
    void forEachOwnedCell(std::function<void(GlobalIndex)> /*callback*/) const override {}
    void forEachBoundaryFace(int /*marker*/,
                             std::function<void(GlobalIndex, GlobalIndex)> /*callback*/) const override {}
    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override {}
};

class ConfigurableSingleTetraMeshAccess final : public IMeshAccess {
public:
    ConfigurableSingleTetraMeshAccess(std::array<std::array<Real, 3>, 4> nodes,
                                      std::array<GlobalIndex, 4> cell_nodes)
        : nodes_(std::move(nodes))
        , cell_nodes_(std::move(cell_nodes))
    {
    }

    void setNodes(std::array<std::array<Real, 3>, 4> nodes)
    {
        nodes_ = std::move(nodes);
        ++geometry_revision_;
    }

    [[nodiscard]] bool revisionTrackingAvailable() const override { return true; }
    [[nodiscard]] std::uint64_t geometryRevision() const override { return geometry_revision_; }
    [[nodiscard]] bool cellIdsAreDense() const override { return true; }

    void resetCoordinateQueryCount() const noexcept { coordinate_query_count_ = 0; }
    [[nodiscard]] std::size_t coordinateQueryCount() const noexcept { return coordinate_query_count_; }

    [[nodiscard]] GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return true; }
    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override { return ElementType::Tetra4; }

    void getCellNodes(GlobalIndex /*cell_id*/, std::vector<GlobalIndex>& nodes) const override {
        nodes.assign(cell_nodes_.begin(), cell_nodes_.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex /*cell_id*/,
                            std::vector<std::array<Real, 3>>& coords) const override {
        ++coordinate_query_count_;
        coords.resize(4);
        for (std::size_t i = 0; i < 4; ++i) {
            coords[i] = nodes_.at(static_cast<std::size_t>(cell_nodes_[i]));
        }
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex /*face_id*/,
                                               GlobalIndex /*cell_id*/) const override {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override { return 0; }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex /*face_id*/) const override {
        return {-1, -1};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }
    void forEachBoundaryFace(int /*marker*/,
                             std::function<void(GlobalIndex, GlobalIndex)> /*callback*/) const override {}
    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override {}

private:
    std::array<std::array<Real, 3>, 4> nodes_{};
    std::array<GlobalIndex, 4> cell_nodes_{};
    std::uint64_t geometry_revision_{0};
    mutable std::size_t coordinate_query_count_{0};
};

interfaces::LevelSetInterfaceDomain makeReferencePlaneInterfaceDomain(int marker)
{
    interfaces::CutInterfaceDomainRequest request;
    request.source = interfaces::LevelSetInterfaceSource::fromField(FieldId{1}, 0u, 1u);
    request.interface_marker = marker;
    request.quadrature_order = 0;
    request.interface_quadrature_order = 0;
    request.volume_quadrature_order = 0;

    interfaces::LevelSetInterfaceDomain domain(request);
    interfaces::CutInterfaceFragment fragment;
    fragment.interface_marker = marker;
    fragment.parent_cell = 0;
    fragment.local_fragment_index = 0;
    fragment.stable_id = 1;
    fragment.kind = interfaces::CutInterfaceFragmentKind::Polygon;
    fragment.measure = std::sqrt(Real{3.0}) / Real{8.0};
    fragment.normal = {{
        Real{1.0} / std::sqrt(Real{3.0}),
        Real{1.0} / std::sqrt(Real{3.0}),
        Real{1.0} / std::sqrt(Real{3.0}),
    }};
    interfaces::CutInterfaceQuadraturePoint qp;
    qp.point = {{Real{1.0} / Real{6.0}, Real{1.0} / Real{6.0}, Real{1.0} / Real{6.0}}};
    qp.parent_coordinate = qp.point;
    qp.normal = fragment.normal;
    qp.weight = fragment.measure;
    fragment.quadrature_points.push_back(qp);
    const auto interface_normal = fragment.normal;
    domain.addFragment(std::move(fragment));

    interfaces::CutInterfaceVolumeRegion negative_region;
    negative_region.interface_marker = marker;
    negative_region.parent_cell = 0;
    negative_region.local_region_index = 0;
    negative_region.stable_id = 2;
    negative_region.side = geometry::CutIntegrationSide::Negative;
    negative_region.measure = Real{0.05};
    negative_region.parent_measure = Real{1.0} / Real{6.0};
    negative_region.volume_fraction =
        negative_region.measure / negative_region.parent_measure;
    negative_region.centroid = {{Real{0.1}, Real{0.1}, Real{0.1}}};
    negative_region.normal = interface_normal;
    domain.addVolumeRegion(std::move(negative_region));

    interfaces::CutInterfaceVolumeRegion positive_region;
    positive_region.interface_marker = marker;
    positive_region.parent_cell = 0;
    positive_region.local_region_index = 1;
    positive_region.stable_id = 3;
    positive_region.side = geometry::CutIntegrationSide::Positive;
    positive_region.measure = Real{0.10};
    positive_region.parent_measure = Real{1.0} / Real{6.0};
    positive_region.volume_fraction =
        positive_region.measure / positive_region.parent_measure;
    positive_region.centroid = {{Real{0.3}, Real{0.1}, Real{0.1}}};
    positive_region.normal = interface_normal;
    domain.addVolumeRegion(std::move(positive_region));

    return domain;
}

interfaces::GeneratedInterfaceBoundaryIntersectionDomain
makeReferencePointContactDomain(int marker,
                                const std::array<Real, 3>& point,
                                const std::array<Real, 3>& normal)
{
    interfaces::GeneratedInterfaceBoundaryIntersectionRequest request;
    request.source =
        interfaces::LevelSetInterfaceSource::fromField(FieldId{11}, 0u, 1u);
    request.generated_domain_id = "unit-reference-contact-point";
    request.interface_marker = marker + 1000;
    request.boundary_marker = 17;
    request.intersection_marker = marker;
    request.frame = geometry::CutGeometryFrame::Reference;

    interfaces::GeneratedInterfaceBoundaryIntersectionDomain domain(request);
    interfaces::GeneratedInterfaceBoundaryIntersectionFragment fragment;
    fragment.parent_cell = 0;
    fragment.parent_face = 0;
    fragment.kind =
        interfaces::GeneratedInterfaceBoundaryIntersectionKind::Point;
    fragment.measure = Real{1.0};
    fragment.interface_normal = normal;
    fragment.quadrature_points.push_back(
        interfaces::GeneratedInterfaceBoundaryIntersectionQuadraturePoint{
            .point = point,
            .parent_coordinate = point,
            .interface_normal = normal,
            .weight = Real{1.0},
            .reference_measure_factor = Real{1.0}});
    domain.addFragment(std::move(fragment));
    return domain;
}

interfaces::GeneratedInterfaceBoundaryIntersectionDomain
makeReferenceLineContactDomain(int marker,
                               const std::array<Real, 3>& a,
                               const std::array<Real, 3>& b,
                               const std::array<Real, 3>& normal)
{
    interfaces::GeneratedInterfaceBoundaryIntersectionRequest request;
    request.source =
        interfaces::LevelSetInterfaceSource::fromField(FieldId{12}, 0u, 1u);
    request.generated_domain_id = "unit-reference-contact-line";
    request.interface_marker = marker + 1000;
    request.boundary_marker = 18;
    request.intersection_marker = marker;
    request.frame = geometry::CutGeometryFrame::Reference;

    const std::array<Real, 3> delta{
        {b[0] - a[0], b[1] - a[1], b[2] - a[2]}};
    const Real reference_length =
        std::sqrt(delta[0] * delta[0] + delta[1] * delta[1] +
                  delta[2] * delta[2]);
    const std::array<Real, 3> tangent{
        {delta[0] / reference_length,
         delta[1] / reference_length,
         delta[2] / reference_length}};
    const std::array<Real, 3> midpoint{
        {(a[0] + b[0]) * Real{0.5},
         (a[1] + b[1]) * Real{0.5},
         (a[2] + b[2]) * Real{0.5}}};

    interfaces::GeneratedInterfaceBoundaryIntersectionDomain domain(request);
    interfaces::GeneratedInterfaceBoundaryIntersectionFragment fragment;
    fragment.parent_cell = 0;
    fragment.parent_face = 0;
    fragment.kind =
        interfaces::GeneratedInterfaceBoundaryIntersectionKind::Segment;
    fragment.measure = reference_length;
    fragment.interface_normal = normal;
    fragment.tangent = tangent;
    fragment.quadrature_points.push_back(
        interfaces::GeneratedInterfaceBoundaryIntersectionQuadraturePoint{
            .point = midpoint,
            .parent_coordinate = midpoint,
            .interface_normal = normal,
            .tangent = tangent,
            .weight = reference_length,
            .reference_measure_factor = reference_length});
    domain.addFragment(std::move(fragment));
    return domain;
}

CutIntegrationContext makeTwoCellReferenceCutVolumeContext(int marker)
{
    CutIntegrationContext context;
    for (GlobalIndex cell = 0; cell < 2; ++cell) {
        geometry::CutQuadraturePoint qp;
        qp.point = {{Real{0.10} + Real{0.05} * static_cast<Real>(cell),
                     Real{0.10},
                     Real{0.10}}};
        qp.parent_coordinate = qp.point;
        qp.normal = {{Real{1.0}, Real{0.0}, Real{0.0}}};
        qp.weight = Real{0.02} + Real{0.01} * static_cast<Real>(cell);

        geometry::CutQuadratureRule rule;
        rule.kind = geometry::CutQuadratureKind::Volume;
        rule.side = geometry::CutIntegrationSide::Negative;
        rule.points.push_back(qp);
        rule.measure = qp.weight;
        rule.parent_measure = Real{1.0} / Real{6.0};
        rule.volume_fraction = rule.measure / rule.parent_measure;
        rule.exact_polynomial_order = 1;
        rule.provenance.parent_entity = cell;
        rule.provenance.marker = marker;
        rule.provenance.cut_topology_revision = 11u + static_cast<std::uint64_t>(cell);
        rule.provenance.predicate_policy_key = 19u;
        rule.provenance.source_value_revision = 23u;

        CutCellAssemblyMetadata metadata;
        metadata.cell = cell;
        metadata.parent_entity = cell;
        metadata.volume_fraction = rule.volume_fraction;
        metadata.side = rule.side;
        metadata.provenance_id = "unit-cut-volume-cache";
        metadata.cut_topology_id = "unit-cut-volume-cache-" + std::to_string(cell);
        metadata.revision_key = rule.provenance.cut_topology_revision;
        metadata.cut_topology_revision = rule.provenance.cut_topology_revision;
        metadata.quadrature_policy_key = rule.provenance.predicate_policy_key;
        metadata.source_value_revision = rule.provenance.source_value_revision;

        context.addGeneratedVolumeRule(marker, std::move(metadata), std::move(rule));
    }
    return context;
}

CutIntegrationContext makeSingleCellReferenceCutVolumeContext(int marker)
{
    CutIntegrationContext context;
    geometry::CutQuadraturePoint qp;
    qp.point = {{Real{0.10}, Real{0.10}, Real{0.10}}};
    qp.parent_coordinate = qp.point;
    qp.normal = {{Real{1.0}, Real{0.0}, Real{0.0}}};
    qp.weight = Real{0.02};

    geometry::CutQuadratureRule rule;
    rule.kind = geometry::CutQuadratureKind::Volume;
    rule.side = geometry::CutIntegrationSide::Negative;
    rule.points.push_back(qp);
    rule.measure = qp.weight;
    rule.parent_measure = Real{1.0} / Real{6.0};
    rule.volume_fraction = rule.measure / rule.parent_measure;
    rule.exact_polynomial_order = 1;
    rule.provenance.parent_entity = 0;
    rule.provenance.marker = marker;
    rule.provenance.cut_topology_revision = 31u;
    rule.provenance.predicate_policy_key = 37u;
    rule.provenance.source_value_revision = 41u;

    CutCellAssemblyMetadata metadata;
    metadata.cell = 0;
    metadata.parent_entity = 0;
    metadata.volume_fraction = rule.volume_fraction;
    metadata.side = rule.side;
    metadata.provenance_id = "unit-single-cut-volume-cache";
    metadata.cut_topology_id = "unit-single-cut-volume-cache";
    metadata.revision_key = rule.provenance.cut_topology_revision;
    metadata.cut_topology_revision = rule.provenance.cut_topology_revision;
    metadata.quadrature_policy_key = rule.provenance.predicate_policy_key;
    metadata.source_value_revision = rule.provenance.source_value_revision;

    context.addGeneratedVolumeRule(marker, std::move(metadata), std::move(rule));
    return context;
}

TEST(StandardAssemblerCutVolumes,
     UniformlySmallShapeRegularTetrahedronUsesScaleConditionedCellInverse)
{
    constexpr int marker = 410;
    constexpr Real scale = Real(1.0e-8);
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{scale, 0.0, 0.0},
            std::array<Real, 3>{0.0, scale, 0.0},
            std::array<Real, 3>{0.0, 0.0, scale},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);
    auto dof_map = createSingleCellDofMap(4);
    auto cut_context = makeSingleCellReferenceCutVolumeContext(marker);
    TestDenseSystemView system(4);
    StiffnessKernel kernel;

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    const auto result = assembler.assembleCutVolumes(
        mesh,
        cut_context,
        marker,
        geometry::CutIntegrationSide::Negative,
        space,
        space,
        kernel,
        &system,
        &system,
        /*assemble_matrix=*/true,
        /*assemble_vector=*/true);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 1);
    for (const Real value : system.matrix()) {
        EXPECT_TRUE(std::isfinite(value));
    }
    for (const Real value : system.vectorData()) {
        EXPECT_TRUE(std::isfinite(value));
    }

    // At the single reference cut point, J = scale I and w_phys = 0.02 scale^3.
    // The (1,1) stiffness entry is therefore w_phys / scale^2.
    ASSERT_EQ(system.matrix().size(), 16u);
    EXPECT_NEAR(system.matrix()[5], Real(0.02) * scale, Real(1.0e-22));
}

// A kernel that asks for a cell rule of higher polynomial exactness than a
// clipped cut-volume rule advertises (degree 1) is not integrated with it, on
// the single-kernel and on the fused path.
TEST(StandardAssemblerCutVolumes, RejectsARuleLessExactThanTheKernelRequests)
{
    constexpr int marker = 412;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{1.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 1.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 1.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);
    auto dof_map = createSingleCellDofMap(4);
    const auto cut_context = makeSingleCellReferenceCutVolumeContext(marker);
    for (const bool fused : {false, true}) {
        for (const int minimum_order : {1, 2}) {
            SCOPED_TRACE(::testing::Message() << "fused=" << fused << " minimum_order=" << minimum_order);
            TestDenseSystemView system(4);
            StiffnessKernel kernel;
            kernel.setMinimumCellQuadratureOrder(minimum_order);
            StandardAssembler assembler;
            assembler.setDofMap(dof_map);
            const auto assemble = [&] {
                if (!fused) {
                    return assembler.assembleCutVolumes(mesh, cut_context, marker,
                                                        geometry::CutIntegrationSide::Negative, space, space,
                                                        kernel, &system, &system, true, true);
                }
                FusedCellTerm term;
                term.test_space = &space;
                term.trial_space = &space;
                term.kernel = &kernel;
                term.row_dof_map = &dof_map;
                term.col_dof_map = &dof_map;
                term.matrix_view = &system;
                term.vector_view = &system;
                term.assemble_matrix = true;
                term.assemble_vector = true;
                return assembler.assembleCutVolumesFused(mesh, cut_context, marker,
                                                         geometry::CutIntegrationSide::Negative,
                                                         std::span<const FusedCellTerm>(&term, 1));
            };
            if (minimum_order <= 1) {
                EXPECT_TRUE(assemble().success);
            } else {
                EXPECT_THROW((void)assemble(), FEException);
            }
        }
    }
}

TEST(StandardAssemblerCutVolumes, ReusesCutVolumeBasisCacheWithinEntryCap)
{
    constexpr int marker = 411;
    MockMeshAccess mesh;
    auto dof_map = createTestDofMap();
    MockFunctionSpace space;
    auto cut_context = makeTwoCellReferenceCutVolumeContext(marker);

    AssemblyOptions options;
    options.cut_volume_basis_cache_max_entries = 2u;
    StandardAssembler assembler(options);
    assembler.setDofMap(dof_map);
    TestDenseSystemView system(5);
    MassKernel kernel;

    auto result = assembler.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative, space, space, kernel,
        &system, &system, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 2);

    auto diagnostics = assembler.cutVolumeBasisCacheDiagnostics();
    EXPECT_EQ(diagnostics.max_entries, 2u);
    EXPECT_EQ(diagnostics.entries, 2u);
    EXPECT_EQ(diagnostics.high_watermark, 2u);
    EXPECT_EQ(diagnostics.hits, 0u);
    EXPECT_EQ(diagnostics.misses, 2u);
    EXPECT_EQ(diagnostics.insertions, 2u);
    EXPECT_EQ(diagnostics.evictions, 0u);

    assembler.resetCutVolumeBasisCacheDiagnostics();
    system.zero();
    result = assembler.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative, space, space, kernel,
        &system, &system, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);

    diagnostics = assembler.cutVolumeBasisCacheDiagnostics();
    EXPECT_EQ(diagnostics.entries, 2u);
    EXPECT_EQ(diagnostics.high_watermark, 2u);
    EXPECT_EQ(diagnostics.hits, 2u);
    EXPECT_EQ(diagnostics.misses, 0u);
    EXPECT_EQ(diagnostics.insertions, 0u);
    EXPECT_EQ(diagnostics.evictions, 0u);
}

TEST(StandardAssemblerCutVolumes, ReusesCutVolumeBasisCacheAcrossCompatibleKernels)
{
    constexpr int marker = 413;
    MockMeshAccess mesh;
    auto dof_map = createTestDofMap();
    MockFunctionSpace space;
    auto cut_context = makeTwoCellReferenceCutVolumeContext(marker);

    AssemblyOptions options;
    options.cut_volume_basis_cache_max_entries = 2u;
    StandardAssembler assembler(options);
    assembler.setDofMap(dof_map);
    TestDenseSystemView system(5);
    MassKernel mass_kernel;
    StiffnessKernel stiffness_kernel;

    auto result = assembler.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative,
        space, space, mass_kernel,
        &system, &system, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    auto diagnostics = assembler.cutVolumeBasisCacheDiagnostics();
    EXPECT_EQ(diagnostics.misses, 2u);
    EXPECT_EQ(diagnostics.insertions, 2u);
    EXPECT_EQ(diagnostics.hits, 0u);

    assembler.resetCutVolumeBasisCacheDiagnostics();
    system.zero();
    result = assembler.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative,
        space, space, stiffness_kernel,
        &system, &system, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);

    diagnostics = assembler.cutVolumeBasisCacheDiagnostics();
    EXPECT_EQ(diagnostics.entries, 2u);
    EXPECT_EQ(diagnostics.hits, 2u);
    EXPECT_EQ(diagnostics.misses, 0u);
    EXPECT_EQ(diagnostics.insertions, 0u);
    EXPECT_EQ(diagnostics.evictions, 0u);
}

TEST(StandardAssemblerCutVolumes, ReusesCutVolumeGeometryAcrossCompatibleKernels)
{
    constexpr int marker = 416;
    CountingMockMeshAccess mesh;
    auto dof_map = createTestDofMap();
    MockFunctionSpace space;
    auto cut_context = makeTwoCellReferenceCutVolumeContext(marker);

    AssemblyOptions options;
    options.cut_volume_basis_cache_max_entries = 2u;
    StandardAssembler assembler(options);
    assembler.setDofMap(dof_map);
    TestDenseSystemView system(5);
    MassKernel mass_kernel;
    StiffnessKernel stiffness_kernel;

    auto result = assembler.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative,
        space, space, mass_kernel,
        &system, &system, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 2);
    const int first_coordinate_calls = mesh.cellCoordinateCalls();
    EXPECT_EQ(first_coordinate_calls, 2);

    system.zero();
    result = assembler.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative,
        space, space, stiffness_kernel,
        &system, &system, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 2);
    EXPECT_EQ(mesh.cellCoordinateCalls(), first_coordinate_calls);
}

TEST(StandardAssemblerCutVolumes, EvictsLeastRecentCutVolumeBasisCacheEntryAtCap)
{
    constexpr int marker = 412;
    MockMeshAccess mesh;
    auto dof_map = createTestDofMap();
    MockFunctionSpace space;
    auto cut_context = makeTwoCellReferenceCutVolumeContext(marker);

    AssemblyOptions options;
    options.cut_volume_basis_cache_max_entries = 1u;
    StandardAssembler assembler(options);
    assembler.setDofMap(dof_map);
    TestDenseSystemView system(5);
    MassKernel kernel;

    const auto result = assembler.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative, space, space, kernel,
        &system, &system, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 2);

    const auto diagnostics = assembler.cutVolumeBasisCacheDiagnostics();
    EXPECT_EQ(diagnostics.max_entries, 1u);
    EXPECT_EQ(diagnostics.entries, 1u);
    EXPECT_EQ(diagnostics.high_watermark, 1u);
    EXPECT_EQ(diagnostics.hits, 0u);
    EXPECT_EQ(diagnostics.misses, 2u);
    EXPECT_EQ(diagnostics.insertions, 2u);
    EXPECT_EQ(diagnostics.evictions, 1u);
}

TEST(StandardAssemblerCutVolumes, ReusesCutVolumeBasisCacheForProductSpace)
{
    constexpr int marker = 414;
    MockMeshAccess mesh;
    auto scalar_space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    spaces::ProductSpace product_space(scalar_space, /*components=*/2);
    const auto dofs_per_cell = static_cast<GlobalIndex>(product_space.dofs_per_element());
    auto dof_map = createTwoCellDisjointDofMap(dofs_per_cell);
    auto cut_context = makeTwoCellReferenceCutVolumeContext(marker);

    AssemblyOptions options;
    options.cut_volume_basis_cache_max_entries = 2u;
    StandardAssembler assembler(options);
    assembler.setDofMap(dof_map);
    TestDenseSystemView first(2 * dofs_per_cell);
    TestDenseSystemView second(2 * dofs_per_cell);
    MassKernel kernel;

    auto result = assembler.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative,
        product_space, product_space, kernel,
        &first, &first, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 2);
    auto diagnostics = assembler.cutVolumeBasisCacheDiagnostics();
    EXPECT_EQ(diagnostics.entries, 2u);
    EXPECT_EQ(diagnostics.misses, 2u);
    EXPECT_EQ(diagnostics.insertions, 2u);

    assembler.resetCutVolumeBasisCacheDiagnostics();
    result = assembler.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative,
        product_space, product_space, kernel,
        &second, &second, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    diagnostics = assembler.cutVolumeBasisCacheDiagnostics();
    EXPECT_EQ(diagnostics.entries, 2u);
    EXPECT_EQ(diagnostics.hits, 2u);
    EXPECT_EQ(diagnostics.misses, 0u);
    EXPECT_EQ(diagnostics.insertions, 0u);
    expectDenseSystemNear(second, first, 1e-12, "ProductSpace cut-volume basis cache reuse");
}

TEST(StandardAssemblerCutVolumes, ReusesCutVolumeBasisCacheForHDivVectorBasis)
{
    constexpr int marker = 415;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{1.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 1.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 1.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});
    spaces::HDivSpace hdiv_space(ElementType::Tetra4, /*order=*/0, BasisType::RaviartThomas);
    const auto dofs_per_cell = static_cast<GlobalIndex>(hdiv_space.dofs_per_element());
    auto dof_map = createSingleCellDofMap(dofs_per_cell);
    auto cut_context = makeSingleCellReferenceCutVolumeContext(marker);

    AssemblyOptions options;
    options.cut_volume_basis_cache_max_entries = 2u;
    StandardAssembler assembler(options);
    assembler.setDofMap(dof_map);
    TestDenseSystemView first(dofs_per_cell);
    TestDenseSystemView second(dofs_per_cell);
    HDivVectorBasisProbeKernel kernel;

    auto result = assembler.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative,
        hdiv_space, hdiv_space, kernel,
        &first, &first, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 1);
    auto diagnostics = assembler.cutVolumeBasisCacheDiagnostics();
    EXPECT_EQ(diagnostics.entries, 1u);
    EXPECT_EQ(diagnostics.misses, 1u);
    EXPECT_EQ(diagnostics.insertions, 1u);
    EXPECT_EQ(diagnostics.hits, 0u);

    assembler.resetCutVolumeBasisCacheDiagnostics();
    result = assembler.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative,
        hdiv_space, hdiv_space, kernel,
        &second, &second, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    diagnostics = assembler.cutVolumeBasisCacheDiagnostics();
    EXPECT_EQ(diagnostics.entries, 1u);
    EXPECT_EQ(diagnostics.hits, 1u);
    EXPECT_EQ(diagnostics.misses, 0u);
    EXPECT_EQ(diagnostics.insertions, 0u);
    EXPECT_EQ(diagnostics.evictions, 0u);
    expectDenseSystemNear(second, first, 1e-12, "H(div) vector cut-volume basis cache reuse");
}

// ---------------------------------------------------------------------------
// Per-epoch cut-volume integration cache
// ---------------------------------------------------------------------------

// One partial cut rule on cell 0 with five interior points. `point_shift`
// moves one point without changing any weight, measure or provenance key, so
// the context's content signature stays the same.
CutIntegrationContext makeEpochCacheCutVolumeContext(int marker,
                                                     std::uint64_t topology_revision = 51u,
                                                     Real point_shift = Real{0.0})
{
    const std::array<std::array<Real, 3>, 5> points{{
        {{Real{0.10}, Real{0.20}, Real{0.15}}},
        {{Real{0.30}, Real{0.10}, Real{0.20}}},
        {{Real{0.15}, Real{0.35}, Real{0.05}}},
        {{Real{0.20}, Real{0.20}, Real{0.30}}},
        {{Real{0.05}, Real{0.10}, Real{0.10}}},
    }};
    geometry::CutQuadratureRule rule;
    rule.kind = geometry::CutQuadratureKind::Volume;
    rule.side = geometry::CutIntegrationSide::Negative;
    for (std::size_t i = 0; i < points.size(); ++i) {
        geometry::CutQuadraturePoint qp;
        qp.point = points[i];
        if (i == 2u) {
            qp.point[0] += point_shift;
        }
        qp.parent_coordinate = qp.point;
        qp.normal = {{Real{0.0}, Real{0.0}, Real{1.0}}};
        qp.weight = Real{0.01} + Real{0.002} * static_cast<Real>(i);
        rule.measure += qp.weight;
        rule.points.push_back(qp);
    }
    rule.parent_measure = Real{1.0} / Real{6.0};
    rule.volume_fraction = rule.measure / rule.parent_measure;
    rule.exact_polynomial_order = 2;
    rule.provenance.parent_entity = 0;
    rule.provenance.marker = marker;
    rule.provenance.cut_topology_revision = topology_revision;
    rule.provenance.predicate_policy_key = 59u;
    rule.provenance.source_value_revision = 61u;

    CutCellAssemblyMetadata metadata;
    metadata.cell = 0;
    metadata.parent_entity = 0;
    metadata.volume_fraction = rule.volume_fraction;
    metadata.side = rule.side;
    metadata.provenance_id = "unit-cut-volume-epoch-cache";
    metadata.cut_topology_id = "unit-cut-volume-epoch-cache";
    metadata.revision_key = rule.provenance.cut_topology_revision;
    metadata.cut_topology_revision = rule.provenance.cut_topology_revision;
    metadata.quadrature_policy_key = rule.provenance.predicate_policy_key;
    metadata.source_value_revision = rule.provenance.source_value_revision;

    CutIntegrationContext context;
    context.addGeneratedVolumeRule(marker, std::move(metadata), std::move(rule));
    return context;
}

std::array<std::array<Real, 3>, 4> skewedEpochCacheTetraNodes()
{
    return {{
        {{Real{0.10}, Real{-0.20}, Real{0.05}}},
        {{Real{1.70}, Real{0.30}, Real{-0.10}}},
        {{Real{0.40}, Real{1.30}, Real{0.20}}},
        {{Real{-0.30}, Real{0.25}, Real{0.90}}},
    }};
}

// Uses every basis array the cut-volume path restores: values, reference and
// physical gradients and Hessians of test and trial bases, plus the entity
// measures.
class CutVolumeEpochProbeKernel final : public AssemblyKernel {
public:
    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        const auto n_test = ctx.numTestDofs();
        const auto n_trial = ctx.numTrialDofs();
        const auto n_qpts = ctx.numQuadraturePoints();
        output.reserve(n_test, n_trial, /*need_matrix=*/true, /*need_vector=*/true);
        const Real h = ctx.cellDiameter();
        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const Real w = ctx.integrationWeight(q);
            for (LocalIndex i = 0; i < n_test; ++i) {
                const Real phi = ctx.basisValue(i, q);
                const auto g = ctx.physicalGradient(i, q);
                const auto gr = ctx.referenceGradient(i, q);
                const auto H = ctx.physicalHessian(i, q);
                const auto Hr = ctx.referenceHessian(i, q);
                output.local_vector[static_cast<std::size_t>(i)] +=
                    w * (phi * (Real{1.0} + H[0][0] + H[1][1] + H[2][2]) +
                         Real{0.2} * (g[0] - g[1] + g[2]) +
                         Real{0.03} * (gr[0] + Hr[0][1]) + Real{0.01} * h * phi);
                for (LocalIndex j = 0; j < n_trial; ++j) {
                    const Real psi = ctx.trialBasisValue(j, q);
                    const auto tg = ctx.trialPhysicalGradient(j, q);
                    const auto tgr = ctx.trialReferenceGradient(j, q);
                    const auto tH = ctx.trialPhysicalHessian(j, q);
                    const auto tHr = ctx.trialReferenceHessian(j, q);
                    Real gg = 0.0;
                    Real hh = 0.0;
                    for (std::size_t r = 0; r < 3u; ++r) {
                        gg += g[r] * tg[r];
                        for (std::size_t c = 0; c < 3u; ++c) {
                            hh += H[r][c] * tH[r][c];
                        }
                    }
                    output.local_matrix[static_cast<std::size_t>(i * n_trial + j)] +=
                        w * (phi * psi + Real{0.3} * gg + Real{0.05} * hh +
                             Real{0.02} * (gr[1] * tgr[2] + Hr[2][2] * tHr[1][1]));
                }
            }
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::BasisValues | RequiredData::PhysicalGradients |
               RequiredData::BasisHessians | RequiredData::IntegrationWeights |
               RequiredData::EntityMeasures;
    }
};

void expectDenseSystemBitwiseEqual(const TestDenseSystemView& actual,
                                   const TestDenseSystemView& expected,
                                   const char* label)
{
    ASSERT_EQ(actual.matrix().size(), expected.matrix().size()) << label;
    ASSERT_EQ(actual.vectorData().size(), expected.vectorData().size()) << label;
    bool any_nonzero = false;
    for (std::size_t i = 0; i < actual.matrix().size(); ++i) {
        EXPECT_EQ(std::memcmp(&actual.matrix()[i], &expected.matrix()[i], sizeof(Real)), 0)
            << label << " matrix[" << i << "] " << actual.matrix()[i] << " vs "
            << expected.matrix()[i];
        any_nonzero = any_nonzero || actual.matrix()[i] != Real{0.0};
    }
    for (std::size_t i = 0; i < actual.vectorData().size(); ++i) {
        EXPECT_EQ(std::memcmp(&actual.vectorData()[i], &expected.vectorData()[i], sizeof(Real)), 0)
            << label << " vector[" << i << "] " << actual.vectorData()[i] << " vs "
            << expected.vectorData()[i];
    }
    EXPECT_TRUE(any_nonzero) << label;
}

AssemblyOptions epochCacheDisabledOptions()
{
    AssemblyOptions options;
    options.cut_volume_epoch_cache_max_bytes = 0u;
    return options;
}

TEST(StandardAssemblerCutVolumeEpochCache, ReusesRuleAndBasisWithinEpoch)
{
    constexpr int marker = 417;
    ConfigurableSingleTetraMeshAccess mesh(skewedEpochCacheTetraNodes(),
                                           std::array<GlobalIndex, 4>{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/2);
    const auto n_dofs = static_cast<GlobalIndex>(space.dofs_per_element());
    auto dof_map = createSingleCellDofMap(n_dofs);
    const auto cut_context = makeEpochCacheCutVolumeContext(marker);
    CutVolumeEpochProbeKernel kernel;

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    TestDenseSystemView first(n_dofs);
    TestDenseSystemView second(n_dofs);

    auto result = assembler.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative, space, space, kernel,
        &first, &first, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 1);
    auto diagnostics = assembler.cutVolumeEpochCacheDiagnostics();
    EXPECT_GT(diagnostics.max_bytes, 0u);
    EXPECT_EQ(diagnostics.epochs, 1u);
    EXPECT_EQ(diagnostics.rule_misses, 1u);
    EXPECT_EQ(diagnostics.rule_hits, 0u);
    EXPECT_EQ(diagnostics.basis_misses, 1u);
    EXPECT_EQ(diagnostics.basis_hits, 0u);
    EXPECT_EQ(diagnostics.entries, 1u);
    EXPECT_EQ(diagnostics.tabulations, 1u);
    EXPECT_GT(diagnostics.bytes, 0u);

    // Next Newton iteration in the same epoch: nothing is recomputed.
    assembler.resetCutVolumeEpochCacheDiagnostics();
    result = assembler.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative, space, space, kernel,
        &second, &second, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    diagnostics = assembler.cutVolumeEpochCacheDiagnostics();
    EXPECT_EQ(diagnostics.epochs, 0u);
    EXPECT_EQ(diagnostics.rule_hits, 1u);
    EXPECT_EQ(diagnostics.rule_misses, 0u);
    EXPECT_EQ(diagnostics.basis_hits, 1u);
    EXPECT_EQ(diagnostics.basis_misses, 0u);
    EXPECT_EQ(diagnostics.tabulations_stored, 0u);
    expectDenseSystemBitwiseEqual(second, first, "epoch cache hit");

    // Same numbers as the uncached path.
    StandardAssembler uncached(epochCacheDisabledOptions());
    uncached.setDofMap(dof_map);
    TestDenseSystemView reference(n_dofs);
    result = uncached.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative, space, space, kernel,
        &reference, &reference, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(uncached.cutVolumeEpochCacheDiagnostics().entries, 0u);
    EXPECT_EQ(uncached.cutVolumeEpochCacheDiagnostics().max_bytes, 0u);
    expectDenseSystemBitwiseEqual(first, reference, "epoch cache miss vs uncached");
    expectDenseSystemBitwiseEqual(second, reference, "epoch cache hit vs uncached");
}

// Adds the cell's current and first previous coefficients to its vector rows.
class HistoryCoefficientKernel final : public AssemblyKernel {
public:
    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        const auto n_test = ctx.numTestDofs();
        output.reserve(n_test, ctx.numTrialDofs(), /*need_matrix=*/false, /*need_vector=*/true);
        const auto current = ctx.solutionCoefficients();
        const auto previous = ctx.previousSolutionCoefficientsRaw(1);
        for (LocalIndex i = 0; i < n_test; ++i) {
            const auto row = static_cast<std::size_t>(i);
            output.local_vector[row] += current[row] + (row < previous.size() ? previous[row] : Real{0.0});
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::SolutionCoefficients | RequiredData::IntegrationWeights;
    }
};

TEST(StandardAssemblerCutVolumeEpochCache, ClearingThePreviousSolutionsUnbindsThemAndKeepsTheCaches)
{
    constexpr int marker = 417;
    ConfigurableSingleTetraMeshAccess mesh(skewedEpochCacheTetraNodes(),
                                           std::array<GlobalIndex, 4>{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);
    const auto n_dofs = static_cast<GlobalIndex>(space.dofs_per_element());
    auto dof_map = createSingleCellDofMap(n_dofs);
    const auto cut_context = makeEpochCacheCutVolumeContext(marker);
    HistoryCoefficientKernel kernel;
    const std::vector<Real> current{Real{1.0}, Real{2.0}, Real{3.0}, Real{4.0}};
    const std::vector<Real> previous{Real{0.5}, Real{0.25}, Real{0.125}, Real{0.0625}};
    // A first-order rate reads one previous state.
    TimeIntegrationContext time{};
    time.dt1 = TimeDerivativeStencil{.order = 1, .a = {Real{1.0}, Real{-1.0}}};

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.setCurrentSolution(current);
    assembler.setTimeIntegrationContext(&time);
    const auto assemble = [&](TestDenseSystemView& out) {
        return assembler.assembleCutVolumes(mesh, cut_context, marker, geometry::CutIntegrationSide::Negative,
                                            space, space, kernel, nullptr, &out, /*assemble_matrix=*/false,
                                            /*assemble_vector=*/true);
    };

    assembler.setPreviousSolution(previous);
    TestDenseSystemView first(n_dofs);
    ASSERT_TRUE(assemble(first).success);
    for (GlobalIndex i = 0; i < n_dofs; ++i) {
        const auto row = static_cast<std::size_t>(i);
        EXPECT_EQ(first.vectorData()[row], current[row] + previous[row]) << i;
    }

    // Unbound, the previous state is missing as before it was first set.
    assembler.clearPreviousSolutions();
    TestDenseSystemView unbound(n_dofs);
    try {
        (void)assemble(unbound);
        ADD_FAILURE() << "expected the missing history state to be refused";
    } catch (const FEException& error) {
        EXPECT_NE(std::string(error.what()).find("requires 1 history states, but only 0 were provided"),
                  std::string::npos)
            << error.what();
    }

    // Bound again, the same values, and the rule cached by the first assembly is reused.
    assembler.setPreviousSolution(previous);
    assembler.resetCutVolumeEpochCacheDiagnostics();
    TestDenseSystemView again(n_dofs);
    ASSERT_TRUE(assemble(again).success);
    const auto diagnostics = assembler.cutVolumeEpochCacheDiagnostics();
    EXPECT_EQ(diagnostics.rule_hits, 1u);
    EXPECT_EQ(diagnostics.rule_misses, 0u);
    EXPECT_EQ(diagnostics.resets, 0u);
    for (GlobalIndex i = 0; i < n_dofs; ++i) {
        const auto row = static_cast<std::size_t>(i);
        EXPECT_EQ(std::memcmp(&again.vectorData()[row], &first.vectorData()[row], sizeof(Real)), 0) << i;
    }
}

TEST(StandardAssemblerCutVolumeEpochCache, TakesTheContentSignatureOncePerContentState)
{
    constexpr int marker = 423;
    constexpr int other_marker = 425;
    ConfigurableSingleTetraMeshAccess mesh(skewedEpochCacheTetraNodes(),
                                           std::array<GlobalIndex, 4>{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/2);
    const auto n_dofs = static_cast<GlobalIndex>(space.dofs_per_element());
    auto dof_map = createSingleCellDofMap(n_dofs);
    CutVolumeEpochProbeKernel kernel;

    // The content epoch: one per content, shared by a copy until either changes.
    auto context = makeEpochCacheCutVolumeContext(marker);
    const auto same_content = makeEpochCacheCutVolumeContext(marker);
    EXPECT_NE(context.contentEpoch(), same_content.contentEpoch());
    auto copy = context;
    EXPECT_EQ(copy.contentEpoch(), context.contentEpoch());

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    const auto assemble = [&](const CutIntegrationContext& cut_context) {
        TestDenseSystemView out(n_dofs);
        ASSERT_TRUE(assembler.assembleCutVolumes(mesh, cut_context, marker, geometry::CutIntegrationSide::Negative,
                                                 space, space, kernel, &out, &out, /*assemble_matrix=*/true,
                                                 /*assemble_vector=*/true)
                        .success);
    };
    const auto generations = [&](const CutIntegrationContext& cut_context) {
        assembler.resetCutVolumeEpochCacheDiagnostics();
        assemble(cut_context);
        return assembler.cutVolumeEpochCacheDiagnostics().epochs;
    };
    EXPECT_EQ(generations(context), 1u); // first use
    EXPECT_EQ(generations(context), 0u);
    EXPECT_EQ(generations(copy), 0u); // the same content

    // Changed in place: a new epoch and a new generation.
    const auto before = context.contentEpoch();
    const auto donor = makeEpochCacheCutVolumeContext(other_marker, /*topology_revision=*/71u);
    context.addGeneratedVolumeRule(other_marker, donor.metadata().front(), donor.volumeRules().front());
    EXPECT_GT(context.contentEpoch(), before);
    EXPECT_EQ(generations(context), 1u);
    EXPECT_EQ(generations(context), 0u);
    // Replaced at the same address by another content: a new generation.
    context = makeEpochCacheCutVolumeContext(marker, /*topology_revision=*/73u);
    EXPECT_EQ(generations(context), 1u);
    // Back to the first content in another object: the generation of that content.
    EXPECT_EQ(generations(copy), 1u);
}

TEST(StandardAssemblerCutVolumeEpochCache, FusedMixedSpacesMatchUncachedBitwise)
{
    constexpr int marker = 418;
    ConfigurableSingleTetraMeshAccess mesh(skewedEpochCacheTetraNodes(),
                                           std::array<GlobalIndex, 4>{0, 1, 2, 3});
    auto scalar_p1 = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    spaces::ProductSpace velocity(scalar_p1, /*components=*/3);
    spaces::H1Space pressure(ElementType::Tetra4, /*order=*/2);
    const auto n_u = static_cast<GlobalIndex>(velocity.dofs_per_element());
    const auto n_p = static_cast<GlobalIndex>(pressure.dofs_per_element());
    auto u_map = createSingleCellDofMap(n_u);
    auto p_map = createSingleCellDofMap(n_p);
    const auto cut_context = makeEpochCacheCutVolumeContext(marker);

    CutVolumeEpochProbeKernel uu;
    CutVolumeEpochProbeKernel up;
    CutVolumeEpochProbeKernel pu;
    CutVolumeEpochProbeKernel pp;
    const auto make_terms = [&](TestDenseSystemView& system) {
        const auto term = [&](const spaces::FunctionSpace& test,
                              const spaces::FunctionSpace& trial,
                              CutVolumeEpochProbeKernel& kernel,
                              const dofs::DofMap& row_map,
                              GlobalIndex row_offset,
                              const dofs::DofMap& col_map,
                              GlobalIndex col_offset) {
            FusedCellTerm t;
            t.test_space = &test;
            t.trial_space = &trial;
            t.kernel = &kernel;
            t.row_dof_map = &row_map;
            t.col_dof_map = &col_map;
            t.row_dof_offset = row_offset;
            t.col_dof_offset = col_offset;
            t.matrix_view = &system;
            t.vector_view = &system;
            t.assemble_matrix = true;
            t.assemble_vector = true;
            return t;
        };
        std::vector<FusedCellTerm> terms;
        terms.push_back(term(velocity, velocity, uu, u_map, 0, u_map, 0));
        terms.push_back(term(velocity, pressure, up, u_map, 0, p_map, n_u));
        terms.push_back(term(pressure, velocity, pu, p_map, n_u, u_map, 0));
        terms.push_back(term(pressure, pressure, pp, p_map, n_u, p_map, n_u));
        return terms;
    };

    StandardAssembler cached;
    cached.setDofMap(u_map);
    StandardAssembler uncached(epochCacheDisabledOptions());
    uncached.setDofMap(u_map);

    TestDenseSystemView first(n_u + n_p);
    TestDenseSystemView second(n_u + n_p);
    TestDenseSystemView reference(n_u + n_p);
    auto first_terms = make_terms(first);
    auto second_terms = make_terms(second);
    auto reference_terms = make_terms(reference);

    auto result = cached.assembleCutVolumesFused(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative, first_terms);
    ASSERT_TRUE(result.success);
    auto diagnostics = cached.cutVolumeEpochCacheDiagnostics();
    // (u,u) stores the velocity test arrays, (u,p) the pressure trial arrays,
    // (p,u) the pressure test and velocity trial arrays; (p,p) reuses one.
    EXPECT_EQ(diagnostics.basis_misses, 3u);
    EXPECT_EQ(diagnostics.basis_hits, 1u);
    EXPECT_EQ(diagnostics.tabulations, 4u);

    cached.resetCutVolumeEpochCacheDiagnostics();
    result = cached.assembleCutVolumesFused(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative, second_terms);
    ASSERT_TRUE(result.success);
    diagnostics = cached.cutVolumeEpochCacheDiagnostics();
    EXPECT_EQ(diagnostics.basis_misses, 0u);
    EXPECT_EQ(diagnostics.basis_hits, 4u);
    EXPECT_EQ(diagnostics.rule_hits, 1u);

    result = uncached.assembleCutVolumesFused(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative, reference_terms);
    ASSERT_TRUE(result.success);
    expectDenseSystemBitwiseEqual(first, reference, "fused epoch cache miss vs uncached");
    expectDenseSystemBitwiseEqual(second, reference, "fused epoch cache hit vs uncached");
}

TEST(StandardAssemblerCutVolumeEpochCache, RebuildsOnContentChangeOnly)
{
    constexpr int marker = 419;
    constexpr int other_marker = 421;
    ConfigurableSingleTetraMeshAccess mesh(skewedEpochCacheTetraNodes(),
                                           std::array<GlobalIndex, 4>{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/2);
    const auto n_dofs = static_cast<GlobalIndex>(space.dofs_per_element());
    auto dof_map = createSingleCellDofMap(n_dofs);
    CutVolumeEpochProbeKernel kernel;

    StandardAssembler cached;
    cached.setDofMap(dof_map);
    StandardAssembler uncached(epochCacheDisabledOptions());
    uncached.setDofMap(dof_map);

    const auto assemble_and_compare = [&](const CutIntegrationContext& cut_context,
                                          int assembled_marker,
                                          const char* label) {
        TestDenseSystemView actual(n_dofs);
        TestDenseSystemView expected(n_dofs);
        // Twice through the cache: the second call must hit and agree too.
        for (int pass = 0; pass < 2; ++pass) {
            actual.zero();
            const auto result = cached.assembleCutVolumes(
                mesh, cut_context, assembled_marker, geometry::CutIntegrationSide::Negative,
                space, space, kernel, &actual, &actual, /*assemble_matrix=*/true,
                /*assemble_vector=*/true);
            ASSERT_TRUE(result.success) << label;
        }
        const auto result = uncached.assembleCutVolumes(
            mesh, cut_context, assembled_marker, geometry::CutIntegrationSide::Negative, space,
            space, kernel, &expected, &expected, /*assemble_matrix=*/true,
            /*assemble_vector=*/true);
        ASSERT_TRUE(result.success) << label;
        expectDenseSystemBitwiseEqual(actual, expected, label);
    };

    const auto first = makeEpochCacheCutVolumeContext(marker, /*topology_revision=*/51u);
    assemble_and_compare(first, marker, "initial epoch");
    auto diagnostics = cached.cutVolumeEpochCacheDiagnostics();
    EXPECT_EQ(diagnostics.resets, 1u);
    EXPECT_EQ(diagnostics.epochs, 1u);

    // A new content key whose rule is bitwise unchanged: new generation, and
    // the cell's data is reused because it is the same content.
    cached.resetCutVolumeEpochCacheDiagnostics();
    const auto relabeled = makeEpochCacheCutVolumeContext(marker, /*topology_revision=*/52u);
    assemble_and_compare(relabeled, marker, "new content key, same rule");
    diagnostics = cached.cutVolumeEpochCacheDiagnostics();
    EXPECT_EQ(diagnostics.epochs, 1u);
    EXPECT_EQ(diagnostics.rule_hits, 2u);
    EXPECT_EQ(diagnostics.rule_misses, 0u);
    EXPECT_EQ(diagnostics.basis_hits, 2u);
    EXPECT_EQ(diagnostics.basis_misses, 0u);

    // A new content key with a changed rule: rebuilt.
    cached.resetCutVolumeEpochCacheDiagnostics();
    const auto moved = makeEpochCacheCutVolumeContext(marker, /*topology_revision=*/53u,
                                                      /*point_shift=*/Real{0.03});
    assemble_and_compare(moved, marker, "new content key, moved point");
    diagnostics = cached.cutVolumeEpochCacheDiagnostics();
    EXPECT_EQ(diagnostics.epochs, 1u);
    EXPECT_EQ(diagnostics.rule_invalidations, 1u);
    EXPECT_EQ(diagnostics.rule_misses, 1u);
    EXPECT_EQ(diagnostics.basis_misses, 1u);
    EXPECT_EQ(diagnostics.basis_hits, 1u);

    // The content key does not see point coordinates; a moved point under an
    // unchanged key is still caught by the entry's own content check.
    cached.resetCutVolumeEpochCacheDiagnostics();
    const auto moved_again = makeEpochCacheCutVolumeContext(marker, /*topology_revision=*/53u,
                                                            /*point_shift=*/Real{0.05});
    assemble_and_compare(moved_again, marker, "moved point under an unchanged key");
    diagnostics = cached.cutVolumeEpochCacheDiagnostics();
    EXPECT_EQ(diagnostics.epochs, 0u);
    EXPECT_EQ(diagnostics.rule_invalidations, 1u);
    EXPECT_EQ(diagnostics.rule_misses, 1u);
    EXPECT_EQ(diagnostics.basis_misses, 1u);

    // Moving the mesh changes its geometry revision: everything is released.
    cached.resetCutVolumeEpochCacheDiagnostics();
    auto nodes = skewedEpochCacheTetraNodes();
    nodes[3][2] += Real{0.25};
    mesh.setNodes(nodes);
    assemble_and_compare(moved_again, marker, "moved mesh");
    diagnostics = cached.cutVolumeEpochCacheDiagnostics();
    EXPECT_EQ(diagnostics.resets, 1u);
    EXPECT_EQ(diagnostics.rule_misses, 1u);
    EXPECT_EQ(diagnostics.basis_misses, 1u);

    // Entries left unused for a whole generation are released.
    cached.resetCutVolumeEpochCacheDiagnostics();
    assemble_and_compare(makeEpochCacheCutVolumeContext(other_marker, 61u), other_marker,
                         "other marker, generation 1");
    EXPECT_EQ(cached.cutVolumeEpochCacheDiagnostics().entries, 2u);
    assemble_and_compare(makeEpochCacheCutVolumeContext(other_marker, 62u), other_marker,
                         "other marker, generation 2");
    diagnostics = cached.cutVolumeEpochCacheDiagnostics();
    EXPECT_EQ(diagnostics.stale_releases, 1u);
    EXPECT_EQ(diagnostics.entries, 1u);

    // Explicit geometry invalidation releases everything.
    cached.invalidateGeometryCaches();
    diagnostics = cached.cutVolumeEpochCacheDiagnostics();
    EXPECT_EQ(diagnostics.entries, 0u);
    EXPECT_EQ(diagnostics.bytes, 0u);
}

TEST(StandardAssemblerCutVolumeEpochCache, StaysWithinMemoryBudget)
{
    constexpr int marker = 420;
    ConfigurableSingleTetraMeshAccess mesh(skewedEpochCacheTetraNodes(),
                                           std::array<GlobalIndex, 4>{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/2);
    const auto n_dofs = static_cast<GlobalIndex>(space.dofs_per_element());
    auto dof_map = createSingleCellDofMap(n_dofs);
    const auto cut_context = makeEpochCacheCutVolumeContext(marker);
    CutVolumeEpochProbeKernel kernel;

    AssemblyOptions tiny;
    tiny.cut_volume_epoch_cache_max_bytes = 256u;
    StandardAssembler assembler(tiny);
    assembler.setDofMap(dof_map);
    StandardAssembler uncached(epochCacheDisabledOptions());
    uncached.setDofMap(dof_map);

    TestDenseSystemView actual(n_dofs);
    TestDenseSystemView expected(n_dofs);
    for (int pass = 0; pass < 2; ++pass) {
        actual.zero();
        const auto result = assembler.assembleCutVolumes(
            mesh, cut_context, marker, geometry::CutIntegrationSide::Negative, space, space,
            kernel, &actual, &actual, /*assemble_matrix=*/true, /*assemble_vector=*/true);
        ASSERT_TRUE(result.success);
    }
    const auto diagnostics = assembler.cutVolumeEpochCacheDiagnostics();
    EXPECT_LE(diagnostics.peak_bytes, 256u);
    EXPECT_GT(diagnostics.over_budget_skips, 0u);
    EXPECT_EQ(diagnostics.basis_hits, 0u);

    const auto result = uncached.assembleCutVolumes(
        mesh, cut_context, marker, geometry::CutIntegrationSide::Negative, space, space,
        kernel, &expected, &expected, /*assemble_matrix=*/true, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    expectDenseSystemBitwiseEqual(actual, expected, "over budget");
}

TEST(StandardAssemblerCutInterfaces, MapsReferenceInterfaceMeasureToPhysicalSurface) {
    constexpr int marker = 314;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{2.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 3.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 4.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});

    auto dof_map = createSingleCellDofMap(4);
    MockFunctionSpace space;
    DenseVectorView rhs(4);

    CutIntegrationContext cut_context;
    cut_context.addGeneratedInterfaceDomain(makeReferencePlaneInterfaceDomain(marker));

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    CutInterfaceDiagnosticsKernel kernel;
    const auto result = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, space, space, kernel,
        nullptr, &rhs, /*assemble_matrix=*/false, /*assemble_vector=*/true);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.interface_faces_assembled, 1);
    EXPECT_NEAR(rhs.getVectorEntry(0), std::sqrt(Real{61.0}) / Real{4.0}, 1e-12);
    EXPECT_NEAR(rhs.getVectorEntry(1), 0.0, 1e-12);
    EXPECT_NEAR(rhs.getVectorEntry(2), Real{6.0} / std::sqrt(Real{61.0}), 1e-12);
    EXPECT_NEAR(rhs.getVectorEntry(3), Real{4.0} / std::sqrt(Real{61.0}), 1e-12);
}

TEST(StandardAssemblerCutInterfaces,
     RejectsOrphanSnapshotRuleWhenMarkerlessSelectionRequestsAll)
{
    constexpr int marker = 1315;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{1.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 1.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 1.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});
    auto dof_map = createSingleCellDofMap(4);
    MockFunctionSpace space;

    CutIntegrationContext generated;
    generated.addGeneratedInterfaceDomain(
        makeReferencePlaneInterfaceDomain(marker));
    ASSERT_EQ(generated.interfaceRules().size(), 1u);
    auto orphan_rule = generated.interfaceRules().front();
    orphan_rule.provenance.level_set_snapshot_revision_key = 91u;
    CutIntegrationContext orphan;
    orphan.addInterfaceRule(std::move(orphan_rule));

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();
    CutInterfaceDiagnosticsKernel kernel;
    EXPECT_THROW(
        (void)assembler.assembleCutInterfaces(
            mesh,
            orphan,
            /*interface_marker=*/-1,
            space,
            space,
            kernel,
            nullptr,
            nullptr,
            /*assemble_matrix=*/false,
            /*assemble_vector=*/false),
        std::invalid_argument);
    RecordProperty(
        "standard_assembler_markerless_snapshot_rejection_count", 1);
}

TEST(StandardAssemblerCutInterfaces,
     SharpActiveBoundaryHalfWetMeasureAndFullyDryResidualAreExact)
{
    constexpr int marker = 2314;
    AffineSingleQuadMeshAccess mesh;
    spaces::H1Space space(ElementType::Quad4, /*order=*/1);
    auto dof_map = createSingleCellDofMap(4);

    interfaces::GeneratedActiveBoundaryRequest request;
    request.source = interfaces::LevelSetInterfaceSource::fromField(
        FieldId{31}, /*layout_revision=*/2u, /*value_revision=*/7u);
    request.generated_domain_id = "sharp-active-boundary-assembly";
    request.interface_marker = 1314;
    request.boundary_marker = 17;
    request.active_boundary_marker = marker;
    request.side = geometry::CutIntegrationSide::Negative;
    request.quadrature_order = 1;
    request.source_value_revision = 7u;

    interfaces::GeneratedActiveBoundaryDomain half_wet(request);
    interfaces::GeneratedActiveBoundaryFragment fragment;
    fragment.parent_cell = 0;
    fragment.parent_face = 0;
    fragment.side = geometry::CutIntegrationSide::Negative;
    fragment.represented_implicit_geometry_mode = "LinearCorner";
    fragment.represented_implicit_quadrature_backend = "LinearCorner";
    fragment.represented_implicit_fallback_status = "None";
    fragment.boundary_normal = {{0.0, -1.0, 0.0}};
    fragment.measure = 1.0;
    fragment.parent_measure = 2.0;
    fragment.achieved_quadrature_order = 1;
    fragment.topology_id = "bottom-edge-negative-half";
    fragment.vertices = {{{-1.0, -1.0, 0.0}}, {{0.0, -1.0, 0.0}}};
    fragment.quadrature_points.push_back(geometry::CutQuadraturePoint{
        .point = {{-0.5, -1.0, 0.0}},
        .normal = fragment.boundary_normal,
        .weight = 1.0,
        .parent_coordinate = {{-0.5, -1.0, 0.0}},
        .reference_measure_factor = 1.0,
    });
    half_wet.addFragment(std::move(fragment));

    const auto assemble_measure = [&](const auto& domain) {
        DenseVectorView rhs(4);
        CutIntegrationContext cut_context;
        cut_context.addGeneratedActiveBoundaryDomain(domain);
        StandardAssembler assembler;
        assembler.setDofMap(dof_map);
        assembler.initialize();
        CutInterfaceMeasureKernel kernel;
        const auto result = assembler.assembleCutInterfaces(
            mesh,
            cut_context,
            marker,
            space,
            space,
            kernel,
            nullptr,
            &rhs,
            /*assemble_matrix=*/false,
            /*assemble_vector=*/true);
        EXPECT_TRUE(result.success);
        return rhs.getVectorEntry(0);
    };

    EXPECT_NEAR(assemble_measure(half_wet), 1.0, 1.0e-14);

    DenseVectorView entity_measures(4);
    CutIntegrationContext entity_context;
    entity_context.addGeneratedActiveBoundaryDomain(half_wet);
    StandardAssembler entity_assembler;
    entity_assembler.setDofMap(dof_map);
    entity_assembler.initialize();
    CutInterfaceEntityMeasuresKernel entity_kernel;
    const auto entity_result = entity_assembler.assembleCutInterfaces(
        mesh,
        entity_context,
        marker,
        space,
        space,
        entity_kernel,
        nullptr,
        &entity_measures,
        /*assemble_matrix=*/false,
        /*assemble_vector=*/true);
    ASSERT_TRUE(entity_result.success);
    EXPECT_NEAR(
        entity_measures.getVectorEntry(0),
        std::sqrt(Real{5.0}),
        Real{1.0e-14});
    EXPECT_NEAR(
        entity_measures.getVectorEntry(1),
        Real{2.0},
        Real{1.0e-14});
    EXPECT_NEAR(
        entity_measures.getVectorEntry(2),
        Real{2.0},
        Real{1.0e-14});
    EXPECT_NEAR(
        entity_measures.getVectorEntry(3),
        Real{2.0},
        Real{1.0e-14});

    interfaces::GeneratedActiveBoundaryDomain fully_dry(request);
    EXPECT_EQ(assemble_measure(fully_dry), 0.0);
}

TEST(StandardAssemblerCutInterfaces,
     CodimensionTwoPointMeasureIsInvariantUnderRotationStretchAndHScaling)
{
    constexpr int marker = 1314;
    constexpr Real sqrt_two = Real{1.4142135623730950488};
    const auto assemble_measure = [&](Real h) {
        const std::array<Real, 3> origin{{1.0, -2.0, 0.0}};
        const std::array<Real, 3> edge_x{
            {h * sqrt_two, h * sqrt_two, 0.0}};
        const std::array<Real, 3> edge_y{
            {-h / sqrt_two, h / sqrt_two, 0.0}};
        const auto sum = [](const std::array<Real, 3>& a,
                            const std::array<Real, 3>& b) {
            return std::array<Real, 3>{{a[0] + b[0],
                                        a[1] + b[1],
                                        a[2] + b[2]}};
        };
        AffineSingleQuadMeshAccess mesh(
            std::array<std::array<Real, 3>, 4>{
                origin,
                sum(origin, edge_x),
                sum(sum(origin, edge_x), edge_y),
                sum(origin, edge_y)});
        spaces::H1Space space(ElementType::Quad4, /*order=*/1);
        auto dof_map = createSingleCellDofMap(4);
        DenseVectorView rhs(4);
        CutIntegrationContext cut_context;
        cut_context.addGeneratedInterfaceBoundaryIntersectionDomain(
            makeReferencePointContactDomain(
                marker,
                std::array<Real, 3>{{0.2, -1.0, 0.0}},
                std::array<Real, 3>{{0.0, -1.0, 0.0}}));
        StandardAssembler assembler;
        assembler.setDofMap(dof_map);
        assembler.initialize();
        CutInterfaceMeasureKernel kernel;
        const auto result = assembler.assembleCutInterfaces(
            mesh, cut_context, marker, space, space, kernel,
            nullptr, &rhs, false, true);
        EXPECT_TRUE(result.success);
        EXPECT_EQ(result.interface_faces_assembled, 1);
        return rhs.getVectorEntry(0);
    };

    EXPECT_NEAR(assemble_measure(Real{0.25}), Real{1.0}, 1e-12);
    EXPECT_NEAR(assemble_measure(Real{4.0}), Real{1.0}, 1e-12);
}

TEST(StandardAssemblerCutInterfaces,
     CodimensionTwoLineUsesAffineTangentJacobianAndCorrectHScaling)
{
    constexpr int marker = 1315;
    constexpr Real inv_sqrt_two = Real{0.7071067811865475244};
    const std::array<Real, 3> a{{0.1, 0.1, 0.1}};
    const std::array<Real, 3> b{{0.6, 0.3, 0.1}};
    const auto assemble_measure = [&](Real h) {
        const std::array<Real, 3> origin{{-0.5, 0.75, 1.25}};
        const std::array<Real, 3> col0{
            {h * Real{2.0} * inv_sqrt_two,
             h * Real{2.0} * inv_sqrt_two,
             0.0}};
        const std::array<Real, 3> col1{
            {-h * Real{3.0} * inv_sqrt_two,
             h * Real{3.0} * inv_sqrt_two,
             0.0}};
        const std::array<Real, 3> col2{{0.0, 0.0, h * Real{4.0}}};
        const auto sum = [](const std::array<Real, 3>& x,
                            const std::array<Real, 3>& y) {
            return std::array<Real, 3>{{x[0] + y[0],
                                        x[1] + y[1],
                                        x[2] + y[2]}};
        };
        ConfigurableSingleTetraMeshAccess mesh(
            std::array<std::array<Real, 3>, 4>{
                origin,
                sum(origin, col0),
                sum(origin, col1),
                sum(origin, col2)},
            std::array<GlobalIndex, 4>{0, 1, 2, 3});
        spaces::H1Space space(ElementType::Tetra4, /*order=*/1);
        auto dof_map = createSingleCellDofMap(4);
        DenseVectorView rhs(4);
        CutIntegrationContext cut_context;
        cut_context.addGeneratedInterfaceBoundaryIntersectionDomain(
            makeReferenceLineContactDomain(
                marker,
                a,
                b,
                std::array<Real, 3>{{0.0, 0.0, 1.0}}));
        StandardAssembler assembler;
        assembler.setDofMap(dof_map);
        assembler.initialize();
        CutInterfaceMeasureKernel kernel;
        const auto result = assembler.assembleCutInterfaces(
            mesh, cut_context, marker, space, space, kernel,
            nullptr, &rhs, false, true);
        EXPECT_TRUE(result.success);
        EXPECT_EQ(result.interface_faces_assembled, 1);

        const std::array<Real, 3> physical_delta{
            {Real{0.5} * col0[0] + Real{0.2} * col1[0],
             Real{0.5} * col0[1] + Real{0.2} * col1[1],
             Real{0.5} * col0[2] + Real{0.2} * col1[2]}};
        const Real expected =
            std::sqrt(physical_delta[0] * physical_delta[0] +
                      physical_delta[1] * physical_delta[1] +
                      physical_delta[2] * physical_delta[2]);
        EXPECT_NEAR(rhs.getVectorEntry(0), expected, 1e-12);
        return rhs.getVectorEntry(0);
    };

    const Real coarse = assemble_measure(Real{2.0});
    const Real fine = assemble_measure(Real{0.5});
    EXPECT_NEAR(coarse / fine, Real{4.0}, 1e-12);
}

TEST(StandardAssemblerCutInterfaces, AssemblesOneSidedInterfaceLoadOnGeneratedSurface)
{
    constexpr int marker = 315;
    constexpr Real load = 2.5;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{2.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 3.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 4.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});

    auto dof_map = createSingleCellDofMap(4);
    MockFunctionSpace space;
    DenseVectorView rhs(4);

    CutIntegrationContext cut_context;
    cut_context.addGeneratedInterfaceDomain(makeReferencePlaneInterfaceDomain(marker));

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    CutInterfaceBasisLoadKernel kernel(load);
    const auto result = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, space, space, kernel,
        nullptr, &rhs, /*assemble_matrix=*/false, /*assemble_vector=*/true);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.interface_faces_assembled, 1);
    const Real physical_area = std::sqrt(Real{61.0}) / Real{4.0};
    EXPECT_NEAR(rhs.getVectorEntry(0), load * physical_area * Real{0.5}, 1e-12);
    EXPECT_NEAR(rhs.getVectorEntry(1), load * physical_area / Real{6.0}, 1e-12);
    EXPECT_NEAR(rhs.getVectorEntry(2), load * physical_area / Real{6.0}, 1e-12);
    EXPECT_NEAR(rhs.getVectorEntry(3), load * physical_area / Real{6.0}, 1e-12);
}

TEST(StandardAssemblerCutInterfaces,
     BindsMaterialStateOnGeneratedSurfaceByCutTopologyRevision)
{
    constexpr int marker = 317;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{2.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 3.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 4.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});

    auto dof_map = createSingleCellDofMap(4);
    MockFunctionSpace space;

    CutIntegrationContext cut_context;
    cut_context.addGeneratedInterfaceDomain(makeReferencePlaneInterfaceDomain(marker));
    const auto rules = cut_context.interfaceRulesForMarker(marker);
    ASSERT_EQ(rules.size(), 1u);
    ASSERT_NE(rules.front(), nullptr);
    const auto cut_topology_revision =
        rules.front()->provenance.cut_topology_revision;
    ASSERT_NE(cut_topology_revision, 0u);

    CutInterfaceMaterialStateCounterKernel kernel;
    systems::MaterialStateProvider provider(
        mesh.numCells(),
        /*boundary_face_ids=*/{},
        /*interior_face_ids=*/{},
        /*generated_interface_ids=*/{cut_topology_revision});
    provider.addKernel(kernel,
                       kernel.materialStateSpec(),
                       /*max_cell_qpts=*/0,
                       /*max_boundary_face_qpts=*/0,
                       /*max_interior_face_qpts=*/0,
                       /*max_generated_interface_qpts=*/1);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.setMaterialStateProvider(&provider);
    assembler.initialize();

    auto result = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, space, space, kernel,
        nullptr, nullptr, /*assemble_matrix=*/false, /*assemble_vector=*/false);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.interface_faces_assembled, 1);
    ASSERT_EQ(kernel.last_values.size(), 1u);
    EXPECT_EQ(kernel.last_values.front(), 1);

    result = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, space, space, kernel,
        nullptr, nullptr, /*assemble_matrix=*/false, /*assemble_vector=*/false);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.interface_faces_assembled, 1);
    ASSERT_EQ(kernel.last_values.size(), 1u);
    EXPECT_EQ(kernel.last_values.front(), 2);
}

TEST(StandardAssemblerFaces, FittedHexNormalLengthUsesTheGeometryOrder)
{
    class CurvedHex final : public SingleTetraBoundaryMeshAccess {
    public:
        ElementType getCellType(GlobalIndex) const override { return ElementType::Hex27; }
        int getCellGeometryOrder(GlobalIndex) const override { return 2; }
        void getCellNodes(GlobalIndex, std::vector<GlobalIndex>& ids) const override {
            ids.resize(27);
            std::iota(ids.begin(),ids.end(),0);
        }
        std::array<Real,3> getNodeCoordinates(GlobalIndex id) const override {
            const auto x = basis::ReferenceNodeLayout::get_node_coords(ElementType::Hex27,id);
            return {x[0]*(1+x[2]*x[2]), x[1]*(1+x[2]*x[2]), x[2]};
        }
        void getCellCoordinates(GlobalIndex, std::vector<std::array<Real,3>>& x) const override {
            x.resize(27);
            for (int i=0; i<27; ++i) x[i] = getNodeCoordinates(i);
        }
    } mesh;
    for (int p : {1,2}) {
        spaces::H1Space space(ElementType::Hex8,p);
        auto dofs = createSingleCellDofMap(space.dofs_per_element());
        StandardAssembler assembler;
        assembler.setDofMap(dofs);
        DenseVectorView rhs(dofs.getNumDofs());
        const auto v = forms::TestFunction(space,"v");
        forms::FormKernel kernel(forms::FormCompiler{}.compileLinear((v*forms::hNormal()).ds(1)));
        ASSERT_TRUE(assembler.assembleBoundaryFaces(mesh,1,space,kernel,nullptr,&rhs).success);
        Real total = 0.;
        for (GlobalIndex i=0; i<dofs.getNumDofs(); ++i) total += rhs.getVectorEntry(i);
        // For F=(x(1+z²),y(1+z²),z), volume=4 ∫(1+z²)² dz=224/15; end area=16.
        EXPECT_NEAR(total/16., 28./15., 1e-11) << p;
    }
}

TEST(StandardAssemblerCutInterfaces, GeneratedFaceMeasuresReferToThePhysicalFacetInEachFrame)
{
    MovingTetraBoundaryMeshAccess mesh;
    spaces::H1Space space(ElementType::Tetra4,1);
    auto dofs = createSingleCellDofMap(4);
    StandardAssembler assembler;
    assembler.setDofMap(dofs);
    constexpr int marker = 317;
    interfaces::CutInterfaceDomainRequest request;
    request.source = interfaces::LevelSetInterfaceSource::fromField(FieldId{1},0u,1u);
    request.interface_marker = marker;
    request.quadrature_order = 2;
    interfaces::LevelSetInterfaceDomain domain(request);
    interfaces::appendLinearLevelSetCellCut3D(domain,{
        .parent_cell=0, .element_type=ElementType::Tetra4,
        .node_coordinates={{0,0,0},{1,0,0},{0,1,0},{0,0,1}},
        .level_set_values={-.25,.75,-.25,-.25}});
    CutIntegrationContext context;
    context.addGeneratedInterfaceDomain(domain);
    const auto v = forms::TestFunction(space,"v");
    const auto integrated = [&](const forms::FormExpr& value, bool plus = false) {
        const auto test = plus ? v.plus() : v;
        forms::FormKernel kernel(forms::FormCompiler{}.compileLinear((test * value).dI(marker)));
        DenseVectorView rhs(4);
        const auto result = assembler.assembleCutInterfaces(mesh,context,marker,space,space,kernel,nullptr,&rhs,false,true);
        EXPECT_TRUE(result.success);
        Real total=0.;
        for (GlobalIndex i=0; i<4; ++i) total+=rhs.getVectorEntry(i);
        return total;
    };
    // The face x=1/4 is stretched by 3 in y. Stretch by 2 in x changes cell volume only.
    constexpr Real current_area = 3.*.75*.75/2.;
    EXPECT_NEAR(integrated(forms::currentMeasure()/forms::referenceMeasure()), 3.*current_area, 1e-12);
    EXPECT_NEAR(integrated(forms::referenceNormal().component(0)),current_area,1e-12);
    EXPECT_NEAR(integrated(forms::currentNormal().component(0)),current_area,1e-12);
    EXPECT_NEAR(integrated(forms::det(forms::surfaceJacobian())), 3.*current_area, 1e-12);
    EXPECT_NEAR(integrated(forms::component(forms::surfaceJacobian(),0,2)), current_area, 1e-12);
    EXPECT_NEAR(integrated(forms::currentNormal().plus().component(0), true), -current_area, 1e-12);
}

TEST(StandardAssemblerCutInterfaces, InternalInterfaceNormalLengthUsesFullPhysicalTetrahedronOnBothSides)
{
    constexpr int marker = 317;
    const std::array<std::array<Real, 3>, 4> reference{{
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    spaces::H1Space space(ElementType::Tetra4, 1);
    auto dofs = createSingleCellDofMap(4);
    const auto v = forms::TestFunction(space, "v");
    forms::FormCompiler compiler;
    for (Real scale : {1.0, 3.0}) {
        auto nodes = reference;
        for (auto& point : nodes) {
            for (auto& x : point) x *= scale;
        }
        ConfigurableSingleTetraMeshAccess mesh(nodes, {0, 1, 2, 3});
        StandardAssembler assembler;
        assembler.setDofMap(dofs);
        for (Real cut : {0.25, 0.625}) {
            interfaces::CutInterfaceDomainRequest request;
            request.source = interfaces::LevelSetInterfaceSource::fromField(FieldId{1}, 0u, 1u);
            request.interface_marker = marker;
            request.quadrature_order = 2;
            interfaces::LevelSetInterfaceDomain domain(request);
            interfaces::appendLinearLevelSetCellCut3D(domain, {
                .parent_cell = 0, .element_type = ElementType::Tetra4,
                .node_coordinates = {reference.begin(), reference.end()},
                .level_set_values = {-cut, 1 - cut, -cut, -cut}});
            CutIntegrationContext context;
            context.addGeneratedInterfaceDomain(domain);
            const Real area = scale * scale * (1 - cut) * (1 - cut) / 2;
            const Real volume = scale * scale * scale / 6;
            for (bool plus : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "scale=" << scale << ", cut=" << cut << ", plus=" << plus);
                // Summing the P1 test loads integrates the terminal over the physical cut.
                const auto integrate = [&](const forms::FormExpr& terminal) {
                    const auto load = plus ? terminal.plus() * v.plus() : terminal.minus() * v.minus();
                    forms::FormKernel kernel(compiler.compileLinear(load.dI(marker)));
                    DenseVectorView rhs(4);
                    const auto result = assembler.assembleCutInterfaces(mesh, context, marker, space, space,
                        kernel, nullptr, &rhs, false, true);
                    EXPECT_TRUE(result.success);
                    Real integral = 0;
                    for (GlobalIndex i = 0; i < 4; ++i) integral += rhs.getVectorEntry(i);
                    return integral;
                };
                EXPECT_NEAR(integrate(forms::FormExpr::constant(1)), area, 1e-12);
                EXPECT_NEAR(integrate(forms::vol()), volume * area, 1e-12);
                EXPECT_NEAR(integrate(forms::hNormal()), 2 * volume, 1e-12);
            }
        }
    }
}

TEST(StandardAssemblerCutInterfaces, InternalInterfaceMeasuresUseFullTrapezoidWithVaryingJacobian)
{
    // The physical width is 2 + y. At y = 1/4 it differs from the average width.
    AffineSingleQuadMeshAccess mesh(std::array<std::array<Real, 3>, 4>{{
        {0, 0, 0}, {2, 0, 0}, {3, 1, 0}, {0, 1, 0}}});
    interfaces::CutInterfaceDomainRequest request;
    request.source = interfaces::LevelSetInterfaceSource::fromField(FieldId{1}, 0u, 1u);
    request.interface_marker = 318;
    request.quadrature_order = 2;
    interfaces::LevelSetInterfaceDomain domain(request);
    interfaces::appendLinearLevelSetCellCut2D(domain, {
        .parent_cell = 0, .element_type = ElementType::Quad4,
        .node_coordinates = {{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}},
        .level_set_values = {-0.25, -0.25, 0.75, 0.75}});
    CutIntegrationContext context;
    context.addGeneratedInterfaceDomain(domain);
    spaces::H1Space space(ElementType::Quad4, 1);
    auto dofs = createSingleCellDofMap(4);
    StandardAssembler assembler;
    assembler.setDofMap(dofs);
    CutInterfaceEntityMeasuresKernel kernel;
    DenseVectorView measures(4);
    ASSERT_TRUE(assembler.assembleCutInterfaces(mesh, context, request.interface_marker, space, space,
        kernel, nullptr, &measures, false, true).success);
    EXPECT_NEAR(measures.getVectorEntry(1), 2.5, 1e-12);
    EXPECT_NEAR(measures.getVectorEntry(2), 2.25, 1e-12);
    EXPECT_NEAR(measures.getVectorEntry(3), 5.0 / 2.25, 1e-12);
}

TEST(StandardAssemblerCutInterfaces, CutSurfaceFieldMotionScalesWithThePhysicalCell)
{
    const std::vector<Real> coefficients{-1, 1, 1, -1};
    interfaces::CutInterfaceDomainRequest request;
    request.source = interfaces::LevelSetInterfaceSource::fromField(FieldId{1}, 0u, 1u);
    request.interface_marker = 318;
    request.quadrature_order = 2;
    interfaces::LevelSetInterfaceDomain domain(request);
    interfaces::appendLinearLevelSetCellCut2D(domain, {
        .parent_cell = 0, .element_type = ElementType::Quad4,
        .node_coordinates = {{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}},
        .level_set_values = coefficients});
    CutIntegrationContext context;
    context.addGeneratedInterfaceDomain(domain);
    ASSERT_EQ(context.interfaceRules().size(), 1u);
    const auto& rule = context.interfaceRules().front();
    spaces::H1Space space(ElementType::Quad4, 1);
    for (const Real length : {1., 1.e8}) {
        SCOPED_TRACE(length);
        AffineSingleQuadMeshAccess mesh(std::array<std::array<Real, 3>, 4>{{
            {0, 0, 0}, {length, 0, 0}, {length, length, 0}, {0, length, 0}}});
        const auto variations = forms::cut_surface::differentiateRule(mesh, 0, rule, space, coefficients, space);
        // A uniform increment moves the zero of phi = 2x/L - 1 by -L/2.
        for (std::size_t q = 0; q < rule.points.size(); ++q) {
            Real motion = 0;
            for (const auto& column : variations) {
                motion += column[q].field_point[0];
            }
            EXPECT_NEAR(motion / length, -0.5, 1.e-13);
        }
    }
}

TEST(StandardAssemblerCutInterfaces, DispatchesTwoSidedGeneratedInterfaceBlocks)
{
    constexpr int marker = 316;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{2.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 3.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 4.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});

    auto dof_map = createSingleCellDofMap(4);
    MockFunctionSpace space;
    TestDenseSystemView system(4);

    CutIntegrationContext cut_context;
    cut_context.addGeneratedInterfaceDomain(makeReferencePlaneInterfaceDomain(marker));
    const auto& bindings =
        cut_context.generatedInterfaceTwoSidedBindingsForMarker(marker);
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_TRUE(bindings.front().complete());

    TwoSidedGeneratedInterfaceDispatchKernel kernel;

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    const auto result = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, space, space, kernel,
        &system, &system, /*assemble_matrix=*/true, /*assemble_vector=*/true);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.interface_faces_assembled, 1);
    EXPECT_EQ(kernel.calls, 1);
    EXPECT_EQ(kernel.observed_marker, marker);
    EXPECT_EQ(kernel.minus_cell, 0);
    EXPECT_EQ(kernel.plus_cell, 0);
    EXPECT_EQ(kernel.minus_qpts, kernel.plus_qpts);
    EXPECT_NEAR(kernel.minus_measure, kernel.plus_measure, 1e-12);

    EXPECT_DOUBLE_EQ(system.getVectorEntry(0), 1.0);
    EXPECT_DOUBLE_EQ(system.getVectorEntry(1), 2.0);
    EXPECT_DOUBLE_EQ(system.getMatrixEntry(0, 0), 10.0);
    EXPECT_DOUBLE_EQ(system.getMatrixEntry(1, 1), 20.0);
    EXPECT_DOUBLE_EQ(system.getMatrixEntry(2, 3), 30.0);
    EXPECT_DOUBLE_EQ(system.getMatrixEntry(3, 2), 40.0);
}

TEST(StandardAssemblerCutInterfaces, SelectsSideSpecificFieldsForGeneratedTwoSidedAssembly)
{
    constexpr int marker = 317;
    constexpr FieldId kMinusField = 401;
    constexpr FieldId kPlusField = 402;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{2.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 3.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 4.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});

    auto dof_map = createSingleCellDofMap(4);
    MockFunctionSpace space;
    TestDenseSystemView rhs(4);

    std::array<FieldSolutionAccess, 2> field_access = {{
        FieldSolutionAccess{
            .field = kMinusField,
            .space = &space,
            .dof_map = &dof_map,
            .dof_offset = 0,
        },
        FieldSolutionAccess{
            .field = kPlusField,
            .space = &space,
            .dof_map = &dof_map,
            .dof_offset = 4,
        },
    }};
    std::vector<Real> current_solution(8, Real{0.0});
    for (std::size_t i = 0; i < 4; ++i) {
        current_solution[i] = Real{2.0};
        current_solution[4 + i] = Real{7.0};
    }

    CutIntegrationContext cut_context;
    cut_context.addGeneratedInterfaceDomain(makeReferencePlaneInterfaceDomain(marker));

    SideSpecificGeneratedInterfaceFieldKernel kernel(kMinusField, kPlusField);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.setFieldSolutionAccess(field_access);
    assembler.setCurrentSolution(current_solution);
    assembler.initialize();

    const auto result = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, space, space, kernel,
        nullptr, &rhs, /*assemble_matrix=*/false, /*assemble_vector=*/true);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.interface_faces_assembled, 1);
    EXPECT_EQ(kernel.calls, 1);
    EXPECT_EQ(kernel.observed_marker, marker);
    EXPECT_TRUE(kernel.minus_has_minus);
    EXPECT_FALSE(kernel.minus_has_plus);
    EXPECT_FALSE(kernel.plus_has_minus);
    EXPECT_TRUE(kernel.plus_has_plus);
    EXPECT_NEAR(kernel.minus_value_sum, Real{2.0} * kernel.minus_measure, 1e-12);
    EXPECT_NEAR(kernel.plus_value_sum, Real{7.0} * kernel.plus_measure, 1e-12);
    EXPECT_NEAR(rhs.getVectorEntry(0), kernel.minus_value_sum, 1e-12);
    EXPECT_NEAR(rhs.getVectorEntry(1), kernel.plus_value_sum, 1e-12);
}

TEST(StandardAssemblerCutInterfaces, AssemblesAverageTwoSidedGeneratedInterfaceForm)
{
    constexpr int marker = 318;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{2.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 3.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 4.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});

    auto dof_map = createSingleCellDofMap(4);
    MockFunctionSpace space;
    DenseMatrixView matrix(4);

    CutIntegrationContext cut_context;
    cut_context.addGeneratedInterfaceDomain(makeReferencePlaneInterfaceDomain(marker));

    forms::FormCompiler compiler;
    const auto u = forms::TrialFunction(space, "u");
    const auto v = forms::TestFunction(space, "v");
    auto ir = compiler.compileBilinear((forms::avg(u) * forms::avg(v)).dI(marker));
    forms::FormKernel kernel(std::move(ir));
    ASSERT_TRUE(kernel.requiresTwoSidedInterfaceFace());

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    const auto result = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, space, space, kernel,
        &matrix, nullptr, /*assemble_matrix=*/true, /*assemble_vector=*/false);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.interface_faces_assembled, 1);
    EXPECT_GT(matrix.getMatrixEntry(0, 0), 0.0);
    EXPECT_GT(matrix.getMatrixEntry(1, 1), 0.0);
    EXPECT_GT(matrix.getMatrixEntry(2, 2), 0.0);
    EXPECT_GT(matrix.getMatrixEntry(3, 3), 0.0);
}

TEST(StandardAssemblerCutInterfaces, AssemblesJumpTwoSidedGeneratedInterfaceForm)
{
    constexpr int marker = 319;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{2.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 3.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 4.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});

    auto dof_map = createSingleCellDofMap(4);
    MockFunctionSpace space;
    DenseMatrixView matrix(4);

    CutIntegrationContext cut_context;
    cut_context.addGeneratedInterfaceDomain(makeReferencePlaneInterfaceDomain(marker));

    forms::FormCompiler compiler;
    const auto u = forms::TrialFunction(space, "u");
    const auto v = forms::TestFunction(space, "v");
    auto ir = compiler.compileBilinear((forms::jump(u) * forms::jump(v)).dI(marker));
    forms::FormKernel kernel(std::move(ir));
    ASSERT_TRUE(kernel.requiresTwoSidedInterfaceFace());

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    const auto result = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, space, space, kernel,
        &matrix, nullptr, /*assemble_matrix=*/true, /*assemble_vector=*/false);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.interface_faces_assembled, 1);
    for (GlobalIndex i = 0; i < 4; ++i) {
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(matrix.getMatrixEntry(i, j), 0.0, 1e-12);
        }
    }
}

TEST(StandardAssemblerCutInterfaces, TwoPhaseNitscheDiffusionCancelsForContinuousGeneratedTrace)
{
    constexpr int marker = 320;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{2.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 3.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 4.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});

    auto dof_map = createSingleCellDofMap(4);
    MockFunctionSpace space;
    TestDenseSystemView system(4);

    CutIntegrationContext cut_context;
    cut_context.addGeneratedInterfaceDomain(makeReferencePlaneInterfaceDomain(marker));

    forms::FormCompiler compiler;
    const auto u = forms::TrialFunction(space, "u");
    const auto v = forms::TestFunction(space, "v");
    const auto n = forms::FormExpr::normal();
    const auto k_plus = forms::FormExpr::constant(Real{2.0});
    const auto k_minus = forms::FormExpr::constant(Real{5.0});
    const auto avg_flux_u =
        Real{0.5} * (k_plus * forms::inner(forms::grad(u).plus(), n.plus()) +
                     k_minus * forms::inner(forms::grad(u).minus(), n.minus()));
    const auto avg_flux_v =
        Real{0.5} * (k_plus * forms::inner(forms::grad(v).plus(), n.plus()) +
                     k_minus * forms::inner(forms::grad(v).minus(), n.minus()));
    const auto penalty = forms::FormExpr::constant(Real{24.0});
    auto ir = compiler.compileBilinear(
        (-avg_flux_u * forms::jump(v) -
         avg_flux_v * forms::jump(u) +
         penalty * forms::jump(u) * forms::jump(v)).dI(marker));
    forms::FormKernel kernel(std::move(ir));
    ASSERT_TRUE(kernel.requiresTwoSidedInterfaceFace());

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    const auto result = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, space, space, kernel,
        &system, nullptr, /*assemble_matrix=*/true, /*assemble_vector=*/false);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.interface_faces_assembled, 1);
    for (GlobalIndex i = 0; i < 4; ++i) {
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(system.getMatrixEntry(i, j), 0.0, 1e-12);
        }
    }
}

TEST(StandardAssemblerCutInterfaces, BalancedVectorTractionCouplingCancelsOnGeneratedInterface)
{
    constexpr int marker = 321;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{2.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 3.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 4.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});

    auto scalar_space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    spaces::ProductSpace vector_space(scalar_space, /*components=*/3);
    auto dof_map = createSingleCellDofMap(12);
    TestDenseSystemView system(12);

    CutIntegrationContext cut_context;
    cut_context.addGeneratedInterfaceDomain(makeReferencePlaneInterfaceDomain(marker));

    forms::FormCompiler compiler;
    const auto v = forms::TestFunction(vector_space, "v");
    const auto n = forms::FormExpr::normal();
    const auto traction_scale = forms::FormExpr::constant(Real{3.0});
    auto ir = compiler.compileLinear(
        (forms::inner(traction_scale * n.plus(), v.plus()) +
         forms::inner(traction_scale * n.minus(), v.minus())).dI(marker));
    forms::FormKernel kernel(std::move(ir));
    ASSERT_TRUE(kernel.requiresTwoSidedInterfaceFace());

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    const auto result = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, vector_space, vector_space, kernel,
        nullptr, &system, /*assemble_matrix=*/false, /*assemble_vector=*/true);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.interface_faces_assembled, 1);
    for (GlobalIndex i = 0; i < 12; ++i) {
        EXPECT_NEAR(system.getVectorEntry(i), 0.0, 1e-12);
    }
}

TEST(StandardAssemblerCutInterfaces, AverageGeneratedTraceMatchesManufacturedSurfaceLoad)
{
    constexpr int marker = 322;
    constexpr Real manufactured_value = Real{4.25};
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{2.0, 0.0, 0.0},
            std::array<Real, 3>{0.0, 3.0, 0.0},
            std::array<Real, 3>{0.0, 0.0, 4.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});

    auto dof_map = createSingleCellDofMap(4);
    MockFunctionSpace space;
    TestDenseSystemView matrix_system(4);
    TestDenseSystemView load_system(4);

    CutIntegrationContext cut_context;
    cut_context.addGeneratedInterfaceDomain(makeReferencePlaneInterfaceDomain(marker));

    forms::FormCompiler compiler;
    const auto u = forms::TrialFunction(space, "u");
    const auto v = forms::TestFunction(space, "v");
    forms::FormKernel matrix_kernel(
        compiler.compileBilinear((forms::avg(u) * forms::avg(v)).dI(marker)));
    forms::FormKernel load_kernel(
        compiler.compileLinear((forms::FormExpr::constant(manufactured_value) *
                                forms::avg(v)).dI(marker)));
    ASSERT_TRUE(matrix_kernel.requiresTwoSidedInterfaceFace());
    ASSERT_TRUE(load_kernel.requiresTwoSidedInterfaceFace());

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    auto result = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, space, space, matrix_kernel,
        &matrix_system, nullptr, /*assemble_matrix=*/true, /*assemble_vector=*/false);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.interface_faces_assembled, 1);

    result = assembler.assembleCutInterfaces(
        mesh, cut_context, marker, space, space, load_kernel,
        nullptr, &load_system, /*assemble_matrix=*/false, /*assemble_vector=*/true);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.interface_faces_assembled, 1);

    for (GlobalIndex i = 0; i < 4; ++i) {
        Real action = Real{0.0};
        for (GlobalIndex j = 0; j < 4; ++j) {
            action += matrix_system.getMatrixEntry(i, j) * manufactured_value;
        }
        EXPECT_NEAR(action, load_system.getVectorEntry(i), 1e-12);
    }
}

class SinglePointMeshAccess final : public IMeshAccess {
public:
    [[nodiscard]] GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return true; }
    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override { return ElementType::Point1; }

    void getCellNodes(GlobalIndex /*cell_id*/, std::vector<GlobalIndex>& nodes) const override {
        nodes.assign({0});
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex /*node_id*/) const override {
        return {0.0, 0.0, 0.0};
    }

    void getCellCoordinates(GlobalIndex /*cell_id*/,
                            std::vector<std::array<Real, 3>>& coords) const override {
        coords.assign({{0.0, 0.0, 0.0}});
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex /*face_id*/,
                                               GlobalIndex /*cell_id*/) const override {
        return 0;
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override { return 0; }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex>
    getInteriorFaceCells(GlobalIndex /*face_id*/) const override {
        return {-1, -1};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }
    void forEachBoundaryFace(int /*marker*/,
                             std::function<void(GlobalIndex, GlobalIndex)> /*callback*/) const override {}
    void forEachInteriorFace(
        std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override {}
};

class EmptyOutputKernel final : public AssemblyKernel {
public:
    void computeCell(const AssemblyContext& /*ctx*/, KernelOutput& /*output*/) override {}
    [[nodiscard]] RequiredData getRequiredData() const noexcept override { return RequiredData::None; }
    [[nodiscard]] bool isMatrixOnly() const noexcept override { return true; }
};

class NaNKernel final : public AssemblyKernel {
public:
    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override {
        const LocalIndex n = ctx.numTestDofs();
        output.local_matrix.assign(static_cast<std::size_t>(n) * static_cast<std::size_t>(n),
                                   std::numeric_limits<Real>::quiet_NaN());
        output.has_matrix = true;
        output.has_vector = false;
    }
    [[nodiscard]] RequiredData getRequiredData() const noexcept override { return RequiredData::None; }
    [[nodiscard]] bool isMatrixOnly() const noexcept override { return true; }
};

class InfKernel final : public AssemblyKernel {
public:
    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override {
        const LocalIndex n = ctx.numTestDofs();
        output.local_matrix.assign(static_cast<std::size_t>(n) * static_cast<std::size_t>(n),
                                   std::numeric_limits<Real>::infinity());
        output.has_matrix = true;
        output.has_vector = false;
    }
    [[nodiscard]] RequiredData getRequiredData() const noexcept override { return RequiredData::None; }
    [[nodiscard]] bool isMatrixOnly() const noexcept override { return true; }
};

} // namespace

TEST(StandardAssemblerEdgeCases, EmptyMeshNoCrashAndNoInsertions) {
    EmptyMeshAccess mesh;
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);

    dofs::DofMap dof_map(0, 0, 0);
    dof_map.setNumDofs(0);
    dof_map.setNumLocalDofs(0);
    dof_map.finalize();

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);

    DenseMatrixView A(0);
    IdentityKernel kernel;

    const auto result = assembler.assembleMatrix(mesh, space, space, kernel, A);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 0);
    EXPECT_EQ(A.numRows(), 0);
}

TEST(StandardAssemblerEdgeCases, SingleElementMeshAssemblesIdentity) {
    const std::array<std::array<Real, 3>, 4> nodes = {{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }};
    ConfigurableSingleTetraMeshAccess mesh(nodes, /*cell_nodes=*/{0, 1, 2, 3});

    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);

    dofs::DofMap dof_map(1, 4, 4);
    const std::array<GlobalIndex, 4> dofs = {0, 1, 2, 3};
    dof_map.setCellDofs(0, dofs);
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);
    dof_map.finalize();

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);

    DenseMatrixView A(4);
    IdentityKernel kernel;
    const auto result = assembler.assembleMatrix(mesh, space, space, kernel, A);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 1);

    for (GlobalIndex i = 0; i < 4; ++i) {
        for (GlobalIndex j = 0; j < 4; ++j) {
            const Real expected = (i == j) ? 1.0 : 0.0;
            EXPECT_DOUBLE_EQ(A.getMatrixEntry(i, j), expected);
        }
    }
}

TEST(StandardAssemblerEdgeCases, SingleNodePoint1IfSupported) {
    try {
        SinglePointMeshAccess mesh;
        spaces::H1Space space(ElementType::Point1, /*order=*/1);

        dofs::DofMap dof_map(1, 1, 1);
        const std::array<GlobalIndex, 1> dofs = {0};
        dof_map.setCellDofs(0, dofs);
        dof_map.setNumDofs(1);
        dof_map.setNumLocalDofs(1);
        dof_map.finalize();

        StandardAssembler assembler;
        assembler.setDofMap(dof_map);

        DenseMatrixView A(1);
        IdentityKernel kernel;
        const auto result = assembler.assembleMatrix(mesh, space, space, kernel, A);
        EXPECT_TRUE(result.success);
        EXPECT_DOUBLE_EQ(A.getMatrixEntry(0, 0), 1.0);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "Point1 element path not supported: " << e.what();
    }
}

TEST(StandardAssemblerEdgeCases, RectangularAssemblyWithOffsets) {
    const std::array<std::array<Real, 3>, 4> nodes = {{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }};
    ConfigurableSingleTetraMeshAccess mesh(nodes, /*cell_nodes=*/{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);

    dofs::DofMap dof_map(1, 4, 4);
    const std::array<GlobalIndex, 4> dofs = {0, 1, 2, 3};
    dof_map.setCellDofs(0, dofs);
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);
    dof_map.finalize();

    IdentityKernel kernel;

    // Row offset only.
    {
        StandardAssembler assembler;
        assembler.setRowDofMap(dof_map, /*row_offset=*/2);
        assembler.setColDofMap(dof_map, /*col_offset=*/0);
        DenseMatrixView A(/*rows=*/6, /*cols=*/4);
        assembler.assembleMatrix(mesh, space, space, kernel, A);
        EXPECT_DOUBLE_EQ(A.getMatrixEntry(2, 0), 1.0);
        EXPECT_DOUBLE_EQ(A.getMatrixEntry(0, 0), 0.0);
    }

    // Col offset only.
    {
        StandardAssembler assembler;
        assembler.setRowDofMap(dof_map, /*row_offset=*/0);
        assembler.setColDofMap(dof_map, /*col_offset=*/3);
        DenseMatrixView A(/*rows=*/4, /*cols=*/7);
        assembler.assembleMatrix(mesh, space, space, kernel, A);
        EXPECT_DOUBLE_EQ(A.getMatrixEntry(0, 3), 1.0);
        EXPECT_DOUBLE_EQ(A.getMatrixEntry(0, 0), 0.0);
    }

    // Both offsets.
    {
        StandardAssembler assembler;
        assembler.setRowDofMap(dof_map, /*row_offset=*/2);
        assembler.setColDofMap(dof_map, /*col_offset=*/3);
        DenseMatrixView A(/*rows=*/6, /*cols=*/7);
        assembler.assembleMatrix(mesh, space, space, kernel, A);
        EXPECT_DOUBLE_EQ(A.getMatrixEntry(2, 3), 1.0);
        EXPECT_DOUBLE_EQ(A.getMatrixEntry(0, 0), 0.0);
    }
}

TEST(StandardAssemblerEdgeCases, KernelReturnsEmptyOutputNoInsertions) {
    const std::array<std::array<Real, 3>, 4> nodes = {{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }};
    ConfigurableSingleTetraMeshAccess mesh(nodes, /*cell_nodes=*/{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);

    dofs::DofMap dof_map(1, 4, 4);
    const std::array<GlobalIndex, 4> dofs = {0, 1, 2, 3};
    dof_map.setCellDofs(0, dofs);
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);
    dof_map.finalize();

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);

    DenseMatrixView A(4);
    EmptyOutputKernel kernel;
    const auto result = assembler.assembleMatrix(mesh, space, space, kernel, A);
    EXPECT_TRUE(result.success);

    for (GlobalIndex i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(A.getMatrixEntry(i, i), 0.0);
    }
}

TEST(StandardAssemblerEdgeCases, KernelReturnsNaNThrowsWhenEnabled) {
    const std::array<std::array<Real, 3>, 4> nodes = {{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }};
    ConfigurableSingleTetraMeshAccess mesh(nodes, /*cell_nodes=*/{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);

    dofs::DofMap dof_map(1, 4, 4);
    const std::array<GlobalIndex, 4> dofs = {0, 1, 2, 3};
    dof_map.setCellDofs(0, dofs);
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);
    dof_map.finalize();

    AssemblyOptions opts;
    opts.check_finite_values = true;
    StandardAssembler assembler(opts);
    assembler.setDofMap(dof_map);

    DenseMatrixView A(4);
    NaNKernel kernel;
    EXPECT_THROW(assembler.assembleMatrix(mesh, space, space, kernel, A), std::runtime_error);
}

TEST(StandardAssemblerEdgeCases, KernelReturnsInfThrowsWhenEnabled) {
    const std::array<std::array<Real, 3>, 4> nodes = {{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }};
    ConfigurableSingleTetraMeshAccess mesh(nodes, /*cell_nodes=*/{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);

    dofs::DofMap dof_map(1, 4, 4);
    const std::array<GlobalIndex, 4> dofs = {0, 1, 2, 3};
    dof_map.setCellDofs(0, dofs);
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);
    dof_map.finalize();

    AssemblyOptions opts;
    opts.check_finite_values = true;
    StandardAssembler assembler(opts);
    assembler.setDofMap(dof_map);

    DenseMatrixView A(4);
    InfKernel kernel;
    EXPECT_THROW(assembler.assembleMatrix(mesh, space, space, kernel, A), std::runtime_error);
}

TEST(StandardAssemblerEdgeCases, NearZeroJacobianProducesSmallMassMatrix) {
    constexpr Real eps = 1e-12;
    const std::array<std::array<Real, 3>, 4> nodes = {{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, eps},
    }};
    ConfigurableSingleTetraMeshAccess mesh(nodes, /*cell_nodes=*/{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);

    dofs::DofMap dof_map(1, 4, 4);
    const std::array<GlobalIndex, 4> dofs = {0, 1, 2, 3};
    dof_map.setCellDofs(0, dofs);
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);
    dof_map.finalize();

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);

    DenseMatrixView A(4);
    MassKernel kernel;
    assembler.assembleMatrix(mesh, space, space, kernel, A);

    const Real volume = eps / 6.0;
    const Real expected_m00 = volume / 10.0;  // P1 tetra mass matrix diag = V/10

    EXPECT_NEAR(A.getMatrixEntry(0, 0), expected_m00, expected_m00 * 1e-6 + 1e-18);
}

TEST(StandardAssemblerEdgeCases, InvertedElementMassMatrixMatchesNonInverted) {
    const std::array<std::array<Real, 3>, 4> nodes = {{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }};
    ConfigurableSingleTetraMeshAccess mesh_a(nodes, /*cell_nodes=*/{0, 1, 2, 3});
    ConfigurableSingleTetraMeshAccess mesh_b(nodes, /*cell_nodes=*/{1, 0, 2, 3});  // inverted orientation

    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);

    dofs::DofMap dof_map(1, 4, 4);
    const std::array<GlobalIndex, 4> dofs = {0, 1, 2, 3};
    dof_map.setCellDofs(0, dofs);
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);
    dof_map.finalize();

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);

    MassKernel kernel;
    DenseMatrixView A(4);
    DenseMatrixView B(4);
    assembler.assembleMatrix(mesh_a, space, space, kernel, A);
    assembler.assembleMatrix(mesh_b, space, space, kernel, B);

    for (GlobalIndex i = 0; i < 4; ++i) {
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(A.getMatrixEntry(i, j), B.getMatrixEntry(i, j), 1e-12);
        }
    }
}

TEST(StandardAssemblerCaches, ReusedAssemblerRebuildsFlatCoordinatesAfterGeometryRevision)
{
    std::array<std::array<Real, 3>, 4> nodes = {{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }};
    ConfigurableSingleTetraMeshAccess mesh(nodes, /*cell_nodes=*/{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);
    auto dof_map = createSingleCellDofMap(4);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    auto assemble_fused_mass = [&](TestDenseSystemView& view) {
        MassKernel kernel;
        const FusedCellTerm term{
            .test_space = &space,
            .trial_space = &space,
            .kernel = &kernel,
            .row_dof_map = &dof_map,
            .col_dof_map = &dof_map,
            .row_dof_offset = 0,
            .col_dof_offset = 0,
            .matrix_view = &view,
            .vector_view = nullptr,
            .assemble_matrix = true,
            .assemble_vector = false,
        };
        return assembler.assembleCellsFused(mesh, std::span<const FusedCellTerm>(&term, 1));
    };

    MassKernel first_kernel;
    TestDenseSystemView first(4);
    first.zero();
    const auto first_result = assemble_fused_mass(first);
    EXPECT_TRUE(first_result.success);
    const Real first_diag = first.getMatrixEntry(0, 0);

    nodes[3] = {0.0, 0.0, 2.0};
    mesh.setNodes(nodes);

    TestDenseSystemView second(4);
    second.zero();
    const auto second_result = assemble_fused_mass(second);
    EXPECT_TRUE(second_result.success);

    EXPECT_NEAR(second.getMatrixEntry(0, 0), Real(2.0) * first_diag, 1e-12);

    nodes[3] = {0.0, 0.0, 3.0};
    mesh.setNodes(nodes);

    MassKernel third_kernel;
    TestDenseSystemView third(4);
    third.zero();
    const auto third_result = assembler.assembleMatrix(mesh, space, space, third_kernel, third);
    EXPECT_TRUE(third_result.success);

    EXPECT_NEAR(third.getMatrixEntry(0, 0), Real(3.0) * first_diag, 1e-12);
}

/// Records the auxiliary state each cell sees, through the legacy alias
/// (coupledAuxState, read by AuxiliaryStateRef) and the neutral accessor.
class AuxiliaryStateEchoKernel final : public AssemblyKernel {
public:
    [[nodiscard]] bool supportsCellBatch() const noexcept override { return true; }
    [[nodiscard]] RequiredData getRequiredData() const override { return RequiredData::None; }

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        record(ctx);
        fill(ctx, output);
    }

    void computeCellBatch(std::span<const AssemblyContext* const> contexts,
                          std::span<KernelOutput> outputs) override
    {
        ++batch_calls;
        for (std::size_t idx = 0; idx < contexts.size(); ++idx) {
            if (contexts[idx] != nullptr) {
                record(*contexts[idx]);
                fill(*contexts[idx], outputs[idx]);
            }
        }
    }

    std::vector<Real> legacy;
    std::vector<Real> neutral;
    int batch_calls{0};

private:
    void record(const AssemblyContext& ctx)
    {
        legacy.push_back(ctx.coupledAuxState().empty() ? Real(-100.0) : ctx.coupledAuxState()[0]);
        neutral.push_back(ctx.auxiliaryState().empty() ? Real(-100.0) : ctx.auxiliaryState()[0]);
    }

    static void fill(const AssemblyContext& ctx, KernelOutput& output)
    {
        const auto n = ctx.numTestDofs();
        output.local_matrix.assign(static_cast<std::size_t>(n * n), 0.0);
        output.local_vector.assign(static_cast<std::size_t>(n), 0.0);
        output.has_matrix = true;
        output.has_vector = false;
    }
};

// A batch slot of fused assembly persists from one assembly to the next.  It
// must see the auxiliary state of the current assembly through the legacy
// alias as well, not the buffer of the preceding one.
TEST(StandardAssemblerCaches, FusedBatchSlotsSeeTheCurrentLegacyAuxiliaryState)
{
    const std::array<std::array<Real, 3>, 4> nodes = {{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }};
    ConfigurableSingleTetraMeshAccess mesh(nodes, /*cell_nodes=*/{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);
    auto dof_map = createSingleCellDofMap(4);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    const std::vector<Real> first_state{1.5};
    const std::vector<Real> second_state{-2.5};
    for (const auto* state : {&first_state, &second_state}) {
        SCOPED_TRACE(::testing::Message() << "state " << (*state)[0]);
        // As SystemAssembly binds them before each assembly.
        assembler.setCoupledValues({}, {});
        assembler.setAuxiliaryValues({}, *state, {});
        AuxiliaryStateEchoKernel kernel;
        TestDenseSystemView view(4);
        view.zero();
        const FusedCellTerm term{
            .test_space = &space,
            .trial_space = &space,
            .kernel = &kernel,
            .row_dof_map = &dof_map,
            .col_dof_map = &dof_map,
            .row_dof_offset = 0,
            .col_dof_offset = 0,
            .matrix_view = &view,
            .vector_view = nullptr,
            .assemble_matrix = true,
            .assemble_vector = false,
        };
        EXPECT_TRUE(assembler.assembleCellsFused(mesh, std::span<const FusedCellTerm>(&term, 1)).success);
        EXPECT_GT(kernel.batch_calls, 0);
        ASSERT_FALSE(kernel.legacy.empty());
        for (std::size_t i = 0; i < kernel.legacy.size(); ++i) {
            EXPECT_EQ(kernel.neutral[i], (*state)[0]);
            EXPECT_EQ(kernel.legacy[i], (*state)[0]);
        }
    }
}

/// The unit square cut into two triangles.
class TwoTriangleSquareMeshAccess final : public IMeshAccess {
public:
    [[nodiscard]] GlobalIndex numCells() const override { return 2; }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return 2; }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return true; }
    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override { return ElementType::Triangle3; }
    void getCellNodes(GlobalIndex cell_id, std::vector<GlobalIndex>& nodes) const override
    {
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_id));
        nodes.assign(cell.begin(), cell.end());
    }
    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }
    void getCellCoordinates(GlobalIndex cell_id, std::vector<std::array<Real, 3>>& coords) const override
    {
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_id));
        coords.resize(cell.size());
        for (std::size_t i = 0; i < cell.size(); ++i) {
            coords[i] = nodes_.at(static_cast<std::size_t>(cell[i]));
        }
    }
    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex /*face_id*/, GlobalIndex /*cell_id*/) const override
    {
        return 0;
    }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex /*face_id*/) const override { return -1; }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }
    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        callback(0);
        callback(1);
    }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override { forEachCell(callback); }
    void forEachBoundaryFace(int /*marker*/, std::function<void(GlobalIndex, GlobalIndex)> /*callback*/) const override {}
    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override {}

private:
    std::vector<std::array<Real, 3>> nodes_{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {1.0, 1.0, 0.0}};
    std::array<std::array<GlobalIndex, 3>, 2> cells_{{{0, 1, 2}, {1, 3, 2}}};
};

// Fused assembly of a space whose element depends on the cell (a P1 and a P2
// triangle) integrates each cell with the rule of its own element, as
// assembly cell by cell does, whichever cell comes first.
TEST(StandardAssemblerFused, CellDependentSpaceUsesEachCellsQuadrature)
{
    for (const bool p2_first : {false, true}) {
        SCOPED_TRACE(p2_first ? "P2 cell first" : "P1 cell first");
        TwoTriangleSquareMeshAccess mesh;
        spaces::AdaptiveSpace space;
        space.add_level(1, std::make_shared<spaces::L2Space>(ElementType::Triangle3, 1));
        space.add_level(2, std::make_shared<spaces::L2Space>(ElementType::Triangle3, 2));
        space.resize_element_orders(2);
        space.set_element_order(0, p2_first ? 2 : 1);
        space.set_element_order(1, p2_first ? 1 : 2);
        const auto n0 = static_cast<GlobalIndex>(space.dofs_per_element(0));
        const auto n1 = static_cast<GlobalIndex>(space.dofs_per_element(1));
        const auto n = n0 + n1;
        dofs::DofMap dof_map(2, n, static_cast<LocalIndex>(std::max(n0, n1)));
        std::vector<GlobalIndex> cell0(static_cast<std::size_t>(n0));
        std::vector<GlobalIndex> cell1(static_cast<std::size_t>(n1));
        std::iota(cell0.begin(), cell0.end(), GlobalIndex{0});
        std::iota(cell1.begin(), cell1.end(), n0);
        dof_map.setCellDofs(0, cell0);
        dof_map.setCellDofs(1, cell1);
        dof_map.setNumDofs(n);
        dof_map.setNumLocalDofs(n);
        dof_map.finalize();

        StandardAssembler per_cell;
        per_cell.setDofMap(dof_map);
        MassKernel per_cell_kernel;
        TestDenseSystemView expected(n);
        expected.zero();
        EXPECT_TRUE(per_cell.assembleMatrix(mesh, space, space, per_cell_kernel, expected).success);

        StandardAssembler fused;
        fused.setDofMap(dof_map);
        MassKernel fused_kernel;
        TestDenseSystemView actual(n);
        actual.zero();
        const FusedCellTerm term{
            .test_space = &space,
            .trial_space = &space,
            .kernel = &fused_kernel,
            .row_dof_map = &dof_map,
            .col_dof_map = &dof_map,
            .row_dof_offset = 0,
            .col_dof_offset = 0,
            .matrix_view = &actual,
            .vector_view = nullptr,
            .assemble_matrix = true,
            .assemble_vector = false,
        };
        EXPECT_TRUE(fused.assembleCellsFused(mesh, std::span<const FusedCellTerm>(&term, 1)).success);
        for (GlobalIndex i = 0; i < n; ++i) {
            for (GlobalIndex j = 0; j < n; ++j) {
                EXPECT_NEAR(actual.getMatrixEntry(i, j), expected.getMatrixEntry(i, j), 1e-14) << i << "," << j;
            }
        }
    }
}

namespace {

class TriangleQuadH1Space final : public spaces::H1Space {
public:
    TriangleQuadH1Space(int degree, bool second_is_quad)
        : H1Space(ElementType::Triangle3, degree), quad_(ElementType::Quad4, degree), second_is_quad_(second_is_quad) {}

    const elements::Element& getElement(ElementType type, GlobalIndex) const noexcept override {
        return type == ElementType::Quad4 ? quad_.element() : element();
    }
    std::size_t dofs_per_element(GlobalIndex cell) const noexcept override {
        return cell == 1 && second_is_quad_ ? quad_.element().num_dofs() : element().num_dofs();
    }
private:
    spaces::H1Space quad_;
    bool second_is_quad_;
};

enum class BlockCellCase { AdditionalTerm, DifferentRules, MixedCells, AdaptiveBlock };

template<class Container>
void checkResolvedCellBlocks(BlockCellCase mode, bool base_fallback)
{
    const bool quad = mode == BlockCellCase::MixedCells;
    const bool extra = mode == BlockCellCase::AdditionalTerm || mode == BlockCellCase::DifferentRules;
    auto base = std::make_shared<MeshBase>();
    std::vector<real_t> nodes{0, 0, 1, 0, 0, 1,  2, 0, 3, 0};
    if (quad) nodes.insert(nodes.end(), {3, 1, 2, 1});
    else nodes.insert(nodes.end(), {2, 1});
    std::vector<index_t> connectivity(nodes.size() / 2);
    std::iota(connectivity.begin(), connectivity.end(), index_t{0});
    const CellShape triangle{CellFamily::Triangle, 3, 1}, square{CellFamily::Quad, 4, 1};
    base->build_from_arrays(2, nodes, {0, 3, static_cast<offset_t>(connectivity.size())},
                            connectivity, {triangle, quad ? square : triangle});
    base->finalize();
    const auto native_mesh = create_mesh(base);
    MeshAccess mesh(*native_mesh);

    auto p1 = std::make_shared<TriangleQuadH1Space>(1, quad);
    auto p2 = std::make_shared<TriangleQuadH1Space>(2, quad);
    auto rule = std::make_shared<TriangleQuadH1Space>(3, quad);
    auto adaptive = std::make_shared<spaces::AdaptiveSpace>();
    adaptive->add_level(1, p1);
    adaptive->add_level(2, p2);
    adaptive->resize_element_orders(2);
    adaptive->set_element_order(0, 1);
    adaptive->set_element_order(1, 2);
    std::array<const spaces::FunctionSpace*, 2> fields{p1.get(), p2.get()};
    if (mode == BlockCellCase::AdaptiveBlock) fields[1] = adaptive.get();

    auto field_map = [&](const spaces::FunctionSpace& space) {
        const auto n0 = space.getElement(mesh.getCellType(0), 0).num_dofs();
        const auto n1 = space.getElement(mesh.getCellType(1), 1).num_dofs();
        std::vector<GlobalIndex> indices(n0 + n1);
        std::iota(indices.begin(), indices.end(), GlobalIndex{0});
        dofs::DofMap map(2, n0+n1, static_cast<LocalIndex>(std::max(n0, n1)));
        map.setCellDofs(0, std::span(indices).first(n0));
        map.setCellDofs(1, std::span(indices).subspan(n0));
        map.setNumDofs(n0+n1);
        map.setNumLocalDofs(n0+n1);
        map.finalize();
        return map;
    };
    std::array maps{field_map(*fields[0]), field_map(*fields[1])};
    const std::array<GlobalIndex, 2> offset{0, maps[0].getNumDofs()};
    const auto n = offset[1] + maps[1].getNumDofs();
    TestDenseSystemView expected(n), actual(n);
    StandardAssembler per_block, fused;
    per_block.setDofMap(maps[0]);
    fused.setDofMap(maps[0]);

    forms::FormCompiler compiler;
    forms::JITOptions jit;
    jit.enable = true;
    std::vector<typename Container::BlockSpec> blocks;
    const auto x = forms::x().component(0);
    const auto f = forms::FormExpr::constant(1) + x*x*x*x;
    const std::array<Real, 4> stiffness{2., -3., 5., 11.};
    const std::array<Real, 2> loads{3., -7.};
    for (std::size_t i = 0; i < 2; ++i) {
        const auto v = forms::TestFunction(*fields[i], "v");
        for (std::size_t j = 0; j < 3; ++j) {
            const bool load = j == 2;
            const auto trial = load ? i : j;
            const auto u = forms::TrialFunction(*fields[trial], "u");
            auto ir = load ? compiler.compileLinear((loads[i] * f * v).dx())
                           : compiler.compileBilinear((stiffness[2*i + j] * v * u).dx());
            auto reference = std::make_shared<forms::FormKernel>(std::move(ir));
            reference->setCellRuleSpace(rule);
            per_block.setRowDofMap(maps[i], offset[i]);
            per_block.setColDofMap(maps[trial], offset[trial]);
            if (load) {
                ASSERT_TRUE(per_block.assembleVector(mesh, *fields[i], *reference, expected).success);
            } else {
                ASSERT_TRUE(per_block.assembleMatrix(mesh, *fields[i], *fields[trial], *reference, expected).success);
            }
            typename Container::BlockSpec b;
            b.test_field = static_cast<FieldId>(i);
            b.trial_field = static_cast<FieldId>(trial);
            b.want_matrix = !load;
            b.want_vector = load;
            b.fallback_kernel = std::make_shared<forms::jit::JITKernelWrapper>(reference, jit);
            b.test_space = fields[i];
            b.trial_space = fields[trial];
            b.row_dof_map = &maps[i];
            b.col_dof_map = &maps[trial];
            b.row_dof_offset = offset[i];
            b.col_dof_offset = offset[trial];
            blocks.push_back(std::move(b));
        }
    }
    Container container(std::move(blocks), forms::jit::JITCompiler::getOrCreate(jit), jit);
    container.setCellRuleSpace(rule);
    container.setResolved();
    FusedCellTerm parent{.test_space = p1.get(), .trial_space = p1.get(), .kernel = &container,
        .row_dof_map = &maps[0], .col_dof_map = &maps[0], .matrix_view = &actual, .vector_view = &actual,
        .assemble_matrix = true, .assemble_vector = true};
    std::vector<FusedCellTerm> terms{parent};
    RectangularMassKernel other;
    if (extra) {
        other.setCellRuleSpace(mode == BlockCellCase::DifferentRules ? p1 : rule);
        FusedCellTerm leaf = parent;
        leaf.kernel = &other;
        terms.push_back(leaf);
        per_block.setDofMap(maps[0]);
        ASSERT_TRUE(per_block.assembleBoth(mesh, *p1, *p1, other, expected, expected).success);
    }

    for (const auto [matrix, vector] : {std::pair{true, true}, {true, false}, {false, true}}) {
        SCOPED_TRACE(::testing::Message() << "matrix=" << matrix << ", vector=" << vector);
        actual.zero();
        for (auto& t : terms) {
            t.assemble_matrix = matrix;
            t.assemble_vector = vector;
        }
        const auto result = base_fallback ? fused.Assembler::assembleCellsFused(mesh, terms)
                                         : fused.assembleCellsFused(mesh, terms);
        ASSERT_TRUE(result.success);
        const Real area = quad ? 1.5 : 1.;
        // Integral of 1+x^4 on the origin triangle and the translated triangle or square.
        const Real source_integral = area + 1./30 + (quad ? 211./5 : 473./30);
        for (std::size_t i = 0; i < 2; ++i) {
            Real load = 0;
            for (auto r = offset[i]; r < offset[i] + maps[i].getNumDofs(); ++r) {
                EXPECT_NEAR(actual.getVectorEntry(r), vector ? expected.getVectorEntry(r) : 0.0, 1e-11) << r;
                load += actual.getVectorEntry(r);
            }
            EXPECT_NEAR(load, vector ? source_integral * loads[i] + area * (extra && i == 0) : 0.0, 1e-11);
            for (std::size_t j = 0; j < 2; ++j) {
                Real constant_action = 0;
                for (auto r = offset[i]; r < offset[i] + maps[i].getNumDofs(); ++r) {
                    for (auto c = offset[j]; c < offset[j] + maps[j].getNumDofs(); ++c) {
                        EXPECT_NEAR(actual.getMatrixEntry(r, c), matrix ? expected.getMatrixEntry(r, c) : 0.0, 1e-11) << r << "," << c;
                        constant_action += actual.getMatrixEntry(r, c);
                    }
                }
                EXPECT_NEAR(constant_action, matrix ? area * (stiffness[2*i + j] + (extra && i == 0 && j == 0)) : 0.0, 1e-11);
            }
        }
    }
}

} // namespace

TEST(StandardAssemblerFused, ResolvedFieldBlocksSurviveOtherTermsAndCellSpecificRules)
{
    for (auto mode : {BlockCellCase::AdditionalTerm, BlockCellCase::DifferentRules,
                      BlockCellCase::MixedCells, BlockCellCase::AdaptiveBlock}) {
        SCOPED_TRACE(static_cast<int>(mode));
        for (bool base_fallback : {false, true}) {
            SCOPED_TRACE(base_fallback ? "base assembler fallback" : "standard assembler");
            checkResolvedCellBlocks<forms::MixedBlockKernelSet>(mode, base_fallback);
            checkResolvedCellBlocks<forms::MonolithicCellKernel>(mode, base_fallback);
        }
    }
}

TEST(StandardAssemblerCaches, FlatCoordinateCacheReusedForStaticDenseMeshes)
{
    const std::array<std::array<Real, 3>, 4> nodes = {{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }};
    ConfigurableSingleTetraMeshAccess mesh(nodes, /*cell_nodes=*/{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);
    auto dof_map = createSingleCellDofMap(4);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    auto assemble_fused_mass = [&](TestDenseSystemView& view) {
        MassKernel kernel;
        const FusedCellTerm term{
            .test_space = &space,
            .trial_space = &space,
            .kernel = &kernel,
            .row_dof_map = &dof_map,
            .col_dof_map = &dof_map,
            .row_dof_offset = 0,
            .col_dof_offset = 0,
            .matrix_view = &view,
            .vector_view = nullptr,
            .assemble_matrix = true,
            .assemble_vector = false,
        };
        return assembler.assembleCellsFused(mesh, std::span<const FusedCellTerm>(&term, 1));
    };

    TestDenseSystemView first(4);
    first.zero();
    mesh.resetCoordinateQueryCount();
    const auto first_result = assemble_fused_mass(first);
    EXPECT_TRUE(first_result.success);
    const auto first_queries = mesh.coordinateQueryCount();
    EXPECT_GT(first_queries, 0u);

    TestDenseSystemView second(4);
    second.zero();
    const auto second_result = assemble_fused_mass(second);
    EXPECT_TRUE(second_result.success);
    EXPECT_EQ(mesh.coordinateQueryCount(), first_queries);

    for (GlobalIndex i = 0; i < 4; ++i) {
        for (GlobalIndex j = 0; j < 4; ++j) {
            EXPECT_NEAR(second.getMatrixEntry(i, j), first.getMatrixEntry(i, j), 1e-12);
        }
    }
}

TEST(StandardAssemblerCaches, ResolvedTablesRespectDofAndBackendLayoutRevisions)
{
    const std::array<std::array<Real, 3>, 4> nodes = {{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }};
    ConfigurableSingleTetraMeshAccess mesh(nodes, /*cell_nodes=*/{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);

    dofs::DofMap dof_map(1, 4, 4);
    dof_map.setCellDofs(0, std::vector<GlobalIndex>{0, 1, 2, 3});
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    TrackingLayoutSystemView system(4);
    IdentityKernel kernel;

    auto first = assembler.assembleBoth(mesh, space, space, kernel, system, system);
    EXPECT_TRUE(first.success);
    const int matrix_after_first = system.matrixResolveCalls();
    const int vector_after_first = system.vectorResolveCalls();
    EXPECT_GT(matrix_after_first, 0);
    EXPECT_GT(vector_after_first, 0);

    system.zero();
    auto second = assembler.assembleBoth(mesh, space, space, kernel, system, system);
    EXPECT_TRUE(second.success);
    EXPECT_EQ(system.matrixResolveCalls(), matrix_after_first);
    EXPECT_EQ(system.vectorResolveCalls(), vector_after_first);

    dof_map.setNumLocalDofs(4);
    system.zero();
    auto after_dof_revision = assembler.assembleBoth(mesh, space, space, kernel, system, system);
    EXPECT_TRUE(after_dof_revision.success);
    const int matrix_after_dof = system.matrixResolveCalls();
    const int vector_after_dof = system.vectorResolveCalls();
    EXPECT_GT(matrix_after_dof, matrix_after_first);
    EXPECT_GT(vector_after_dof, vector_after_first);

    system.bumpMatrixLayoutRevision();
    system.bumpVectorLayoutRevision();
    system.zero();
    auto after_backend_revision = assembler.assembleBoth(mesh, space, space, kernel, system, system);
    EXPECT_TRUE(after_backend_revision.success);
    EXPECT_GT(system.matrixResolveCalls(), matrix_after_dof);
    EXPECT_GT(system.vectorResolveCalls(), vector_after_dof);
}

TEST(StandardAssemblerEdgeCases, ConstraintChainDistributesToMasters) {
    const std::array<std::array<Real, 3>, 4> nodes = {{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }};
    ConfigurableSingleTetraMeshAccess mesh(nodes, /*cell_nodes=*/{0, 1, 2, 3});
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);

    dofs::DofMap dof_map(1, 4, 4);
    const std::array<GlobalIndex, 4> dofs = {0, 1, 2, 3};
    dof_map.setCellDofs(0, dofs);
    dof_map.setNumDofs(4);
    dof_map.setNumLocalDofs(4);
    dof_map.finalize();

    constraints::AffineConstraints constraints;
    constraints.addLine(0);
    constraints.addEntry(0, 1, 1.0);
    constraints.addLine(1);
    constraints.addEntry(1, 2, 1.0);
    constraints.close();  // resolves chain 0 -> 2

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.setConstraints(&constraints);

    DenseSystemView sys(4);
    IdentityKernel kernel;
    assembler.assembleBoth(mesh, space, space, kernel, sys, sys);

    // Identity local matrix and RHS:
    // dof0 and dof1 are constrained and distribute to master dof2.
    EXPECT_DOUBLE_EQ(sys.getMatrixEntry(2, 2), 3.0);
    EXPECT_DOUBLE_EQ(sys.getVectorEntry(2), 3.0);

    // Constrained rows receive identity diagonals (not term contributions) so
    // factorizations never see empty rows; values are reconstructed by the
    // post-solve distribute().
    EXPECT_DOUBLE_EQ(sys.getMatrixEntry(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(sys.getMatrixEntry(1, 1), 1.0);
    EXPECT_DOUBLE_EQ(sys.getVectorEntry(0), 0.0);
    EXPECT_DOUBLE_EQ(sys.getVectorEntry(1), 0.0);
}

TEST(StandardAssemblerMovingDomain, MissingMeshMotionBindingThrowsClearly)
{
    SingleQuadMeshAccess mesh;
    spaces::H1Space space(ElementType::Quad4, /*order=*/1);
    auto dof_map = createSingleCellDofMap(4);

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();

    DenseVectorView rhs(4);
    MovingDomainProbeKernel kernel(/*displacement_field=*/301, /*velocity_field=*/302);

    try {
        (void)assembler.assembleVector(mesh, space, kernel, rhs);
        FAIL() << "Expected FEException";
    } catch (const FEException& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("meshDisplacement()"), std::string::npos);
        EXPECT_NE(message.find("MeshMotionFieldRole"), std::string::npos);
    }
}

TEST(StandardAssemblerMovingDomain, KernelsAccessMeshMotionAndCurrentReferenceGeometry)
{
    SingleQuadMeshAccess mesh;
    auto current_nodes = mesh.referenceNodes();
    for (auto& x : current_nodes) {
        x[0] += 2.0;
    }
    mesh.setCurrentNodes(std::move(current_nodes));

    auto scalar_space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<spaces::ProductSpace>(scalar_space, /*components=*/2);
    auto scalar_map = createSingleCellDofMap(4);
    auto vector_map = createSingleCellDofMap(8);

    constexpr FieldId kDisplacement = 301;
    constexpr FieldId kVelocity = 302;
    std::array<FieldSolutionAccess, 2> field_access = {{
        FieldSolutionAccess{
            .field = kDisplacement,
            .space = vector_space.get(),
            .dof_map = &vector_map,
            .dof_offset = 0,
        },
        FieldSolutionAccess{
            .field = kVelocity,
            .space = vector_space.get(),
            .dof_map = &vector_map,
            .dof_offset = 8,
        },
    }};

    std::vector<Real> current_solution(16, 0.0);
    std::fill(current_solution.begin(), current_solution.begin() + 8, 0.5);
    std::fill(current_solution.begin() + 8, current_solution.end(), 0.25);

    StandardAssembler assembler;
    assembler.setDofMap(scalar_map);
    assembler.setFieldSolutionAccess(field_access);
    assembler.setMeshMotionFieldAccess(MeshMotionFieldAccess{
        .mesh_displacement = kDisplacement,
        .mesh_velocity = kVelocity,
    });
    assembler.setCurrentSolution(current_solution);
    assembler.initialize();

    MovingDomainProbeKernel kernel(kDisplacement, kVelocity);
    TestDenseSystemView rhs(4);
    rhs.zero();
    const FusedCellTerm term{
        .test_space = scalar_space.get(),
        .trial_space = scalar_space.get(),
        .kernel = &kernel,
        .row_dof_map = &scalar_map,
        .col_dof_map = &scalar_map,
        .row_dof_offset = 0,
        .col_dof_offset = 0,
        .matrix_view = nullptr,
        .vector_view = &rhs,
        .assemble_matrix = false,
        .assemble_vector = true,
    };

    const auto result = assembler.assembleCellsFused(mesh, std::span<const FusedCellTerm>(&term, 1));
    EXPECT_TRUE(result.success);
    ASSERT_GT(kernel.qpts_seen, LocalIndex{0});
    EXPECT_NEAR(kernel.sum_delta_x, Real(2.0) * static_cast<Real>(kernel.qpts_seen), 1e-12);
    EXPECT_NEAR(kernel.sum_displacement_x, Real(0.5) * static_cast<Real>(kernel.qpts_seen), 1e-12);
    EXPECT_NEAR(kernel.sum_velocity_y, Real(0.25) * static_cast<Real>(kernel.qpts_seen), 1e-12);
    EXPECT_NEAR(kernel.max_measure_delta, 0.0, 1e-12);
    EXPECT_NEAR(kernel.first_transform_00, 1.0, 1e-12);
    EXPECT_NEAR(rhs.getVectorEntry(0), kernel.output_value, 1e-12);
}

TEST(StandardAssemblerCaches, MonolithicCompiledDispatchDefersToSelectiveWeightFallback)
{
    ScopedStandardAssemblerEnvVar enable_compiled(
        "SVMP_FE_ENABLE_MONOLITHIC_COMPILED_DISPATCH", "1");
    ScopedStandardAssemblerEnvVar allow_compiled(
        "SVMP_FE_DISABLE_MONOLITHIC_COMPILED_DISPATCH", "0");
    ScopedStandardAssemblerEnvVar disable_compare(
        "SVMP_FE_COMPARE_MONOLITHIC_COMPILED", "0");

    SingleQuadMeshAccess mesh;
    auto scalar_space =
        std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);
    auto scalar_map = createSingleCellDofMap(4);
    auto fallback_kernel =
        std::make_shared<CountingDiameterMassKernel>();

    const auto u = forms::TrialFunction(*scalar_space, "u");
    const auto v = forms::TestFunction(*scalar_space, "v");
    forms::FormCompiler form_compiler;
    auto tangent_ir = form_compiler.compileBilinear(
        (forms::h() * u * v).dx());

    forms::JITOptions jit_options;
    jit_options.enable = true;
    jit_options.vectorize = false;
    auto jit_compiler = forms::jit::JITCompiler::getOrCreate(jit_options);

    std::vector<forms::MonolithicCellKernel::BlockSpec> blocks;
    blocks.push_back(forms::MonolithicCellKernel::BlockSpec{
        .test_field = 1,
        .trial_field = 1,
        .want_matrix = true,
        .want_vector = false,
        .fallback_kernel = fallback_kernel,
        .tangent_ir = std::move(tangent_ir),
        .test_space = scalar_space.get(),
        .trial_space = scalar_space.get(),
        .row_dof_map = &scalar_map,
        .col_dof_map = &scalar_map,
        .row_dof_offset = 0,
        .col_dof_offset = 0,
    });

    forms::MonolithicCellKernel monolithic_kernel(
        std::move(blocks), std::move(jit_compiler), jit_options);
    monolithic_kernel.setResolved();
    monolithic_kernel.ensureCompiled();
    if (!monolithic_kernel.hasCompiledDispatch()) {
        GTEST_SKIP() << monolithic_kernel.compileMessage();
    }

    TimeIntegrationContext time_ctx;
    time_ctx.time_derivative_term_weight = Real{1.0};
    time_ctx.non_time_derivative_term_weight = Real{1.0};

    StandardAssembler assembler;
    assembler.setDofMap(scalar_map);
    assembler.setTimeIntegrationContext(&time_ctx);
    assembler.initialize();

    TestDenseSystemView output(4);
    const FusedCellTerm parent_term{
        .test_space = scalar_space.get(),
        .trial_space = scalar_space.get(),
        .kernel = &monolithic_kernel,
        .row_dof_map = &scalar_map,
        .col_dof_map = &scalar_map,
        .row_dof_offset = 0,
        .col_dof_offset = 0,
        .matrix_view = &output,
        .vector_view = nullptr,
        .assemble_matrix = true,
        .assemble_vector = false,
    };

    output.zero();
    const auto compiled = assembler.assembleCellsFused(
        mesh, std::span<const FusedCellTerm>(&parent_term, 1));
    ASSERT_TRUE(compiled.success);
    EXPECT_EQ(fallback_kernel->computeCellCalls(), 0)
        << "control assembly did not take the env-enabled coupled dispatch";
    const auto compiled_matrix = output.matrix();
    Real compiled_l1 = 0.0;
    for (const auto value : compiled_matrix) {
        EXPECT_TRUE(std::isfinite(value));
        compiled_l1 += std::abs(value);
    }
    EXPECT_GT(compiled_l1, 0.0);

    time_ctx.time_derivative_term_weight = Real{0.0};
    time_ctx.non_time_derivative_term_weight = Real{1.0};
    output.zero();
    const auto selective = assembler.assembleCellsFused(
        mesh, std::span<const FusedCellTerm>(&parent_term, 1));
    ASSERT_TRUE(selective.success);
    EXPECT_EQ(fallback_kernel->computeCellCalls(), 1)
        << "coupled compiled dispatch bypassed selective-weight fallback";

    ASSERT_EQ(output.matrix().size(), compiled_matrix.size());
    for (std::size_t i = 0; i < compiled_matrix.size(); ++i) {
        EXPECT_NEAR(output.matrix()[i], compiled_matrix[i], Real{1.0e-12})
            << "matrix[" << i << "]";
    }
}

TEST(StandardAssemblerCaches, MonolithicFieldPopulationFastPathMatchesSequentialFallbackOnQuad4)
{
    SingleQuadMeshAccess mesh;
    auto scalar_space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);
    auto vector_space = std::make_shared<spaces::ProductSpace>(scalar_space, /*components=*/2);
    auto scalar_map = createSingleCellDofMap(4);
    auto vector_map = createSingleCellDofMap(8);

    constexpr FieldId kScalarField = 101;
    constexpr FieldId kVectorField = 102;

    std::array<FieldSolutionAccess, 2> field_access = {{
        FieldSolutionAccess{
            .field = kScalarField,
            .space = scalar_space.get(),
            .dof_map = &scalar_map,
            .dof_offset = 0,
        },
        FieldSolutionAccess{
            .field = kVectorField,
            .space = vector_space.get(),
            .dof_map = &vector_map,
            .dof_offset = 4,
        },
    }};

    std::vector<Real> current(12, 0.0);
    std::vector<Real> previous1(12, 0.0);
    std::vector<Real> previous2(12, 0.0);
    for (std::size_t i = 0; i < current.size(); ++i) {
        current[i] = Real(0.07) * Real(i + 1);
        previous1[i] = Real(-0.03) * Real(i + 2);
        previous2[i] = Real(0.02) * Real(i + 3);
    }

    TimeIntegrationContext time_ctx;
    time_ctx.integrator_name = "test-history";
    time_ctx.dt1 = TimeDerivativeStencil{
        .order = 1,
        .a = {Real(1.0), Real(-1.0), Real(0.25)},
    };

    auto configure_field_state = [&](StandardAssembler& assembler) {
        assembler.setFieldSolutionAccess(field_access);
        assembler.setCurrentSolution(current);
        assembler.setPreviousSolution(previous1);
        assembler.setPreviousSolution2(previous2);
        assembler.setTimeIntegrationContext(&time_ctx);
    };

    auto block0_kernel = std::make_shared<FieldAwareKernel>(kScalarField, kVectorField);
    auto block1_kernel = std::make_shared<FieldAwareKernel>(kScalarField, kVectorField);

    TestDenseSystemView reference(8);
    reference.zero();

    StandardAssembler sequential;
    sequential.setDofMap(scalar_map);
    sequential.initialize();
    configure_field_state(sequential);

    sequential.setRowDofMap(scalar_map, /*row_offset=*/0);
    sequential.setColDofMap(scalar_map, /*col_offset=*/0);
    auto seq0 = sequential.assembleBoth(
        mesh, *scalar_space, *scalar_space, *block0_kernel, reference, reference);
    EXPECT_TRUE(seq0.success);

    sequential.setRowDofMap(scalar_map, /*row_offset=*/4);
    sequential.setColDofMap(scalar_map, /*col_offset=*/4);
    auto seq1 = sequential.assembleBoth(
        mesh, *scalar_space, *scalar_space, *block1_kernel, reference, reference);
    EXPECT_TRUE(seq1.success);

    std::vector<forms::MonolithicCellKernel::BlockSpec> blocks;
    blocks.push_back(forms::MonolithicCellKernel::BlockSpec{
        .test_field = 1,
        .trial_field = 1,
        .want_matrix = true,
        .want_vector = true,
        .fallback_kernel = block0_kernel,
        .test_space = scalar_space.get(),
        .trial_space = scalar_space.get(),
        .row_dof_map = &scalar_map,
        .col_dof_map = &scalar_map,
        .row_dof_offset = 0,
        .col_dof_offset = 0,
    });
    blocks.push_back(forms::MonolithicCellKernel::BlockSpec{
        .test_field = 2,
        .trial_field = 2,
        .want_matrix = true,
        .want_vector = true,
        .fallback_kernel = block1_kernel,
        .test_space = scalar_space.get(),
        .trial_space = scalar_space.get(),
        .row_dof_map = &scalar_map,
        .col_dof_map = &scalar_map,
        .row_dof_offset = 4,
        .col_dof_offset = 4,
    });

    forms::MonolithicCellKernel monolithic_kernel(
        std::move(blocks),
        std::shared_ptr<forms::jit::JITCompiler>{},
        forms::JITOptions{});
    monolithic_kernel.setResolved();

    TestDenseSystemView actual(8);
    actual.zero();

    StandardAssembler monolithic;
    monolithic.setDofMap(scalar_map);
    monolithic.initialize();
    configure_field_state(monolithic);

    const FusedCellTerm parent_term{
        .test_space = scalar_space.get(),
        .trial_space = scalar_space.get(),
        .kernel = &monolithic_kernel,
        .row_dof_map = &scalar_map,
        .col_dof_map = &scalar_map,
        .row_dof_offset = 0,
        .col_dof_offset = 0,
        .matrix_view = &actual,
        .vector_view = &actual,
        .assemble_matrix = true,
        .assemble_vector = true,
    };

    const auto fused = monolithic.assembleCellsFused(
        mesh, std::span<const FusedCellTerm>(&parent_term, 1));
    EXPECT_TRUE(fused.success);
    expectDenseSystemNear(
        actual, reference, Real(1.0e-12),
        "Monolithic field fast-path parity");
}

TEST(StandardAssemblerCaches, GeometryCacheInvalidatesAcrossQuadToTetraReuse)
{
    SingleQuadMeshAccess quad_mesh;
    spaces::H1Space quad_space(ElementType::Quad4, /*order=*/1);
    auto quad_map = createSingleCellDofMap(4);

    const std::array<std::array<Real, 3>, 4> tetra_nodes = {{
        {0.0, 0.0, 0.0},
        {1.2, 0.1, 0.0},
        {0.2, 1.1, 0.1},
        {0.1, 0.3, 1.4},
    }};
    ConfigurableSingleTetraMeshAccess tetra_mesh(
        tetra_nodes, /*cell_nodes=*/{0, 1, 2, 3});
    spaces::H1Space tetra_space(ElementType::Tetra4, /*order=*/1);
    auto tetra_map = createSingleCellDofMap(4);

    RectangularStiffnessKernel warmup_kernel;
    RectangularStiffnessKernel test_kernel;
    RectangularStiffnessKernel reference_kernel;

    StandardAssembler reused;
    reused.setDofMap(quad_map);
    reused.initialize();

    TestDenseSystemView quad_warmup(4);
    quad_warmup.zero();
    auto warm = reused.assembleBoth(
        quad_mesh, quad_space, quad_space, warmup_kernel, quad_warmup, quad_warmup);
    EXPECT_TRUE(warm.success);

    reused.setDofMap(tetra_map);
    reused.setRowDofMap(tetra_map);
    reused.setColDofMap(tetra_map);
    reused.initialize();

    TestDenseSystemView actual(4);
    actual.zero();
    auto reused_result = reused.assembleBoth(
        tetra_mesh, tetra_space, tetra_space, test_kernel, actual, actual);
    EXPECT_TRUE(reused_result.success);

    StandardAssembler fresh;
    fresh.setDofMap(tetra_map);
    fresh.initialize();

    TestDenseSystemView expected(4);
    expected.zero();
    auto fresh_result = fresh.assembleBoth(
        tetra_mesh, tetra_space, tetra_space, reference_kernel, expected, expected);
    EXPECT_TRUE(fresh_result.success);

    expectDenseSystemNear(
        actual, expected, Real(1.0e-12),
        "Geometry cache invalidation");
}

TEST(StandardAssemblerCaches, BasisCachesInvalidateAcrossSameSpaceToRectangularFusedReuse)
{
    SingleQuadMeshAccess mesh;
    spaces::H1Space q1_space(ElementType::Quad4, /*order=*/1);
    spaces::H1Space q2_space(ElementType::Quad4, /*order=*/2);
    auto q1_map = createSingleCellDofMap(4);
    auto q2_map = createSingleCellDofMap(9);

    ASSERT_EQ(q1_space.dofs_per_element(), std::size_t{4});
    ASSERT_EQ(q2_space.dofs_per_element(), std::size_t{9});

    RectangularMassKernel warmup_kernel;
    RectangularMassKernel reused_kernel_a;
    RectangularMassKernel reused_kernel_b;
    RectangularMassKernel fresh_kernel_a;
    RectangularMassKernel fresh_kernel_b;

    auto assemble_rectangular_fused =
        [&](StandardAssembler& assembler,
            RectangularMassKernel& kernel_a,
            RectangularMassKernel& kernel_b,
            TestDenseSystemView& out) {
            assembler.setRowDofMap(q1_map);
            assembler.setColDofMap(q2_map);

            const std::array<FusedCellTerm, 2> terms = {{
                FusedCellTerm{
                    .test_space = &q1_space,
                    .trial_space = &q2_space,
                    .kernel = &kernel_a,
                    .row_dof_map = &q1_map,
                    .col_dof_map = &q2_map,
                    .row_dof_offset = 0,
                    .col_dof_offset = 0,
                    .matrix_view = &out,
                    .vector_view = &out,
                    .assemble_matrix = true,
                    .assemble_vector = true,
                },
                FusedCellTerm{
                    .test_space = &q1_space,
                    .trial_space = &q2_space,
                    .kernel = &kernel_b,
                    .row_dof_map = &q1_map,
                    .col_dof_map = &q2_map,
                    .row_dof_offset = 0,
                    .col_dof_offset = 0,
                    .matrix_view = &out,
                    .vector_view = &out,
                    .assemble_matrix = true,
                    .assemble_vector = true,
                },
            }};

            return assembler.assembleCellsFused(
                mesh, std::span<const FusedCellTerm>(terms));
        };

    StandardAssembler reused;
    reused.setDofMap(q1_map);
    reused.initialize();

    TestDenseSystemView warmup(4);
    warmup.zero();
    auto warm = reused.assembleBoth(
        mesh, q1_space, q1_space, warmup_kernel, warmup, warmup);
    EXPECT_TRUE(warm.success);

    TestDenseSystemView actual(9);
    actual.zero();
    auto reused_result = assemble_rectangular_fused(
        reused, reused_kernel_a, reused_kernel_b, actual);
    EXPECT_TRUE(reused_result.success);

    StandardAssembler fresh;
    fresh.setDofMap(q1_map);
    fresh.initialize();

    TestDenseSystemView expected(9);
    expected.zero();
    auto fresh_result = assemble_rectangular_fused(
        fresh, fresh_kernel_a, fresh_kernel_b, expected);
    EXPECT_TRUE(fresh_result.success);

    expectDenseSystemNear(
        actual, expected, Real(1.0e-12),
        "Basis cache invalidation");
}

TEST(StandardAssemblerCaches, BasisCachesRefreshAcrossHessianRequirementAndProductSpaceReuse)
{
    AffineSingleQuadMeshAccess mesh;
    auto q1_space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);
    auto q2_space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/2);
    auto product_space = std::make_shared<spaces::ProductSpace>(q1_space, /*components=*/2);
    auto q2_map = createSingleCellDofMap(9);
    auto product_map = createSingleCellDofMap(8);

    RectangularMassKernel warmup_kernel;
    BasisHessianEnergyKernel reused_hessian_kernel;
    BasisHessianEnergyKernel fresh_hessian_kernel;
    RectangularStiffnessKernel reused_product_kernel;
    RectangularStiffnessKernel fresh_product_kernel;

    StandardAssembler reused;
    reused.setDofMap(q2_map);
    reused.initialize();

    TestDenseSystemView warmup(9);
    warmup.zero();
    auto warm = reused.assembleBoth(
        mesh, *q2_space, *q2_space, warmup_kernel, warmup, warmup);
    EXPECT_TRUE(warm.success);

    TestDenseSystemView actual_hessian(9);
    actual_hessian.zero();
    auto hessian_reused = reused.assembleBoth(
        mesh, *q2_space, *q2_space, reused_hessian_kernel, actual_hessian, actual_hessian);
    EXPECT_TRUE(hessian_reused.success);

    StandardAssembler fresh_hessian;
    fresh_hessian.setDofMap(q2_map);
    fresh_hessian.initialize();

    TestDenseSystemView expected_hessian(9);
    expected_hessian.zero();
    auto hessian_fresh = fresh_hessian.assembleBoth(
        mesh, *q2_space, *q2_space, fresh_hessian_kernel, expected_hessian, expected_hessian);
    EXPECT_TRUE(hessian_fresh.success);
    expectDenseSystemNear(
        actual_hessian, expected_hessian, Real(1.0e-12),
        "Basis cache hessian requirement refresh");

    constexpr GlobalIndex kProductOffset = 2;
    reused.setDofMap(product_map);
    reused.setRowDofMap(product_map, kProductOffset);
    reused.setColDofMap(product_map, kProductOffset);
    reused.initialize();

    TestDenseSystemView actual_product(10);
    actual_product.zero();
    auto product_reused = reused.assembleBoth(
        mesh, *product_space, *product_space,
        reused_product_kernel, actual_product, actual_product);
    EXPECT_TRUE(product_reused.success);

    StandardAssembler fresh_product;
    fresh_product.setDofMap(product_map);
    fresh_product.setRowDofMap(product_map, kProductOffset);
    fresh_product.setColDofMap(product_map, kProductOffset);
    fresh_product.initialize();

    TestDenseSystemView expected_product(10);
    expected_product.zero();
    auto product_fresh = fresh_product.assembleBoth(
        mesh, *product_space, *product_space,
        fresh_product_kernel, expected_product, expected_product);
    EXPECT_TRUE(product_fresh.success);
    expectDenseSystemNear(
        actual_product, expected_product, Real(1.0e-12),
        "Basis cache scalar-to-ProductSpace refresh");
}

TEST(StandardAssemblerCaches, TrialBasisCacheRefreshesAcrossOffsetAndQuadratureReuse)
{
    AffineSingleQuadMeshAccess mesh;
    spaces::H1Space q1_space(ElementType::Quad4, /*order=*/1);
    spaces::H1Space q2_space(ElementType::Quad4, /*order=*/2);
    auto q1_map = createSingleCellDofMap(4);
    auto q2_map = createSingleCellDofMap(9);

    RectangularStiffnessKernel warmup_kernel;
    RectangularStiffnessKernel reused_kernel;
    RectangularStiffnessKernel fresh_kernel;

    constexpr GlobalIndex kRowOffset = 2;
    constexpr GlobalIndex kColOffset = 8;

    auto assemble_offset_rectangular =
        [&](StandardAssembler& assembler,
            RectangularStiffnessKernel& kernel,
            TestDenseSystemView& out) {
            assembler.setRowDofMap(q1_map, kRowOffset);
            assembler.setColDofMap(q2_map, kColOffset);

            const FusedCellTerm term{
                .test_space = &q1_space,
                .trial_space = &q2_space,
                .kernel = &kernel,
                .row_dof_map = &q1_map,
                .col_dof_map = &q2_map,
                .row_dof_offset = kRowOffset,
                .col_dof_offset = kColOffset,
                .matrix_view = &out,
                .vector_view = &out,
                .assemble_matrix = true,
                .assemble_vector = true,
            };
            return assembler.assembleCellsFused(
                mesh, std::span<const FusedCellTerm>(&term, 1));
        };

    StandardAssembler reused;
    reused.setDofMap(q1_map);
    reused.initialize();

    TestDenseSystemView warmup(4);
    warmup.zero();
    auto warm = reused.assembleBoth(
        mesh, q1_space, q1_space, warmup_kernel, warmup, warmup);
    EXPECT_TRUE(warm.success);

    TestDenseSystemView actual(17);
    actual.zero();
    auto reused_result = assemble_offset_rectangular(reused, reused_kernel, actual);
    EXPECT_TRUE(reused_result.success);

    StandardAssembler fresh;
    fresh.setDofMap(q1_map);
    fresh.initialize();

    TestDenseSystemView expected(17);
    expected.zero();
    auto fresh_result = assemble_offset_rectangular(fresh, fresh_kernel, expected);
    EXPECT_TRUE(fresh_result.success);

    expectDenseSystemNear(
        actual, expected, Real(1.0e-12),
        "Trial basis cache offset/quadrature refresh");
}

TEST(StandardAssemblerCaches, CoupledQptMajorCacheRefreshesAcrossSpaceAndHessianRequirementReuse)
{
    AffineSingleQuadMeshAccess mesh;
    spaces::H1Space q1_space(ElementType::Quad4, /*order=*/1);
    spaces::H1Space q2_space(ElementType::Quad4, /*order=*/2);
    auto q1_map = createSingleCellDofMap(4);
    auto q2_map = createSingleCellDofMap(9);

    auto run_monolithic =
        [&](StandardAssembler& assembler,
            const spaces::FunctionSpace& space,
            const dofs::DofMap& map,
            bool require_hessians,
            TestDenseSystemView& out) {
            std::vector<std::shared_ptr<AssemblyKernel>> kernels;
            if (require_hessians) {
                kernels.push_back(std::make_shared<BasisHessianEnergyKernel>());
                kernels.push_back(std::make_shared<BasisHessianEnergyKernel>());
            } else {
                kernels.push_back(std::make_shared<RectangularMassKernel>());
                kernels.push_back(std::make_shared<RectangularMassKernel>());
            }
            return assembleDiagonalMonolithic(assembler, mesh, space, map, kernels, out);
        };

    StandardAssembler reused;
    reused.setDofMap(q1_map);
    reused.initialize();

    TestDenseSystemView warmup(8);
    warmup.zero();
    auto warm = run_monolithic(
        reused, q1_space, q1_map, /*require_hessians=*/false, warmup);
    EXPECT_TRUE(warm.success);

    TestDenseSystemView actual_q2(18);
    actual_q2.zero();
    auto reused_q2 = run_monolithic(
        reused, q2_space, q2_map, /*require_hessians=*/false, actual_q2);
    EXPECT_TRUE(reused_q2.success);

    StandardAssembler fresh_q2;
    fresh_q2.setDofMap(q2_map);
    fresh_q2.initialize();

    TestDenseSystemView expected_q2(18);
    expected_q2.zero();
    auto fresh_q2_result = run_monolithic(
        fresh_q2, q2_space, q2_map, /*require_hessians=*/false, expected_q2);
    EXPECT_TRUE(fresh_q2_result.success);
    expectDenseSystemNear(
        actual_q2, expected_q2, Real(1.0e-12),
        "Coupled qpt-major space refresh");

    TestDenseSystemView actual_hessian(18);
    actual_hessian.zero();
    auto reused_hessian = run_monolithic(
        reused, q2_space, q2_map, /*require_hessians=*/true, actual_hessian);
    EXPECT_TRUE(reused_hessian.success);

    StandardAssembler fresh_hessian;
    fresh_hessian.setDofMap(q2_map);
    fresh_hessian.initialize();

    TestDenseSystemView expected_hessian(18);
    expected_hessian.zero();
    auto fresh_hessian_result = run_monolithic(
        fresh_hessian, q2_space, q2_map, /*require_hessians=*/true, expected_hessian);
    EXPECT_TRUE(fresh_hessian_result.success);
    expectDenseSystemNear(
        actual_hessian, expected_hessian, Real(1.0e-12),
        "Coupled qpt-major Hessian refresh");
}

TEST(StandardAssemblerCaches, FieldFastPathFallsBackForHessianAndLaplacianRequirements)
{
    AffineSingleQuadMeshAccess mesh;
    auto state_space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);
    auto field_scalar_space = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/2);
    auto field_vector_space = std::make_shared<spaces::ProductSpace>(field_scalar_space, /*components=*/2);
    auto state_map = createSingleCellDofMap(4);
    auto scalar_field_map = createSingleCellDofMap(9);
    auto vector_field_map = createSingleCellDofMap(18);

    constexpr FieldId kScalarField = 301;
    constexpr FieldId kVectorField = 302;

    std::array<FieldSolutionAccess, 2> field_access = {{
        FieldSolutionAccess{
            .field = kScalarField,
            .space = field_scalar_space.get(),
            .dof_map = &scalar_field_map,
            .dof_offset = 0,
        },
        FieldSolutionAccess{
            .field = kVectorField,
            .space = field_vector_space.get(),
            .dof_map = &vector_field_map,
            .dof_offset = 9,
        },
    }};

    std::vector<Real> current(27, 0.0);
    for (std::size_t i = 0; i < current.size(); ++i) {
        current[i] =
            Real(0.04) * Real(i + 1) +
            Real(0.01) * Real((i % 5) + 1);
    }

    auto configure_field_state = [&](StandardAssembler& assembler) {
        assembler.setFieldSolutionAccess(field_access);
        assembler.setCurrentSolution(current);
    };

    auto kernel = std::make_shared<FieldFullDerivativeKernel>(kScalarField, kVectorField);

    StandardAssembler sequential;
    sequential.setDofMap(state_map);
    sequential.initialize();
    configure_field_state(sequential);

    TestDenseSystemView reference(4);
    reference.zero();
    auto seq = sequential.assembleBoth(
        mesh, *state_space, *state_space, *kernel, reference, reference);
    EXPECT_TRUE(seq.success);

    StandardAssembler monolithic;
    monolithic.setDofMap(state_map);
    monolithic.initialize();
    configure_field_state(monolithic);

    TestDenseSystemView actual(4);
    actual.zero();
    std::vector<std::shared_ptr<AssemblyKernel>> kernels{kernel};
    auto fused = assembleDiagonalMonolithic(
        monolithic, mesh, *state_space, state_map, kernels, actual);
    EXPECT_TRUE(fused.success);

    expectDenseSystemNear(
        actual, reference, Real(1.0e-12),
        "Field fast-path Hessian/Laplacian fallback");
}

// ============================================================================
// Per-cell P1 field derivatives on rules without a tabulated basis
// ============================================================================

namespace {

// Records, point by point, every field output populateFieldSolutionData()
// hands a kernel: current values, gradients, Hessians and Laplacians of a
// scalar and a ProductSpace field, and the history values (and scalar history
// gradients) of both.
class FieldOutputRecordingKernel final : public AssemblyKernel {
public:
    FieldOutputRecordingKernel(FieldId scalar_field,
                               FieldId vector_field,
                               int vector_components,
                               int history_states)
        : scalar_field_(scalar_field)
        , vector_field_(vector_field)
        , vector_components_(vector_components)
        , history_states_(history_states)
    {
    }

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        output.reserve(ctx.numTestDofs(), ctx.numTrialDofs(),
                       /*need_matrix=*/true, /*need_vector=*/true);
        const auto push3 = [&](const AssemblyContext::Vector3D& v) {
            recorded.insert(recorded.end(), v.begin(), v.end());
        };
        const auto push33 = [&](const AssemblyContext::Matrix3x3& m) {
            for (const auto& row : m) {
                push3(row);
            }
        };
        for (LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
            recorded.push_back(ctx.fieldValue(scalar_field_, q));
            push3(ctx.fieldGradient(scalar_field_, q));
            push33(ctx.fieldHessian(scalar_field_, q));
            recorded.push_back(ctx.fieldLaplacian(scalar_field_, q));
            push3(ctx.fieldVectorValue(vector_field_, q));
            push33(ctx.fieldJacobian(vector_field_, q));
            for (int c = 0; c < vector_components_; ++c) {
                push33(ctx.fieldComponentHessian(vector_field_, q, c));
                recorded.push_back(ctx.fieldComponentLaplacian(vector_field_, q, c));
            }
            for (int k = 1; k <= history_states_; ++k) {
                recorded.push_back(ctx.fieldPreviousValue(scalar_field_, q, k));
                push3(ctx.fieldPreviousGradient(scalar_field_, q, k));
                push3(ctx.fieldPreviousVectorValue(vector_field_, q, k));
            }
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::BasisValues | RequiredData::IntegrationWeights;
    }

    [[nodiscard]] std::vector<FieldRequirement> fieldRequirements() const override
    {
        const auto all_derivatives =
            RequiredData::SolutionValues |
            RequiredData::SolutionGradients |
            RequiredData::SolutionHessians |
            RequiredData::SolutionLaplacians;
        return {
            FieldRequirement{scalar_field_, all_derivatives},
            FieldRequirement{vector_field_, all_derivatives},
        };
    }

    std::vector<Real> recorded;

private:
    FieldId scalar_field_{INVALID_FIELD_ID};
    FieldId vector_field_{INVALID_FIELD_ID};
    int vector_components_{0};
    int history_states_{0};
};

// Restores the per-cell P1 path when a test leaves early.
struct P1FieldShortcutGuard {
    explicit P1FieldShortcutGuard(bool enabled)
    {
        detail::setP1FieldDerivativeShortcutForTesting(enabled);
    }
    ~P1FieldShortcutGuard() { detail::setP1FieldDerivativeShortcutForTesting(true); }
    P1FieldShortcutGuard(const P1FieldShortcutGuard&) = delete;
    P1FieldShortcutGuard& operator=(const P1FieldShortcutGuard&) = delete;
};

// One cut-volume rule on cell 0 with the given reference points, so the
// field population takes its per-point path (a transient rule has no
// tabulated basis).
CutIntegrationContext makeSingleCellMultiPointCutVolumeContext(
    int marker,
    Real parent_measure,
    const std::vector<std::array<Real, 3>>& points)
{
    geometry::CutQuadratureRule rule;
    rule.kind = geometry::CutQuadratureKind::Volume;
    rule.side = geometry::CutIntegrationSide::Negative;
    Real measure{0.0};
    for (std::size_t i = 0; i < points.size(); ++i) {
        geometry::CutQuadraturePoint qp;
        qp.point = points[i];
        qp.parent_coordinate = points[i];
        qp.normal = {{Real{1.0}, Real{0.0}, Real{0.0}}};
        qp.weight = Real{0.01} + Real{0.002} * static_cast<Real>(i);
        measure += qp.weight;
        rule.points.push_back(qp);
    }
    rule.measure = measure;
    rule.parent_measure = parent_measure;
    rule.volume_fraction = rule.measure / rule.parent_measure;
    rule.exact_polynomial_order = 1;
    rule.provenance.parent_entity = 0;
    rule.provenance.marker = marker;
    rule.provenance.cut_topology_revision = 51u;
    rule.provenance.predicate_policy_key = 53u;
    rule.provenance.source_value_revision = 57u;

    CutCellAssemblyMetadata metadata;
    metadata.cell = 0;
    metadata.parent_entity = 0;
    metadata.volume_fraction = rule.volume_fraction;
    metadata.side = rule.side;
    metadata.provenance_id = "unit-p1-field-derivatives";
    metadata.cut_topology_id = "unit-p1-field-derivatives";
    metadata.revision_key = rule.provenance.cut_topology_revision;
    metadata.cut_topology_revision = rule.provenance.cut_topology_revision;
    metadata.quadrature_policy_key = rule.provenance.predicate_policy_key;
    metadata.source_value_revision = rule.provenance.source_value_revision;

    CutIntegrationContext context;
    context.addGeneratedVolumeRule(marker, std::move(metadata), std::move(rule));
    return context;
}

struct FieldDerivativeCase {
    const IMeshAccess* mesh{nullptr};
    const CutIntegrationContext* cut_context{nullptr};
    int marker{0};
    const spaces::FunctionSpace* state_space{nullptr};
    const dofs::DofMap* state_map{nullptr};
    GlobalIndex n_state{0};
    std::span<const FieldSolutionAccess> fields{};
    std::span<const Real> current{};
    std::span<const Real> previous1{};
    std::span<const Real> previous2{};
    const TimeIntegrationContext* time_ctx{nullptr};
};

std::vector<Real> recordFieldOutputs(const FieldDerivativeCase& c,
                                     FieldOutputRecordingKernel& kernel,
                                     bool per_cell_p1_path)
{
    P1FieldShortcutGuard guard(per_cell_p1_path);
    StandardAssembler assembler;
    assembler.setDofMap(*c.state_map);
    assembler.initialize();
    assembler.setFieldSolutionAccess(c.fields);
    assembler.setCurrentSolution(c.current);
    assembler.setPreviousSolution(c.previous1);
    assembler.setPreviousSolution2(c.previous2);
    assembler.setTimeIntegrationContext(c.time_ctx);

    kernel.recorded.clear();
    TestDenseSystemView system(c.n_state);
    const auto result = assembler.assembleCutVolumes(
        *c.mesh, *c.cut_context, c.marker, geometry::CutIntegrationSide::Negative,
        *c.state_space, *c.state_space, kernel, &system, &system,
        /*assemble_matrix=*/true, /*assemble_vector=*/true);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, 1);
    return kernel.recorded;
}

void expectBitwiseEqualOutputs(const std::vector<Real>& actual,
                               const std::vector<Real>& expected,
                               const std::string& label)
{
    ASSERT_FALSE(expected.empty()) << label;
    ASSERT_EQ(actual.size(), expected.size()) << label;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        std::uint64_t a = 0;
        std::uint64_t b = 0;
        std::memcpy(&a, &actual[i], sizeof(a));
        std::memcpy(&b, &expected[i], sizeof(b));
        EXPECT_EQ(a, b) << label << " entry " << i << ": " << actual[i]
                        << " vs " << expected[i];
    }
}

// Mixed-sign coefficients with a signed zero.
std::vector<Real> mixedSignCoefficients(std::size_t n, Real scale, Real shift)
{
    std::vector<Real> values(n);
    for (std::size_t i = 0; i < n; ++i) {
        const Real sign = (i % 3u == 1u) ? Real{-1.0} : Real{1.0};
        values[i] = sign * (scale * static_cast<Real>(i + 1) + shift);
    }
    if (n > 2u) {
        values[2] = Real{-0.0};
    }
    return values;
}

} // namespace

TEST(StandardAssemblerFieldDerivatives, PerCellP1PathMatchesPerPointPathBitwiseOnTetra4)
{
    constexpr int marker = 431;
    constexpr FieldId kScalarField = 501;
    constexpr FieldId kVectorField = 502;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.1, -0.2, 0.05},
            std::array<Real, 3>{2.0, 0.3, -0.1},
            std::array<Real, 3>{0.3, 3.0, 0.2},
            std::array<Real, 3>{-0.2, 0.4, 4.0},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});
    const std::vector<std::array<Real, 3>> points{
        {{0.10, 0.10, 0.10}}, {{0.20, 0.15, 0.05}}, {{0.05, 0.30, 0.12}},
        {{0.25, 0.25, 0.25}}, {{0.40, 0.10, 0.20}}, {{0.12, 0.07, 0.61}},
    };
    const auto cut_context =
        makeSingleCellMultiPointCutVolumeContext(marker, Real{1.0} / Real{6.0}, points);

    auto scalar_space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    spaces::ProductSpace vector_space(scalar_space, /*components=*/3);
    auto state_map = createSingleCellDofMap(4);
    auto scalar_map = createSingleCellDofMap(4);
    auto vector_map = createSingleCellDofMap(12);
    std::array<FieldSolutionAccess, 2> fields = {{
        FieldSolutionAccess{.field = kScalarField, .space = scalar_space.get(),
                            .dof_map = &scalar_map, .dof_offset = 0},
        FieldSolutionAccess{.field = kVectorField, .space = &vector_space,
                            .dof_map = &vector_map, .dof_offset = 4},
    }};

    TimeIntegrationContext time_ctx;
    time_ctx.integrator_name = "test-p1-field-history";
    time_ctx.dt1 = TimeDerivativeStencil{
        .order = 1,
        .a = {Real(1.0), Real(-1.0), Real(0.25)},
    };

    const auto current = mixedSignCoefficients(16, Real{0.37}, Real{-0.11});
    const auto previous1 = mixedSignCoefficients(16, Real{-0.23}, Real{0.07});
    const auto previous2 = mixedSignCoefficients(16, Real{0.19}, Real{0.31});

    FieldDerivativeCase c;
    c.mesh = &mesh;
    c.cut_context = &cut_context;
    c.marker = marker;
    c.state_space = scalar_space.get();
    c.state_map = &state_map;
    c.n_state = 4;
    c.fields = fields;
    c.current = current;
    c.previous1 = previous1;
    c.previous2 = previous2;
    c.time_ctx = &time_ctx;

    FieldOutputRecordingKernel kernel(kScalarField, kVectorField, 3, 2);
    const auto reference = recordFieldOutputs(c, kernel, /*per_cell_p1_path=*/false);
    const auto per_cell = recordFieldOutputs(c, kernel, /*per_cell_p1_path=*/true);
    expectBitwiseEqualOutputs(per_cell, reference, "Tetra4 P1 fields");
    // Per point: 1+3+9+1 scalar, 3+9 vector, 3*(9+1) component and
    // 2*(1+3+3) history entries.
    EXPECT_EQ(reference.size(), points.size() * (14u + 12u + 30u + 14u));

    // Non-finite coefficients keep the per-point loop; NaN and Inf propagate
    // exactly as there.
    auto current_nonfinite = current;
    current_nonfinite[1] = std::numeric_limits<Real>::quiet_NaN();
    current_nonfinite[9] = std::numeric_limits<Real>::infinity();
    auto previous1_nonfinite = previous1;
    previous1_nonfinite[0] = -std::numeric_limits<Real>::infinity();
    previous1_nonfinite[7] = std::numeric_limits<Real>::quiet_NaN();
    c.current = current_nonfinite;
    c.previous1 = previous1_nonfinite;
    const auto reference_nonfinite = recordFieldOutputs(c, kernel, false);
    const auto per_cell_nonfinite = recordFieldOutputs(c, kernel, true);
    expectBitwiseEqualOutputs(per_cell_nonfinite, reference_nonfinite,
                              "Tetra4 P1 fields with NaN/Inf coefficients");
}

TEST(StandardAssemblerFieldDerivatives, PerCellP1PathMatchesPerPointPathBitwiseOnTriangle3)
{
    constexpr int marker = 432;
    constexpr FieldId kScalarField = 511;
    constexpr FieldId kVectorField = 512;
    SingleTriangleBoundaryMeshAccess mesh(/*local_face_id=*/0);
    const std::vector<std::array<Real, 3>> points{
        {{0.10, 0.10, 0.0}}, {{0.30, 0.15, 0.0}}, {{0.05, 0.60, 0.0}},
        {{0.33, 0.33, 0.0}}, {{0.70, 0.12, 0.0}},
    };
    const auto cut_context =
        makeSingleCellMultiPointCutVolumeContext(marker, Real{0.5}, points);

    auto scalar_space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, /*order=*/1);
    spaces::ProductSpace vector_space(scalar_space, /*components=*/2);
    auto state_map = createSingleCellDofMap(3);
    auto scalar_map = createSingleCellDofMap(3);
    auto vector_map = createSingleCellDofMap(6);
    std::array<FieldSolutionAccess, 2> fields = {{
        FieldSolutionAccess{.field = kScalarField, .space = scalar_space.get(),
                            .dof_map = &scalar_map, .dof_offset = 0},
        FieldSolutionAccess{.field = kVectorField, .space = &vector_space,
                            .dof_map = &vector_map, .dof_offset = 3},
    }};

    TimeIntegrationContext time_ctx;
    time_ctx.integrator_name = "test-p1-field-history-2d";
    time_ctx.dt1 = TimeDerivativeStencil{
        .order = 1,
        .a = {Real(1.0), Real(-1.0), Real(0.25)},
    };

    const auto current = mixedSignCoefficients(9, Real{-0.41}, Real{0.13});
    const auto previous1 = mixedSignCoefficients(9, Real{0.29}, Real{-0.05});
    const auto previous2 = mixedSignCoefficients(9, Real{-0.17}, Real{0.23});

    FieldDerivativeCase c;
    c.mesh = &mesh;
    c.cut_context = &cut_context;
    c.marker = marker;
    c.state_space = scalar_space.get();
    c.state_map = &state_map;
    c.n_state = 3;
    c.fields = fields;
    c.current = current;
    c.previous1 = previous1;
    c.previous2 = previous2;
    c.time_ctx = &time_ctx;

    FieldOutputRecordingKernel kernel(kScalarField, kVectorField, 2, 2);
    const auto reference = recordFieldOutputs(c, kernel, false);
    const auto per_cell = recordFieldOutputs(c, kernel, true);
    expectBitwiseEqualOutputs(per_cell, reference, "Triangle3 P1 fields");
}

TEST(StandardAssemblerFieldDerivatives, QuadraticFieldsKeepThePerPointPath)
{
    constexpr int marker = 433;
    constexpr FieldId kScalarField = 521;
    constexpr FieldId kVectorField = 522;
    ConfigurableSingleTetraMeshAccess mesh(
        std::array<std::array<Real, 3>, 4>{
            std::array<Real, 3>{0.0, 0.0, 0.0},
            std::array<Real, 3>{1.5, 0.2, 0.0},
            std::array<Real, 3>{0.1, 1.7, 0.3},
            std::array<Real, 3>{0.2, -0.1, 2.2},
        },
        std::array<GlobalIndex, 4>{0, 1, 2, 3});
    const std::vector<std::array<Real, 3>> points{
        {{0.10, 0.20, 0.30}}, {{0.30, 0.10, 0.20}}, {{0.20, 0.30, 0.10}},
    };
    const auto cut_context =
        makeSingleCellMultiPointCutVolumeContext(marker, Real{1.0} / Real{6.0}, points);

    auto state_space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    auto p2_space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/2);
    spaces::ProductSpace vector_space(p2_space, /*components=*/3);
    const auto n_p2 = static_cast<GlobalIndex>(p2_space->dofs_per_element());
    auto state_map = createSingleCellDofMap(4);
    auto scalar_map = createSingleCellDofMap(n_p2);
    auto vector_map = createSingleCellDofMap(3 * n_p2);
    std::array<FieldSolutionAccess, 2> fields = {{
        FieldSolutionAccess{.field = kScalarField, .space = p2_space.get(),
                            .dof_map = &scalar_map, .dof_offset = 0},
        FieldSolutionAccess{.field = kVectorField, .space = &vector_space,
                            .dof_map = &vector_map, .dof_offset = n_p2},
    }};
    const auto current =
        mixedSignCoefficients(static_cast<std::size_t>(4 * n_p2), Real{0.21}, Real{-0.4});

    FieldDerivativeCase c;
    c.mesh = &mesh;
    c.cut_context = &cut_context;
    c.marker = marker;
    c.state_space = state_space.get();
    c.state_map = &state_map;
    c.n_state = 4;
    c.fields = fields;
    c.current = current;

    FieldOutputRecordingKernel kernel(kScalarField, kVectorField, 3, 0);
    const auto reference = recordFieldOutputs(c, kernel, false);
    const auto per_cell = recordFieldOutputs(c, kernel, true);
    expectBitwiseEqualOutputs(per_cell, reference, "Tetra4 P2 fields");
}

// ============================================================================
// Per-cell field caches: reused storage reproduces released storage
// ============================================================================

namespace {

// Records the current values and gradients and the history values of a
// scalar and a vector field (the requirements the cached fast field path
// serves) and adds them into the block output.
class CachedFieldRecordingKernel final : public AssemblyKernel {
public:
    CachedFieldRecordingKernel(FieldId scalar_field, FieldId vector_field)
        : scalar_field_(scalar_field)
        , vector_field_(vector_field)
    {
    }

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        const auto n_test = ctx.numTestDofs();
        const auto n_trial = ctx.numTrialDofs();
        output.reserve(n_test, n_trial, /*need_matrix=*/true, /*need_vector=*/true);
        const auto push3 = [&](const AssemblyContext::Vector3D& v) {
            recorded.insert(recorded.end(), v.begin(), v.end());
        };
        for (LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
            const Real s = ctx.fieldValue(scalar_field_, q);
            const auto gs = ctx.fieldGradient(scalar_field_, q);
            const auto v = ctx.fieldVectorValue(vector_field_, q);
            const auto jv = ctx.fieldJacobian(vector_field_, q);
            recorded.push_back(s);
            push3(gs);
            push3(v);
            for (const auto& row : jv) {
                push3(row);
            }
            Real history = 0.0;
            for (int k = 1; k <= 2; ++k) {
                const Real sk = ctx.fieldPreviousValue(scalar_field_, q, k);
                const auto vk = ctx.fieldPreviousVectorValue(vector_field_, q, k);
                recorded.push_back(sk);
                push3(vk);
                history += sk + vk[0];
            }
            const Real w = ctx.integrationWeight(q);
            const Real coeff = s + gs[0] - Real(0.5) * v[1] + jv[0][1] + Real(0.25) * history;
            for (LocalIndex i = 0; i < n_test; ++i) {
                const Real phi_i = ctx.basisValue(i, q);
                output.local_vector[static_cast<std::size_t>(i)] += w * phi_i * coeff;
                for (LocalIndex j = 0; j < n_trial; ++j) {
                    output.local_matrix[static_cast<std::size_t>(i * n_trial + j)] +=
                        w * phi_i * ctx.trialBasisValue(j, q) * (Real(1.0) + coeff);
                }
            }
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::BasisValues | RequiredData::IntegrationWeights;
    }

    [[nodiscard]] std::vector<FieldRequirement> fieldRequirements() const override
    {
        return {
            FieldRequirement{scalar_field_,
                             RequiredData::SolutionValues | RequiredData::SolutionGradients},
            FieldRequirement{vector_field_,
                             RequiredData::SolutionValues | RequiredData::SolutionGradients},
        };
    }

    std::vector<Real> recorded;

private:
    FieldId scalar_field_{INVALID_FIELD_ID};
    FieldId vector_field_{INVALID_FIELD_ID};
};

struct PerCellCacheReuseGuard {
    explicit PerCellCacheReuseGuard(bool enabled)
    {
        detail::setPerCellCacheStorageReuseForTesting(enabled);
    }
    ~PerCellCacheReuseGuard() { detail::setPerCellCacheStorageReuseForTesting(true); }
    PerCellCacheReuseGuard(const PerCellCacheReuseGuard&) = delete;
    PerCellCacheReuseGuard& operator=(const PerCellCacheReuseGuard&) = delete;
};

std::vector<std::uint64_t> realBitsOf(const std::vector<Real>& values)
{
    std::vector<std::uint64_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        std::memcpy(&bits[i], &values[i], sizeof(std::uint64_t));
    }
    return bits;
}

} // namespace

TEST(StandardAssemblerCaches, PerCellFieldCacheStorageReuseMatchesReleasedStorageBitwise)
{
    // Two tetrahedra with different geometry and coefficients; fields of
    // orders 1 and 2, scalar and vector, current and two history states; two
    // blocks whose kernels request different field pairs, in both block
    // orders and for matrix+vector and vector-only assembly.  Every recorded
    // field output and the assembled system must not depend on whether the
    // per-cell caches keep their entry storage from cell to cell.
    MockMeshAccess mesh;
    auto state_space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    auto scalar_p1 = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    auto scalar_p2 = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/2);
    auto vector_p1 = std::make_shared<spaces::ProductSpace>(scalar_p1, /*components=*/3);
    const auto n_p2 = static_cast<GlobalIndex>(scalar_p2->dofs_per_element());
    auto state_map = createTestDofMap();
    auto scalar_p1_map = createTestDofMap();
    auto scalar_p2_map = createTwoCellDisjointDofMap(n_p2);
    auto vector_map = createTwoCellDisjointDofMap(12);

    constexpr FieldId kScalarP1 = 601;
    constexpr FieldId kScalarP2 = 602;
    constexpr FieldId kVectorP1 = 603;
    const GlobalIndex p2_offset = 5;
    const GlobalIndex vector_offset = p2_offset + 2 * n_p2;
    const auto n_total = static_cast<std::size_t>(vector_offset + 24);
    std::array<FieldSolutionAccess, 3> fields = {{
        FieldSolutionAccess{.field = kScalarP1, .space = scalar_p1.get(),
                            .dof_map = &scalar_p1_map, .dof_offset = 0},
        FieldSolutionAccess{.field = kScalarP2, .space = scalar_p2.get(),
                            .dof_map = &scalar_p2_map, .dof_offset = p2_offset},
        FieldSolutionAccess{.field = kVectorP1, .space = vector_p1.get(),
                            .dof_map = &vector_map, .dof_offset = vector_offset},
    }};

    std::vector<Real> current(n_total);
    std::vector<Real> previous1(n_total);
    std::vector<Real> previous2(n_total);
    for (std::size_t i = 0; i < n_total; ++i) {
        const Real sign = (i % 3u == 1u) ? Real{-1.0} : Real{1.0};
        current[i] = sign * (Real(0.07) * Real(i + 1) + Real(0.013));
        previous1[i] = -sign * (Real(0.03) * Real(i + 2) - Real(0.21));
        previous2[i] = sign * (Real(0.02) * Real(i + 3) + Real(0.005));
    }
    TimeIntegrationContext time_ctx;
    time_ctx.integrator_name = "test-per-cell-cache";
    time_ctx.dt1 = TimeDerivativeStencil{
        .order = 1,
        .a = {Real(1.0), Real(-1.0), Real(0.25)},
    };

    struct Run {
        std::vector<std::uint64_t> recorded_a;
        std::vector<std::uint64_t> recorded_b;
        std::vector<std::uint64_t> matrix;
        std::vector<std::uint64_t> vector;
    };
    const auto run = [&](bool reuse_storage, bool swap_blocks, bool vector_only) {
        PerCellCacheReuseGuard guard(reuse_storage);
        auto kernel_a = std::make_shared<CachedFieldRecordingKernel>(kScalarP1, kVectorP1);
        auto kernel_b = std::make_shared<CachedFieldRecordingKernel>(kScalarP2, kVectorP1);
        StandardAssembler assembler;
        assembler.setDofMap(state_map);
        assembler.initialize();
        assembler.setFieldSolutionAccess(fields);
        assembler.setCurrentSolution(current);
        assembler.setPreviousSolution(previous1);
        assembler.setPreviousSolution2(previous2);
        assembler.setTimeIntegrationContext(&time_ctx);

        std::vector<std::shared_ptr<AssemblyKernel>> kernels;
        if (swap_blocks) {
            kernels = {kernel_b, kernel_a};
        } else {
            kernels = {kernel_a, kernel_b};
        }
        TestDenseSystemView output(10);
        output.zero();
        if (!vector_only) {
            const auto result = assembleDiagonalMonolithic(
                assembler, mesh, *state_space, state_map, kernels, output);
            EXPECT_TRUE(result.success);
        } else {
            std::vector<forms::MonolithicCellKernel::BlockSpec> blocks;
            for (std::size_t bi = 0; bi < kernels.size(); ++bi) {
                const auto offset = static_cast<GlobalIndex>(4 * bi);
                blocks.push_back(forms::MonolithicCellKernel::BlockSpec{
                    .test_field = static_cast<FieldId>(2100 + static_cast<int>(bi)),
                    .trial_field = static_cast<FieldId>(2100 + static_cast<int>(bi)),
                    .want_matrix = false,
                    .want_vector = true,
                    .fallback_kernel = kernels[bi],
                    .test_space = state_space.get(),
                    .trial_space = state_space.get(),
                    .row_dof_map = &state_map,
                    .col_dof_map = &state_map,
                    .row_dof_offset = offset,
                    .col_dof_offset = offset,
                });
            }
            forms::MonolithicCellKernel monolithic_kernel(
                std::move(blocks),
                std::shared_ptr<forms::jit::JITCompiler>{},
                forms::JITOptions{});
            monolithic_kernel.setResolved();
            const FusedCellTerm parent_term{
                .test_space = state_space.get(),
                .trial_space = state_space.get(),
                .kernel = &monolithic_kernel,
                .row_dof_map = &state_map,
                .col_dof_map = &state_map,
                .row_dof_offset = 0,
                .col_dof_offset = 0,
                .matrix_view = nullptr,
                .vector_view = &output,
                .assemble_matrix = false,
                .assemble_vector = true,
            };
            const auto result = assembler.assembleCellsFused(
                mesh, std::span<const FusedCellTerm>(&parent_term, 1));
            EXPECT_TRUE(result.success);
        }
        return Run{
            .recorded_a = realBitsOf(kernel_a->recorded),
            .recorded_b = realBitsOf(kernel_b->recorded),
            .matrix = realBitsOf(output.matrix()),
            .vector = realBitsOf(output.vectorData()),
        };
    };

    for (const bool swap_blocks : {false, true}) {
        for (const bool vector_only : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "swap_blocks=" << swap_blocks
                                              << " vector_only=" << vector_only);
            const auto released = run(/*reuse_storage=*/false, swap_blocks, vector_only);
            const auto reused = run(/*reuse_storage=*/true, swap_blocks, vector_only);
            ASSERT_FALSE(released.recorded_a.empty());
            ASSERT_FALSE(released.recorded_b.empty());
            EXPECT_EQ(reused.recorded_a, released.recorded_a);
            EXPECT_EQ(reused.recorded_b, released.recorded_b);
            EXPECT_EQ(reused.matrix, released.matrix);
            EXPECT_EQ(reused.vector, released.vector);
        }
    }
}

// ============================================================================
// Solution setters: direct table reads reproduce the per-entry accessor loops
// ============================================================================

namespace {

[[nodiscard]] std::uint64_t setterBits(Real value)
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// Recomputes, point by point through the context's per-entry accessors
// (trialBasisValue, trialPhysicalGradient, trialPhysicalHessian), what
// setSolutionCoefficients() and setPreviousSolutionCoefficientsK() computed
// before they read the tables directly, and counts every output whose bits
// differ.
class SolutionSetterReferenceKernel final : public AssemblyKernel {
public:
    SolutionSetterReferenceKernel(bool hessians, int history_states)
        : hessians_(hessians), history_states_(history_states)
    {
    }

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        output.reserve(ctx.numTestDofs(), ctx.numTrialDofs(), /*need_matrix=*/true, /*need_vector=*/true);
        const auto n = ctx.numTrialDofs();
        const auto nq = ctx.numQuadraturePoints();
        const int dim = ctx.dimension();
        const auto expect = [&](Real actual, Real reference) {
            ++compared;
            if (setterBits(actual) != setterBits(reference)) {
                ++mismatches;
            }
        };
        const auto expect3 = [&](const AssemblyContext::Vector3D& a, const AssemblyContext::Vector3D& b) {
            for (std::size_t i = 0; i < 3; ++i) expect(a[i], b[i]);
        };
        const auto expect33 = [&](const AssemblyContext::Matrix3x3& a, const AssemblyContext::Matrix3x3& b) {
            for (std::size_t i = 0; i < 3; ++i) expect3(a[i], b[i]);
        };

        if (ctx.trialFieldType() == FieldType::Scalar) {
            const auto check = [&](std::span<const Real> coef, int k) {
                for (LocalIndex q = 0; q < nq; ++q) {
                    Real val = 0.0;
                    for (LocalIndex j = 0; j < n; ++j) {
                        val += coef[static_cast<std::size_t>(j)] * ctx.trialBasisValue(j, q);
                    }
                    AssemblyContext::Vector3D grad = {0.0, 0.0, 0.0};
                    for (LocalIndex j = 0; j < n; ++j) {
                        const auto g = ctx.trialPhysicalGradient(j, q);
                        const Real c = coef[static_cast<std::size_t>(j)];
                        grad[0] += c * g[0];
                        grad[1] += c * g[1];
                        grad[2] += c * g[2];
                    }
                    expect(k == 0 ? ctx.solutionValue(q) : ctx.previousSolutionValue(q, k), val);
                    expect3(k == 0 ? ctx.solutionGradient(q) : ctx.previousSolutionGradient(q, k), grad);
                    if (k == 0 && hessians_) {
                        AssemblyContext::Matrix3x3 H{};
                        for (LocalIndex j = 0; j < n; ++j) {
                            const auto Hj = ctx.trialPhysicalHessian(j, q);
                            const Real c = coef[static_cast<std::size_t>(j)];
                            for (std::size_t r = 0; r < 3; ++r) {
                                for (std::size_t cc = 0; cc < 3; ++cc) {
                                    H[r][cc] += c * Hj[r][cc];
                                }
                            }
                        }
                        expect33(ctx.solutionHessian(q), H);
                        Real lap = 0.0;
                        for (int d = 0; d < dim; ++d) {
                            lap += H[static_cast<std::size_t>(d)][static_cast<std::size_t>(d)];
                        }
                        expect(ctx.solutionLaplacian(q), lap);
                    }
                }
            };
            check(ctx.solutionCoefficients(), 0);
            for (int k = 1; k <= history_states_; ++k) {
                check(ctx.previousSolutionCoefficientsRaw(k), k);
            }
            return;
        }

        const int vd = ctx.trialValueDimension();
        const auto dpc = static_cast<LocalIndex>(n / static_cast<LocalIndex>(vd));
        const auto check = [&](std::span<const Real> coef, int k) {
            for (LocalIndex q = 0; q < nq; ++q) {
                AssemblyContext::Vector3D u = {0.0, 0.0, 0.0};
                AssemblyContext::Matrix3x3 J{};
                for (int c = 0; c < vd; ++c) {
                    Real val_c = 0.0;
                    const auto base = static_cast<LocalIndex>(c) * dpc;
                    for (LocalIndex j = 0; j < dpc; ++j) {
                        const LocalIndex jj = base + j;
                        val_c += coef[static_cast<std::size_t>(jj)] * ctx.trialBasisValue(jj, q);
                    }
                    u[static_cast<std::size_t>(c)] = val_c;
                }
                for (int c = 0; c < vd; ++c) {
                    const auto base = static_cast<LocalIndex>(c) * dpc;
                    for (LocalIndex j = 0; j < dpc; ++j) {
                        const LocalIndex jj = base + j;
                        const auto g = ctx.trialPhysicalGradient(jj, q);
                        const Real cf = coef[static_cast<std::size_t>(jj)];
                        J[static_cast<std::size_t>(c)][0] += cf * g[0];
                        J[static_cast<std::size_t>(c)][1] += cf * g[1];
                        J[static_cast<std::size_t>(c)][2] += cf * g[2];
                    }
                }
                expect3(k == 0 ? ctx.solutionVectorValue(q) : ctx.previousSolutionVectorValue(q, k), u);
                expect33(k == 0 ? ctx.solutionJacobian(q) : ctx.previousSolutionJacobian(q, k), J);
                if (k == 0 && hessians_) {
                    for (int comp = 0; comp < vd; ++comp) {
                        AssemblyContext::Matrix3x3 H{};
                        const auto base = static_cast<LocalIndex>(comp) * dpc;
                        for (LocalIndex j = 0; j < dpc; ++j) {
                            const LocalIndex jj = base + j;
                            const auto Hj = ctx.trialPhysicalHessian(jj, q);
                            const Real cf = coef[static_cast<std::size_t>(jj)];
                            for (std::size_t r = 0; r < 3; ++r) {
                                for (std::size_t cc = 0; cc < 3; ++cc) {
                                    H[r][cc] += cf * Hj[r][cc];
                                }
                            }
                        }
                        expect33(ctx.solutionComponentHessian(q, comp), H);
                        Real lap = 0.0;
                        for (int d = 0; d < dim; ++d) {
                            lap += H[static_cast<std::size_t>(d)][static_cast<std::size_t>(d)];
                        }
                        expect(ctx.solutionComponentLaplacian(q, comp), lap);
                    }
                }
            }
        };
        check(ctx.solutionCoefficients(), 0);
        for (int k = 1; k <= history_states_; ++k) {
            check(ctx.previousSolutionCoefficientsRaw(k), k);
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        auto data = RequiredData::BasisValues | RequiredData::PhysicalGradients |
                    RequiredData::IntegrationWeights | RequiredData::SolutionValues |
                    RequiredData::SolutionGradients;
        if (hessians_) {
            data = data | RequiredData::BasisHessians | RequiredData::SolutionHessians |
                   RequiredData::SolutionLaplacians;
        }
        return data;
    }

    std::size_t compared{0};
    std::size_t mismatches{0};

private:
    bool hessians_{false};
    int history_states_{0};
};

} // namespace

TEST(StandardAssemblerSolutionSetters, DirectTableReadsMatchPerEntryAccessorLoopsBitwise)
{
    MockMeshAccess mesh;
    auto p1 = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    auto p2 = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/2);
    auto p1_vector = std::make_shared<spaces::ProductSpace>(p1, /*components=*/3);
    auto p2_vector = std::make_shared<spaces::ProductSpace>(p2, /*components=*/3);

    TimeIntegrationContext time_ctx;
    time_ctx.integrator_name = "test-solution-setters";
    time_ctx.dt1 = TimeDerivativeStencil{
        .order = 1,
        .a = {Real(1.0), Real(-1.0), Real(0.25)},
    };

    struct Case {
        const spaces::FunctionSpace* space;
        bool hessians;
        const char* label;
    };
    const std::vector<Case> cases{
        {p1.get(), false, "P1 scalar"},
        {p1.get(), true, "P1 scalar with Hessians"},
        {p2.get(), true, "P2 scalar with Hessians"},
        {p1_vector.get(), true, "P1 vector with Hessians"},
        {p2_vector.get(), false, "P2 vector"},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.label);
        const auto n_cell = static_cast<GlobalIndex>(c.space->dofs_per_element());
        auto dof_map = createTwoCellDisjointDofMap(n_cell);
        const auto n_total = static_cast<std::size_t>(2 * n_cell);
        for (const bool non_finite : {false, true}) {
            std::vector<Real> current(n_total);
            std::vector<Real> previous1(n_total);
            std::vector<Real> previous2(n_total);
            for (std::size_t i = 0; i < n_total; ++i) {
                const Real sign = (i % 3u == 1u) ? Real{-1.0} : Real{1.0};
                current[i] = sign * (Real(0.11) * Real(i + 1) - Real(0.07));
                previous1[i] = -sign * (Real(0.05) * Real(i + 2) + Real(0.3));
                previous2[i] = sign * (Real(0.02) * Real(i + 1) - Real(0.4));
            }
            current[1] = Real{-0.0};
            previous1[2] = Real{-0.0};
            if (non_finite) {
                current[0] = std::numeric_limits<Real>::quiet_NaN();
                previous1[3] = std::numeric_limits<Real>::infinity();
                previous2[n_total - 1] = -std::numeric_limits<Real>::infinity();
            }

            StandardAssembler assembler;
            assembler.setDofMap(dof_map);
            assembler.initialize();
            assembler.setCurrentSolution(current);
            assembler.setPreviousSolution(previous1);
            assembler.setPreviousSolution2(previous2);
            assembler.setTimeIntegrationContext(&time_ctx);

            SolutionSetterReferenceKernel kernel(c.hessians, /*history_states=*/2);
            TestDenseSystemView system(static_cast<GlobalIndex>(n_total));
            const auto result = assembler.assembleBoth(mesh, *c.space, *c.space, kernel, system, system);
            ASSERT_TRUE(result.success);
            EXPECT_GT(kernel.compared, 0u);
            EXPECT_EQ(kernel.mismatches, 0u) << "non_finite=" << non_finite;
        }
    }
}

// ============================================================================
// Deferred solution data: assembled cell and face contexts read the bits an
// immediate evaluation gives
// ============================================================================

namespace {

struct DeferredSolutionGuard {
    explicit DeferredSolutionGuard(bool enabled)
    {
        detail::setDeferredSolutionDataForTesting(enabled);
    }
    ~DeferredSolutionGuard() { detail::setDeferredSolutionDataForTesting(true); }
    DeferredSolutionGuard(const DeferredSolutionGuard&) = delete;
    DeferredSolutionGuard& operator=(const DeferredSolutionGuard&) = delete;
};

// Records the bits of every solution accessor (current and two history
// states) a cell or boundary-face context answers.
class SolutionDataRecordingKernel final : public AssemblyKernel {
public:
    SolutionDataRecordingKernel(bool hessians, int history_states)
        : hessians_(hessians), history_states_(history_states)
    {
    }

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        output.reserve(ctx.numTestDofs(), ctx.numTrialDofs(), /*need_matrix=*/true, /*need_vector=*/true);
        record(ctx);
    }

    [[nodiscard]] bool hasBoundaryFace() const noexcept override { return true; }

    void computeBoundaryFace(const AssemblyContext& ctx, int /*boundary_marker*/,
                             KernelOutput& output) override
    {
        const auto n = ctx.numTestDofs();
        output.local_vector.assign(static_cast<std::size_t>(n), 0.0);
        output.has_vector = true;
        output.has_matrix = false;
        output.n_test_dofs = n;
        output.n_trial_dofs = ctx.numTrialDofs();
        record(ctx);
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        auto data = RequiredData::BasisValues | RequiredData::PhysicalGradients |
                    RequiredData::IntegrationWeights | RequiredData::SolutionValues |
                    RequiredData::SolutionGradients;
        if (hessians_) {
            data = data | RequiredData::BasisHessians | RequiredData::SolutionHessians |
                   RequiredData::SolutionLaplacians;
        }
        return data;
    }

    std::vector<std::uint64_t> recorded;

private:
    void put(Real v) { recorded.push_back(setterBits(v)); }
    void put3(const AssemblyContext::Vector3D& v)
    {
        for (const Real x : v) put(x);
    }
    void put33(const AssemblyContext::Matrix3x3& m)
    {
        for (const auto& row : m) put3(row);
    }

    void record(const AssemblyContext& ctx)
    {
        recorded.push_back(ctx.hasSolutionData() ? 1u : 0u);
        const auto nq = ctx.numQuadraturePoints();
        for (LocalIndex q = 0; q < nq; ++q) {
            if (ctx.trialFieldType() == FieldType::Scalar) {
                put(ctx.solutionValue(q));
                put3(ctx.solutionGradient(q));
                if (hessians_) {
                    put33(ctx.solutionHessian(q));
                    put(ctx.solutionLaplacian(q));
                }
                for (int k = 1; k <= history_states_; ++k) {
                    put(ctx.previousSolutionValue(q, k));
                    put3(ctx.previousSolutionGradient(q, k));
                }
            } else {
                put3(ctx.solutionVectorValue(q));
                put33(ctx.solutionJacobian(q));
                if (hessians_) {
                    for (int c = 0; c < ctx.trialValueDimension(); ++c) {
                        put33(ctx.solutionComponentHessian(q, c));
                        put(ctx.solutionComponentLaplacian(q, c));
                    }
                }
                for (int k = 1; k <= history_states_; ++k) {
                    put3(ctx.previousSolutionVectorValue(q, k));
                    put33(ctx.previousSolutionJacobian(q, k));
                }
            }
        }
    }

    bool hessians_{false};
    int history_states_{0};
};

[[nodiscard]] std::vector<Real> deferredSolutionVector(std::size_t n, Real scale, Real offset, bool non_finite,
                                                       std::size_t special)
{
    std::vector<Real> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        const Real sign = (i % 3u == 1u) ? Real{-1.0} : Real{1.0};
        v[i] = sign * (scale * Real(i + 1) + offset);
    }
    v[special % n] = Real{-0.0};
    if (non_finite) {
        v[(special + 1u) % n] = std::numeric_limits<Real>::quiet_NaN();
        v[(special + 2u) % n] = -std::numeric_limits<Real>::infinity();
    }
    return v;
}

} // namespace

TEST(StandardAssemblerDeferredSolution, CellAndFaceSolutionDataMatchImmediateEvaluationBitwise)
{
    TimeIntegrationContext time_ctx;
    time_ctx.integrator_name = "test-deferred-solution";
    time_ctx.dt1 = TimeDerivativeStencil{
        .order = 1,
        .a = {Real(1.0), Real(-1.0), Real(0.25)},
    };

    const auto run_both = [](const auto& assemble) {
        std::vector<std::uint64_t> immediate;
        std::vector<std::uint64_t> deferred;
        {
            DeferredSolutionGuard guard(false);
            immediate = assemble();
        }
        {
            DeferredSolutionGuard guard(true);
            deferred = assemble();
        }
        EXPECT_FALSE(immediate.empty());
        EXPECT_EQ(deferred, immediate);
    };

    MockMeshAccess mesh;
    auto p1 = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    auto p2 = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/2);
    auto p1_vector = std::make_shared<spaces::ProductSpace>(p1, /*components=*/3);
    auto p2_vector = std::make_shared<spaces::ProductSpace>(p2, /*components=*/3);
    struct Case {
        const spaces::FunctionSpace* space;
        bool hessians;
        const char* label;
    };
    const std::vector<Case> cases{
        {p1.get(), false, "cells P1 scalar"},
        {p1.get(), true, "cells P1 scalar with Hessians"},
        {p2.get(), true, "cells P2 scalar with Hessians"},
        {p1_vector.get(), true, "cells P1 vector with Hessians"},
        {p2_vector.get(), false, "cells P2 vector"},
    };
    for (const auto& c : cases) {
        for (const bool non_finite : {false, true}) {
            SCOPED_TRACE(::testing::Message() << c.label << " non_finite=" << non_finite);
            const auto n_cell = static_cast<GlobalIndex>(c.space->dofs_per_element());
            auto dof_map = createTwoCellDisjointDofMap(n_cell);
            const auto n_total = static_cast<std::size_t>(2 * n_cell);
            const auto current = deferredSolutionVector(n_total, Real(0.11), Real(-0.07), non_finite, 1u);
            const auto previous1 = deferredSolutionVector(n_total, Real(-0.05), Real(0.3), non_finite, 2u);
            const auto previous2 = deferredSolutionVector(n_total, Real(0.02), Real(-0.4), false, 3u);
            run_both([&] {
                StandardAssembler assembler;
                assembler.setDofMap(dof_map);
                assembler.initialize();
                assembler.setCurrentSolution(current);
                assembler.setPreviousSolution(previous1);
                assembler.setPreviousSolution2(previous2);
                assembler.setTimeIntegrationContext(&time_ctx);
                SolutionDataRecordingKernel kernel(c.hessians, /*history_states=*/2);
                TestDenseSystemView system(static_cast<GlobalIndex>(n_total));
                const auto result = assembler.assembleBoth(mesh, *c.space, *c.space, kernel, system, system);
                EXPECT_TRUE(result.success);
                return kernel.recorded;
            });
        }
    }

    for (const int order : {1, 2}) {
        SCOPED_TRACE(order == 1 ? "face P1" : "face P2");
        spaces::H1Space space(ElementType::Tetra4, order);
        const auto n = static_cast<std::size_t>(space.dofs_per_element());
        auto map = createSingleCellDofMap(static_cast<GlobalIndex>(n));
        const auto current = deferredSolutionVector(n, Real(0.21), Real(-0.5), false, 0u);
        for (LocalIndex local_face = 0; local_face < 4; ++local_face) {
            SingleTetraBoundaryMeshAccess face_mesh(local_face);
            run_both([&] {
                StandardAssembler assembler;
                assembler.setDofMap(map);
                assembler.initialize();
                assembler.setCurrentSolution(current);
                SolutionDataRecordingKernel kernel(/*hessians=*/false, /*history_states=*/0);
                DenseVectorView rhs(static_cast<GlobalIndex>(n));
                (void)assembler.assembleBoundaryFaces(face_mesh, /*marker=*/1, space, kernel, nullptr, &rhs);
                return kernel.recorded;
            });
        }
    }
}

// ============================================================================
// Resolved cell vector entries: the last-hit memo returns the scan's result
// ============================================================================

namespace {

struct ResolvedLookupMemoGuard {
    explicit ResolvedLookupMemoGuard(bool enabled)
    {
        detail::setResolvedVectorLookupMemoForTesting(enabled);
    }
    ~ResolvedLookupMemoGuard() { detail::setResolvedVectorLookupMemoForTesting(true); }
    ResolvedLookupMemoGuard(const ResolvedLookupMemoGuard&) = delete;
    ResolvedLookupMemoGuard& operator=(const ResolvedLookupMemoGuard&) = delete;
};

// A solution view whose backend slots rotate with every layout revision, so a
// gather through a stale resolved table reads the wrong (NaN) slots.
class RotatedLayoutSolutionView final : public TestDenseSystemView {
public:
    explicit RotatedLayoutSolutionView(std::vector<Real> fe_values)
        : TestDenseSystemView(static_cast<GlobalIndex>(fe_values.size())), fe_(std::move(fe_values))
    {
        relayout();
    }

    [[nodiscard]] const void* vectorLayoutHandle() const noexcept override { return this; }
    [[nodiscard]] std::uint64_t vectorLayoutRevision() const noexcept override { return revision_; }

    void resolveVectorEntries(std::span<const GlobalIndex> dofs,
                              std::span<GlobalIndex> resolved) const override
    {
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            resolved[i] = slot(dofs[i]);
        }
    }

    void getVectorEntriesResolved(std::span<const GlobalIndex> resolved,
                                  std::span<Real> out) const override
    {
        for (std::size_t i = 0; i < resolved.size(); ++i) {
            out[i] = backend_[static_cast<std::size_t>(resolved[i])];
        }
    }

    void getVectorEntries(std::span<const GlobalIndex> dofs, std::span<Real> out) const override
    {
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            out[i] = fe_[static_cast<std::size_t>(dofs[i])];
        }
    }

    [[nodiscard]] Real getVectorEntry(GlobalIndex dof) const override
    {
        return fe_[static_cast<std::size_t>(dof)];
    }

    void relayoutWithNewRevision()
    {
        ++revision_;
        relayout();
    }

private:
    [[nodiscard]] GlobalIndex slot(GlobalIndex dof) const
    {
        const auto n = static_cast<GlobalIndex>(fe_.size());
        return (dof + 3 * static_cast<GlobalIndex>(revision_)) % n;
    }

    void relayout()
    {
        backend_.assign(fe_.size(), std::numeric_limits<Real>::quiet_NaN());
        for (std::size_t d = 0; d < fe_.size(); ++d) {
            backend_[static_cast<std::size_t>(slot(static_cast<GlobalIndex>(d)))] = fe_[d];
        }
    }

    std::vector<Real> fe_;
    std::vector<Real> backend_;
    std::uint64_t revision_{0};
};

// Records the cell id and the bits of the gathered solution coefficients.
class CoefficientRecordingKernel final : public AssemblyKernel {
public:
    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        output.reserve(ctx.numTestDofs(), ctx.numTrialDofs(), /*need_matrix=*/true, /*need_vector=*/true);
        recorded.push_back(static_cast<std::uint64_t>(ctx.cellId()));
        for (const Real c : ctx.solutionCoefficients()) {
            recorded.push_back(setterBits(c));
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::BasisValues | RequiredData::IntegrationWeights | RequiredData::SolutionValues;
    }

    std::vector<std::uint64_t> recorded;
};

} // namespace

TEST(StandardAssemblerResolvedEntries, LookupMemoReturnsWhatTheTableScanFinds)
{
    MockMeshAccess mesh;
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);
    constexpr GlobalIndex n_cell = 4;
    auto dof_map = createTwoCellDisjointDofMap(n_cell);
    std::vector<Real> fe(static_cast<std::size_t>(2 * n_cell));
    for (std::size_t d = 0; d < fe.size(); ++d) {
        fe[d] = Real(0.5) * Real(d) - Real(1.25);
    }
    fe[2] = Real{-0.0};

    const auto run = [&](bool memo) {
        ResolvedLookupMemoGuard guard(memo);
        std::vector<std::uint64_t> all;
        RotatedLayoutSolutionView solution(fe);
        const auto assemble = [&](StandardAssembler& assembler) {
            CoefficientRecordingKernel kernel;
            TestDenseSystemView system(2 * n_cell);
            assembler.setCurrentSolutionView(&solution);
            const auto result = assembler.assembleBoth(mesh, space, space, kernel, system, system);
            EXPECT_TRUE(result.success);
            // Every gathered coefficient is the FE value of its DOF.
            ASSERT_EQ(kernel.recorded.size(), static_cast<std::size_t>(2 * (n_cell + 1)));
            for (std::size_t c = 0; c < 2; ++c) {
                const auto base = c * static_cast<std::size_t>(n_cell + 1);
                const auto cell = static_cast<std::size_t>(kernel.recorded[base]);
                for (std::size_t i = 0; i < static_cast<std::size_t>(n_cell); ++i) {
                    EXPECT_EQ(kernel.recorded[base + 1 + i],
                              setterBits(fe[cell * static_cast<std::size_t>(n_cell) + i]))
                        << "cell " << cell << " dof " << i;
                }
            }
            all.insert(all.end(), kernel.recorded.begin(), kernel.recorded.end());
        };

        StandardAssembler first;
        first.setDofMap(dof_map);
        first.initialize();
        assemble(first);
        assemble(first);
        solution.relayoutWithNewRevision();
        assemble(first);

        StandardAssembler second;
        second.setDofMap(dof_map);
        second.initialize();
        assemble(second);
        assemble(first);
        solution.relayoutWithNewRevision();
        assemble(second);
        assemble(first);
        return all;
    };

    const auto scanned = run(/*memo=*/false);
    const auto memoized = run(/*memo=*/true);
    EXPECT_FALSE(scanned.empty());
    EXPECT_EQ(memoized, scanned);
}

namespace {

// A vector layout that several view objects share (as a backend's vectors of
// one layout do): the views name it as their handle, and it counts the
// resolutions made for it.
struct SharedTestLayout {
    std::uint64_t revision{0};
    mutable int vector_resolve_calls{0};
};

// A read view of a shared layout whose backend slots rotate with the layout
// revision, so a gather through a table resolved for another revision, or a
// table with unresolved entries, reads a wrong value or NaN.
class SharedLayoutSolutionView final : public TestDenseSystemView {
public:
    SharedLayoutSolutionView(const SharedTestLayout& layout, std::vector<Real> fe_values)
        : TestDenseSystemView(static_cast<GlobalIndex>(fe_values.size()))
        , layout_(&layout)
        , fe_(std::move(fe_values))
    {
    }

    [[nodiscard]] const void* vectorLayoutHandle() const noexcept override { return layout_; }
    [[nodiscard]] std::uint64_t vectorLayoutRevision() const noexcept override { return layout_->revision; }

    void resolveVectorEntries(std::span<const GlobalIndex> dofs,
                              std::span<GlobalIndex> resolved) const override
    {
        ++layout_->vector_resolve_calls;
        const auto n = static_cast<GlobalIndex>(fe_.size());
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            resolved[i] = (dofs[i] + 3 * static_cast<GlobalIndex>(layout_->revision)) % n;
        }
    }

    void getVectorEntriesResolved(std::span<const GlobalIndex> resolved,
                                  std::span<Real> out) const override
    {
        const auto n = static_cast<GlobalIndex>(fe_.size());
        const auto shift = (3 * static_cast<GlobalIndex>(layout_->revision)) % n;
        for (std::size_t i = 0; i < resolved.size(); ++i) {
            out[i] = (resolved[i] >= 0 && resolved[i] < n)
                         ? fe_[static_cast<std::size_t>((resolved[i] - shift + n) % n)]
                         : std::numeric_limits<Real>::quiet_NaN();
        }
    }

    void getVectorEntries(std::span<const GlobalIndex> dofs, std::span<Real> out) const override
    {
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            out[i] = fe_[static_cast<std::size_t>(dofs[i])];
        }
    }

    [[nodiscard]] Real getVectorEntry(GlobalIndex dof) const override
    {
        return fe_[static_cast<std::size_t>(dof)];
    }

private:
    const SharedTestLayout* layout_;
    std::vector<Real> fe_;
};

// Every gathered coefficient of the two disjoint cells is the FE value of its DOF.
void expectGatheredFeValues(const CoefficientRecordingKernel& kernel, const std::vector<Real>& fe,
                            GlobalIndex n_cell)
{
    ASSERT_EQ(kernel.recorded.size(), static_cast<std::size_t>(2 * (n_cell + 1)));
    for (std::size_t c = 0; c < 2; ++c) {
        const auto base = c * static_cast<std::size_t>(n_cell + 1);
        const auto cell = static_cast<std::size_t>(kernel.recorded[base]);
        for (std::size_t i = 0; i < static_cast<std::size_t>(n_cell); ++i) {
            EXPECT_EQ(kernel.recorded[base + 1 + i],
                      setterBits(fe[cell * static_cast<std::size_t>(n_cell) + i]))
                << "cell " << cell << " dof " << i;
        }
    }
}

} // namespace

TEST(StandardAssemblerResolvedEntries, TablesOutliveRebindingViewsOfOneLayout)
{
    // A resolved table is keyed on the layout it was resolved for: binding a
    // new view object of that layout (after a raw span, as a system binds its
    // state for every assembly, or as a history state) resolves nothing again.
    MockMeshAccess mesh;
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);
    constexpr GlobalIndex n_cell = 4;
    auto dof_map = createTwoCellDisjointDofMap(n_cell);
    std::vector<Real> fe(static_cast<std::size_t>(2 * n_cell));
    for (std::size_t d = 0; d < fe.size(); ++d) {
        fe[d] = Real(0.75) * Real(d) - Real(2.5);
    }

    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();
    // The output names one layout of its own, so the tables it adds do not
    // depend on where the view object lives.
    SharedTestLayout output_layout;
    const auto assemble = [&](const GlobalSystemView& solution, bool span_first = true) {
        CoefficientRecordingKernel kernel;
        SharedLayoutSolutionView system(output_layout, std::vector<Real>(fe.size(), Real(0)));
        if (span_first) {
            assembler.setCurrentSolution(std::span<const Real>(fe));
        }
        assembler.setCurrentSolutionView(&solution);
        const auto result = assembler.assembleBoth(mesh, space, space, kernel, system, system);
        EXPECT_TRUE(result.success);
        expectGatheredFeValues(kernel, fe, n_cell);
    };

    SharedTestLayout layout;
    {
        SharedLayoutSolutionView first(layout, fe);
        assemble(first);
    }
    const int resolved_once = layout.vector_resolve_calls;
    EXPECT_GT(resolved_once, 0);
    {
        SharedLayoutSolutionView second(layout, fe);
        SharedLayoutSolutionView history(layout, fe);
        assembler.setPreviousSolutionK(1, std::span<const Real>(fe));
        assembler.setPreviousSolutionViewK(1, &history);
        assemble(second);
        assembler.setPreviousSolutionViewK(1, nullptr);
    }
    EXPECT_EQ(layout.vector_resolve_calls, resolved_once);

    // A new revision of the layout is resolved again and read at its new slots.
    layout.revision = 1;
    {
        SharedLayoutSolutionView relaid(layout, fe);
        assemble(relaid);
    }
    const int resolved_twice = layout.vector_resolve_calls;
    EXPECT_GT(resolved_twice, resolved_once);

    // Views of other layouts come and go.  Each binding keeps, besides the
    // layouts the slots name, the tables of the eight other layouts built
    // most recently (views only here, so the count is exact): a return to the
    // first layout after eight others resolves nothing, after nine it
    // resolves again.
    std::array<SharedTestLayout, 9> others{};
    for (std::size_t i = 0; i < others.size(); ++i) {
        {
            SharedLayoutSolutionView elsewhere(others[i], fe);
            assemble(elsewhere, /*span_first=*/false);
        }
        EXPECT_GT(others[i].vector_resolve_calls, 0);
        if (i + 1 == 8) {
            SharedLayoutSolutionView back(layout, fe);
            assemble(back, /*span_first=*/false);
            EXPECT_EQ(layout.vector_resolve_calls, resolved_twice);
        }
    }
    {
        SharedLayoutSolutionView back(layout, fe);
        assemble(back, /*span_first=*/false);
    }
    EXPECT_GT(layout.vector_resolve_calls, resolved_twice);
}

TEST(StandardAssemblerResolvedEntries, OwnedRowFilteringResolvesTheWholeSharedLayout)
{
    // Owned-row filtering drops unowned rows where entries are inserted; the
    // table it resolves is the layout's table, which the next assembly's
    // gathers read, unowned rows included.
    MockMeshAccess mesh;
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);
    constexpr GlobalIndex n_cell = 4;
    auto dof_map = createTwoCellDisjointDofMap(n_cell);
    std::vector<Real> fe(static_cast<std::size_t>(2 * n_cell));
    for (std::size_t d = 0; d < fe.size(); ++d) {
        fe[d] = Real(1.5) - Real(0.25) * Real(d);
    }

    AssemblyOptions options;
    options.ghost_policy = GhostPolicy::OwnedRowsOnly;
    options.row_owner_rank = [n_cell](GlobalIndex row) { return row < n_cell ? 0 : 1; };
    StandardAssembler assembler(options);
    assembler.setDofMap(dof_map);
    assembler.initialize();

    SharedTestLayout layout;
    SharedLayoutSolutionView output(layout, std::vector<Real>(fe.size(), Real(0)));
    IdentityKernel identity;
    const auto first = assembler.assembleBoth(mesh, space, space, identity, output, output);
    EXPECT_TRUE(first.success);
    const auto& inserted = output.vectorData();
    for (GlobalIndex d = 0; d < 2 * n_cell; ++d) {
        EXPECT_EQ(inserted[static_cast<std::size_t>(d)], d < n_cell ? Real(1) : Real(0))
            << "row " << d << ": only owned rows receive entries";
    }

    SharedLayoutSolutionView solution(layout, fe);
    CoefficientRecordingKernel kernel;
    TestDenseSystemView system(2 * n_cell);
    assembler.setCurrentSolutionView(&solution);
    const auto second = assembler.assembleBoth(mesh, space, space, kernel, system, system);
    EXPECT_TRUE(second.success);
    expectGatheredFeValues(kernel, fe, n_cell);
}

namespace {

// Mock cells whose topology and attached-field revisions are tracked.
class RevisionTrackedMockMeshAccess final : public MockMeshAccess {
public:
    [[nodiscard]] bool revisionTrackingAvailable() const override { return true; }
    [[nodiscard]] std::uint64_t topologyRevision() const override { return topology_revision_; }
    [[nodiscard]] std::uint64_t fieldLayoutRevision() const override { return field_layout_revision_; }
    void bumpTopologyRevision() noexcept { ++topology_revision_; }
    void bumpFieldLayoutRevision() noexcept { ++field_layout_revision_; }

private:
    std::uint64_t topology_revision_{0};
    std::uint64_t field_layout_revision_{0};
};

} // namespace

TEST(StandardAssemblerCaches, CellTablesOutliveChangesOfMeshAttachedFields)
{
    // The cell DOF tables follow the DOF maps over the mesh's cells.  A change
    // of the data fields attached to the mesh (its field layout revision)
    // keeps them and the resolved tables built on them; a topology change
    // rebuilds them.
    spaces::H1Space space(ElementType::Tetra4, /*order=*/1);
    constexpr GlobalIndex n_cell = 4;
    auto dof_map = createTwoCellDisjointDofMap(n_cell);
    StandardAssembler assembler;
    assembler.setDofMap(dof_map);
    assembler.initialize();
    TrackingLayoutSystemView system(2 * n_cell);
    IdentityKernel kernel;
    RevisionTrackedMockMeshAccess mesh;
    std::vector<Real> reference;
    const auto assemble = [&]() {
        system.zero();
        const auto result = assembler.assembleBoth(mesh, space, space, kernel, system, system);
        EXPECT_TRUE(result.success);
        if (reference.empty()) {
            reference = system.vectorData();
        }
        EXPECT_EQ(system.vectorData(), reference);
    };

    assemble();
    const int matrix_once = system.matrixResolveCalls();
    const int vector_once = system.vectorResolveCalls();
    EXPECT_GT(matrix_once, 0);
    EXPECT_GT(vector_once, 0);
    mesh.bumpFieldLayoutRevision();
    assemble();
    mesh.bumpFieldLayoutRevision();
    assemble();
    EXPECT_EQ(system.matrixResolveCalls(), matrix_once);
    EXPECT_EQ(system.vectorResolveCalls(), vector_once);

    mesh.bumpTopologyRevision();
    assemble();
    EXPECT_GT(system.matrixResolveCalls(), matrix_once);
    EXPECT_GT(system.vectorResolveCalls(), vector_once);
}

// ============================================================================
// Basis Hessian transforms: the signed-zero rule reproduces the sums
// ============================================================================

namespace {

struct ZeroHessianRuleGuard {
    explicit ZeroHessianRuleGuard(bool enabled)
    {
        detail::setZeroHessianTermsShortcutForTesting(enabled);
    }
    ~ZeroHessianRuleGuard() { detail::setZeroHessianTermsShortcutForTesting(true); }
    ZeroHessianRuleGuard(const ZeroHessianRuleGuard&) = delete;
    ZeroHessianRuleGuard& operator=(const ZeroHessianRuleGuard&) = delete;
};

[[nodiscard]] std::uint64_t hessianBits(Real value)
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// Records every physical basis gradient and Hessian of the test and trial
// bases a cell or boundary-face context holds.
class BasisHessianRecordingKernel final : public AssemblyKernel {
public:
    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        output.reserve(ctx.numTestDofs(), ctx.numTrialDofs(), /*need_matrix=*/true, /*need_vector=*/false);
        record(ctx);
    }

    [[nodiscard]] bool hasBoundaryFace() const noexcept override { return true; }

    void computeBoundaryFace(const AssemblyContext& ctx, int /*boundary_marker*/,
                             KernelOutput& output) override
    {
        const auto n = ctx.numTestDofs();
        output.local_vector.assign(static_cast<std::size_t>(n), 0.0);
        output.has_vector = true;
        output.has_matrix = false;
        output.n_test_dofs = n;
        output.n_trial_dofs = ctx.numTrialDofs();
        record(ctx);
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::BasisValues | RequiredData::PhysicalGradients |
               RequiredData::BasisHessians | RequiredData::IntegrationWeights;
    }

    std::vector<std::uint64_t> recorded;
    /// Test DOFs, trial DOFs and points of each recorded call.
    std::vector<std::array<LocalIndex, 3>> shapes;

private:
    void record(const AssemblyContext& ctx)
    {
        shapes.push_back({ctx.numTestDofs(), ctx.numTrialDofs(), ctx.numQuadraturePoints()});
        for (LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
            for (LocalIndex i = 0; i < ctx.numTestDofs(); ++i) {
                for (const auto& row : ctx.physicalHessian(i, q)) {
                    for (const Real v : row) recorded.push_back(hessianBits(v));
                }
                for (const Real v : ctx.physicalGradient(i, q)) recorded.push_back(hessianBits(v));
            }
            for (LocalIndex j = 0; j < ctx.numTrialDofs(); ++j) {
                for (const auto& row : ctx.trialPhysicalHessian(j, q)) {
                    for (const Real v : row) recorded.push_back(hessianBits(v));
                }
            }
        }
    }
};

/// What one assembly recorded: the kernel's records and the shape of each call.
struct BasisHessianRecords {
    std::vector<std::uint64_t> recorded;
    std::vector<std::array<LocalIndex, 3>> shapes;
};

} // namespace

TEST(StandardAssemblerHessianTransforms, ZeroRuleMatchesTheSumsBitwise)
{
    using M = AssemblyContext::Matrix3x3;
    using V = AssemblyContext::Vector3D;
    const Real inf = std::numeric_limits<Real>::infinity();
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    const std::vector<M> inverse_jacobians{
        M{{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}},
        M{{{0.7, -0.2, 0.1}, {0.3, 1.9, -0.4}, {-0.5, 0.25, 2.2}}},
        // Large but finite: a product of two or three such entries overflows.
        M{{{1.0e200, -3.0e199, 2.0e150}, {7.0e199, 1.0e200, -1.0e180}, {-2.0e199, 5.0e190, 1.0e200}}},
        M{{{1.0e-200, 0.0, -0.0}, {-0.0, 1.0e-300, 0.0}, {0.0, -0.0, 2.0e-250}}},
        M{{{1.0, inf, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}},
        M{{{1.0, 0.0, 0.0}, {0.0, nan, 0.0}, {0.0, 0.0, 1.0}}},
        M{{{-0.0, 1.0, 0.0}, {2.0, -0.0, 0.0}, {0.0, 0.0, -3.0}}},
    };
    const auto mapping_hessian = [](Real a, Real b, Real c) {
        geometry::GeometryMapping::MappingHessian h{};
        h[0](0, 0) = a;
        h[1](0, 1) = b;
        h[1](1, 0) = b;
        h[2](2, 2) = c;
        return h;
    };
    const std::vector<geometry::GeometryMapping::MappingHessian> mapping_hessians{
        mapping_hessian(0.0, 0.0, 0.0),
        mapping_hessian(-0.0, 0.0, -0.0),
        mapping_hessian(0.0, 1.0e-3, 0.0),
        mapping_hessian(0.0, 0.0, inf),
        mapping_hessian(2.0, -1.0, 0.5),
    };
    const std::vector<M> reference_hessians{
        M{},
        M{{{-0.0, 0.0, -0.0}, {0.0, -0.0, 0.0}, {-0.0, 0.0, -0.0}}},
        M{{{0.0, 4.0, 0.0}, {4.0, 0.0, 0.0}, {0.0, 0.0, -1.0}}},
        M{{{nan, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}},
        // Zero leading 2 x 2 block only: zero for dim 1 and 2, not for dim 3.
        M{{{0.0, -0.0, 5.0}, {0.0, 0.0, -2.0}, {5.0, -2.0, 7.0}}},
    };
    const std::vector<V> reference_gradients{
        V{-1.0, 1.0, 0.5},
        V{1.0e300, -1.0e300, 3.0e299},
        V{-0.0, 0.0, -0.0},
        V{inf, 0.0, 1.0},
        V{1.0, nan, 0.0},
    };

    std::size_t rule_taken = 0;
    std::size_t hessian_rule_taken = 0;
    std::size_t affine_rule_taken = 0;
    std::size_t compared = 0;
    for (int dim = 1; dim <= 3; ++dim) {
        for (const auto& J_inv : inverse_jacobians) {
            // The affine transform J_inv^T H_ref J_inv: rule on, rule off, and
            // the sum as the assembler's affine loops formed it before.
            bool affine_on = false;
            bool affine_off = true;
            {
                ZeroHessianRuleGuard guard(true);
                affine_on = detail::affineBasisHessianZeroRuleApplies(J_inv, dim);
            }
            {
                ZeroHessianRuleGuard guard(false);
                affine_off = detail::affineBasisHessianZeroRuleApplies(J_inv, dim);
            }
            EXPECT_FALSE(affine_off);
            bool finite_inverse = true;
            for (int r = 0; r < dim; ++r) {
                for (int c = 0; c < dim; ++c) {
                    finite_inverse = finite_inverse &&
                                     std::isfinite(J_inv[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)]);
                }
            }
            EXPECT_EQ(affine_on, finite_inverse) << "dim " << dim;
            for (const auto& H_ref : reference_hessians) {
                M a_on{};
                M a_off{};
                {
                    ZeroHessianRuleGuard guard(true);
                    a_on = detail::affineBasisHessian(J_inv, H_ref, dim, affine_on);
                }
                {
                    ZeroHessianRuleGuard guard(false);
                    a_off = detail::affineBasisHessian(J_inv, H_ref, dim, affine_off);
                }
                M a_sum{};
                bool leading_zero = true;
                for (int r = 0; r < dim; ++r) {
                    for (int c = 0; c < dim; ++c) {
                        Real sum = 0.0;
                        for (int a = 0; a < dim; ++a) {
                            for (int b = 0; b < dim; ++b) {
                                sum += J_inv[static_cast<std::size_t>(a)][static_cast<std::size_t>(r)] *
                                       H_ref[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] *
                                       J_inv[static_cast<std::size_t>(b)][static_cast<std::size_t>(c)];
                            }
                        }
                        a_sum[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] = sum;
                        leading_zero = leading_zero &&
                                       H_ref[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] == 0.0;
                    }
                }
                affine_rule_taken += (affine_on && leading_zero) ? 1u : 0u;
                for (std::size_t r = 0; r < 3; ++r) {
                    for (std::size_t c = 0; c < 3; ++c) {
                        ++compared;
                        EXPECT_EQ(hessianBits(a_on[r][c]), hessianBits(a_off[r][c]))
                            << "dim " << dim << " affine H, rule on against off " << r << c;
                        // A NaN sum is compared as NaN.  Which NaN an invalid
                        // product or a sum of two NaNs returns (its sign and
                        // payload) follows the operand order the compiler emits,
                        // so the separately compiled sum above may carry another.
                        if (std::isnan(a_sum[r][c])) {
                            EXPECT_TRUE(std::isnan(a_off[r][c])) << "dim " << dim << " affine H " << r << c;
                        } else {
                            EXPECT_EQ(hessianBits(a_off[r][c]), hessianBits(a_sum[r][c]))
                                << "dim " << dim << " affine H " << r << c;
                        }
                    }
                }
            }
            for (const auto& map_hess : mapping_hessians) {
                std::array<M, 3> d2xi_on{};
                std::array<M, 3> d2xi_off{};
                bool zero_on = false;
                {
                    ZeroHessianRuleGuard guard(true);
                    zero_on = detail::inverseMappingSecondDerivatives(J_inv, map_hess, dim, d2xi_on);
                }
                bool zero_off = true;
                {
                    ZeroHessianRuleGuard guard(false);
                    zero_off = detail::inverseMappingSecondDerivatives(J_inv, map_hess, dim, d2xi_off);
                }
                EXPECT_FALSE(zero_off);
                rule_taken += zero_on ? 1u : 0u;
                for (std::size_t a = 0; a < 3; ++a) {
                    for (std::size_t i = 0; i < 3; ++i) {
                        for (std::size_t j = 0; j < 3; ++j) {
                            ++compared;
                            EXPECT_EQ(hessianBits(d2xi_on[a][i][j]), hessianBits(d2xi_off[a][i][j]))
                                << "dim " << dim << " d2xi " << a << i << j;
                        }
                    }
                }
                for (const auto& H_ref : reference_hessians) {
                    for (const auto& grad_ref : reference_gradients) {
                        M h_on{};
                        M h_off{};
                        {
                            ZeroHessianRuleGuard guard(true);
                            h_on = detail::physicalBasisHessian(J_inv, H_ref, grad_ref, d2xi_on, dim, zero_on);
                        }
                        {
                            ZeroHessianRuleGuard guard(false);
                            h_off = detail::physicalBasisHessian(J_inv, H_ref, grad_ref, d2xi_off, dim, false);
                        }
                        const bool zero_h = zero_on && H_ref == M{} && std::isfinite(grad_ref[0]) &&
                                            std::isfinite(grad_ref[1]) && std::isfinite(grad_ref[2]);
                        hessian_rule_taken += zero_h ? 1u : 0u;
                        for (std::size_t r = 0; r < 3; ++r) {
                            for (std::size_t c = 0; c < 3; ++c) {
                                ++compared;
                                EXPECT_EQ(hessianBits(h_on[r][c]), hessianBits(h_off[r][c]))
                                    << "dim " << dim << " H " << r << c;
                            }
                        }
                    }
                }
            }
        }
    }
    EXPECT_GT(rule_taken, 0u);
    EXPECT_GT(hessian_rule_taken, 0u);
    EXPECT_GT(affine_rule_taken, 0u);
    EXPECT_GT(compared, 10000u);
}

TEST(StandardAssemblerHessianTransforms, ZeroRuleKeepsCellAndFaceBasisHessiansBitwise)
{
    const auto run_both = [](const auto& assemble) {
        std::vector<std::uint64_t> on;
        std::vector<std::uint64_t> off;
        {
            ZeroHessianRuleGuard guard(false);
            off = assemble();
        }
        {
            ZeroHessianRuleGuard guard(true);
            on = assemble();
        }
        EXPECT_FALSE(off.empty());
        EXPECT_EQ(on, off);
    };

    // Affine tetrahedron, P1 test and P2 trial bases (per-point cell path):
    // the rule applies to every P1 Hessian and to d2xi_dx2, not to P2 Hessians.
    {
        SCOPED_TRACE("tetra P1 x P2");
        ConfigurableSingleTetraMeshAccess mesh(
            std::array<std::array<Real, 3>, 4>{
                std::array<Real, 3>{0.1, -0.2, 0.05},
                std::array<Real, 3>{1.3, 0.1, -0.1},
                std::array<Real, 3>{0.2, 0.9, 0.3},
                std::array<Real, 3>{-0.1, 0.25, 1.1},
            },
            std::array<GlobalIndex, 4>{0, 1, 2, 3});
        spaces::H1Space p1(ElementType::Tetra4, /*order=*/1);
        spaces::H1Space p2(ElementType::Tetra4, /*order=*/2);
        auto row_map = createSingleCellDofMap(4);
        auto col_map = createSingleCellDofMap(static_cast<GlobalIndex>(p2.dofs_per_element()));
        run_both([&] {
            StandardAssembler assembler;
            assembler.setRowDofMap(row_map, /*row_offset=*/0);
            assembler.setColDofMap(col_map, /*col_offset=*/0);
            BasisHessianRecordingKernel kernel;
            DenseMatrixView A(/*rows=*/4, /*cols=*/static_cast<GlobalIndex>(p2.dofs_per_element()));
            (void)assembler.assembleMatrix(mesh, p1, p2, kernel, A);
            return kernel.recorded;
        });
    }

    // Affine (rectangular) and non-affine quadrilaterals with Q1 bases.
    const auto quad_case = [&](const IMeshAccess& mesh, const char* label) {
        SCOPED_TRACE(label);
        spaces::H1Space q1(ElementType::Quad4, /*order=*/1);
        auto map = createSingleCellDofMap(4);
        run_both([&] {
            StandardAssembler assembler;
            assembler.setDofMap(map);
            assembler.initialize();
            BasisHessianRecordingKernel kernel;
            DenseMatrixView A(/*rows=*/4, /*cols=*/4);
            (void)assembler.assembleMatrix(mesh, q1, q1, kernel, A);
            return kernel.recorded;
        });
    };
    AffineSingleQuadMeshAccess affine_quad;
    quad_case(affine_quad, "affine quad Q1");
    SingleQuadMeshAccess skewed_quad;
    quad_case(skewed_quad, "non-affine quad Q1");

    // Two cells: the second reuses the first cell's reference tables
    // (prepareBasis's cell-to-cell path) and transforms them with its own
    // J_inv.  Affine tetrahedra and triangles, where P1 Hessians are zero and P2
    // Hessians are not, and two cubes, whose Q1 Hessians are not zero.
    // Each case returns its records with the rule on, so that a product
    // space's records can be compared with its scalar space's.
    const auto two_cell_case = [&](const IMeshAccess& mesh, const spaces::FunctionSpace& test,
                                   const spaces::FunctionSpace& trial, const char* label) {
        SCOPED_TRACE(label);
        const auto n_test = static_cast<GlobalIndex>(test.dofs_per_element());
        const auto n_trial = static_cast<GlobalIndex>(trial.dofs_per_element());
        auto row_map = createTwoCellDisjointDofMap(n_test);
        auto col_map = createTwoCellDisjointDofMap(n_trial);
        BasisHessianRecords last;
        run_both([&] {
            StandardAssembler assembler;
            if (&test == &trial) {
                assembler.setDofMap(row_map);
                assembler.initialize();
            } else {
                assembler.setRowDofMap(row_map, /*row_offset=*/0);
                assembler.setColDofMap(col_map, /*col_offset=*/0);
            }
            BasisHessianRecordingKernel kernel;
            DenseMatrixView A(2 * n_test, 2 * n_trial);
            (void)assembler.assembleMatrix(mesh, test, trial, kernel, A);
            last = BasisHessianRecords{kernel.recorded, kernel.shapes};
            return kernel.recorded;
        });
        EXPECT_EQ(last.shapes.size(), 2u);
        return last;
    };

    // A product space on one scalar basis: every component block of its
    // records (gradient and Hessian of test DOF c * n + s, Hessian of trial
    // DOF c * m + s) equals the scalar space's records of DOF s, bit for bit.
    const auto expect_component_blocks = [](const BasisHessianRecords& product,
                                            const BasisHessianRecords& scalar, const char* label) {
        SCOPED_TRACE(label);
        ASSERT_EQ(product.shapes.size(), scalar.shapes.size());
        std::size_t p_at = 0;
        std::size_t s_at = 0;
        std::size_t compared = 0;
        for (std::size_t call = 0; call < product.shapes.size(); ++call) {
            const auto [p_test, p_trial, nq] = product.shapes[call];
            const auto [s_test, s_trial, s_nq] = scalar.shapes[call];
            ASSERT_EQ(nq, s_nq);
            ASSERT_EQ(p_test % s_test, 0u);
            ASSERT_EQ(p_trial % s_trial, 0u);
            for (LocalIndex q = 0; q < nq; ++q) {
                const std::size_t p_point = p_at;
                const std::size_t s_point = s_at;
                for (LocalIndex i = 0; i < p_test; ++i) {
                    for (std::size_t k = 0; k < 12; ++k) {
                        ++compared;
                        EXPECT_EQ(product.recorded[p_point + 12u * i + k],
                                  scalar.recorded[s_point + 12u * (i % s_test) + k])
                            << "call " << call << " point " << q << " test dof " << i;
                    }
                }
                const std::size_t p_trial_at = p_point + 12u * p_test;
                const std::size_t s_trial_at = s_point + 12u * s_test;
                for (LocalIndex j = 0; j < p_trial; ++j) {
                    for (std::size_t k = 0; k < 9; ++k) {
                        ++compared;
                        EXPECT_EQ(product.recorded[p_trial_at + 9u * j + k],
                                  scalar.recorded[s_trial_at + 9u * (j % s_trial) + k])
                            << "call " << call << " point " << q << " trial dof " << j;
                    }
                }
                p_at = p_trial_at + 9u * p_trial;
                s_at = s_trial_at + 9u * s_trial;
            }
        }
        EXPECT_EQ(p_at, product.recorded.size());
        EXPECT_EQ(s_at, scalar.recorded.size());
        EXPECT_GT(compared, 0u);
    };
    {
        MockMeshAccess tetrahedra;
        auto p1 = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
        auto p2 = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/2);
        spaces::ProductSpace p1_vector(p1, /*components=*/3);
        spaces::ProductSpace p2_vector(p2, /*components=*/3);
        const auto s1 = two_cell_case(tetrahedra, *p1, *p1, "two tetrahedra P1");
        const auto s2 = two_cell_case(tetrahedra, *p2, *p2, "two tetrahedra P2");
        const auto s12 = two_cell_case(tetrahedra, *p1, *p2, "two tetrahedra P1 x P2");
        expect_component_blocks(two_cell_case(tetrahedra, p1_vector, p1_vector, "two tetrahedra P1^3"), s1,
                                "P1^3");
        expect_component_blocks(two_cell_case(tetrahedra, p2_vector, p2_vector, "two tetrahedra P2^3"), s2,
                                "P2^3");
        expect_component_blocks(two_cell_case(tetrahedra, p1_vector, *p1, "two tetrahedra P1^3 x P1"), s1,
                                "P1^3 x P1");
        expect_component_blocks(two_cell_case(tetrahedra, *p1, p1_vector, "two tetrahedra P1 x P1^3"), s1,
                                "P1 x P1^3");
        expect_component_blocks(two_cell_case(tetrahedra, p1_vector, p2_vector, "two tetrahedra P1^3 x P2^3"),
                                s12, "P1^3 x P2^3");
    }
    {
        TwoTriangleSquareMeshAccess triangles;
        auto p1 = std::make_shared<spaces::H1Space>(ElementType::Triangle3, /*order=*/1);
        auto p2 = std::make_shared<spaces::H1Space>(ElementType::Triangle3, /*order=*/2);
        spaces::ProductSpace p1_vector(p1, /*components=*/2);
        const auto s1 = two_cell_case(triangles, *p1, *p1, "two triangles P1");
        (void)two_cell_case(triangles, *p2, *p2, "two triangles P2");
        expect_component_blocks(two_cell_case(triangles, p1_vector, p1_vector, "two triangles P1^2"), s1,
                                "P1^2");
    }
    {
        TwoHexStackedMeshAccess cubes;
        auto q1 = std::make_shared<spaces::H1Space>(ElementType::Hex8, /*order=*/1);
        spaces::ProductSpace q1_vector(q1, /*components=*/3);
        const auto s1 = two_cell_case(cubes, *q1, *q1, "two cubes Q1");
        expect_component_blocks(two_cell_case(cubes, q1_vector, q1_vector, "two cubes Q1^3"), s1, "Q1^3");
    }
    {
        // Two non-affine trapezoids (x = s, y = t (1 + s / 2), as in
        // MixedBlocksOnNonAffineTrapezoids): the cell-to-cell path's
        // non-affine branch.
        auto base = std::make_shared<MeshBase>();
        const std::vector<real_t> coordinates{-1, -0.5, 1, -1.5, 1, 1.5, -1, 0.5,
                                              -1, 3.5,  1, 2.5,  1, 5.5, -1, 4.5};
        std::vector<index_t> nodes(8);
        std::iota(nodes.begin(), nodes.end(), index_t{0});
        base->build_from_arrays(2, coordinates, {0, 4, 8}, nodes,
                                std::vector<CellShape>(2, CellShape{CellFamily::Quad, 4, 1}));
        base->finalize();
        const auto trapezoid_mesh = create_mesh(std::move(base));
        MeshAccess trapezoids(*trapezoid_mesh);
        auto q1 = std::make_shared<spaces::H1Space>(ElementType::Quad4, /*order=*/1);
        spaces::ProductSpace q1_vector(q1, /*components=*/2);
        const auto s1 = two_cell_case(trapezoids, *q1, *q1, "two trapezoids Q1");
        expect_component_blocks(two_cell_case(trapezoids, q1_vector, q1_vector, "two trapezoids Q1^2"), s1,
                                "trapezoids Q1^2");
    }

    // The coupled cell loops of assembleCellsFused, 256 cells of a mixed-block
    // kernel whose third block integrates a basis Hessian: the batch transform
    // on the affine triangles and prepareBasis on the non-affine trapezoids,
    // on one OpenMP thread serially and on two on threads; and the monolithic
    // kernel's vector-only cell loop, which calls prepareBasis per block.  The
    // assembled vectors are compared bit for bit.
    const auto vector_bits = [](const std::vector<Real>& values) {
        std::vector<std::uint64_t> bits;
        bits.reserve(values.size());
        for (const Real v : values) bits.push_back(hessianBits(v));
        return bits;
    };
    for (const int threads : {1, 2}) {
        SCOPED_TRACE(threads == 1 ? "one OpenMP thread" : "two OpenMP threads");
        const Real scale = std::sqrt(2.0);
        run_both([&] {
            SCOPED_TRACE("mixed blocks, tilted triangles");
            std::vector<Real> assembled;
            checkMixedBlockIntegrals(3, {CellFamily::Triangle, 3, 1}, {{-1, -1}, {1, -1}, {-1, 1}},
                                     {2 * scale / 3, 2 * scale / 3, 2 * scale / 3},
                                     {-1 / scale, 1 / scale, 0}, {0, 0, 0}, false, threads, &assembled);
            return vector_bits(assembled);
        });
        for (const int spatial_dim : {2, 3}) {
            const Real s = spatial_dim == 3 ? scale : 1.0;
            run_both([&] {
                SCOPED_TRACE(spatial_dim == 2 ? "mixed blocks, trapezoids" : "mixed blocks, tilted trapezoids");
                std::vector<Real> assembled;
                checkMixedBlockIntegrals(spatial_dim, {CellFamily::Quad, 4, 1},
                                         {{-1, -0.5}, {1, -1.5}, {1, 1.5}, {-1, 0.5}},
                                         {5 * s / 6, 7 * s / 6, 7 * s / 6, 5 * s / 6},
                                         {-1 / s, 1 / s, 1 / s, -1 / s},
                                         {1.5 / s, -0.5 / s, 0.5 / s, -1.5 / s}, false, threads, &assembled);
                return vector_bits(assembled);
            });
        }
        const Real stretch = std::sqrt(5.0);
        run_both([&] {
            SCOPED_TRACE("monolithic kernel, moving triangles");
            std::vector<Real> assembled;
            checkMixedBlockIntegrals<forms::MonolithicCellKernel>(
                3, {CellFamily::Triangle, 3, 1}, {{-1, -1}, {1, -1}, {-1, 1}},
                {2 * stretch / 3, 2 * stretch / 3, 2 * stretch / 3},
                {-2 / stretch, 2 / stretch, 0}, {0, 0, 0}, true, threads, &assembled);
            return vector_bits(assembled);
        });
    }

    // The monolithic batch (assembleMonolithicCellBatch): a monolithic kernel
    // that assembles a matrix, with two blocks on one scalar basis over
    // affine cells, transforms the per-cell scalar tables once per batch and
    // expands them into each block.  Both blocks' kernels record what they
    // receive.
    const auto monolithic_case = [&](const IMeshAccess& mesh, const spaces::FunctionSpace& space,
                                     const char* label) {
        SCOPED_TRACE(label);
        const auto n = static_cast<GlobalIndex>(space.dofs_per_element());
        auto map = createTwoCellDisjointDofMap(n);
        run_both([&] {
            StandardAssembler assembler;
            assembler.setDofMap(map);
            assembler.initialize();
            const auto first = std::make_shared<BasisHessianRecordingKernel>();
            const auto second = std::make_shared<BasisHessianRecordingKernel>();
            // assembleDiagonalMonolithic puts block b's DOFs at offset b * n.
            TestDenseSystemView out(3 * n);
            out.zero();
            const auto result = assembleDiagonalMonolithic(assembler, mesh, space, map, {first, second}, out);
            EXPECT_TRUE(result.success);
            EXPECT_EQ(first->shapes.size(), 2u);
            EXPECT_EQ(second->shapes.size(), 2u);
            auto recorded = first->recorded;
            recorded.insert(recorded.end(), second->recorded.begin(), second->recorded.end());
            return recorded;
        });
    };
    {
        MockMeshAccess tetrahedra;
        auto p1 = std::make_shared<spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
        spaces::H1Space p2(ElementType::Tetra4, /*order=*/2);
        spaces::ProductSpace p1_vector(p1, /*components=*/3);
        monolithic_case(tetrahedra, *p1, "monolithic batch, two tetrahedra P1");
        monolithic_case(tetrahedra, p2, "monolithic batch, two tetrahedra P2");
        monolithic_case(tetrahedra, p1_vector, "monolithic batch, two tetrahedra P1^3");
        TwoTriangleSquareMeshAccess triangles;
        spaces::H1Space triangle_p1(ElementType::Triangle3, /*order=*/1);
        monolithic_case(triangles, triangle_p1, "monolithic batch, two triangles P1");
        TwoHexStackedMeshAccess cubes;
        spaces::H1Space q1(ElementType::Hex8, /*order=*/1);
        monolithic_case(cubes, q1, "monolithic batch, two cubes Q1");
    }

    // Boundary faces of a tetrahedron (prepareContextFace), P1 and P2 bases.
    for (const int order : {1, 2}) {
        SCOPED_TRACE(order == 1 ? "face P1" : "face P2");
        spaces::H1Space space(ElementType::Tetra4, order);
        auto map = createSingleCellDofMap(static_cast<GlobalIndex>(space.dofs_per_element()));
        for (LocalIndex local_face = 0; local_face < 4; ++local_face) {
            SingleTetraBoundaryMeshAccess mesh(local_face);
            run_both([&] {
                StandardAssembler assembler;
                assembler.setDofMap(map);
                assembler.initialize();
                BasisHessianRecordingKernel kernel;
                DenseVectorView rhs(static_cast<GlobalIndex>(space.dofs_per_element()));
                (void)assembler.assembleBoundaryFaces(mesh, /*marker=*/1, space, kernel, nullptr, &rhs);
                return kernel.recorded;
            });
        }
    }

    // Boundary faces with P1 test and P2 trial bases (the face trial path).
    {
        SCOPED_TRACE("face P1 x P2");
        spaces::H1Space p1(ElementType::Tetra4, /*order=*/1);
        spaces::H1Space p2(ElementType::Tetra4, /*order=*/2);
        auto row_map = createSingleCellDofMap(4);
        auto col_map = createSingleCellDofMap(static_cast<GlobalIndex>(p2.dofs_per_element()));
        for (LocalIndex local_face = 0; local_face < 4; ++local_face) {
            SingleTetraBoundaryMeshAccess mesh(local_face);
            run_both([&] {
                StandardAssembler assembler;
                assembler.setRowDofMap(row_map, /*row_offset=*/0);
                assembler.setColDofMap(col_map, /*col_offset=*/0);
                BasisHessianRecordingKernel kernel;
                DenseVectorView rhs(4);
                (void)assembler.assembleBoundaryFaces(mesh, /*marker=*/1, p1, p2, kernel, nullptr, &rhs);
                return kernel.recorded;
            });
        }
    }
}

// ============================================================================
// Factory Function Tests
// ============================================================================

TEST(AssemblerFactory, CreateStandardAssembler) {
    auto assembler = createStandardAssembler();
    EXPECT_NE(assembler, nullptr);
    EXPECT_EQ(assembler->name(), "StandardAssembler");
}

TEST(AssemblerFactory, CreateWithOptions) {
    AssemblyOptions options;
    options.verbose = true;

    auto assembler = createStandardAssembler(options);
    EXPECT_NE(assembler, nullptr);
    EXPECT_TRUE(assembler->getOptions().verbose);
}

TEST(AssemblerFactory, CreateAssemblerByStrategy) {
    auto assembler = createAssembler(ThreadingStrategy::Sequential);
    EXPECT_NE(assembler, nullptr);
}

} // namespace test
} // namespace assembly
} // namespace FE
} // namespace svmp
