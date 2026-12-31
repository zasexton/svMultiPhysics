/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Assembly/FunctionalAssembler.h"
#include "Forms/FormExpr.h"
#include "Forms/JIT/JITFunctionalKernelWrapper.h"
#include "Spaces/H1Space.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"
#include "Tests/Unit/Forms/JITTestHelpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace forms {
namespace test {
namespace {

class SingleTetraDomainMeshAccess final : public assembly::IMeshAccess {
public:
    explicit SingleTetraDomainMeshAccess(int domain_id)
        : domain_id_(domain_id)
    {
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
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }

    [[nodiscard]] bool isOwnedCell(GlobalIndex /*cell_id*/) const override { return true; }

    [[nodiscard]] ElementType getCellType(GlobalIndex /*cell_id*/) const override { return ElementType::Tetra4; }

    [[nodiscard]] int getCellDomainId(GlobalIndex /*cell_id*/) const override { return domain_id_; }

    void getCellNodes(GlobalIndex /*cell_id*/, std::vector<GlobalIndex>& nodes) const override
    {
        nodes.assign(cell_.begin(), cell_.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex /*cell_id*/, std::vector<std::array<Real, 3>>& coords) const override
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

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex /*face_id*/) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override { callback(0); }

    void forEachBoundaryFace(int /*marker*/,
                             std::function<void(GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> /*callback*/) const override
    {
    }

private:
    int domain_id_{0};
    std::vector<std::array<Real, 3>> nodes_{};
    std::array<GlobalIndex, 4> cell_{};
};

/// Per element the assembler visits: the values @p candidate gives at every
/// quadrature point in one call (evaluateCellPoints, evaluateBoundaryFacePoints)
/// and the values @p reference gives point by point.
class PointValueProbe final : public assembly::FunctionalKernel {
public:
    PointValueProbe(assembly::FunctionalKernel& candidate, assembly::FunctionalKernel& reference)
        : candidate_(candidate), reference_(reference)
    {
    }

    [[nodiscard]] assembly::RequiredData getRequiredData() const noexcept override
    {
        return reference_.getRequiredData();
    }
    [[nodiscard]] std::vector<assembly::FieldRequirement> fieldRequirements() const override
    {
        return reference_.fieldRequirements();
    }
    [[nodiscard]] bool hasCell() const noexcept override { return reference_.hasCell(); }
    [[nodiscard]] bool hasBoundaryFace() const noexcept override { return reference_.hasBoundaryFace(); }

    [[nodiscard]] Real evaluateCell(const assembly::AssemblyContext& ctx, LocalIndex q) override
    {
        return reference_.evaluateCell(ctx, q);
    }
    [[nodiscard]] Real evaluateCellTotal(const assembly::AssemblyContext& ctx) override
    {
        std::vector<Real> values(static_cast<std::size_t>(ctx.numQuadraturePoints()));
        candidate_.evaluateCellPoints(ctx, values);
        for (LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
            candidate_values.push_back(values[static_cast<std::size_t>(q)]);
            reference_values.push_back(reference_.evaluateCell(ctx, q));
        }
        return Real(0.0);
    }
    [[nodiscard]] Real evaluateBoundaryFaceTotal(const assembly::AssemblyContext& ctx, int marker) override
    {
        std::vector<Real> values(static_cast<std::size_t>(ctx.numQuadraturePoints()));
        candidate_.evaluateBoundaryFacePoints(ctx, marker, values);
        for (LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
            candidate_values.push_back(values[static_cast<std::size_t>(q)]);
            reference_values.push_back(reference_.evaluateBoundaryFace(ctx, q, marker));
        }
        return Real(0.0);
    }

    std::vector<Real> candidate_values{};
    std::vector<Real> reference_values{};

private:
    assembly::FunctionalKernel& candidate_;
    assembly::FunctionalKernel& reference_;
};

/// The compiled point values equal the interpreter's at every point, to the
/// integrand's round-off, and are NaN exactly where the interpreter's are.
void expectSamePointValues(const PointValueProbe& probe, std::size_t at_least)
{
    ASSERT_EQ(probe.candidate_values.size(), probe.reference_values.size());
    EXPECT_GE(probe.candidate_values.size(), at_least);
    for (std::size_t i = 0; i < probe.reference_values.size(); ++i) {
        SCOPED_TRACE("point " + std::to_string(i));
        const Real expected = probe.reference_values[i];
        const Real actual = probe.candidate_values[i];
        if (std::isnan(expected)) {
            EXPECT_TRUE(std::isnan(actual)) << actual;
            continue;
        }
        EXPECT_NEAR(actual, expected,
                    Real(8.0) * std::numeric_limits<Real>::epsilon() * std::max(Real(1.0), std::abs(expected)));
    }
}

void expectNotAllEqual(const std::vector<Real>& values)
{
    EXPECT_TRUE(std::any_of(values.begin(), values.end(), [&](Real v) { return v != values.front(); }));
}

} // namespace

TEST(LLVMGenFunctionalKernels, ConstantMatchesInterpreter)
{
    requireLLVMJITOrSkip();

    SingleTetraMeshAccess mesh;
    const auto dof_map = createSingleTetraDofMap();
    spaces::H1Space space(ElementType::Tetra4, 1);

    const auto integrand = FormExpr::constant(Real(2.5));
    auto interp = makeFunctionalFormKernel(integrand, FunctionalFormKernel::Domain::Cell);

    auto throw_fallback = makeThrowingTotalKernelFor(integrand, /*has_cell=*/true, /*has_boundary=*/false);
    jit::JITFunctionalKernelWrapper jit_kernel(
        throw_fallback, integrand, jit::JITFunctionalKernelWrapper::Domain::Cell, makeUnitTestJITOptions());

    assembly::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setDofMap(dof_map);
    assembler.setSpace(space);

    const Real expected = assembler.assembleScalar(*interp);
    const Real actual = assembler.assembleScalar(jit_kernel);
    EXPECT_NEAR(actual, expected, 1e-12);
}

TEST(LLVMGenFunctionalKernels, ParameterRefLoadsFromJITConstants)
{
    requireLLVMJITOrSkip();

    SingleTetraMeshAccess mesh;
    const auto dof_map = createSingleTetraDofMap();
    spaces::H1Space space(ElementType::Tetra4, 1);

    const auto integrand = FormExpr::parameterRef(1);
    auto interp = makeFunctionalFormKernel(integrand, FunctionalFormKernel::Domain::Cell);

    auto throw_fallback = makeThrowingTotalKernelFor(integrand, /*has_cell=*/true, /*has_boundary=*/false);
    jit::JITFunctionalKernelWrapper jit_kernel(
        throw_fallback, integrand, jit::JITFunctionalKernelWrapper::Domain::Cell, makeUnitTestJITOptions());

    const std::array<Real, 3> jit_constants = {Real(1.25), Real(3.75), Real(-2.0)};

    assembly::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setDofMap(dof_map);
    assembler.setSpace(space);
    assembler.setJITConstants(jit_constants);

    const Real expected = assembler.assembleScalar(*interp);
    const Real actual = assembler.assembleScalar(jit_kernel);
    EXPECT_NEAR(actual, expected, 1e-12);
}

TEST(LLVMGenFunctionalKernels, CoupledRefsLoadFromCoupledArrays)
{
    requireLLVMJITOrSkip();

    SingleTetraMeshAccess mesh;
    const auto dof_map = createSingleTetraDofMap();
    spaces::H1Space space(ElementType::Tetra4, 1);

    const auto integrand = FormExpr::boundaryIntegralRef(0) + FormExpr::auxiliaryStateRef(1);
    auto interp = makeFunctionalFormKernel(integrand, FunctionalFormKernel::Domain::Cell);

    auto throw_fallback = makeThrowingTotalKernelFor(integrand, /*has_cell=*/true, /*has_boundary=*/false);
    jit::JITFunctionalKernelWrapper jit_kernel(
        throw_fallback, integrand, jit::JITFunctionalKernelWrapper::Domain::Cell, makeUnitTestJITOptions());

    const std::array<Real, 2> coupled_integrals = {Real(2.0), Real(9.0)};
    const std::array<Real, 2> coupled_aux = {Real(10.0), Real(-3.0)};

    assembly::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setDofMap(dof_map);
    assembler.setSpace(space);
    assembler.setCoupledValues(coupled_integrals, coupled_aux);

    const Real expected = assembler.assembleScalar(*interp);
    const Real actual = assembler.assembleScalar(jit_kernel);
    EXPECT_NEAR(actual, expected, 1e-12);
}

TEST(LLVMGenFunctionalKernels, TimeAndTimeStepLoadFromSideArgs)
{
    requireLLVMJITOrSkip();

    SingleTetraMeshAccess mesh;
    const auto dof_map = createSingleTetraDofMap();
    spaces::H1Space space(ElementType::Tetra4, 1);

    const auto integrand = FormExpr::time() + FormExpr::timeStep();
    auto interp = makeFunctionalFormKernel(integrand, FunctionalFormKernel::Domain::Cell);

    auto throw_fallback = makeThrowingTotalKernelFor(integrand, /*has_cell=*/true, /*has_boundary=*/false);
    jit::JITFunctionalKernelWrapper jit_kernel(
        throw_fallback, integrand, jit::JITFunctionalKernelWrapper::Domain::Cell, makeUnitTestJITOptions());

    assembly::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setDofMap(dof_map);
    assembler.setSpace(space);
    assembler.setTime(Real(1.5));
    assembler.setTimeStep(Real(0.125));

    const Real expected = assembler.assembleScalar(*interp);
    const Real actual = assembler.assembleScalar(jit_kernel);
    EXPECT_NEAR(actual, expected, 1e-12);
}

TEST(LLVMGenFunctionalKernels, EntityMeasuresLoadFromSideArgs)
{
    requireLLVMJITOrSkip();

    SingleTetraMeshAccess mesh;
    const auto dof_map = createSingleTetraDofMap();
    spaces::H1Space space(ElementType::Tetra4, 1);

    const auto integrand = FormExpr::cellDiameter() + FormExpr::cellVolume();
    auto interp = makeFunctionalFormKernel(integrand, FunctionalFormKernel::Domain::Cell);

    auto throw_fallback = makeThrowingTotalKernelFor(integrand, /*has_cell=*/true, /*has_boundary=*/false);
    jit::JITFunctionalKernelWrapper jit_kernel(
        throw_fallback, integrand, jit::JITFunctionalKernelWrapper::Domain::Cell, makeUnitTestJITOptions());

    assembly::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setDofMap(dof_map);
    assembler.setSpace(space);

    const Real expected = assembler.assembleScalar(*interp);
    const Real actual = assembler.assembleScalar(jit_kernel);
    EXPECT_NEAR(actual, expected, 1e-12);
}

TEST(LLVMGenFunctionalKernels, FacetAreaLoadsOnBoundaryFace)
{
    requireLLVMJITOrSkip();

    constexpr int boundary_marker = 2;
    SingleTetraOneBoundaryFaceMeshAccess mesh(boundary_marker);
    const auto dof_map = createSingleTetraDofMap();
    spaces::H1Space space(ElementType::Tetra4, 1);

    const auto integrand = FormExpr::facetArea();
    auto interp = makeFunctionalFormKernel(integrand, FunctionalFormKernel::Domain::BoundaryFace);

    auto throw_fallback = makeThrowingTotalKernelFor(integrand, /*has_cell=*/false, /*has_boundary=*/true);
    jit::JITFunctionalKernelWrapper jit_kernel(
        throw_fallback, integrand, jit::JITFunctionalKernelWrapper::Domain::BoundaryFace, makeUnitTestJITOptions());

    assembly::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setDofMap(dof_map);
    assembler.setSpace(space);

    const Real expected = assembler.assembleBoundaryScalar(*interp, boundary_marker);
    const Real actual = assembler.assembleBoundaryScalar(jit_kernel, boundary_marker);
    EXPECT_NEAR(actual, expected, 1e-12);
}

TEST(LLVMGenFunctionalKernels, CellDomainIdLoadsFromMesh)
{
    requireLLVMJITOrSkip();

    SingleTetraDomainMeshAccess mesh(/*domain_id=*/7);
    const auto dof_map = createSingleTetraDofMap();
    spaces::H1Space space(ElementType::Tetra4, 1);

    const auto integrand = FormExpr::cellDomainId();
    auto interp = makeFunctionalFormKernel(integrand, FunctionalFormKernel::Domain::Cell);

    auto throw_fallback = makeThrowingTotalKernelFor(integrand, /*has_cell=*/true, /*has_boundary=*/false);
    jit::JITFunctionalKernelWrapper jit_kernel(
        throw_fallback, integrand, jit::JITFunctionalKernelWrapper::Domain::Cell, makeUnitTestJITOptions());

    assembly::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setDofMap(dof_map);
    assembler.setSpace(space);

    const Real expected = assembler.assembleScalar(*interp);
    const Real actual = assembler.assembleScalar(jit_kernel);
    EXPECT_NEAR(actual, expected, 1e-12);
}

TEST(LLVMGenFunctionalKernels, CoordinatesLoadPhysicalAndReference)
{
    requireLLVMJITOrSkip();

    SingleTetraMeshAccess mesh;
    const auto dof_map = createSingleTetraDofMap();
    spaces::H1Space space(ElementType::Tetra4, 1);

    const auto integrand = FormExpr::coordinate().component(0) + FormExpr::referenceCellCoordinate().component(1);
    auto interp = makeFunctionalFormKernel(integrand, FunctionalFormKernel::Domain::Cell);

    auto throw_fallback = makeThrowingTotalKernelFor(integrand, /*has_cell=*/true, /*has_boundary=*/false);
    jit::JITFunctionalKernelWrapper jit_kernel(
        throw_fallback, integrand, jit::JITFunctionalKernelWrapper::Domain::Cell, makeUnitTestJITOptions());

    assembly::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setDofMap(dof_map);
    assembler.setSpace(space);

    const Real expected = assembler.assembleScalar(*interp);
    const Real actual = assembler.assembleScalar(jit_kernel);
    EXPECT_NEAR(actual, expected, 1e-12);
}

TEST(LLVMGenFunctionalKernels, CellPointValuesAreTheInterpretersAtEveryPoint)
{
    requireLLVMJITOrSkip();

    SingleTetraMeshAccess mesh;
    const auto dof_map = createSingleTetraDofMap();
    spaces::H1Space space(ElementType::Tetra4, 1);

    const auto x = FormExpr::coordinate();
    const auto integrand = x.component(0) * x.component(0) + Real(2.0) * x.component(1) * x.component(2) +
                           FormExpr::time();
    auto interp = makeFunctionalFormKernel(integrand, FunctionalFormKernel::Domain::Cell);

    // The one-element kernel call and the batched call (SIMD pads where the
    // hardware has two lanes).
    for (const bool vectorize : {false, true}) {
        SCOPED_TRACE(vectorize ? "batched" : "one element");
        auto options = makeUnitTestJITOptions();
        options.vectorize = vectorize;
        auto throw_fallback = makeThrowingTotalKernelFor(integrand, /*has_cell=*/true, /*has_boundary=*/false);
        jit::JITFunctionalKernelWrapper jit_kernel(
            throw_fallback, integrand, jit::JITFunctionalKernelWrapper::Domain::Cell, options);
        PointValueProbe probe(jit_kernel, *interp);

        assembly::FunctionalAssembler assembler;
        assembler.setMesh(mesh);
        assembler.setDofMap(dof_map);
        assembler.setSpace(space);
        assembler.setTime(Real(1.5));
        (void)assembler.assembleScalar(probe);
        expectSamePointValues(probe, /*at_least=*/2u);
        // The values are the points', not the element's.
        expectNotAllEqual(probe.candidate_values);

        // The element total is unchanged by the point output.
        const Real expected = assembler.assembleScalar(*interp);
        const Real actual = assembler.assembleScalar(jit_kernel);
        EXPECT_NEAR(actual, expected, 1e-12);
    }
}

TEST(LLVMGenFunctionalKernels, BoundaryFacePointValuesAreTheInterpretersAtEveryPoint)
{
    requireLLVMJITOrSkip();

    constexpr int boundary_marker = 2;
    SingleTetraOneBoundaryFaceMeshAccess mesh(boundary_marker);
    const auto dof_map = createSingleTetraDofMap();
    spaces::H1Space space(ElementType::Tetra4, 1);

    const auto x = FormExpr::coordinate();
    const auto integrand = x.component(0) * x.component(1) + Real(3.0) * x.component(2) + FormExpr::facetArea();
    auto interp = makeFunctionalFormKernel(integrand, FunctionalFormKernel::Domain::BoundaryFace);
    auto throw_fallback = makeThrowingTotalKernelFor(integrand, /*has_cell=*/false, /*has_boundary=*/true);
    jit::JITFunctionalKernelWrapper jit_kernel(
        throw_fallback, integrand, jit::JITFunctionalKernelWrapper::Domain::BoundaryFace, makeUnitTestJITOptions());
    PointValueProbe probe(jit_kernel, *interp);

    assembly::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setDofMap(dof_map);
    assembler.setSpace(space);
    (void)assembler.assembleBoundaryScalar(probe, boundary_marker);
    expectSamePointValues(probe, /*at_least=*/2u);
    expectNotAllEqual(probe.candidate_values);
}

TEST(LLVMGenFunctionalKernels, AnIntegrandConstantOverTheCellHasItsValueAtEveryPoint)
{
    requireLLVMJITOrSkip();

    SingleTetraMeshAccess mesh;
    const auto dof_map = createSingleTetraDofMap();
    spaces::H1Space space(ElementType::Tetra4, 1);

    // Constant over the points of an affine cell: the kernel evaluates it once.
    const auto integrand = FormExpr::constant(Real(2.5)) + FormExpr::cellVolume();
    auto interp = makeFunctionalFormKernel(integrand, FunctionalFormKernel::Domain::Cell);
    for (const bool vectorize : {false, true}) {
        SCOPED_TRACE(vectorize ? "batched" : "one element");
        auto options = makeUnitTestJITOptions();
        options.vectorize = vectorize;
        auto throw_fallback = makeThrowingTotalKernelFor(integrand, /*has_cell=*/true, /*has_boundary=*/false);
        jit::JITFunctionalKernelWrapper jit_kernel(
            throw_fallback, integrand, jit::JITFunctionalKernelWrapper::Domain::Cell, options);
        PointValueProbe probe(jit_kernel, *interp);

        assembly::FunctionalAssembler assembler;
        assembler.setMesh(mesh);
        assembler.setDofMap(dof_map);
        assembler.setSpace(space);
        (void)assembler.assembleScalar(probe);
        expectSamePointValues(probe, /*at_least=*/2u);
        for (const Real value : probe.candidate_values) {
            EXPECT_EQ(value, probe.candidate_values.front());
        }
    }
}

TEST(LLVMGenFunctionalKernels, APointValueIsNaNExactlyWhereTheInterpretersIs)
{
    requireLLVMJITOrSkip();

    SingleTetraMeshAccess mesh;
    const auto dof_map = createSingleTetraDofMap();
    spaces::H1Space space(ElementType::Tetra4, 1);

    // NaN at the points with x < 0.2, finite at the others.
    const auto integrand = sqrt(FormExpr::coordinate().component(0) - FormExpr::constant(Real(0.2)));
    auto interp = makeFunctionalFormKernel(integrand, FunctionalFormKernel::Domain::Cell);
    auto throw_fallback = makeThrowingTotalKernelFor(integrand, /*has_cell=*/true, /*has_boundary=*/false);
    jit::JITFunctionalKernelWrapper jit_kernel(
        throw_fallback, integrand, jit::JITFunctionalKernelWrapper::Domain::Cell, makeUnitTestJITOptions());
    PointValueProbe probe(jit_kernel, *interp);

    assembly::FunctionalAssembler assembler;
    assembler.setMesh(mesh);
    assembler.setDofMap(dof_map);
    assembler.setSpace(space);
    (void)assembler.assembleScalar(probe);
    expectSamePointValues(probe, /*at_least=*/2u);
    const auto nan_points = std::count_if(probe.reference_values.begin(), probe.reference_values.end(),
                                          [](Real v) { return std::isnan(v); });
    EXPECT_GT(nan_points, 0);
    EXPECT_LT(static_cast<std::size_t>(nan_points), probe.reference_values.size());
}

} // namespace test
} // namespace forms
} // namespace FE
} // namespace svmp
