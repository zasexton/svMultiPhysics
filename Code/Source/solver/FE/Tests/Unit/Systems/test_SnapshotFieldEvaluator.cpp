/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Interfaces/SnapshotFieldEvaluator.h"
#include "Basis/LagrangeBasis.h"
#include "LevelSet/LevelSetCellEvaluator.h"
#include "Spaces/AdaptiveSpace.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"
#include "Assembly/CutIntegrationContext.h"
#include "Systems/FESystem.h"
#include "Systems/SnapshotFieldAccess.h"

#include "Tests/Unit/Forms/FormsTestHelpers.h"
#include "Tests/Support/QuadCutSnapshotFixture.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using svmp::FE::ElementType;
using svmp::FE::FieldId;
using svmp::FE::GlobalIndex;
using svmp::FE::Real;
using svmp::FE::spaces::H1Space;
using svmp::FE::spaces::ProductSpace;
using svmp::FE::systems::FESystem;
using svmp::FE::systems::FieldSpec;

// The vertices of the single reference tetrahedron, which is also the mesh
// cell (SingleTetraMeshAccess): reference and physical points coincide.
const std::array<std::array<Real, 3>, 4> kVertices{{
    {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};

// A linear field f_c(x) = a_c + sum_j b_cj x_j for components c.
constexpr std::array<Real, 3> kOffset{0.25, -1.5, 2.0};
constexpr std::array<std::array<Real, 3>, 3> kSlope{{
    {1.0, -2.0, 0.5}, {0.75, 3.0, -1.25}, {-0.5, 0.125, 4.0}}};

Real linear(std::size_t component, const std::array<Real, 3>& x)
{
    return kOffset[component] + kSlope[component][0] * x[0] +
           kSlope[component][1] * x[1] + kSlope[component][2] * x[2];
}

struct Fixture {
    std::shared_ptr<H1Space> scalar_space =
        std::make_shared<H1Space>(ElementType::Tetra4, /*order=*/1);
    std::shared_ptr<ProductSpace> vector_space =
        std::make_shared<ProductSpace>(scalar_space, /*components=*/3);
    FESystem system{std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>()};
    FieldId velocity{};
    FieldId pressure{};
    std::vector<Real> solution{};

    Fixture()
    {
        velocity = system.addField(
            FieldSpec{.name = "u", .space = vector_space, .components = 3});
        pressure = system.addField(
            FieldSpec{.name = "p", .space = scalar_space, .components = 1});
        system.setup();
        solution.assign(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);

        // The vertex of each scalar basis function, found from the basis
        // itself (basis i is 1 at its vertex), so the test does not assume a
        // DOF order.
        std::array<std::size_t, 4> vertex_of{};
        for (std::size_t i = 0; i < 4; ++i) {
            std::vector<Real> unit(4, 0.0);
            unit[i] = 1.0;
            for (std::size_t v = 0; v < 4; ++v) {
                const svmp::FE::spaces::FunctionSpace::Value xi{
                    kVertices[v][0], kVertices[v][1], kVertices[v][2]};
                if (std::abs(scalar_space->evaluate(xi, unit)[0] - 1.0) < 1e-12) {
                    vertex_of[i] = v;
                }
            }
        }
        const auto velocity_dofs = system.fieldDofHandler(velocity).getCellDofs(0);
        const auto velocity_offset = system.fieldDofOffset(velocity);
        EXPECT_EQ(velocity_dofs.size(), 12u);
        for (std::size_t c = 0; c < 3; ++c) {
            for (std::size_t i = 0; i < 4; ++i) {
                solution[static_cast<std::size_t>(velocity_offset + velocity_dofs[c * 4 + i])] =
                    linear(c, kVertices[vertex_of[i]]);
            }
        }
        const auto pressure_dofs = system.fieldDofHandler(pressure).getCellDofs(0);
        const auto pressure_offset = system.fieldDofOffset(pressure);
        EXPECT_EQ(pressure_dofs.size(), 4u);
        for (std::size_t i = 0; i < 4; ++i) {
            solution[static_cast<std::size_t>(pressure_offset + pressure_dofs[i])] =
                linear(0, kVertices[vertex_of[i]]);
        }
    }
};

const std::vector<std::array<Real, 3>> kPoints{
    {0.25, 0.25, 0.25}, {0.1, 0.2, 0.3}, {0.6, 0.1, 0.05}, {0.0, 0.0, 0.0}, {0.0, 0.5, 0.5}};

std::uint64_t bitsOf(Real value)
{
    return std::bit_cast<std::uint64_t>(value);
}

} // namespace

TEST(SnapshotFieldEvaluator, FieldAccessReadsTheSystem)
{
    Fixture f;
    const auto access = svmp::FE::systems::snapshotFieldAccess(f.system, f.velocity);
    EXPECT_EQ(access.space, f.system.fieldRecord(f.velocity).space);
    EXPECT_EQ(access.components, 3);
    EXPECT_EQ(access.dof_offset, f.system.fieldDofOffset(f.velocity));
    EXPECT_EQ(&access.mesh(), &f.system.meshAccess());
    const auto dofs = access.cell_dofs(0);
    const auto expected = f.system.fieldDofHandler(f.velocity).getCellDofs(0);
    ASSERT_EQ(dofs.size(), expected.size());
    for (std::size_t i = 0; i < dofs.size(); ++i) {
        EXPECT_EQ(dofs[i], expected[i]);
    }
}

TEST(SnapshotFieldEvaluator, VectorFieldValuesAndGradientsOfALinearField)
{
    Fixture f;
    const auto velocity = svmp::FE::interfaces::makeSnapshotVectorFieldEvaluator(
        svmp::FE::systems::snapshotFieldAccess(f.system, f.velocity), f.solution, "unit");
    ASSERT_TRUE(velocity.canEvaluateValue());
    const svmp::FE::geometry::CutQuadratureProvenance provenance{};
    for (const auto& point : kPoints) {
        const auto value = velocity.value(0, point, provenance);
        const auto gradient = velocity.physical_gradient(0, point, provenance);
        for (std::size_t c = 0; c < 3; ++c) {
            EXPECT_NEAR(value[c], linear(c, point), 1e-13);
            for (std::size_t j = 0; j < 3; ++j) {
                EXPECT_NEAR(gradient[c][j], kSlope[c][j], 1e-13);
            }
        }
    }
}

TEST(SnapshotFieldEvaluator, ScalarProductFastPathIsBitwiseTheGenericPath)
{
    Fixture f;
    const auto access = svmp::FE::systems::snapshotFieldAccess(f.system, f.velocity);
    const auto fast = svmp::FE::interfaces::makeSnapshotVectorFieldEvaluator(
        access, f.solution, "unit", /*allow_scalar_product_fast_path=*/true);
    const auto generic = svmp::FE::interfaces::makeSnapshotVectorFieldEvaluator(
        access, f.solution, "unit", /*allow_scalar_product_fast_path=*/false);
    const svmp::FE::geometry::CutQuadratureProvenance provenance{};
    for (const auto& point : kPoints) {
        const auto a = fast.value(0, point, provenance);
        const auto b = generic.value(0, point, provenance);
        const auto ga = fast.physical_gradient(0, point, provenance);
        const auto gb = generic.physical_gradient(0, point, provenance);
        for (std::size_t c = 0; c < 3; ++c) {
            EXPECT_EQ(bitsOf(a[c]), bitsOf(b[c]));
            for (std::size_t j = 0; j < 3; ++j) {
                EXPECT_EQ(bitsOf(ga[c][j]), bitsOf(gb[c][j]));
            }
        }
    }
}

TEST(SnapshotFieldEvaluator, ScalarFieldValuesAndReferenceGradients)
{
    Fixture f;
    const auto pressure = svmp::FE::interfaces::makeSnapshotScalarFieldEvaluator(
        svmp::FE::systems::snapshotFieldAccess(f.system, f.pressure), f.solution, "unit");
    ASSERT_TRUE(pressure.canEvaluateValue());
    const svmp::FE::geometry::CutQuadratureProvenance provenance{};
    for (const auto& point : kPoints) {
        EXPECT_NEAR(pressure.value(0, point, provenance), linear(0, point), 1e-13);
        const auto gradient = pressure.reference_gradient(0, point, provenance);
        for (std::size_t j = 0; j < 3; ++j) {
            EXPECT_NEAR(gradient[j], kSlope[0][j], 1e-13);
        }
    }
}

TEST(SnapshotFieldEvaluator, UsesTheParentCellOrderForScalarAndVectorTraces)
{
    using namespace svmp::FE;
    auto p1 = std::make_shared<H1Space>(ElementType::Tetra4, 1);
    auto p2 = std::make_shared<H1Space>(ElementType::Tetra4, 2);
    auto scalar_space = std::make_shared<spaces::AdaptiveSpace>();
    auto vector_space = std::make_shared<spaces::AdaptiveSpace>();
    scalar_space->add_level(1, p1);
    scalar_space->add_level(2, p2);
    vector_space->add_level(1, std::make_shared<ProductSpace>(p1, 3));
    vector_space->add_level(2, std::make_shared<ProductSpace>(p2, 3));
    for (const auto& space : {scalar_space, vector_space}) {
        space->resize_element_orders(2, 1);
        space->set_element_order(0, 2);
    }
    FESystem system(std::make_shared<forms::test::TwoTetraSharedFaceMeshAccess>());
    const auto scalar_id = system.addField({.name = "scalar", .space = scalar_space});
    const auto vector_id = system.addField({.name = "vector", .space = vector_space, .components = 3});
    system.setup();
    std::vector<Real> solution(system.dofHandler().getNumDofs(), 0.0);
    const auto& nodes = dynamic_cast<const basis::LagrangeBasis&>(p2->element().basis()).nodes();
    const auto scalar_rows = system.fieldDofHandler(scalar_id).getCellDofs(0);
    const auto vector_rows = system.fieldDofHandler(vector_id).getCellDofs(0);
    ASSERT_EQ(scalar_rows.size(), nodes.size());
    ASSERT_EQ(vector_rows.size(), 3 * nodes.size());
    // x(1-x-y-z) vanishes on the shared face. The P1 neighbor stays zero.
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const auto& x = nodes[i];
        const Real value = x[0] * (1 - x[0] - x[1] - x[2]);
        solution[system.fieldDofOffset(scalar_id) + scalar_rows[i]] = value;
        for (int c = 0; c < 3; ++c) {
            solution[system.fieldDofOffset(vector_id) + vector_rows[c * nodes.size() + i]] = (c + 1) * value;
        }
    }
    const auto cell_field = level_set::makeLevelSetCellEvaluator(system, scalar_id, solution);
    const auto scalar = interfaces::makeSnapshotScalarFieldEvaluator(
        systems::snapshotFieldAccess(system, scalar_id), solution, "mixed-order test");
    const auto vector = interfaces::makeSnapshotVectorFieldEvaluator(
        systems::snapshotFieldAccess(system, vector_id), solution, "mixed-order test");
    constexpr std::array<Real, 3> point{0.25, 0.25, 0.125};
    const geometry::CutQuadratureProvenance provenance{};
    for (int cell : {0, 1, 0}) {
        SCOPED_TRACE(cell);
        const Real value = cell == 0 ? 3.0 / 32 : 0;
        const std::array<Real, 3> gradient = cell == 0 ? std::array<Real, 3>{0.125, -0.25, -0.25}
                                                       : std::array<Real, 3>{};
        const auto result = cell_field.evaluate(cell, point);
        EXPECT_EQ(result.interpolation_order, cell == 0 ? 2 : 1);
        EXPECT_DOUBLE_EQ(result.value, value);
        EXPECT_EQ(result.reference_gradient, gradient);
        EXPECT_DOUBLE_EQ(scalar.value(cell, point, provenance), value);
        EXPECT_EQ(scalar.reference_gradient(cell, point, provenance), gradient);
        const auto v = vector.value(cell, point, provenance);
        const auto grad_v = vector.physical_gradient(cell, point, provenance);
        for (int c = 0; c < 3; ++c) {
            EXPECT_DOUBLE_EQ(v[c], (c + 1) * value);
            for (int d = 0; d < 3; ++d) EXPECT_DOUBLE_EQ(grad_v[c][d], (c + 1) * gradient[d]);
        }
    }
}

TEST(SnapshotFieldEvaluator, RejectsIncompatibleFieldsAndShortSolutions)
{
    Fixture f;
    const auto scalar = svmp::FE::systems::snapshotFieldAccess(f.system, f.pressure);
    try {
        (void)svmp::FE::interfaces::makeSnapshotVectorFieldEvaluator(scalar, f.solution, "unit context");
        ADD_FAILURE() << "a scalar field was accepted as a vector";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()),
                  "unit context vector field is "
                  "incompatible with its level-set declaration.");
    }
    try {
        (void)svmp::FE::interfaces::makeSnapshotVectorFieldEvaluator(
            scalar, f.solution, "elastic diagnostics", true, "displacement");
        ADD_FAILURE() << "a scalar field was accepted as a vector";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()),
                  "elastic diagnostics displacement field is incompatible with its level-set declaration.");
    }
    const auto vector = svmp::FE::systems::snapshotFieldAccess(f.system, f.velocity);
    try {
        (void)svmp::FE::interfaces::makeSnapshotScalarFieldEvaluator(vector, f.solution, "unit context");
        ADD_FAILURE() << "a vector field was accepted as a scalar";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()),
                  "unit context scalar field is "
                  "incompatible with its diagnostic declaration.");
    }

    const std::vector<Real> short_solution(1, 0.0);
    const auto velocity = svmp::FE::interfaces::makeSnapshotVectorFieldEvaluator(
        vector, short_solution, "unit context");
    const svmp::FE::geometry::CutQuadratureProvenance provenance{};
    try {
        (void)velocity.value(0, kPoints[0], provenance);
        ADD_FAILURE() << "a short solution was read";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()),
                  "unit context solution is too "
                  "small for the vector field.");
    }
}

namespace {

// ---------------------------------------------------------------------------
// The field-slot group: the volume and two-sided trace frames, their moments
// and the group's reduction
// ---------------------------------------------------------------------------

namespace quad_cut = svmp::FE::testing::quad_cut;
namespace interfaces = svmp::FE::interfaces;
using Side = svmp::FE::geometry::CutIntegrationSide;
using interfaces::SampleMoment;
using interfaces::SampleMomentKind;
using interfaces::SnapshotFrameKind;
using interfaces::SnapshotJumpPart;
using interfaces::SnapshotSlotData;

std::uint64_t groupBits(Real value)
{
    return std::bit_cast<std::uint64_t>(value);
}

// Synthetic slot fields of the reference point: a vector field per side and a
// scalar field per side, each a different affine function, with constant
// gradients.
std::array<Real, 3> vectorField(Side side, const std::array<Real, 3>& xi)
{
    const Real s = side == Side::Negative ? 1.0 : -0.5;
    return {0.25 + s * xi[0] - 0.75 * xi[1], -1.5 + 0.5 * xi[0] + s * xi[1], 0.0};
}

svmp::FE::interfaces::SnapshotVectorGradient vectorGradient(Side side)
{
    const Real s = side == Side::Negative ? 1.0 : -0.5;
    return {{{s, -0.75, 0.0}, {0.5, s, 0.0}, {0.0, 0.0, 0.0}}};
}

Real scalarField(Side side, const std::array<Real, 3>& xi)
{
    return side == Side::Negative ? 2.0 - 0.3 * xi[0] + 0.7 * xi[1] : -1.0 + 0.9 * xi[0] - 0.2 * xi[1];
}

std::array<Real, 3> scalarReferenceGradient(Side side)
{
    return side == Side::Negative ? std::array<Real, 3>{-0.3, 0.7, 0.0} : std::array<Real, 3>{0.9, -0.2, 0.0};
}

struct GroupEvaluators {
    std::array<interfaces::SnapshotVectorEvaluator, 2> vectors{};
    std::array<interfaces::LevelSetGeometryScalarEvaluator, 2> scalars{};
};

GroupEvaluators groupEvaluators()
{
    GroupEvaluators e;
    for (const Side side : {Side::Negative, Side::Positive}) {
        const auto i = side == Side::Negative ? 0u : 1u;
        e.vectors[i].value = [side](GlobalIndex, const std::array<Real, 3>& xi,
                                    const svmp::FE::geometry::CutQuadratureProvenance&) {
            return vectorField(side, xi);
        };
        e.vectors[i].physical_gradient = [side](GlobalIndex, const std::array<Real, 3>&,
                                                const svmp::FE::geometry::CutQuadratureProvenance&) {
            return vectorGradient(side);
        };
        e.scalars[i].value = [side](GlobalIndex, const std::array<Real, 3>& xi,
                                    const svmp::FE::geometry::CutQuadratureProvenance&) {
            return scalarField(side, xi);
        };
        e.scalars[i].reference_gradient = [side](GlobalIndex, const std::array<Real, 3>&,
                                                 const svmp::FE::geometry::CutQuadratureProvenance&) {
            return scalarReferenceGradient(side);
        };
    }
    return e;
}

// The test law: outputs 0-2 the first row of the frame's slot-0 gradient times
// coefficient 0 on the trace (zero on a volume); output 3 coefficient 1 times
// the squared jump of pair 0 times h_n on the trace; outputs 4-6 the mapped
// gradient of the side's scalar slot minus coefficient 0 times the side's
// vector value on a volume.  Output 7 is 1 when coefficient 2 is present.
void testGroupLaw(const interfaces::SnapshotPointFrame& frame, const interfaces::SnapshotLawInputs& inputs,
                  std::span<Real> outputs)
{
    outputs[7] = !inputs.present.empty() && inputs.present[2] != 0u ? 1.0 : 0.0;
    if (frame.kind == SnapshotFrameKind::TwoSidedTrace) {
        const auto& trace = *frame.two_sided_trace;
        for (std::size_t k = 0; k < 3; ++k) {
            outputs[k] = trace.slots[0].gradient[0][k] * inputs.coefficients[0];
        }
        outputs[3] = (inputs.coefficients[1] * trace.jumps[0].squared_norm) * trace.normal_length;
        return;
    }
    const auto& volume = *frame.volume;
    const std::size_t vector_slot = volume.side == Side::Negative ? 0u : 2u;
    const std::size_t scalar_slot = vector_slot + 1u;
    for (std::size_t k = 0; k < 3; ++k) {
        outputs[4 + k] = volume.slots[scalar_slot].gradient[0][k] -
                         inputs.coefficients[0] * volume.slots[vector_slot].value[k];
    }
}

// Slots u- (vector, minus), p- (scalar, minus), u+ (vector, plus), p+ (scalar,
// plus); jump pairs (u-, u+) and (p-, p+).
interfaces::SnapshotSampleSpec groupSpec(const GroupEvaluators& e, std::vector<SampleMoment> moments)
{
    interfaces::SnapshotSampleSpec spec;
    spec.slots = {{.vector = &e.vectors[0], .side = Side::Negative},
                  {.scalar = &e.scalars[0], .side = Side::Negative},
                  {.vector = &e.vectors[1], .side = Side::Positive},
                  {.scalar = &e.scalars[1], .side = Side::Positive}};
    spec.volume_reads = {{0, SnapshotSlotData::Value}, {1, SnapshotSlotData::Value}, {1, SnapshotSlotData::Gradient},
                         {2, SnapshotSlotData::Value}, {3, SnapshotSlotData::Value}, {3, SnapshotSlotData::Gradient}};
    spec.trace_reads = {{0, SnapshotSlotData::Value},    {2, SnapshotSlotData::Value},
                        {0, SnapshotSlotData::Gradient}, {2, SnapshotSlotData::Gradient},
                        {1, SnapshotSlotData::Value},    {3, SnapshotSlotData::Value}};
    spec.jump_pairs = {{0, 2}, {1, 3}};
    spec.parent_measure = [](GlobalIndex) { return Real{4.0}; };
    spec.group_coefficients = {0.5, 3.0, 0.0};
    spec.group_coefficient_present = {1u, 1u, 0u};
    spec.law = &testGroupLaw;
    spec.law_output_count = 8;
    spec.moments = std::move(moments);
    spec.texts = {.missing_slot_data = "missing slot data",
                  .invalid_volume_rule = "invalid volume rule",
                  .classification_only_volume = "classification only",
                  .invalid_volume_point = "invalid volume point",
                  .nonfinite_volume_point = "nonfinite volume point",
                  .invalid_trace_rule = "invalid trace rule",
                  .invalid_normal_length = "invalid normal length",
                  .invalid_trace_point = "invalid trace point",
                  .nonfinite_trace_slot = "nonfinite trace slot",
                  .trace_projection = "trace projection"};
    return spec;
}

// Every moment kind on both group frames, the volume moments of each side.
std::vector<SampleMoment> everyGroupMoment()
{
    using interfaces::frameQuantity;
    using interfaces::jumpPart;
    using interfaces::lawOutput;
    using interfaces::slotGradient;
    using interfaces::slotValue;
    using Q = interfaces::SnapshotFrameQuantity;
    const auto trace = [](interfaces::SampleQuantity q, SampleMomentKind kind) {
        return SampleMoment{.frame = SnapshotFrameKind::TwoSidedTrace, .quantity = q, .kind = kind};
    };
    std::vector<SampleMoment> moments{
        trace(frameQuantity(Q::Normal), SampleMomentKind::Integral),
        trace(jumpPart(0, SnapshotJumpPart::SquaredNorm), SampleMomentKind::Integral),
        trace(jumpPart(0, SnapshotJumpPart::NormalPartSquared), SampleMomentKind::Integral),
        trace(jumpPart(0, SnapshotJumpPart::TangentialRemainder), SampleMomentKind::Integral),
        trace(slotValue(0, 3), SampleMomentKind::NormalComponent),
        trace(slotValue(2, 3), SampleMomentKind::NormalComponent),
        trace(lawOutput(0, 3), SampleMomentKind::Integral),
        trace(lawOutput(0, 3), SampleMomentKind::SquaredNorm),
        trace(lawOutput(0, 3), SampleMomentKind::NormalComponent),
        trace(jumpPart(1, SnapshotJumpPart::Jump, 1), SampleMomentKind::Integral),
        trace(jumpPart(1, SnapshotJumpPart::Jump, 1), SampleMomentKind::SquaredNorm),
        trace(lawOutput(3), SampleMomentKind::Integral),
        trace(frameQuantity(Q::NormalLength), SampleMomentKind::Integral),
        trace(slotValue(0, 3), SampleMomentKind::MaximumSquaredNorm),
    };
    for (const Side side : {Side::Negative, Side::Positive}) {
        const std::uint16_t vector_slot = side == Side::Negative ? 0u : 2u;
        const std::uint16_t scalar_slot = static_cast<std::uint16_t>(vector_slot + 1u);
        const auto volume = [side](interfaces::SampleQuantity q, SampleMomentKind kind) {
            return SampleMoment{.frame = SnapshotFrameKind::Volume, .quantity = q, .kind = kind, .side = side};
        };
        moments.push_back(volume(slotValue(vector_slot, 3), SampleMomentKind::Integral));
        moments.push_back(volume(slotValue(vector_slot, 3), SampleMomentKind::SquaredNorm));
        moments.push_back(volume(slotValue(vector_slot, 3), SampleMomentKind::MaximumSquaredNorm));
        moments.push_back(volume(slotValue(scalar_slot, 1), SampleMomentKind::Integral));
        moments.push_back(volume(slotValue(scalar_slot, 1), SampleMomentKind::SquaredNorm));
        moments.push_back(volume(slotGradient(scalar_slot), SampleMomentKind::Integral));
        moments.push_back(volume(lawOutput(4, 3), SampleMomentKind::Integral));
        moments.push_back(volume(lawOutput(4, 3), SampleMomentKind::SquaredNorm));
        moments.push_back(volume(lawOutput(7), SampleMomentKind::Integral));
    }
    return moments;
}

// Today's arithmetic, written out: a dot product summed from +0.0, a gradient
// mapped by the inverse Jacobian row by row from zero.
Real dotFromZero(const std::array<Real, 3>& a, const std::array<Real, 3>& b)
{
    Real value{0.0};
    for (std::size_t k = 0; k < 3; ++k) {
        value += a[k] * b[k];
    }
    return value;
}

std::array<Real, 3> mappedGradient(const svmp::FE::geometry::CutGeometryJacobian& inverse,
                                   const std::array<Real, 3>& gradient)
{
    std::array<Real, 3> value{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            value[row] += inverse[column][row] * gradient[column];
        }
    }
    return value;
}

// The hand sums of everyGroupMoment in rule order, as the inline loops of the
// two-sided evaluation accumulated them.
interfaces::SnapshotSampleAccumulators::Group handGroupSums(const interfaces::LevelSetGeometrySnapshot& snapshot,
                                                            const interfaces::SnapshotSampleSpec& spec)
{
    using Role = interfaces::LevelSetGeometryRuleRole;
    interfaces::SnapshotSampleAccumulators::Group group;
    std::size_t width = 0;
    for (const auto& moment : spec.moments) {
        width += interfaces::sampleMomentWidth(moment);
    }
    group.sums.assign(width, 0.0);
    // Offsets of the moments: 14 trace moments, then 9 per side.
    struct Volume {
        std::array<Real, 3> u{}, h{};
        Real p{0.0}, uu{0.0}, hh{0.0}, presence{0.0};
        std::array<Real, 3> dp{};
    };
    const Real c0 = spec.group_coefficients[0];
    const Real c1 = spec.group_coefficients[1];
    interfaces::forEachOwnedRetainedRule(snapshot, [&](const interfaces::LevelSetGeometryRuleRecord& record) {
        if (record.role == Role::NegativeVolume || record.role == Role::PositiveVolume) {
            const Side side = record.role == Role::NegativeVolume ? Side::Negative : Side::Positive;
            const std::size_t part = side == Side::Negative ? 0u : 1u;
            std::size_t offset = 3 + 1 + 1 + 1 + 1 + 1 + 3 + 1 + 1 + 1 + 1 + 1 + 1 + 1;
            if (side == Side::Positive) {
                offset += 3 + 1 + 1 + 1 + 1 + 3 + 3 + 1 + 1;
            }
            for (std::size_t i = 0; i < record.physical_rule.points.size(); ++i) {
                const auto& physical = record.physical_rule.points[i];
                const auto& xi = record.reference_rule.points[i].parent_coordinate;
                const Real w = physical.physical_weight;
                Volume v;
                v.u = vectorField(side, xi);
                v.p = scalarField(side, xi);
                v.dp = mappedGradient(physical.inverse_jacobian, scalarReferenceGradient(side));
                for (std::size_t k = 0; k < 3; ++k) {
                    v.h[k] = v.dp[k] - c0 * v.u[k];
                }
                ++group.point_counts[part];
                group.measures[part] += w;
                auto* sums = group.sums.data() + offset;
                for (std::size_t k = 0; k < 3; ++k) sums[k] += v.u[k] * w;
                const Real uu = dotFromZero(v.u, v.u);
                sums[3] += uu * w;
                sums[4] = std::max(sums[4], uu);
                sums[5] += v.p * w;
                sums[6] += v.p * v.p * w;
                for (std::size_t k = 0; k < 3; ++k) sums[7 + k] += v.dp[k] * w;
                for (std::size_t k = 0; k < 3; ++k) sums[10 + k] += v.h[k] * w;
                sums[13] += dotFromZero(v.h, v.h) * w;
                sums[14] += 0.0 * w;
            }
            return;
        }
        if (record.role != Role::Interface) {
            return;
        }
        const Real h_n = interfaces::interfaceNormalLength(4.0, record);
        for (std::size_t i = 0; i < record.physical_rule.points.size(); ++i) {
            const auto& physical = record.physical_rule.points[i];
            const auto& xi = record.reference_rule.points[i].parent_coordinate;
            const auto& n = physical.normal;
            const Real w = physical.physical_weight;
            const auto um = vectorField(Side::Negative, xi);
            const auto up = vectorField(Side::Positive, xi);
            const auto gm = vectorGradient(Side::Negative);
            std::array<Real, 3> jump{};
            for (std::size_t k = 0; k < 3; ++k) jump[k] = um[k] - up[k];
            const Real normal_jump = dotFromZero(jump, n);
            const Real jump_squared = dotFromZero(jump, jump);
            const Real normal_jump_squared = normal_jump * normal_jump;
            const Real tangential = std::max(0.0, jump_squared - normal_jump_squared);
            const Real pressure_jump = scalarField(Side::Negative, xi) - scalarField(Side::Positive, xi);
            std::array<Real, 3> t{};
            for (std::size_t k = 0; k < 3; ++k) t[k] = gm[0][k] * c0;
            ++group.point_counts[2];
            group.measures[2] += w;
            auto* sums = group.sums.data();
            for (std::size_t k = 0; k < 3; ++k) sums[k] += n[k] * w;
            sums[3] += jump_squared * w;
            sums[4] += normal_jump_squared * w;
            sums[5] += tangential * w;
            sums[6] += dotFromZero(um, n) * w;
            sums[7] += dotFromZero(up, n) * w;
            for (std::size_t k = 0; k < 3; ++k) sums[8 + k] += t[k] * w;
            sums[11] += dotFromZero(t, t) * w;
            sums[12] += dotFromZero(t, n) * w;
            sums[13] += pressure_jump * w;
            sums[14] += pressure_jump * pressure_jump * w;
            sums[15] += ((c1 * jump_squared) * h_n) * w;
            sums[16] += h_n * w;
            sums[17] = std::max(sums[17], dotFromZero(um, um));
        }
    });
    return group;
}

void expectSameGroup(const interfaces::SnapshotSampleAccumulators::Group& actual,
                     const interfaces::SnapshotSampleAccumulators::Group& expected)
{
    EXPECT_EQ(actual.point_counts, expected.point_counts);
    for (std::size_t part = 0; part < 3; ++part) {
        EXPECT_EQ(groupBits(actual.measures[part]), groupBits(expected.measures[part])) << part;
    }
    ASSERT_EQ(actual.sums.size(), expected.sums.size());
    for (std::size_t i = 0; i < actual.sums.size(); ++i) {
        EXPECT_EQ(groupBits(actual.sums[i]), groupBits(expected.sums[i]))
            << "accumulator " << i << ": " << actual.sums[i] << " vs " << expected.sums[i];
    }
}

// Each group moment is the inline sum of today's two-sided evaluation, bit for
// bit, in rule order, on a tensor-product cell and on a simplex.
TEST(SnapshotGroupFrames, VolumeAndTraceMomentsAreTheInlineSumsOnBothCellKinds)
{
    const auto evaluators = groupEvaluators();
    const quad_cut::SingleQuadBoundaryMesh quad;
    const quad_cut::SingleQuadBoundaryMesh triangle(
        7, 0, 1, 0, true, svmp::FE::ElementType::Triangle3,
        std::vector<std::array<Real, 3>>{{{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}},
        /*expose_opposite_face=*/true);
    const std::vector<std::shared_ptr<const interfaces::LevelSetGeometrySnapshot>> snapshots{
        quad_cut::verticalCutSnapshot(quad, 3, 7),
        quad_cut::triangleCutSnapshot(triangle, 3, 7, {{-0.4, 0.6, 0.3}})};
    for (const auto& snapshot : snapshots) {
        const auto spec = groupSpec(evaluators, everyGroupMoment());
        const auto samples = interfaces::sampleSnapshot(*snapshot, spec);
        ASSERT_TRUE(samples.group.has_value());
        EXPECT_TRUE(samples.markers.empty());
        EXPECT_GT(samples.group->point_counts[0], 0u);
        EXPECT_GT(samples.group->point_counts[1], 0u);
        EXPECT_GT(samples.group->point_counts[2], 0u);
        expectSameGroup(*samples.group, handGroupSums(*snapshot, spec));
        // The law read coefficient 2 as absent at every volume point: the
        // last accumulator of each side (offsets 18 and 33, 15 wide).
        ASSERT_EQ(samples.group->sums.size(), 48u);
        EXPECT_EQ(groupBits(samples.group->sums[18 + 14]), groupBits(0.0));
        EXPECT_EQ(groupBits(samples.group->sums[33 + 14]), groupBits(0.0));
        // With coefficient 2 present the law's indicator integrates to each side's measure.
        auto present = spec;
        present.group_coefficient_present = {1u, 1u, 1u};
        const auto with_presence = interfaces::sampleSnapshot(*snapshot, present);
        EXPECT_EQ(groupBits(with_presence.group->sums[18 + 14]), groupBits(with_presence.group->measures[0]));
        EXPECT_EQ(groupBits(with_presence.group->sums[33 + 14]), groupBits(with_presence.group->measures[1]));
        // The boundary means are not the group's: finalisation leaves it out.
        EXPECT_TRUE(interfaces::finalizeSnapshotSamples(samples).markers.empty());
    }
}

// A side without points (its volume pruned below the retention fraction): a
// zero count, a zero measure, every sum +0.0 and the maximum +0.0 as well
// (its accumulator starts at +0.0).
TEST(SnapshotGroupFrames, ASideWithoutPointsHasZeroSumsAndAZeroMaximum)
{
    const auto evaluators = groupEvaluators();
    const Real delta = std::ldexp(Real{1.0}, -29);
    const quad_cut::SingleQuadBoundaryMesh mesh(
        7, 0, 1, 0, true, svmp::FE::ElementType::Triangle3,
        std::vector<std::array<Real, 3>>{{{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}},
        /*expose_opposite_face=*/true);
    interfaces::LevelSetGeometrySnapshotPolicy policy;
    policy.minimum_retained_volume_fraction =
        svmp::FE::assembly::CutIntegrationContext::minGeneratedCutVolumeFraction();
    const auto snapshot = quad_cut::triangleCutSnapshot(mesh, 3, 7, {{-delta, -delta, 1.0 - delta}}, policy);
    const auto samples = interfaces::sampleSnapshot(*snapshot, groupSpec(evaluators, everyGroupMoment()));
    ASSERT_TRUE(samples.group.has_value());
    EXPECT_EQ(samples.group->point_counts[0], 0u);
    EXPECT_GT(samples.group->point_counts[1], 0u);
    EXPECT_EQ(groupBits(samples.group->measures[0]), groupBits(0.0));
    ASSERT_EQ(samples.group->sums.size(), 48u);
    for (std::size_t i = 18; i < 33; ++i) {
        EXPECT_EQ(groupBits(samples.group->sums[i]), groupBits(0.0)) << i;
    }
    // The other side's maximum is its largest squared value.
    EXPECT_GT(samples.group->sums[33 + 4], 0.0);
}

// A spec of boundary frames only samples no group: the contact frames keep
// their accumulators exactly.
TEST(SnapshotGroupFrames, WithoutSlotsNoGroupIsSampled)
{
    const quad_cut::SingleQuadBoundaryMesh mesh;
    const auto snapshot = quad_cut::verticalCutSnapshot(mesh, 3, 7);
    interfaces::SnapshotSampleSpec spec;
    const auto samples = interfaces::sampleSnapshot(*snapshot, spec);
    EXPECT_FALSE(samples.group.has_value());
}

// Each frame's checks refuse with the spec's text; a spec that asks for a
// quantity its frame cannot give is a defect.
TEST(SnapshotGroupFrames, FramesRefuseWithTheirTextsAndSpecsTheirDefects)
{
    const quad_cut::SingleQuadBoundaryMesh mesh;
    const auto snapshot = quad_cut::verticalCutSnapshot(mesh, 3, 7);
    const auto refusal = [&](const interfaces::SnapshotSampleSpec& spec) -> std::string {
        try {
            (void)interfaces::sampleSnapshot(*snapshot, spec);
        } catch (const std::invalid_argument& error) {
            return error.what();
        }
        return "accepted";
    };
    auto evaluators = groupEvaluators();
    EXPECT_EQ(refusal(groupSpec(evaluators, everyGroupMoment())), "accepted");
    // A non-finite gradient read on the volume only, then a non-finite value
    // read on the trace.
    auto broken_gradient = groupEvaluators();
    broken_gradient.scalars[0].reference_gradient = [](GlobalIndex, const std::array<Real, 3>&,
                                                       const svmp::FE::geometry::CutQuadratureProvenance&) {
        return std::array<Real, 3>{std::numeric_limits<Real>::infinity(), 0.0, 0.0};
    };
    EXPECT_EQ(refusal(groupSpec(broken_gradient, everyGroupMoment())), "nonfinite volume point");
    auto broken = groupEvaluators();
    broken.scalars[0].value = [](GlobalIndex, const std::array<Real, 3>&,
                                 const svmp::FE::geometry::CutQuadratureProvenance&) {
        return std::numeric_limits<Real>::quiet_NaN();
    };
    auto trace_only = groupSpec(broken, everyGroupMoment());
    trace_only.volume_reads = {{0, SnapshotSlotData::Value}, {2, SnapshotSlotData::Value}};
    trace_only.moments.resize(14);
    EXPECT_EQ(refusal(trace_only), "nonfinite trace slot");
    // A non-positive parent measure.
    auto measure = groupSpec(evaluators, everyGroupMoment());
    measure.parent_measure = [](GlobalIndex) { return Real{0.0}; };
    EXPECT_EQ(refusal(measure), "invalid normal length");
    // A read of data the evaluator does not give.
    auto missing = groupEvaluators();
    missing.scalars[1].reference_gradient = nullptr;
    EXPECT_EQ(refusal(groupSpec(missing, everyGroupMoment())), "missing slot data");
    // Defects: a volume moment of a slot of the other side; a normal component
    // off the trace; a jump of a pair of two minus slots; a group moment
    // without slots; a law output past the count.
    const auto defect = [&](interfaces::SnapshotSampleSpec spec) {
        EXPECT_NE(refusal(spec).find("snapshot sample specification"), std::string::npos);
    };
    auto other_side = groupSpec(evaluators, {SampleMoment{.frame = SnapshotFrameKind::Volume,
                                                          .quantity = interfaces::slotValue(2, 3),
                                                          .side = Side::Negative}});
    defect(other_side);
    defect(groupSpec(evaluators, {SampleMoment{.frame = SnapshotFrameKind::Volume,
                                               .quantity = interfaces::slotValue(0, 3),
                                               .kind = SampleMomentKind::NormalComponent}}));
    auto pairs = groupSpec(evaluators, {});
    pairs.jump_pairs = {{0, 1}};
    defect(pairs);
    interfaces::SnapshotSampleSpec no_slots;
    no_slots.moments = {SampleMoment{.frame = SnapshotFrameKind::TwoSidedTrace,
                                     .quantity = interfaces::frameQuantity(interfaces::SnapshotFrameQuantity::Point)}};
    defect(no_slots);
    defect(groupSpec(evaluators, {SampleMoment{.frame = SnapshotFrameKind::TwoSidedTrace,
                                               .quantity = interfaces::lawOutput(6, 3)}}));
}

} // namespace
