/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include <mpi.h>

#include "Assembly/CutIntegrationContext.h"
#include "Assembly/FunctionalAssembler.h"
#include "Assembly/MeshAccess.h"
#include "Dofs/EntityDofMap.h"
#include "Forms/BoundaryFunctional.h"
#include "Forms/FormExpr.h"
#include "Forms/IntegrationDomain.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#include "Mesh/Core/InterfaceMesh.h"
#include "Mesh/Core/MeshBase.h"
#endif
#include "PostProcessing/ScalarHistory.h"
#include "Spaces/H1Space.h"
#include "Systems/BoundaryReductionService.h"
#include "Systems/FESystem.h"
#include "Systems/FunctionalFormEvaluator.h"
#include "Systems/FunctionalForms.h"
#include "Systems/OperatorStageMetadata.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemState.h"
#include "Tests/Unit/Systems/FunctionalFormEvaluatorFixtures.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace forms = svmp::FE::forms;
namespace systems = svmp::FE::systems;
namespace fixture = svmp::FE::systems::functional_form_test;
using svmp::FE::GlobalIndex;
using svmp::FE::Real;
using forms::FormExpr;

constexpr GlobalIndex kCellCount = 16;
constexpr Real kExtent = 4.0;

/// A rotated elliptic cap on the wall (phi < 0 inside): a curved interface,
/// two contact points and a wetted wall between them.
[[nodiscard]] Real sessileCap(Real x, Real y)
{
    const Real angle = 0.35;
    const Real c = std::cos(angle);
    const Real s = std::sin(angle);
    const Real dx = x - Real{2.1};
    const Real dy = y - Real{0.2};
    const Real a = c * dx + s * dy;
    const Real b = -s * dx + c * dy;
    return a * a / (Real{0.85} * Real{0.85}) + b * b / (Real{0.55} * Real{0.55}) - Real{1.0};
}

[[nodiscard]] Real field(Real x, Real y)
{
    return Real{0.3} + Real{0.7} * x - Real{0.2} * y + Real{0.15} * x * y;
}

[[nodiscard]] std::vector<std::uint64_t> allGatherUnsignedValues(std::span<const std::uint64_t> local)
{
    const int local_count = static_cast<int>(local.size());
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    std::vector<int> counts(static_cast<std::size_t>(size), 0);
    MPI_Allgather(&local_count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    std::vector<int> displacements(static_cast<std::size_t>(size), 0);
    int global_count = 0;
    for (int peer = 0; peer < size; ++peer) {
        displacements[static_cast<std::size_t>(peer)] = global_count;
        global_count += counts[static_cast<std::size_t>(peer)];
    }
    std::vector<std::uint64_t> gathered(static_cast<std::size_t>(global_count));
    MPI_Allgatherv(local.empty() ? nullptr : local.data(),
                   local_count,
                   MPI_UINT64_T,
                   gathered.empty() ? nullptr : gathered.data(),
                   counts.data(),
                   displacements.data(),
                   MPI_UINT64_T,
                   MPI_COMM_WORLD);
    return gathered;
}

[[nodiscard]] svmp::FE::interfaces::LevelSetGeometryOwnershipCollective worldCollective(int rank, int size)
{
    svmp::FE::interfaces::LevelSetGeometryOwnershipCollective collective;
    collective.rank = rank;
    collective.size = size;
    collective.all_gather_owned_rule_identity_values = allGatherUnsignedValues;
    collective.all_gather_revision_values = allGatherUnsignedValues;
    return collective;
}

/// The strip, its field and its snapshot, as seen by one rank of @p size.
struct CapView {
    fixture::QuadStripMeshAccess mesh;
    svmp::FE::dofs::DofMap dof_map;
    svmp::FE::spaces::H1Space space{svmp::FE::ElementType::Quad4, 1};
    std::vector<Real> u_values;
    std::shared_ptr<svmp::FE::assembly::CutIntegrationContext> cut_context;
    svmp::FE::assembly::FunctionalAssembler assembler{};

    CapView(int rank, int size, svmp::FE::interfaces::LevelSetGeometryOwnershipCollective collective)
        : mesh(rank, size, kCellCount, kExtent)
        , dof_map(fixture::quadStripDofMap(mesh))
        , u_values(fixture::nodalValues(mesh, field))
        , cut_context(fixture::quadStripCutContext(mesh, sessileCap, std::move(collective)))
    {
        fixture::configureQuadStripAssembler(assembler, mesh, dof_map, space, u_values);
    }

    [[nodiscard]] FormExpr u() const { return FormExpr::discreteField(fixture::kField, space, "u"); }
};

using fixture::Measure;

/// One signed integral of a form, for the long-double reference.
struct Term {
    Real sign;
    Measure measure;
    int marker;
    svmp::FE::geometry::CutIntegrationSide side;
    FormExpr integrand;
};

[[nodiscard]] FormExpr integral(const Term& term)
{
    return fixture::integralOver(term.measure, term.marker, term.side, term.integrand);
}

[[nodiscard]] FormExpr form(const std::vector<Term>& terms)
{
    FormExpr sum{};
    for (const auto& term : terms) {
        const auto measured = integral(term);
        if (!sum.isValid()) {
            sum = term.sign < Real{0.0} ? -measured : measured;
        } else {
            sum = term.sign < Real{0.0} ? sum - measured : sum + measured;
        }
    }
    return sum;
}

/// The sum of the form's terms on the one-rank view, in long double, rounded
/// once to double.
[[nodiscard]] Real longDoubleReference(CapView& view, const std::vector<Term>& terms)
{
    long double sum = 0.0L;
    for (const auto& term : terms) {
        const auto points = fixture::recordQuadraturePoints(view.assembler, view.cut_context.get(), term.measure,
                                                            term.marker, term.side, term.integrand);
        EXPECT_TRUE(view.assembler.getLastResult().success) << view.assembler.getLastResult().error_message;
        EXPECT_FALSE(points.empty());
        for (const auto& point : points) {
            sum += static_cast<long double>(term.sign) * static_cast<long double>(point.value * point.weight);
        }
    }
    return static_cast<Real>(sum);
}

[[nodiscard]] Real ulp(Real value)
{
    const Real magnitude = std::abs(value);
    return std::nextafter(magnitude, std::numeric_limits<Real>::infinity()) - magnitude;
}

/// The strip as a set-up system on @p comm: cell c owned by rank c % size,
/// DOFs numbered by global vertex ids (the same at any rank count), and
/// u = 1 + 2x + 3y + x y at the vertices.
struct StripSystem {
    std::shared_ptr<fixture::QuadStripMeshAccess> mesh{};
    std::unique_ptr<systems::FESystem> system{};
    svmp::FE::FieldId u{svmp::FE::INVALID_FIELD_ID};
    std::vector<Real> u_values{};
};

/// The strip system on @p comm; @p declare states functionals of the field u before setup.
[[nodiscard]] StripSystem stripSystem(MPI_Comm comm,
                                      int fitted_marker = -1,
                                      const std::function<void(systems::FESystem&, const FormExpr& u)>& declare = {})
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    StripSystem out;
    out.mesh = std::make_shared<fixture::QuadStripMeshAccess>(
        rank, size, kCellCount, kExtent, [](Real x) { return Real{0.15} * std::sin(Real{1.3} * x); });
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Quad4, 1);
    out.system = std::make_unique<systems::FESystem>(out.mesh);
    auto& sys = *out.system;
    out.u = sys.addField(systems::FieldSpec{.name = "u", .space = space, .components = 1});

    svmp::FE::dofs::MeshTopologyInfo topology;
    topology.n_cells = kCellCount;
    topology.n_vertices = out.mesh->numVertices();
    topology.dim = 2;
    using Offset = decltype(topology.cell2vertex_offsets)::value_type;
    using Vertex = decltype(topology.cell2vertex_data)::value_type;
    using Gid = decltype(topology.vertex_gids)::value_type;
    for (GlobalIndex cell = 0; cell < kCellCount; ++cell) {
        std::vector<GlobalIndex> nodes;
        out.mesh->getCellNodes(cell, nodes);
        topology.cell2vertex_offsets.push_back(static_cast<Offset>(topology.cell2vertex_data.size()));
        for (const auto node : nodes) {
            topology.cell2vertex_data.push_back(static_cast<Vertex>(node));
        }
        topology.cell_gids.push_back(static_cast<Gid>(out.mesh->getCellGlobalId(cell)));
        topology.cell_owner_ranks.push_back(out.mesh->getCellOwnerRank(cell));
    }
    topology.cell2vertex_offsets.push_back(static_cast<Offset>(topology.cell2vertex_data.size()));
    for (GlobalIndex vertex = 0; vertex < out.mesh->numVertices(); ++vertex) {
        topology.vertex_gids.push_back(static_cast<Gid>(vertex));
    }
    systems::SetupOptions options;
    options.dof_options.global_numbering = svmp::FE::dofs::GlobalNumberingMode::GlobalIds;
    options.dof_options.ownership = svmp::FE::dofs::OwnershipStrategy::VertexGID;
    options.dof_options.my_rank = rank;
    options.dof_options.world_size = size;
    options.dof_options.mpi_comm = comm;
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    if (fitted_marker >= 0) {
        svmp::MeshBase base;
        std::vector<svmp::real_t> coordinates;
        for (GlobalIndex v = 0; v < out.mesh->numVertices(); ++v) {
            const auto p = out.mesh->getNodeCoordinates(v);
            coordinates.insert(coordinates.end(), {p[0], p[1]});
        }
        svmp::CellShape quad{};
        quad.family = svmp::CellFamily::Quad;
        quad.num_corners = 4;
        quad.order = 1;
        base.build_from_arrays(2, coordinates,
            std::vector<svmp::offset_t>(topology.cell2vertex_offsets.begin(), topology.cell2vertex_offsets.end()),
            std::vector<svmp::index_t>(topology.cell2vertex_data.begin(), topology.cell2vertex_data.end()),
            std::vector<svmp::CellShape>(kCellCount, quad));
        base.finalize();
        for (svmp::index_t face = 0; face < static_cast<svmp::index_t>(base.n_faces()); ++face) {
            const auto vertices = base.face_vertices(face);
            const auto p = out.mesh->getNodeCoordinates(vertices[0]);
            const auto q = out.mesh->getNodeCoordinates(vertices[1]);
            if (p[0] == q[0] && p[0] > 0. && p[0] < kExtent) {
                base.add_to_set(svmp::EntityKind::Face, "interior", face);
            }
        }
        sys.setInterfaceMesh(fitted_marker, std::make_shared<svmp::InterfaceMesh>(
            svmp::InterfaceMesh::build_from_face_set(base, "interior")));
    }
#else
    (void)fitted_marker;
#endif
    if (declare) {
        declare(sys, FormExpr::discreteField(out.u, *space, "u"));
    }
    systems::SetupInputs inputs;
    inputs.topology_override = topology;
    sys.setup(options, inputs);

    out.u_values.assign(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), Real{0.0});
    const auto* vertex_dofs = sys.fieldDofHandler(out.u).getEntityDofMap();
    EXPECT_NE(vertex_dofs, nullptr);
    for (GlobalIndex vertex = 0; vertex < out.mesh->numVertices(); ++vertex) {
        const auto p = out.mesh->getNodeCoordinates(vertex);
        for (const auto dof : vertex_dofs->getVertexDofs(vertex)) {
            out.u_values[static_cast<std::size_t>(sys.fieldDofOffset(out.u) + dof)] =
                Real{1.0} + Real{2.0} * p[0] + Real{3.0} * p[1] + p[0] * p[1];
        }
    }
    return out;
}


} // namespace

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
TEST(FunctionalFormEvaluatorMPI, ASharedFittedInterfaceContributesOncePerPhysicalFace)
{
    constexpr int marker = fixture::kInterfaceMarker;
    auto strip = stripSystem(MPI_COMM_WORLD, marker);
    const auto u = FormExpr::discreteField(strip.u, *strip.system->fieldRecord(strip.u).space, "u");
    const std::array<FormExpr, 2> quantities{FormExpr::constant(1.).dI(marker),
                                             (2. * u.plus() - u.minus()).dI(marker)};
    systems::SystemStateView state;
    state.u = strip.u_values;
    const auto values = systems::evaluateFunctionalForms(*strip.system, quantities, state,
                                                         systems::CollectiveCommunicator(MPI_COMM_WORLD));
    std::array<Real, 2> expected{};
    for (GlobalIndex i = 1; i < kCellCount; ++i) {
        const auto p = strip.mesh->getNodeCoordinates(i);
        const Real length = 1. - p[1];
        expected[0] += length;
        // u=1+2x+(3+x)y is affine along each vertical facet.
        expected[1] += length * (1. + 2.*p[0] + (3.+p[0])*(1.+p[1])/2.);
    }
    ASSERT_EQ(values.size(), expected.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        EXPECT_NEAR(values[i].value, expected[i], 1e-12);
        EXPECT_NEAR(values[i].absolute_mass, expected[i], 1e-12);
    }

    // A marker can also carry a generated interface. Its independent contribution
    // is integrated once, as for the assembled interface operator.
    constexpr Real x = 1.13;
    const auto context = fixture::quadStripCutContext(*strip.mesh, [](Real xx, Real) { return xx - x; },
        worldCollective(strip.mesh->parallelRank(), strip.mesh->parallelSize()));
    const auto combined = systems::evaluateFunctionalForms(*strip.system, quantities, state,
        systems::CollectiveCommunicator(MPI_COMM_WORLD), context.get());
    // The wall is piecewise linear on each cell. Interpolate the bottom ordinate at x.
    const auto cell = static_cast<GlobalIndex>(x * kCellCount / kExtent);
    const auto left = strip.mesh->getNodeCoordinates(cell);
    const auto right = strip.mesh->getNodeCoordinates(cell + 1);
    const Real bottom = left[1] + (x-left[0]) / (right[0]-left[0]) * (right[1]-left[1]);
    const Real length = 1. - bottom;
    EXPECT_NEAR(combined[0].value, expected[0] + length, 1e-12);
    // The nodal Q1 data on the distorted strip interpolates xy on the top and bottom edges.
    const Real fraction = (x-left[0]) / (right[0]-left[0]);
    const auto field = [](Real px, Real py) { return 1. + 2.*px + (3.+px)*py; };
    const Real lower_u = (1.-fraction)*field(left[0], left[1]) + fraction*field(right[0], right[1]);
    const Real upper_u = field(x, 1.);
    EXPECT_NEAR(combined[1].value, expected[1] + length * (lower_u + upper_u) / 2., 1e-12);

}

#endif

TEST(FunctionalFormEvaluatorMPI, FunctionalNormAndBatchUseTheMeshCommunicator)
{
    namespace fe = svmp::FE;
    int world_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm group;
    MPI_Comm_split(MPI_COMM_WORLD, world_rank % 2, world_rank, &group);
    for (auto comm : {MPI_COMM_WORLD, group}) {
        int rank = 0, size = 1;
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &size);
        const Real left = Real(rank * (rank + 1)) / Real(size * (size + 1));
        const Real right = Real((rank + 1) * (rank + 2)) / Real(size * (size + 1));
        auto base = std::make_shared<svmp::MeshBase>();
        svmp::CellShape shape{};
        shape.family = svmp::CellFamily::Quad;
        shape.num_corners = 4;
        shape.order = 1;
        base->build_from_arrays(2, {left, 0., right, 0., right, 1., left, 1.},
                                {0, 4}, {0, 1, 2, 3}, {shape});
        base->finalize();
        auto mesh = svmp::create_mesh(base, svmp::MeshComm(comm));
        fe::assembly::MeshAccess access(*mesh);
        fe::dofs::DofMap map(1, 4, 4);
        map.setCellDofs(0, std::array<GlobalIndex, 4>{0, 1, 2, 3});
        map.finalize();
        fe::spaces::H1Space space(fe::ElementType::Quad4, 1);
        const Real value = comm == group ? 2. + world_rank % 2 : 1.;
        const std::array<Real, 4> ones{value, value, value, value};
        fe::assembly::FunctionalAssembler assembler;
        assembler.setMesh(access);
        assembler.setSpace(space);
        assembler.setDofMap(map);
        assembler.setSolution(ones);
        EXPECT_NEAR(assembler.computeL2Norm(), value, 2e-14);
        EXPECT_NEAR(assembler.computeL2Error([](Real, Real, Real) { return 0.; }), value, 2e-14);
        fe::assembly::L2NormKernel norm;
        fe::assembly::VolumeKernel volume;
        std::array<fe::assembly::FunctionalKernel*, 2> kernels{&norm, &volume};
        const auto values = assembler.assembleMultiple(kernels);
        EXPECT_NEAR(values[0], value, 2e-14);
        EXPECT_NEAR(values[1], 1., 2e-14);
        const auto raw = assembler.assembleScalarDetailed(norm, fe::assembly::FunctionalReduction::LocalRaw);
        EXPECT_NEAR(raw.value, (right - left) * value * value, 2e-14);
        EXPECT_NEAR(assembler.assembleScalarDetailed(norm).value, value, 2e-14);
        // On multi-rank meshes only the last rank selects a cell.
        std::vector<GlobalIndex> selected;
        if (rank + 1 == size) selected.push_back(0);
        EXPECT_NEAR(assembler.assembleScalarOverCells(norm, selected),
                    value * std::sqrt(2. / (size + 1)), 2e-14);
        const std::array<Real, 4> linear{left, right, right, left};
        assembler.setSolution(linear);
        EXPECT_NEAR(assembler.computeH1Seminorm(), 1., 2e-14);
        EXPECT_NEAR(assembler.computeH1Error([](Real, Real, Real) {
            return std::array<Real, 3>{0., 0., 0.};
        }), 1., 2e-14);
        if (size > 1) {
            // One rank passing an empty batch must not strand its peers.
            const auto n = rank == 0 ? 0u : kernels.size();
            EXPECT_THROW((void)assembler.assembleMultiple(std::span(kernels).first(n)), fe::FEException);
            class FailureOnRank final : public fe::assembly::VolumeKernel {
            public:
                explicit FailureOnRank(bool fail) : fail_(fail) {}
                Real evaluateCell(const fe::assembly::AssemblyContext&, fe::LocalIndex) override {
                    if (fail_) throw std::runtime_error("injected rank-local functional failure");
                    return 1.;
                }
            private:
                bool fail_;
            };
            FailureOnRank failing(rank == 0);
            EXPECT_THROW((void)assembler.assembleScalar(failing), std::exception);
            EXPECT_NEAR(assembler.computeVolume(), 1., 2e-14);
        }

    }
    MPI_Comm_free(&group);
}

TEST(FunctionalFormEvaluatorMPI, FittedAndCutIntegralsFinalizeExactlyOnceAfterReduction)
{
    namespace fe = svmp::FE;
    namespace assembly = fe::assembly;
    class Moment final : public assembly::FunctionalKernel {
    public:
        assembly::RequiredData getRequiredData() const noexcept override {
            return assembly::RequiredData::IntegrationWeights;
        }
        bool hasBoundaryFace() const noexcept override { return true; }
        Real evaluateCell(const assembly::AssemblyContext&, fe::LocalIndex) override { return 1.; }
        Real evaluateBoundaryFace(const assembly::AssemblyContext&, fe::LocalIndex, int) override { return 1.; }
        Real postProcess(Real raw) const noexcept override {
            ++calls;
            return 7. + raw * raw;
        }
        mutable int calls = 0;
    };
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CapView distributed(rank, size, worldCollective(rank, size));
    distributed.assembler.setCommunicator(MPI_COMM_WORLD);
    CapView serial(0, 1, {});
    const auto negative = fe::geometry::CutIntegrationSide::Negative;
    for (int domain = 0; domain < 4; ++domain) {
        SCOPED_TRACE(domain);
        Moment moment;
        const auto integrate = [&](CapView& view, assembly::FunctionalReduction mode) {
            switch (domain) {
            case 0: return view.assembler.assembleBoundaryScalar(moment, fixture::kWallMarker, mode);
            case 1: return view.assembler.assembleCutVolumeScalar(moment, *view.cut_context,
                                                                 fixture::kInterfaceMarker, negative, mode);
            case 2: return view.assembler.assembleGeneratedInterfaceScalar(moment, *view.cut_context,
                                                                            fixture::kInterfaceMarker, mode);
            default: return view.assembler.assembleCutInterfaceScalar(moment, *view.cut_context,
                                                                     fixture::kWettedWallMarker, mode);
            }
        };
        const Real expected = integrate(serial, assembly::FunctionalReduction::LocalRaw);
        EXPECT_GT(expected, 0.);
        Real raw = integrate(distributed, assembly::FunctionalReduction::LocalRaw);
        MPI_Allreduce(MPI_IN_PLACE, &raw, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        EXPECT_NEAR(raw, expected, 1e-12);
        EXPECT_EQ(moment.calls, 0);
        EXPECT_NEAR(integrate(distributed, assembly::FunctionalReduction::Global), 7. + expected * expected, 1e-11);
        EXPECT_EQ(moment.calls, 1);
        EXPECT_NEAR(distributed.assembler.getLastResult().value, 7. + expected * expected, 1e-11);
    }
}

TEST(FunctionalFormEvaluatorMPI, ValuesAreTheSameAtEveryRankCount)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // The partitioned view (cell c on rank c % size) and, on every rank, the
    // one-rank view of the same strip.
    CapView parallel(rank, size, worldCollective(rank, size));
    CapView serial(0, 1, {});
    auto options = parallel.assembler.getOptions();
    options.num_threads = 4;
    options.deterministic = true;
    parallel.assembler.setOptions(options);

    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    const auto positive = svmp::FE::geometry::CutIntegrationSide::Positive;
    const auto x = FormExpr::coordinate().component(0);
    const auto y = FormExpr::coordinate().component(1);
    const auto build = [&](const CapView& view) {
        const auto u = view.u();
        return std::vector<std::vector<Term>>{
            {{1.0, Measure::Cell, -1, negative, Real{0.5} * u * u}},
            {{1.0, Measure::CutVolume, fixture::kInterfaceMarker, negative, Real{9.81} * y}},
            {{1.0, Measure::CutVolume, fixture::kInterfaceMarker, positive, inner(grad(u), grad(u))}},
            {{1.0, Measure::Interface, fixture::kInterfaceMarker, negative, FormExpr::constant(0.072)}},
            {{1.0, Measure::Interface, fixture::kContactMarker, negative, u * x}},
            {{1.0, Measure::Interface, fixture::kWettedWallMarker, negative, u - FormExpr::constant(0.5)}},
            {{1.0, Measure::Cell, -1, negative, x - FormExpr::constant(2.0)},
             {-1.0, Measure::Interface, fixture::kInterfaceMarker, negative, u},
             {1.0, Measure::Boundary, fixture::kWallMarker, negative, u * y + x},
             {-1.0, Measure::CutVolume, fixture::kInterfaceMarker, negative, u}},
            // One integral whose integrand takes both signs, negated.
            {{-1.0, Measure::Cell, -1, negative, x - FormExpr::constant(2.0)}},
        };
    };
    const auto parallel_terms = build(parallel);
    const auto serial_terms = build(serial);
    std::vector<FormExpr> parallel_forms;
    std::vector<FormExpr> serial_forms;
    for (std::size_t i = 0; i < parallel_terms.size(); ++i) {
        parallel_forms.push_back(form(parallel_terms[i]));
        serial_forms.push_back(form(serial_terms[i]));
    }

    const auto distributed = systems::evaluateFunctionalForms(
        parallel.assembler, parallel_forms, parallel.cut_context.get(), systems::CollectiveCommunicator(MPI_COMM_WORLD));
    const auto one_rank = systems::evaluateFunctionalForms(
        serial.assembler, serial_forms, serial.cut_context.get(), systems::CollectiveCommunicator{});
    ASSERT_EQ(distributed.size(), serial_forms.size());
    ASSERT_EQ(one_rank.size(), serial_forms.size());

    for (std::size_t i = 0; i < serial_forms.size(); ++i) {
        SCOPED_TRACE("form " + std::to_string(i));
        // Bitwise: the same rounding of the same exact sum.
        EXPECT_EQ(std::bit_cast<std::uint64_t>(distributed[i].value), std::bit_cast<std::uint64_t>(one_rank[i].value))
            << distributed[i].value << " vs " << one_rank[i].value;
        EXPECT_EQ(std::bit_cast<std::uint64_t>(distributed[i].absolute_mass),
                  std::bit_cast<std::uint64_t>(one_rank[i].absolute_mass));
        EXPECT_GT(one_rank[i].absolute_mass, Real{0.0});

        const Real reference = longDoubleReference(serial, serial_terms[i]);
        EXPECT_LE(std::abs(one_rank[i].value - reference), ulp(reference))
            << one_rank[i].value << " vs long-double " << reference;
    }

    // Every rank holds the same values.
    for (std::size_t i = 0; i < distributed.size(); ++i) {
        double low = distributed[i].value;
        double high = distributed[i].value;
        MPI_Allreduce(MPI_IN_PLACE, &low, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &high, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        EXPECT_EQ(low, high);
    }

    // The point counts, the largest integrands and the sign census: those of
    // the one-rank points, bit for bit, at every rank count and on every rank.
    for (std::size_t i = 0; i < serial_forms.size(); ++i) {
        SCOPED_TRACE("form " + std::to_string(i));
        std::uint64_t points = 0;
        Real largest = -std::numeric_limits<Real>::infinity();
        systems::PointSignCounts signs;
        for (const auto& term : serial_terms[i]) {
            for (const auto& point : fixture::recordQuadraturePoints(serial.assembler, serial.cut_context.get(),
                                                                     term.measure, term.marker, term.side,
                                                                     term.integrand)) {
                ++points;
                largest = std::max(largest, term.sign * point.value);
                signs.above += term.sign * point.value > Real{0.0} ? 1u : 0u;
                signs.below += term.sign * point.value < Real{0.0} ? 1u : 0u;
            }
        }
        EXPECT_EQ(one_rank[i].point_count, points);
        EXPECT_EQ(distributed[i].point_count, points);
        const bool single = serial_terms[i].size() == 1u;
        ASSERT_EQ(one_rank[i].maximum.has_value(), single);
        ASSERT_EQ(distributed[i].maximum.has_value(), single);
        ASSERT_EQ(one_rank[i].sign_counts.has_value(), single);
        ASSERT_EQ(distributed[i].sign_counts.has_value(), single);
        std::uint64_t words[4] = {points, 0u, 0u, 0u};
        if (single) {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(*one_rank[i].maximum), std::bit_cast<std::uint64_t>(largest));
            EXPECT_EQ(std::bit_cast<std::uint64_t>(*distributed[i].maximum), std::bit_cast<std::uint64_t>(largest))
                << *distributed[i].maximum << " vs " << largest;
            words[1] = std::bit_cast<std::uint64_t>(*distributed[i].maximum);
            EXPECT_EQ(*one_rank[i].sign_counts, signs);
            EXPECT_EQ(*distributed[i].sign_counts, signs);
            words[2] = distributed[i].sign_counts->above;
            words[3] = distributed[i].sign_counts->below;
        }
        words[0] = distributed[i].point_count;
        std::uint64_t low[4] = {words[0], words[1], words[2], words[3]};
        std::uint64_t high[4] = {words[0], words[1], words[2], words[3]};
        MPI_Allreduce(MPI_IN_PLACE, low, 4, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, high, 4, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
        for (std::size_t k = 0; k < 4u; ++k) {
            EXPECT_EQ(low[k], high[k]);
        }
    }
    // The last form's integrand takes both signs.
    ASSERT_TRUE(one_rank.back().sign_counts.has_value());
    EXPECT_GT(one_rank.back().sign_counts->above, 0u);
    EXPECT_GT(one_rank.back().sign_counts->below, 0u);
    if (rank == 0) {
        RecordProperty("mpi_rank_count", size);
    }
}

TEST(FunctionalFormEvaluatorMPI, ANaNPointOnOneRankAndZerosOfBothSignsGiveTheSameMaximumAtEveryRankCount)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CapView parallel(rank, size, worldCollective(rank, size));
    CapView serial(0, 1, {});
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    const auto x = FormExpr::coordinate().component(0);
    const auto y = FormExpr::coordinate().component(1);

    // The point of the largest x + y, alone (in the last cell, on the rank
    // that owns it): halfway between the two largest values of x + y.
    auto sums = fixture::recordQuadraturePoints(serial.assembler, nullptr, Measure::Cell, -1, negative, x + y);
    ASSERT_GE(sums.size(), 2u);
    std::sort(sums.begin(), sums.end(), [](const auto& a, const auto& b) { return a.value < b.value; });
    ASSERT_LT(sums[sums.size() - 2].value, sums.back().value);
    const Real threshold = Real{0.5} * (sums[sums.size() - 2].value + sums.back().value);
    const auto nan = FormExpr::constant(std::numeric_limits<Real>::quiet_NaN());
    // -0 on the even cells and +0 on the odd ones, so at two ranks the local
    // largest value is -0 on rank 0 and +0 on rank 1.  The zeros are x
    // (positive at every point) times the kernel constants +0 and -0: the
    // code generator folds the sign of a literal zero.
    const Real width = kExtent / static_cast<Real>(kCellCount);
    const std::array<Real, 2> zeros{Real{0.0}, -Real{0.0}};
    parallel.assembler.setJITConstants(zeros);
    serial.assembler.setJITConstants(zeros);
    const auto plus_zero = x * FormExpr::parameterRef(0);
    const auto minus_zero = x * FormExpr::parameterRef(1);
    FormExpr parity = minus_zero;
    for (GlobalIndex cell = 1; cell < kCellCount; ++cell) {
        parity = conditional(gt(x, static_cast<Real>(cell) * width), cell % 2 == 1 ? plus_zero : minus_zero, parity);
    }
    const auto local_zeros = fixture::recordQuadraturePoints(parallel.assembler, nullptr, Measure::Cell, -1, negative,
                                                             parity);
    ASSERT_FALSE(local_zeros.empty());
    if (size == 2 || size == 4) {
        for (const auto& point : local_zeros) {
            EXPECT_EQ(point.value, Real{0.0});
            EXPECT_EQ(std::signbit(point.value), rank % 2 == 0);
        }
    }

    const auto build = [&](const CapView& view) {
        const auto at_one_point = conditional(gt(x + y, threshold), nan, view.u());
        return std::vector<FormExpr>{at_one_point.dx(), -(at_one_point.dx()), parity.dx(), -(parity.dx()),
                                     at_one_point.dx() + view.u().dx()};
    };
    const auto distributed = systems::evaluateFunctionalForms(
        parallel.assembler, build(parallel), parallel.cut_context.get(), systems::CollectiveCommunicator(MPI_COMM_WORLD));
    const auto one_rank = systems::evaluateFunctionalForms(
        serial.assembler, build(serial), serial.cut_context.get(), systems::CollectiveCommunicator{});
    ASSERT_EQ(distributed.size(), 5u);
    ASSERT_EQ(one_rank.size(), 5u);
    const auto cell_points = static_cast<std::uint64_t>(sums.size());
    for (std::size_t i = 0; i < distributed.size(); ++i) {
        SCOPED_TRACE("form " + std::to_string(i));
        EXPECT_EQ(distributed[i].point_count, one_rank[i].point_count);
        EXPECT_EQ(distributed[i].point_count, i == 4u ? 2u * cell_points : cell_points);
    }
    // A NaN at one point of one rank: the largest value and the value are NaN on every rank.
    for (std::size_t i : {0u, 1u}) {
        SCOPED_TRACE("form " + std::to_string(i));
        ASSERT_TRUE(distributed[i].maximum.has_value());
        EXPECT_TRUE(std::isnan(*distributed[i].maximum));
        EXPECT_TRUE(std::isnan(distributed[i].value));
        ASSERT_TRUE(one_rank[i].maximum.has_value());
        EXPECT_TRUE(std::isnan(*one_rank[i].maximum));
    }
    // Zeros of both signs: +0 on every rank.
    for (std::size_t i : {2u, 3u}) {
        SCOPED_TRACE("form " + std::to_string(i));
        ASSERT_TRUE(distributed[i].maximum.has_value());
        EXPECT_EQ(std::bit_cast<std::uint64_t>(*distributed[i].maximum), std::uint64_t{0});
        EXPECT_EQ(std::bit_cast<std::uint64_t>(*one_rank[i].maximum), std::uint64_t{0});
        EXPECT_EQ(std::bit_cast<std::uint64_t>(distributed[i].value), std::uint64_t{0});
    }
    EXPECT_FALSE(distributed[4].maximum.has_value());
    EXPECT_TRUE(std::isnan(distributed[4].value));
    // The sign census at every rank count: the NaN point and every zero in neither count, and no census for the
    // form of two integrals.
    for (std::size_t i = 0; i < distributed.size(); ++i) {
        SCOPED_TRACE("form " + std::to_string(i));
        EXPECT_EQ(distributed[i].sign_counts, one_rank[i].sign_counts);
    }
    const auto u_points = fixture::recordQuadraturePoints(serial.assembler, nullptr, Measure::Cell, -1, negative,
                                                          serial.u());
    const auto u_above = static_cast<std::uint64_t>(
        std::count_if(u_points.begin(), u_points.end(), [](const auto& p) { return p.value > Real{0.0}; }));
    ASSERT_EQ(u_above, cell_points);
    EXPECT_EQ(*distributed[0].sign_counts, (systems::PointSignCounts{.above = cell_points - 1u, .below = 0u}));
    EXPECT_EQ(*distributed[1].sign_counts, (systems::PointSignCounts{.above = 0u, .below = cell_points - 1u}));
    EXPECT_EQ(*distributed[2].sign_counts, systems::PointSignCounts{});
    EXPECT_EQ(*distributed[3].sign_counts, systems::PointSignCounts{});
    EXPECT_FALSE(distributed[4].sign_counts.has_value());
    // Every rank: a NaN maximum (forms 0 and 1) and +0 (forms 2 and 3).
    int local[4] = {std::isnan(*distributed[0].maximum) ? 1 : 0, std::isnan(*distributed[1].maximum) ? 1 : 0,
                    std::bit_cast<std::uint64_t>(*distributed[2].maximum) == 0u ? 1 : 0,
                    std::bit_cast<std::uint64_t>(*distributed[3].maximum) == 0u ? 1 : 0};
    MPI_Allreduce(MPI_IN_PLACE, local, 4, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    for (const int holds : local) {
        EXPECT_EQ(holds, 1);
    }
}

TEST(FunctionalFormEvaluatorMPI, AMarkerNoRankKnowsIsRejectedOnEveryRank)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CapView parallel(rank, size, worldCollective(rank, size));

    const std::vector<FormExpr> forms{FormExpr::constant(1.0).dI(999)};
    int rejected = 0;
    try {
        (void)systems::evaluateFunctionalForms(
            parallel.assembler, forms, parallel.cut_context.get(), systems::CollectiveCommunicator(MPI_COMM_WORLD));
    } catch (const svmp::FE::InvalidArgumentException& error) {
        rejected = std::string(error.what()).find("marker 999") != std::string::npos ? 1 : 0;
    }
    int everywhere = 0;
    MPI_Allreduce(&rejected, &everywhere, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    EXPECT_EQ(everywhere, 1);
}

// A coupled boundary input (FESystem::boundaryIntegral) is evaluated with
// FaceSummation::Exact: each face's total is computed as before and the
// totals are summed exactly, so the value is the same at any rank count, bit
// for bit, where the per-rank sum agrees only to round-off.
TEST(FunctionalFormEvaluatorMPI, ExactBoundaryFaceSumIsTheSameAtEveryRankCount)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    using Summation = systems::BoundaryReductionService::FaceSummation;

    auto distributed = stripSystem(MPI_COMM_WORLD);
    auto one_rank = stripSystem(MPI_COMM_SELF);
    const auto value = [&](StripSystem& strip, Summation summation) {
        auto& service = strip.system->boundaryReductionService(strip.u);
        if (!service.hasFunctional("flux")) {
            const auto u = FormExpr::discreteField(strip.u, *strip.system->fieldRecord(strip.u).space, "u");
            forms::BoundaryFunctional functional;
            functional.integrand = u * u + FormExpr::coordinate().component(0) * u;
            functional.boundary_marker = fixture::kWallMarker;
            functional.name = "flux";
            functional.reduction = forms::BoundaryFunctional::Reduction::Sum;
            service.addBoundaryFunctional(functional);
        }
        systems::SystemStateView state;
        state.u = strip.u_values;
        return service.evaluateFunctional("flux", state, summation);
    };

    const Real exact = value(distributed, Summation::Exact);
    const Real per_rank = value(distributed, Summation::PerRank);
    const Real one_rank_exact = value(one_rank, Summation::Exact);
    EXPECT_EQ(std::bit_cast<std::uint64_t>(exact), std::bit_cast<std::uint64_t>(one_rank_exact))
        << exact << " vs " << one_rank_exact;
    EXPECT_NEAR(per_rank, exact, Real{8.0} * std::numeric_limits<Real>::epsilon() * std::abs(exact));
    EXPECT_GT(std::abs(exact), Real{1.0});

    // Every rank holds the same value.
    double low = exact;
    double high = exact;
    MPI_Allreduce(MPI_IN_PLACE, &low, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &high, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    EXPECT_EQ(low, high);
}

namespace {

/// A level whose other clock words differ from its state time and from the
/// step the tests pass.
[[nodiscard]] systems::OperatorStageMeasurementMetadata issuedLevel()
{
    systems::OperatorStageMeasurementMetadata level;
    level.step_start_time = Real{1.25};
    level.state_time = Real{1.75};
    level.rate_time = Real{2.5};
    level.step_end_time = Real{3.0};
    level.dt = Real{1.75};
    return level;
}

} // namespace

TEST(FunctionalFormEvaluatorMPI, AtAnIssuedLevelTheValuesAreTheSameAtEveryRankCount)
{
    auto distributed = stripSystem(MPI_COMM_WORLD);
    auto one_rank = stripSystem(MPI_COMM_SELF);
    const auto level = issuedLevel();
    constexpr Real step_length = Real{0.375};
    const auto forms_of = [](const StripSystem& strip) {
        const auto u = FormExpr::discreteField(strip.u, *strip.system->fieldRecord(strip.u).space, "u");
        const auto x = FormExpr::coordinate().component(0);
        return std::vector<FormExpr>{(FormExpr::time() * u).dx(),
                                     (FormExpr::timeStep() * u * u).ds(fixture::kWallMarker),
                                     (u * x - FormExpr::time() * FormExpr::timeStep()).dx()};
    };
    const auto distributed_forms = forms_of(distributed);
    const auto one_rank_forms = forms_of(one_rank);
    const auto values = systems::evaluateFunctionalFormsAtLevel(
        *distributed.system, distributed_forms, distributed.u_values, level, step_length,
        systems::CollectiveCommunicator(MPI_COMM_WORLD), "unused");
    const auto reference = systems::evaluateFunctionalFormsAtLevel(
        *one_rank.system, one_rank_forms, one_rank.u_values, level, step_length, systems::CollectiveCommunicator{},
        "unused");
    systems::SystemStateView view;
    view.u = one_rank.u_values;
    view.time = level.state_time;
    view.dt = step_length;
    const auto direct =
        systems::evaluateFunctionalForms(*one_rank.system, one_rank_forms, view, systems::CollectiveCommunicator{});
    ASSERT_EQ(values.size(), one_rank_forms.size());
    ASSERT_EQ(reference.size(), one_rank_forms.size());
    ASSERT_EQ(direct.size(), one_rank_forms.size());
    for (std::size_t i = 0; i < one_rank_forms.size(); ++i) {
        SCOPED_TRACE("form " + std::to_string(i));
        EXPECT_EQ(std::bit_cast<std::uint64_t>(values[i].value), std::bit_cast<std::uint64_t>(reference[i].value));
        EXPECT_EQ(std::bit_cast<std::uint64_t>(values[i].absolute_mass),
                  std::bit_cast<std::uint64_t>(reference[i].absolute_mass));
        EXPECT_EQ(std::bit_cast<std::uint64_t>(reference[i].value), std::bit_cast<std::uint64_t>(direct[i].value));
        EXPECT_GT(std::abs(values[i].value), Real{0.0});
        double low = values[i].value;
        double high = values[i].value;
        MPI_Allreduce(MPI_IN_PLACE, &low, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &high, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        EXPECT_EQ(low, high);
        // The sign census: the one-rank one, at the level and directly, on every rank.
        ASSERT_TRUE(values[i].sign_counts.has_value());
        EXPECT_EQ(values[i].sign_counts, reference[i].sign_counts);
        EXPECT_EQ(reference[i].sign_counts, direct[i].sign_counts);
        EXPECT_EQ(values[i].point_count, reference[i].point_count);
        std::uint64_t counts_low[2] = {values[i].sign_counts->above, values[i].sign_counts->below};
        std::uint64_t counts_high[2] = {counts_low[0], counts_low[1]};
        MPI_Allreduce(MPI_IN_PLACE, counts_low, 2, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, counts_high, 2, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
        EXPECT_EQ(counts_low[0], counts_high[0]);
        EXPECT_EQ(counts_low[1], counts_high[1]);
    }
}

TEST(FunctionalFormEvaluatorMPI, KeptValuesOfAPlainStateAreTheSameAtEveryRankCountAndEveryRankDecidesTogether)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    auto distributed = stripSystem(MPI_COMM_WORLD);
    auto one_rank = stripSystem(MPI_COMM_SELF);
    constexpr Real time = Real{1.75};
    constexpr Real dt = Real{0.375};
    const auto forms_of = [](const StripSystem& strip) {
        const auto u = FormExpr::discreteField(strip.u, *strip.system->fieldRecord(strip.u).space, "u");
        const auto x = FormExpr::coordinate().component(0);
        return std::vector<FormExpr>{(FormExpr::time() * u).dx(),
                                     (FormExpr::timeStep() * u * u).ds(fixture::kWallMarker),
                                     (u * x - FormExpr::time() * FormExpr::timeStep()).dx()};
    };
    const auto forms = forms_of(distributed);
    const systems::CollectiveCommunicator world(MPI_COMM_WORLD);
    auto& sys = *distributed.system;
    const auto first = systems::evaluateFunctionalFormsOnState(sys, forms, distributed.u_values, time, dt, world);
    const auto reference = systems::evaluateFunctionalFormsOnState(*one_rank.system, forms_of(one_rank),
                                                                   one_rank.u_values, time, dt,
                                                                   systems::CollectiveCommunicator{});
    const auto bits = [](Real value) { return std::bit_cast<std::uint64_t>(value); };
    const auto expect_same = [&](const std::vector<systems::FunctionalFormValue>& a,
                                 const std::vector<systems::FunctionalFormValue>& b) {
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            EXPECT_EQ(bits(a[i].value), bits(b[i].value)) << i;
            EXPECT_EQ(bits(a[i].absolute_mass), bits(b[i].absolute_mass)) << i;
            EXPECT_EQ(a[i].point_count, b[i].point_count) << i;
        }
    };
    expect_same(first, reference);
    EXPECT_EQ(sys.functionalFormValueMemo().keptStates(), 1u);
    expect_same(first, systems::evaluateFunctionalFormsOnState(sys, forms, distributed.u_values, time, dt, world));
    EXPECT_EQ(sys.functionalFormValueMemo().keptStates(), 1u);
    if (size > 1) {
        // Rank 0 alone holds another state: it differs at the vertices of the last cell, which another rank owns and
        // rank 0 never reads.  Rank 0 has no kept value of that state, so every rank evaluates again (alone, rank 0
        // would enter collectives the others skip), and the values are the same.
        ASSERT_NE(distributed.mesh->getCellOwnerRank(kCellCount - 1), 0);
        auto changed = distributed.u_values;
        if (rank == 0) {
            const auto* vertex_dofs = sys.fieldDofHandler(distributed.u).getEntityDofMap();
            ASSERT_NE(vertex_dofs, nullptr);
            for (const auto vertex : {distributed.mesh->node(kCellCount, 0), distributed.mesh->node(kCellCount, 1)}) {
                for (const auto dof : vertex_dofs->getVertexDofs(vertex)) {
                    changed[static_cast<std::size_t>(sys.fieldDofOffset(distributed.u) + dof)] += Real{1.0};
                }
            }
        }
        expect_same(first, systems::evaluateFunctionalFormsOnState(sys, forms, changed, time, dt, world));
        EXPECT_EQ(sys.functionalFormValueMemo().keptStates(), rank == 0 ? 2u : 1u);
    }
}

TEST(FunctionalFormEvaluatorMPI, AFormCountThatDiffersAcrossRanksThrowsTheCallersTextOnEveryRank)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size < 2) {
        GTEST_SKIP() << "needs two ranks";
    }
    auto distributed = stripSystem(MPI_COMM_WORLD);
    const auto u = FormExpr::discreteField(distributed.u, *distributed.system->fieldRecord(distributed.u).space, "u");
    // Rank 0 states two forms, every other rank one; the empty list on the
    // last rank checks that a count of zero is agreed too.
    std::vector<FormExpr> forms;
    if (rank == 0) {
        forms = {u.dx(), (u * u).dx()};
    } else if (rank + 1 < size) {
        forms = {u.dx()};
    }
    constexpr std::string_view text = "The forms of this level differ across the communicator.";
    int thrown_here = 0;
    try {
        (void)systems::evaluateFunctionalFormsAtLevel(*distributed.system, forms, distributed.u_values, issuedLevel(),
                                                      Real{0.5}, systems::CollectiveCommunicator(MPI_COMM_WORLD),
                                                      text);
    } catch (const std::runtime_error& error) {
        thrown_here = std::string_view(error.what()) == text ? 1 : 0;
    }
    int everywhere = 0;
    MPI_Allreduce(&thrown_here, &everywhere, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    EXPECT_EQ(everywhere, 1);
}

TEST(FunctionalFormEvaluatorMPI, NamedSumsAreTheSameAtEveryRankCountAndAllOrNone)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    using Kind = systems::FunctionalKind;
    using Measure = systems::BoundaryFunctionalMeasure;
    // Every rank declares the functionals u and t*u*u on the boundary, and two per-boundary
    // functionals; "local" is declared on rank 0 of the distributed system only.
    const auto declare = [](bool local) {
        return [local](systems::FESystem& sys, const FormExpr& u) {
            systems::declareFunctionalForm(sys, {.name = "t.u", .kind = Kind::Integral, .form = u.dx(), .owner = "t"});
            systems::declareFunctionalForm(sys, {.name = "t.tuu",
                                                 .kind = Kind::Integral,
                                                 .form = (FormExpr::time() * u * u).ds(fixture::kWallMarker),
                                                 .owner = "t"});
            if (local) {
                systems::declareFunctionalForm(sys, {.name = "t.local", .kind = Kind::Integral, .form = u.dx(), .owner = "t"});
            }
            systems::declareBoundaryFunctionalForm(sys, {.prefix = "t.", .boundary_entry = "wall.{}.",
                                                         .quantity = "points", .kind = Kind::Measure,
                                                         .measure = Measure::ContactLines,
                                                         .integrand = FormExpr::constant(1.0), .owner = "t"});
            systems::declareBoundaryFunctionalForm(sys, {.prefix = "t.", .boundary_entry = "wall.{}.",
                                                         .quantity = "u_subset", .kind = Kind::Integral,
                                                         .measure = Measure::ActiveBoundarySubset, .integrand = u,
                                                         .owner = "t"});
        };
    };
    auto distributed = stripSystem(MPI_COMM_WORLD, -1, declare(rank == 0));
    auto one_rank = stripSystem(MPI_COMM_SELF, -1, declare(true));
    const auto phi = [](Real x, Real) { return x - Real{1.3}; };
    distributed.system->setCutIntegrationContext(
        fixture::quadStripCutContext(*distributed.mesh, phi, worldCollective(rank, size)));
    one_rank.system->setCutIntegrationContext(fixture::quadStripCutContext(*one_rank.mesh, phi));

    static constexpr std::array<std::string_view, 2> boundary_quantities{"points", "u_subset"};
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 2> totals{
        {{"points_total", "points"}, {"u_subset_total", "u_subset"}}};
    const systems::NamedFunctionalSumNames names{.boundary_quantities = boundary_quantities, .totals = totals};
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    constexpr Real time = Real{0.75};
    constexpr Real dt = Real{0.125};
    using Request = std::vector<std::vector<std::string_view>>;
    const Request sums{{"u"}, {"tuu", "u_subset_total"}, {"points_total"}};
    const auto evaluate = [&](StripSystem& strip, const Request& request,
                              std::optional<svmp::FE::geometry::CutIntegrationSide> side) {
        return systems::evaluateNamedFunctionalSums(*strip.system, "t.", fixture::kInterfaceMarker, side, names,
                                                    request, strip.u_values, time, dt);
    };
    const auto values = evaluate(distributed, sums, negative);
    const auto reference = evaluate(one_rank, sums, negative);
    ASSERT_TRUE(values.has_value());
    ASSERT_TRUE(reference.has_value());
    ASSERT_EQ(values->size(), sums.size());
    ASSERT_EQ(reference->size(), sums.size());
    // The reference is the sums of the declared forms evaluated directly.
    const auto& sys = *one_rank.system;
    const auto snapshot = sys.cutIntegrationContext()->levelSetGeometrySnapshotForMarker(fixture::kInterfaceMarker);
    ASSERT_NE(snapshot, nullptr);
    // In declaration order on the one boundary: points, then u_subset.
    const auto declared = systems::declaredBoundaryFunctionalForms(
        sys, "t.", *snapshot, svmp::FE::interfaces::snapshotBoundaryMarkers(*snapshot), negative, boundary_quantities);
    ASSERT_EQ(declared.size(), 2u);
    ASSERT_EQ(declared[0].quantity, "points");
    const auto u = FormExpr::discreteField(one_rank.u, *sys.fieldRecord(one_rank.u).space, "u");
    const std::vector<FormExpr> direct_forms{
        u.dx(), (FormExpr::time() * u * u).ds(fixture::kWallMarker) + declared[1].form, declared[0].form};
    systems::SystemStateView view;
    view.u = one_rank.u_values;
    view.time = time;
    view.dt = dt;
    const auto direct = systems::evaluateFunctionalForms(sys, direct_forms, view, systems::CollectiveCommunicator{});
    for (std::size_t i = 0; i < sums.size(); ++i) {
        SCOPED_TRACE("sum " + std::to_string(i));
        EXPECT_EQ(std::bit_cast<std::uint64_t>((*values)[i]), std::bit_cast<std::uint64_t>((*reference)[i]));
        EXPECT_EQ(std::bit_cast<std::uint64_t>((*reference)[i]), std::bit_cast<std::uint64_t>(direct[i].value));
        EXPECT_GT(std::abs((*values)[i]), Real{0.0});
        double low = (*values)[i];
        double high = (*values)[i];
        MPI_Allreduce(MPI_IN_PLACE, &low, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &high, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        EXPECT_EQ(low, high);
    }
    EXPECT_NEAR((*values)[2], Real{1.0}, Real{1.0e-12}); // one contact point

    // A name that one rank cannot resolve gives nothing on every rank: "local" is
    // declared on rank 0 only, and the per-boundary names need the active side,
    // which rank 0 alone passes here.
    const auto nothing_everywhere = [&](const Request& request, bool side_on_rank_zero_only) {
        const auto side = side_on_rank_zero_only && rank != 0
                              ? std::optional<svmp::FE::geometry::CutIntegrationSide>{}
                              : std::optional<svmp::FE::geometry::CutIntegrationSide>{negative};
        int nothing_here = evaluate(distributed, request, side).has_value() ? 0 : 1;
        int everywhere = 0;
        MPI_Allreduce(&nothing_here, &everywhere, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        return everywhere == 1;
    };
    if (size > 1) {
        EXPECT_TRUE(nothing_everywhere({{"u"}, {"local"}}, false));
        EXPECT_TRUE(nothing_everywhere({{"u", "points_total"}}, true));
    } else {
        EXPECT_FALSE(nothing_everywhere({{"u"}, {"local"}}, false));
    }
    // An empty request gives nothing on every rank.
    EXPECT_TRUE(nothing_everywhere({}, false));
}

TEST(ScalarHistoryMPI, TheFileIsTheSameAtEveryRankCount)
{
    // The history of two states of the strip, written by the distributed
    // system (rank 0 writes), equals byte for byte the history of the
    // one-rank system: the quantities are summed exactly.
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    auto distributed = stripSystem(MPI_COMM_WORLD);
    auto one_rank = stripSystem(MPI_COMM_SELF);
    const auto declare = [](StripSystem& strip) {
        const auto u = FormExpr::discreteField(strip.u, *strip.system->fieldRecord(strip.u).space, "u");
        const auto x = FormExpr::coordinate().component(0);
        svmp::FE::post::record(*strip.system,
                               systems::quantity("mass", systems::FunctionalKind::Integral, (u * u + x).dx()));
        svmp::FE::post::record(*strip.system,
                               systems::quantity("wall_flux", systems::FunctionalKind::Integral,
                                                 (x * u).ds(fixture::kWallMarker) - (Real{0.25} * u).dx()));
    };
    declare(distributed);
    declare(one_rank);

    const auto path = std::filesystem::temp_directory_path() /
                      ("svmp_scalar_history_mpi_np" + std::to_string(size) + ".csv");
    std::string expected = svmp::FE::post::scalarHistoryHeader(*one_rank.system);
    {
        svmp::FE::post::ScalarHistoryWriter writer(*distributed.system, path.string(),
                                                   systems::CollectiveCommunicator(MPI_COMM_WORLD));
        for (std::uint64_t step = 1; step <= 2; ++step) {
            const auto scale = static_cast<Real>(step);
            std::vector<Real> distributed_u = distributed.u_values;
            std::vector<Real> one_rank_u = one_rank.u_values;
            for (auto& value : distributed_u) {
                value = scale * value + Real{0.125};
            }
            for (auto& value : one_rank_u) {
                value = scale * value + Real{0.125};
            }
            systems::SystemStateView state;
            state.time = Real{0.1} * scale;
            state.u = distributed_u;
            writer.write(step, state);

            systems::SystemStateView one_rank_state;
            one_rank_state.time = state.time;
            one_rank_state.u = one_rank_u;
            const auto values =
                svmp::FE::post::scalarHistoryValues(*one_rank.system, one_rank_state, systems::CollectiveCommunicator{});
            expected += svmp::FE::post::scalarHistoryRow(step, state.time, values);

            // Every rank holds the same values.
            auto distributed_values =
                svmp::FE::post::scalarHistoryValues(*distributed.system, state,
                                                    systems::CollectiveCommunicator(MPI_COMM_WORLD));
            for (auto& value : distributed_values) {
                double low = value;
                double high = value;
                MPI_Allreduce(MPI_IN_PLACE, &low, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, &high, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                EXPECT_EQ(low, high);
            }
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        std::ifstream in(path);
        const std::string written((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        EXPECT_EQ(written, expected);
        EXPECT_EQ(std::count(written.begin(), written.end(), '\n'), 3);
        std::filesystem::remove(path);
    }
}

TEST(FunctionalFormEvaluatorMPI, OnePassOfCutRulesGivesEachKernelTheValuesOfItsOwnPassAtEveryRankCount)
{
    namespace assembly = svmp::FE::assembly;
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CapView parallel(rank, size, worldCollective(rank, size));
    parallel.assembler.setCommunicator(MPI_COMM_WORLD);

    // The cut integrands of ValuesAreTheSameAtEveryRankCount, each pass with
    // more than one kernel, on this rank's parent cells.
    const auto negative = svmp::FE::geometry::CutIntegrationSide::Negative;
    const auto positive = svmp::FE::geometry::CutIntegrationSide::Positive;
    const auto x = FormExpr::coordinate().component(0);
    const auto y = FormExpr::coordinate().component(1);
    const auto u = parallel.u();
    struct Pass {
        Measure measure;
        int marker;
        svmp::FE::geometry::CutIntegrationSide side;
        std::vector<FormExpr> integrands;
    };
    const std::vector<Pass> passes{
        {Measure::CutVolume, fixture::kInterfaceMarker, negative, {Real{9.81} * y, u, Real{0.5} * u * u}},
        {Measure::CutVolume, fixture::kInterfaceMarker, positive, {inner(grad(u), grad(u)), u, FormExpr::constant(1.0)}},
        {Measure::Interface, fixture::kInterfaceMarker, negative, {FormExpr::constant(0.072), u, x}},
        {Measure::Interface, fixture::kInterfaceMarker, negative, {u.minus() - u.plus(), Real{2.0} * u.plus()}},
        {Measure::Interface, fixture::kContactMarker, negative, {u * x, FormExpr::constant(1.0)}},
        {Measure::Interface, fixture::kWettedWallMarker, negative, {u - FormExpr::constant(0.5), y}},
    };
    long local_points = 0;
    for (std::size_t p = 0; p < passes.size(); ++p) {
        SCOPED_TRACE("pass " + std::to_string(p));
        const auto& pass = passes[p];
        const auto together = fixture::recordQuadraturePointsInOnePass(
            parallel.assembler, *parallel.cut_context, pass.measure, pass.marker, pass.side, pass.integrands);
        ASSERT_TRUE(parallel.assembler.getLastResult().success);
        ASSERT_EQ(together.size(), pass.integrands.size());
        for (std::size_t i = 0; i < pass.integrands.size(); ++i) {
            const auto alone = fixture::recordQuadraturePoints(parallel.assembler, parallel.cut_context.get(),
                                                               pass.measure, pass.marker, pass.side,
                                                               pass.integrands[i]);
            ASSERT_EQ(alone.size(), together[i].size()) << "integrand " << i;
            local_points += static_cast<long>(alone.size());
            for (std::size_t q = 0; q < alone.size(); ++q) {
                EXPECT_EQ(std::bit_cast<std::uint64_t>(alone[q].value),
                          std::bit_cast<std::uint64_t>(together[i][q].value)) << "integrand " << i << " point " << q;
                EXPECT_EQ(std::bit_cast<std::uint64_t>(alone[q].weight),
                          std::bit_cast<std::uint64_t>(together[i][q].weight)) << "integrand " << i << " point " << q;
            }
        }
    }
    long points = local_points;
    MPI_Allreduce(MPI_IN_PLACE, &points, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_GT(points, 0L);

    // Global values: one reduction of the pass, each kernel's own value and
    // post-processing once, as from its one-kernel entry.
    class Moment final : public assembly::FunctionalKernel {
    public:
        explicit Moment(Real offset) : offset_(offset) {}
        assembly::RequiredData getRequiredData() const noexcept override {
            return assembly::RequiredData::IntegrationWeights;
        }
        bool hasBoundaryFace() const noexcept override { return true; }
        Real evaluateCell(const assembly::AssemblyContext&, svmp::FE::LocalIndex) override { return 1.; }
        Real evaluateBoundaryFace(const assembly::AssemblyContext&, svmp::FE::LocalIndex, int) override { return 1.; }
        Real postProcess(Real raw) const noexcept override {
            ++calls;
            return offset_ + raw * raw;
        }
        mutable int calls = 0;

    private:
        Real offset_;
    };
    Moment first(7.0);
    Moment second(-3.0);
    std::array<assembly::FunctionalKernel*, 2> kernels{&first, &second};
    const auto volumes = parallel.assembler.assembleCutVolumeMultiple(kernels, *parallel.cut_context,
                                                                      fixture::kInterfaceMarker, negative);
    const auto lengths = parallel.assembler.assembleGeneratedInterfaceMultiple(kernels, *parallel.cut_context,
                                                                               fixture::kInterfaceMarker);
    EXPECT_EQ(first.calls, 2);
    EXPECT_EQ(second.calls, 2);
    Moment single(7.0);
    const auto bits = [](Real value) { return std::bit_cast<std::uint64_t>(value); };
    EXPECT_EQ(bits(volumes[0]), bits(parallel.assembler.assembleCutVolumeScalar(single, *parallel.cut_context,
                                                                                fixture::kInterfaceMarker, negative)));
    EXPECT_EQ(bits(lengths[0]), bits(parallel.assembler.assembleGeneratedInterfaceScalar(
                                    single, *parallel.cut_context, fixture::kInterfaceMarker)));
    EXPECT_EQ(single.calls, 2);
    Moment other(-3.0);
    EXPECT_EQ(bits(volumes[1]), bits(parallel.assembler.assembleCutVolumeScalar(other, *parallel.cut_context,
                                                                                fixture::kInterfaceMarker, negative)));
    EXPECT_EQ(bits(lengths[1]), bits(parallel.assembler.assembleGeneratedInterfaceScalar(
                                    other, *parallel.cut_context, fixture::kInterfaceMarker)));
    EXPECT_GT(volumes[0], Real{7.0});
    EXPECT_GT(lengths[0], Real{7.0});
    // Every rank holds the same values.
    for (const auto value : {volumes[0], lengths[0]}) {
        double low = value;
        double high = value;
        MPI_Allreduce(MPI_IN_PLACE, &low, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &high, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        EXPECT_EQ(low, high);
    }
    if (size > 1) {
        // One rank passing fewer kernels must not strand its peers.
        const auto n = rank == 0 ? 1u : kernels.size();
        EXPECT_THROW((void)parallel.assembler.assembleCutVolumeMultiple(
                         std::span(kernels).first(n), *parallel.cut_context, fixture::kInterfaceMarker, negative),
                     svmp::FE::FEException);
        EXPECT_THROW((void)parallel.assembler.assembleGeneratedInterfaceMultiple(
                         std::span(kernels).first(n), *parallel.cut_context, fixture::kInterfaceMarker),
                     svmp::FE::FEException);
    }
}
