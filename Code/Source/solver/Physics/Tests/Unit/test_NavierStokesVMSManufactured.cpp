/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#if SVMP_FE_WITH_MESH && FE_HAS_EIGEN && SVMP_FE_ENABLE_LLVM_JIT

#include "NavierStokesManufacturedSolution.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Materials/Fluid/CarreauYasudaViscosity.h"

#include "FE/Analysis/RowConsistencyHarness.h"
#include "FE/Assembly/AssemblyContext.h"
#include "FE/Assembly/FunctionalAssembler.h"
#include "FE/Assembly/GlobalSystemView.h"
#include "FE/Backends/Interfaces/BackendFactory.h"
#include "FE/Dofs/EntityDofMap.h"
#include "FE/Forms/FormKernels.h"
#include "FE/Forms/JIT/JITKernelWrapper.h"
#include "FE/Forms/MixedBlockKernelSet.h"
#include "FE/Forms/MonolithicCellKernel.h"
#include "FE/Forms/Vocabulary.h"
#include "FE/LevelSet/LevelSetGeometryService.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/TimeIntegrator.h"
#include "FE/Systems/TimeSeries.h"
#include "FE/TimeStepping/GeneralizedAlpha.h"
#include "FE/TimeStepping/OverlappingFieldInitialization.h"
#include "FE/TimeStepping/StepController.h"
#include "FE/TimeStepping/StepIntegration.h"
#include "FE/TimeStepping/TimeHistoryCheckpoint.h"
#include "FE/TimeStepping/TimeLoop.h"
#include "FE/TimeStepping/TimeSteppingUtils.h"
#include "FE/TimeStepping/VSVO_BDF_Controller.h"
#include "FE/Tests/Unit/TimedLinearSolver.h"
#include "Mesh/Mesh.h"
#include "Mesh/Topology/DistributedTopology.h"

#include <algorithm>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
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
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace svmp::Physics::test {
namespace {

namespace ns = formulations::navier_stokes;
namespace ts = FE::timestepping;
using ns_mms::ErrorNorms;

constexpr int boundary_marker = 1;
constexpr double final_time = 0.25;
constexpr double rho_inf = 0.5;

std::shared_ptr<Mesh> makeSquare(int n)
{
    std::vector<real_t> coordinates;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            coordinates.push_back(static_cast<double>(i) / n);
            coordinates.push_back(static_cast<double>(j) / n);
        }
    }
    std::vector<index_t> vertices;
    std::vector<offset_t> offsets{0};
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const index_t sw = j * (n + 1) + i;
            const index_t nw = sw + n + 1;
            vertices.insert(vertices.end(), {sw, sw + 1, nw + 1, sw, nw + 1, nw});
            offsets.push_back(offsets.back() + 3);
            offsets.push_back(offsets.back() + 3);
        }
    }
    auto base = std::make_shared<MeshBase>();
    const CellShape tri{.family = CellFamily::Triangle, .num_corners = 3, .order = 1};
    base->build_from_arrays(2, coordinates, offsets, vertices, std::vector<CellShape>(2 * n * n, tri));
    base->finalize();
    base->register_label("boundary", boundary_marker);
    for (const auto face : base->boundary_faces()) {
        base->set_boundary_label(face, boundary_marker);
    }
    return create_mesh(std::move(base));
}

/// The bulk stabilization of a run: the method and, for residual VMS, ct_m
/// (ct_m = 0 drops the 4 ct_m^2/dt^2 term: tau without the time step).
struct Stabilization {
    ns::NavierStokesStabilization method{ns::NavierStokesStabilization::ResidualVMS};
    double ct_m{1.0};
    ns::ContinuousInteriorPenaltyCoefficients penalty{};
};

void installFluid(FE::systems::FESystem& system, const Stabilization& stabilization = {}, bool monolithic_subscale = false)
{
    // Each parameter is updated at the assembly time. The spatial polynomial
    // is part of the compiled residual, including its occurrences in PSPG and SUPG.
    using namespace FE::forms;
    const auto coordinates = FormExpr::coordinate();
    const auto force = ns_mms::bodyAcceleration(
        component(coordinates, 0), component(coordinates, 1),
        FE::systems::timeFunction(system, "mms_amplitude", ns_mms::velocityAmplitude),
        FE::systems::timeFunction(system, "mms_amplitude_rate", ns_mms::velocityAmplitudeRate),
        FE::systems::timeFunction(system, "mms_pressure", ns_mms::pressureAmplitude));

    ns::IncompressibleNavierStokesVMSOptions options;
    options.density = ns_mms::kDensity;
    options.viscosity = ns_mms::kViscosity;
    options.enable_convection = true;
    options.enable_vms = true;
    options.stabilization = stabilization.method;
    options.ct_m = stabilization.ct_m;
    options.continuous_interior_penalty = stabilization.penalty;
    options.jit_policy.enable = true;
    options.jit_policy.enable_was_explicitly_set = true;
    options.has_body_force_spacetime = true;
    options.body_force_spacetime = {force[0], force[1], 0.0};
    // The streamfunction and its first derivatives vanish on all four sides.
    options.velocity_dirichlet = {{.boundary_marker = boundary_marker, .value = {1.0, 0.0, 0.0}}};
    options.node_pressure_constraints.id_type = ns::IncompressibleNavierStokesVMSOptions::
        NodePressureConstraintIdType::LocalVertexId;
    options.node_pressure_constraints.values = {{.node_id = 0, .pressure = 0.0}};

    auto p1 = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
    auto velocity = std::make_shared<FE::spaces::ProductSpace>(p1, 2);
    ns::IncompressibleNavierStokesVMSModule(velocity, p1, std::move(options)).registerOn(system);
    if (monolithic_subscale) {
        // DynamicASGS condenses its subscale in the Newton solves; the
        // reference keeps it in the monolithic solve.
        system.keepCellLocalFieldsMonolithic("equations");
    }
    system.setup();
}

void expectCompiled(const FE::systems::FESystem& system)
{
    using namespace FE::forms;
    const auto expect_block = [](const auto& kernel) {
        ASSERT_NE(kernel, nullptr);
        const auto* block = dynamic_cast<const jit::JITKernelWrapper*>(kernel.get());
        ASSERT_NE(block, nullptr) << kernel->name();
        EXPECT_TRUE(block->isJITReady()) << block->name();
    };
    const auto expect_blocks = [&](const auto& grouped) {
        ASSERT_GT(grouped.numBlocks(), 0u);
        for (std::size_t i = 0; i < grouped.numBlocks(); ++i) {
            expect_block(grouped.blockSpec(i).fallback_kernel);
        }
    };
    const auto& cells = system.operatorDefinition("equations").cells;
    ASSERT_FALSE(cells.empty());
    for (const auto& term : cells) {
        if (const auto* fused = dynamic_cast<const MonolithicCellKernel*>(term.kernel.get())) {
            // Residual-only assembly uses the blocks even when a fused tangent is available.
            expect_blocks(*fused);
        } else if (const auto* mixed = dynamic_cast<const MixedBlockKernelSet*>(term.kernel.get())) {
            expect_blocks(*mixed);
        } else {
            expect_block(term.kernel);
        }
    }
}

struct VertexDofs {
    FE::GlobalIndex ux, uy, p;
};

std::vector<VertexDofs> vertexDofs(const FE::systems::FESystem& system, std::size_t count)
{
    const auto u = system.findFieldByName("u");
    const auto p = system.findFieldByName("p");
    const auto* umap = system.fieldDofHandler(u).getEntityDofMap();
    const auto* pmap = system.fieldDofHandler(p).getEntityDofMap();
    if (!umap || !pmap) {
        throw std::runtime_error("Expected nodal velocity and pressure DOFs");
    }
    std::vector<VertexDofs> dofs;
    for (std::size_t v = 0; v < count; ++v) {
        const auto uv = umap->getVertexDofs(v);
        const auto pv = pmap->getVertexDofs(v);
        if (uv.size() != 2 || pv.size() != 1) {
            throw std::runtime_error("Expected P1/P1 vertex DOFs on the square");
        }
        dofs.push_back({system.fieldDofOffset(u) + uv[0], system.fieldDofOffset(u) + uv[1],
                        system.fieldDofOffset(p) + pv[0]});
    }
    return dofs;
}

// A second time difference divided by four recovers the amplitude of an
// alternating error. Remove the nodal mean on each stage to eliminate the gauge.
struct PressureHistory {
    std::vector<double> previous, older;
    double peak{}, late_peak{};

    void observe(const Mesh& mesh, std::span<const double> p, double time, double end)
    {
        std::vector<double> error(p.size());
        for (std::size_t v = 0; v < p.size(); ++v) {
            const auto x = mesh.get_vertex_coords(v);
            error[v] = p[v] - ns_mms::pressure(x[0], x[1], time);
        }
        const double mean = std::accumulate(error.begin(), error.end(), 0.0) / error.size();
        for (auto& value : error) {
            value -= mean;
        }
        if (!older.empty()) {
            double sum = 0.0;
            for (std::size_t v = 0; v < p.size(); ++v) {
                const double d = error[v] - 2 * previous[v] + older[v];
                sum += d * d;
            }
            const double amplitude = 0.25 * std::sqrt(sum / p.size());
            peak = std::max(peak, amplitude);
            if (time >= 0.5 * end) {
                late_peak = std::max(late_peak, amplitude);
            }
        }
        older = std::move(previous);
        previous = std::move(error);
    }
};

struct Result {
    ErrorNorms error;
    ns_mms::SpatialPressureCheck spatial;
    double temporal_peak, late_temporal_peak;
    // The generalized-alpha pressure unknown is the stage value; the endpoint
    // value is recovered from it after each accepted step.
    double endpoint_pressure_l2{};
    int newton_iterations{};
    FE::timestepping::OverlapInitializationReport start{};   // when the run initialized the overlap
    std::vector<ns_mms::Vector> nodal_velocity{};   // endpoint, by vertex
    std::vector<double> nodal_pressure{};           // stage, by vertex
};

/// The compiled residual and tangent of every cell block of @p op (a fused
/// kernel's blocks, a mixed block set's blocks, or a single kernel).
void expectCompiledDispatch(const FE::systems::FESystem& system, const std::string& op)
{
    using namespace FE::forms;
    int checked = 0;
    const auto expect = [&](const std::shared_ptr<FE::assembly::AssemblyKernel>& kernel, bool residual,
                            bool tangent) {
        ASSERT_NE(kernel, nullptr);
        const auto* wrapper = dynamic_cast<const jit::JITKernelWrapper*>(kernel.get());
        ASSERT_NE(wrapper, nullptr) << kernel->name();
        ++checked;
        if (residual) {
            EXPECT_TRUE(wrapper->hasCompiledResidualDispatch(IntegralDomain::Cell, -1))
                << op << ": residual interpreted in " << wrapper->name();
        }
        if (tangent) {
            EXPECT_TRUE(wrapper->hasCompiledTangentDispatch(IntegralDomain::Cell, -1))
                << op << ": tangent interpreted in " << wrapper->name();
        }
    };
    const auto& cells = system.operatorDefinition(op).cells;
    ASSERT_FALSE(cells.empty()) << op;
    for (const auto& term : cells) {
        if (const auto* fused = dynamic_cast<const MonolithicCellKernel*>(term.kernel.get())) {
            for (std::size_t b = 0; b < fused->numBlocks(); ++b) {
                const auto& block = fused->blockSpec(b);
                if (block.fallback_kernel && (block.want_vector || block.want_matrix)) {
                    expect(block.fallback_kernel, block.want_vector, block.want_matrix);
                }
            }
        } else if (const auto* mixed = dynamic_cast<const MixedBlockKernelSet*>(term.kernel.get())) {
            for (std::size_t b = 0; b < mixed->numBlocks(); ++b) {
                const auto& block = mixed->blockSpec(b);
                if (block.fallback_kernel && (block.want_vector || block.want_matrix)) {
                    expect(block.fallback_kernel, block.want_vector, block.want_matrix);
                }
            }
        } else {
            expect(term.kernel, true, true);
        }
    }
    EXPECT_GT(checked, 0) << op;
}

struct ManufacturedRun {
    int n{12};
    int steps{25};
    double end_time{final_time};
    bool monitor_pressure{false};
    Stabilization stabilization{};
    bool initialize_overlap{true};   // when the system declares an overlap
    bool zero_interior{false};       // data: zero inside, the wall values from the strong conditions
    double start_time{0.0};   // the run covers [start_time, start_time + end_time]
    bool monolithic_subscale{false};   // DynamicASGS: the monolithic reference (the module condenses the subscale)
    double newton_abs_tolerance{1e-11};
    double newton_rel_tolerance{1e-10};
};

Result solve(const ManufacturedRun& run)
{
    const int n = run.n;
    const int steps = run.steps;
    const double end_time = run.end_time;
    const auto& stabilization = run.stabilization;
    const bool monitor_pressure = run.monitor_pressure;
    const double dt = end_time / steps;
    SCOPED_TRACE(::testing::Message() << "N=" << n << ", dt=" << dt << ", T=" << end_time);
    const auto mesh = makeSquare(n);
    FE::systems::FESystem system(mesh);
    installFluid(system, stabilization, run.monolithic_subscale);
    const auto dofs = vertexDofs(system, mesh->n_vertices());

    using namespace FE::backends;
    auto factory = BackendFactory::create(BackendKind::Eigen);
    SolverOptions linear_options;
    linear_options.method = SolverMethod::Direct;
    auto linear = factory->createLinearSolver(linear_options);
    auto history = ts::TimeHistory::allocate(*factory, system.dofHandler().getNumDofs());
    // The exact initial fields are constant and the exact velocity rate is zero.
    history.ensureSecondOrderState(*factory);
    history.uDot().zero();
    history.u().zero();
    const double t0 = run.start_time;
    for (std::size_t v = 0; v < dofs.size() && !run.zero_interior; ++v) {
        const auto x = mesh->get_vertex_coords(v);
        const auto u = ns_mms::velocity(x[0], x[1], t0);
        const auto rate = ns_mms::velocityRate(x[0], x[1], t0);
        const auto& d = dofs[v];
        history.uSpan()[d.ux] = u[0];
        history.uSpan()[d.uy] = u[1];
        history.uSpan()[d.p] = ns_mms::pressure(x[0], x[1], t0);
        history.uDotSpan()[d.ux] = rate[0];
        history.uDotSpan()[d.uy] = rate[1];
    }
    history.setTime(t0);
    for (int k = 1; k <= history.historyDepth(); ++k) {
        history.uPrevK(k).copyFrom(history.u());
    }
    history.primeDtHistory(dt);
    // A subscale that copies the velocity space makes the combined mass
    // singular: the overlapping-field initialization makes the state, the
    // split, the multiplier and the carried rates consistent before the first
    // step.  At t = 0 the data (u = (1, 0), z = 0, p = 0, zero rates and
    // load) are at rest and come back unchanged.
    ts::OverlapInitializationReport start{};
    if (run.initialize_overlap && ts::findOverlappingFields(system) != nullptr) {
        start = ts::initializeOverlappingFields(system, *factory, *linear, history, {.time = t0});
    }

    const auto ga = ts::utils::generalizedAlphaFirstOrderFromRhoInf(rho_inf);
    auto integrator = std::make_shared<ts::GeneralizedAlphaFirstOrderIntegrator>(
        ts::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m, .alpha_f = ga.alpha_f, .gamma = ga.gamma, .history_rate_order = 0});
    FE::systems::TransientSystem transient(system, integrator);
    ts::TimeLoopOptions options;
    options.scheme = ts::SchemeKind::GeneralizedAlpha;
    options.generalized_alpha_rho_inf = rho_inf;
    options.t0 = t0;
    options.t_end = t0 + end_time;
    options.dt = dt;
    options.max_steps = steps;
    options.newton.residual_op = options.newton.jacobian_op = "equations";
    options.newton.abs_tolerance = run.newton_abs_tolerance;
    options.newton.rel_tolerance = run.newton_rel_tolerance;

    double stage_time = 0.0;
    std::vector<double> stage_pressure(dofs.size());
    PressureHistory pressure_history;
    ts::TimeLoopCallbacks callbacks;
    callbacks.on_candidate_stage = [&](const ts::CandidateStageObservation& stage) {
        stage_time = stage.time_level.state_time;
        const auto state = stage.state_vector->localSpan();
        for (std::size_t v = 0; v < dofs.size(); ++v) {
            stage_pressure[v] = state[dofs[v].p];
        }
    };
    int newton_iterations = 0;
    callbacks.on_nonlinear_done = [&](const ts::TimeHistory&, const ts::NewtonReport& newton) {
        newton_iterations += newton.iterations;
    };
    if (monitor_pressure) {
        callbacks.on_step_accepted = [&](const ts::TimeHistory&) {
            pressure_history.observe(*mesh, stage_pressure, stage_time, t0 + end_time);
        };
    }
    const auto report = ts::TimeLoop(options).run(transient, *factory, *linear, history, callbacks);
    if (!report.success || report.steps_taken != steps) {
        throw std::runtime_error("Incomplete manufactured solution run: " + report.message);
    }
    EXPECT_NEAR(report.final_time, t0 + end_time, 1e-12);
    EXPECT_NEAR(stage_time, t0 + end_time - (1.0 - ga.alpha_f) * dt, 1e-12);
    expectCompiled(system);
    if (stabilization.method == ns::NavierStokesStabilization::DynamicASGS) {
        expectCompiledDispatch(system, "equations");
    }

    const auto endpoint = history.uPrevSpan();
    std::vector<ns_mms::Vector> velocity;
    std::vector<double> endpoint_pressure;
    for (const auto& d : dofs) {
        velocity.push_back({endpoint[d.ux], endpoint[d.uy]});
        endpoint_pressure.push_back(endpoint[d.p]);
    }
    auto error = ns_mms::measureErrors(*mesh, velocity, stage_pressure, report.final_time, stage_time);
    const auto spatial = ns_mms::checkPressure(error.nodal_pressure_error, stage_pressure, n);
    const auto endpoint_error =
        ns_mms::measureErrors(*mesh, velocity, endpoint_pressure, report.final_time, report.final_time);
    return {std::move(error), spatial, pressure_history.peak, pressure_history.late_peak,
            endpoint_error.pressure_l2, newton_iterations, start, std::move(velocity), stage_pressure};
}

Result solve(int n, int steps, bool monitor_pressure = false, const Stabilization& stabilization = {})
{
    return solve(ManufacturedRun{.n = n, .steps = steps, .monitor_pressure = monitor_pressure, .stabilization = stabilization});
}

using FourNorms = std::array<double, 4>;

FourNorms norms(const ErrorNorms& error)
{
    return {error.velocity_l2, error.velocity_h1, error.pressure_l2, error.divergence_l2};
}

void printRow(const char* kind, int n, double dt, const FourNorms& values)
{
    std::ostringstream row;
    row << std::setprecision(10) << kind << ' ' << n << ' ' << dt;
    for (double value : values) {
        row << ' ' << value;
        EXPECT_TRUE(std::isfinite(value));
    }
    std::cout << row.str() << '\n';
}

FourNorms rates(const FourNorms& coarse, const FourNorms& fine)
{
    FourNorms result;
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = std::log2(coarse[i] / fine[i]);
    }
    return result;
}

void expectSimplexGradDivWork(int dim, const std::vector<real_t>& coordinates,
                              const std::vector<std::vector<index_t>>& orderings,
                              double measure, double expected_tau_c, bool cut = false,
                              double mass_scale = 1.0, double frequency_squared_floor = 1e-12)
{
    const CellShape shape{dim == 2 ? CellFamily::Triangle : CellFamily::Tetra, dim + 1, 1};
    const auto element = dim == 2 ? FE::ElementType::Triangle3 : FE::ElementType::Tetra4;
    const double viscosity = mass_scale * 0.00088733;
    for (const auto& vertices : orderings) {
        SCOPED_TRACE(::testing::PrintToString(vertices));
        auto base = std::make_shared<MeshBase>();
        base->build_from_arrays(dim, coordinates, {0, dim + 1}, vertices, {shape});
        base->finalize();
        auto mesh = create_mesh(base);
        FE::systems::FESystem system(mesh);
        auto scalar = std::make_shared<FE::spaces::H1Space>(element, 1);
        auto velocity = std::make_shared<FE::spaces::ProductSpace>(scalar, dim);
        ns::IncompressibleNavierStokesVMSOptions options;
        options.density = mass_scale * 997.0;
        options.stabilization_epsilon = frequency_squared_floor;
        options.viscosity = viscosity;
        options.enable_convection = false;
        options.enable_vms = true;
        options.jit_policy.enable = true;
        options.jit_policy.enable_was_explicitly_set = true;
        std::optional<FE::level_set::CutGeometry> geometry;
        std::vector<double> nodal_phi;
        FE::FieldId phi = FE::INVALID_FIELD_ID;
        if (cut) {
            // Retain x < h_x/2. Its fraction of the parent measure is 1 - 2^(-dim).
            for (int node = 0; node <= dim; ++node) {
                nodal_phi.push_back(coordinates[node * dim] - 0.5 * coordinates[dim]);
            }
            const auto field = base->attach_field(EntityKind::Vertex, "phi", FieldScalarType::Float64, 1);
            std::copy(nodal_phi.begin(), nodal_phi.end(), base->field_data_as<real_t>(field));
            phi = system.addField({.name = "phi", .space = scalar,
                                   .source_kind = FE::systems::FieldSourceKind::PrescribedData});
            constexpr int marker = 27190;
            geometry = FE::level_set::cutGeometry(system, *mesh, {.level_set_field_name = "phi",
                .domain_id = "half_leg", .interface_marker = marker});
            (void)geometry->side(FE::forms::CutVolumeSide::Negative);
            options.free_surface.push_back({.implementation = ns::FreeSurfaceImplementation::UnfittedLevelSet,
                .interface_marker = marker, .level_set_field_name = "phi", .generated_interface_domain_id = "half_leg",
                .active_domain = ns::FreeSurfaceActiveDomain::LevelSetNegative, .surface_tension = 0.0,
                .small_cut_aggregation = false});
        } else {
            options.node_pressure_constraints.id_type =
                ns::IncompressibleNavierStokesVMSOptions::NodePressureConstraintIdType::LocalVertexId;
            options.node_pressure_constraints.values = {{.node_id = 0, .pressure = 0.0}};
        }
        ns::IncompressibleNavierStokesVMSModule(velocity, scalar, std::move(options)).registerOn(system);
        system.setup();
        if (geometry) {
            std::vector<double> coefficients(system.fieldDofHandler(phi).getNumDofs());
            (void)system.projectMeshVertexValuesToFieldCoefficients(phi, nodal_phi, 1, coefficients);
            system.setPrescribedFieldCoefficients(phi, coefficients);
            (void)geometry->refresh();
        }

        // u = x/dim has unit divergence and zero strong momentum residual at constant time.
        const auto u = system.findFieldByName("u");
        const auto* map = system.fieldDofHandler(u).getEntityDofMap();
        ASSERT_NE(map, nullptr);
        const auto n = system.dofHandler().getNumDofs();
        std::vector<double> values(n, 0.0);
        for (const auto vertex : vertices) {
            const auto x = mesh->get_vertex_coords(vertex);
            const auto dofs = map->getVertexDofs(vertex);
            ASSERT_EQ(dofs.size(), dim);
            for (int i = 0; i < dim; ++i) {
                values[system.fieldDofOffset(u) + dofs[i]] = x[i] / dim;
            }
        }
        FE::systems::SystemStateView state;
        state.dt = 0.001;
        state.u = state.u_prev = values;
        const auto time = FE::systems::BackwardDifferenceIntegrator().buildContext(1, state);
        state.time_integration = &time;
        FE::systems::AssemblyRequest request;
        request.op = "equations";
        request.want_vector = true;
        FE::assembly::DenseVectorView residual(n);
        const auto result = system.assemble(request, state, nullptr, &residual);
        ASSERT_TRUE(result.success) << result.error_message;
        if (cut) {
            EXPECT_FALSE(system.operatorDefinition("equations").cut_volumes.empty());
        } else {
            expectCompiled(system);
        }

        // Testing the momentum residual with u gives integral(2 mu / dim + tau_C).
        const double work = std::inner_product(values.begin(), values.end(), residual.data().begin(), 0.0);
        EXPECT_NEAR(work / measure - 2.0 * viscosity / dim, expected_tau_c, 1.0e-8);
    }
}

TEST(NavierStokesVMSManufactured, BulkIntegrandsInferTheCellFromACompositeTestField)
{
    using FE::forms::FormExpr;
    using FE::forms::FunctionalFormKernel;
    using IntegrandsBuilder = ns::NavierStokesVMSIntegrands (*)(
        const ns::NavierStokesTerms&, const ns::NavierStokesVMSSettings&);
    static_assert(std::is_same_v<decltype(&ns::navierStokesVMSIntegrands), IntegrandsBuilder>);
    const IntegrandsBuilder build = &ns::navierStokesVMSIntegrands;

    auto scalar = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
    FE::systems::FESystem system(makeSquare(1));
    const auto field = system.addField({.name = "p", .space = scalar, .components = 1});
    system.setup();
    FE::assembly::FunctionalAssembler assembler;
    assembler.setMesh(system.meshAccess());
    assembler.setSpace(*scalar);
    assembler.setDofMap(system.fieldDofHandler(field).getDofMap());
    assembler.setTimeStep(1.0);

    const auto zero = FormExpr::constant(0.0);
    const auto one = FormExpr::constant(1.0);
    const auto zero_vector = FormExpr::asVector({zero, zero});
    const auto x = FormExpr::coordinate().component(0);
    // A symbolic field can be constructed before the caller has chosen an element.
    const FE::forms::SpaceSignature vector_space{.space_type = FE::spaces::SpaceType::Product,
        .field_type = FE::FieldType::Vector, .value_dimension = 2};
    const auto u = FormExpr::trialFunction(vector_space, "u");
    const auto pressure_work = [&](const FormExpr& v) {
        const ns::NavierStokesTerms terms{u, x, v, x, one, one, zero_vector, 2};
        const auto r = build(terms, {.convection = false, .ct_m = 0.0, .ct_c = 1.0, .epsilon = 1.0});
        FunctionalFormKernel kernel(r.pspg_pressure_gradient, FunctionalFormKernel::Domain::Cell,
                                    FE::assembly::RequiredData::BasicGeometry);
        return assembler.assembleScalar(kernel);
    };
    // With p = q = x, the pressure work integrates 1/sqrt(1 + G:G).
    // The two unit-square triangles both have G:G = (4 + 1 + 1 + 4) / 3.
    auto triangle = vector_space;
    triangle.element_type = FE::ElementType::Triangle3;
    EXPECT_NEAR(pressure_work(FormExpr::constant(2.0) * FormExpr::testFunction(triangle)),
                std::sqrt(3.0 / 13.0), 1e-12);
    // An unspecified element uses the original chart metric, with G:G = 7 on both triangles.
    EXPECT_NEAR(pressure_work(FormExpr::testFunction(vector_space)), 1.0 / std::sqrt(8.0), 1e-12);
}

TEST(NavierStokesVMSManufactured, TranslatingShearHasZeroAccelerationInEachHistoryFrame)
{
    using Context = FE::assembly::AssemblyContext;
    using FE::forms::FormExpr;
    using FE::forms::FunctionalFormKernel;
    constexpr FE::FieldId velocity_id = 0;
    constexpr double speed = 3.0, shear = 2.0, previous_step = 0.025;
    const auto scalar = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
    const FE::spaces::ProductSpace velocity_space(scalar, 2);
    const auto u = FormExpr::discreteField(velocity_id, velocity_space, "u");
    const auto zero = FormExpr::constant(0.0), one = FormExpr::constant(1.0);
    const ns::NavierStokesTerms terms{u, zero, FormExpr::asVector({zero, one}), zero,
                                      one, zero, FormExpr::asVector({zero, zero}), 2};
    const auto momentum = [&](bool moving) {
        const auto forms = ns::navierStokesVMSIntegrands(terms,
            {.ale = moving, .moving_control_volume = moving, .conservative_transport = moving, .vms = false});
        return FunctionalFormKernel(forms.galerkin_momentum, FunctionalFormKernel::Domain::Cell,
                                    FE::assembly::RequiredData::None);
    };
    auto eulerian = momentum(false), moving = momentum(true);

    // u = (speed, shear * (x - speed*t)) has zero material acceleration.
    // The vertical momentum residual is constant, so the triangle centroid integrates it exactly.
    constexpr double area = 0.5, x = 1.0 / 3.0;
    const std::array<Context::Vector3D, 1> points{{{x, x, 0.0}}};
    const std::array weights{area};
    // Retaining the fixed-coordinate rate with material history contributes
    // -speed*shear*(1 - alpha_m/gamma) for the halved, unchanged and doubled steps.
    const std::array<std::pair<double, double>, 3> rate_controls{{
        {0.0125, 1.2}, {0.025, 1.5}, {0.05, 12.0 / 7.0}}};
    for (const auto& [step, expected_wrong_rate] : rate_controls) {
        SCOPED_TRACE(step);
        const auto parameters = ts::utils::generalizedAlphaFirstOrderForStep(rho_inf, previous_step, step);
        const ts::GeneralizedAlphaFirstOrderIntegrator integrator({.alpha_m = parameters.alpha_m,
            .alpha_f = parameters.alpha_f, .gamma = parameters.gamma, .history_rate_order = 0});
        const double elapsed = parameters.alpha_f * step;
        const std::array<Context::Vector3D, 1> stage{{{speed, shear * (x - speed * elapsed), 0.0}}};
        std::array<Context::Matrix3x3, 1> gradient{};
        gradient[0][1][0] = shear;

        // A frame moving at fraction*u has old x-coordinate x - fraction*speed*elapsed.
        const auto acceleration = [&](double history_fraction, double rate_fraction, double convection_fraction) {
            const std::array<Context::Vector3D, 1> old{{{speed, shear * (x - history_fraction * speed * elapsed), 0.0}}};
            const std::array<Context::Vector3D, 1> rate{{{0.0, shear * speed * (rate_fraction - 1.0), 0.0}}};
            const std::array<std::span<const FE::Real>, 2> history{old[0], rate[0]};
            FE::systems::SystemStateView state;
            state.dt = step;
            state.dt_prev = previous_step;
            state.u_history = history;
            const auto time = integrator.buildContext(1, state);
            Context context;
            context.configure(0, *scalar, *scalar, FE::assembly::RequiredData::None);
            context.reserve(3, 1, 2);
            context.setQuadratureData(points, weights);
            context.setPhysicalPoints(points);
            context.setIntegrationWeights(weights);
            context.setTimeIntegrationContext(&time);
            context.setFieldSolutionVector(velocity_id, 2, stage, gradient);
            context.setFieldPreviousSolutionVectorK(velocity_id, 1, 2, old);
            context.setFieldPreviousSolutionVectorK(velocity_id, 2, 2, rate);
            const std::array<Context::Vector3D, 1> map_velocity{{
                {convection_fraction * speed, convection_fraction * stage[0][1], 0.0}}};
            std::array<Context::Matrix3x3, 1> map_gradient{};
            map_gradient[0][1][0] = convection_fraction * shear;
            context.setMeshVelocities(map_velocity);
            context.setMeshVelocityJacobians(map_gradient);
            auto& kernel = convection_fraction == 0.0 ? eulerian : moving;
            return kernel.evaluateCellTotal(context) / area;
        };

        for (const double fraction : {0.0, 0.5, 1.0}) {
            EXPECT_NEAR(acceleration(fraction, fraction, fraction), 0.0, 1e-12) << "frame fraction " << fraction;
        }
        EXPECT_NEAR(acceleration(1.0, 1.0, 0.0), speed * shear, 1e-12);
        EXPECT_NEAR(acceleration(1.0, 0.0, 1.0), expected_wrong_rate, 1e-12);
    }
}

TEST(NavierStokesVMSManufactured, QuadraticConvectionIntegratesPolynomialWork)
{
    const std::vector<std::vector<index_t>> cells{{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 1, 2, 3}};
    for (const bool jit : {false, true}) {
        for (const auto& vertices : cells) {
            const bool quad = vertices.size() == 4;
            const auto type = quad ? FE::ElementType::Quad4 : FE::ElementType::Triangle3;
            SCOPED_TRACE(::testing::Message() << "jit=" << jit << " vertices="
                                              << ::testing::PrintToString(vertices));
            auto base = std::make_shared<MeshBase>();
            if (quad) {
                base->build_from_arrays(2, {0, 0, 1, 0, 1, 1, 0, 1}, {0, 4}, vertices, {{CellFamily::Quad, 4, 1}});
            } else {
                base->build_from_arrays(2, {0, 0, 1, 0, 0, 1}, {0, 3}, vertices, {{CellFamily::Triangle, 3, 1}});
            }
            base->finalize();
            auto mesh = create_mesh(base);
            FE::systems::FESystem system(mesh);
            auto p2 = std::make_shared<FE::spaces::H1Space>(type, 2);
            auto p1 = std::make_shared<FE::spaces::H1Space>(type, 1);
            auto velocity = std::make_shared<FE::spaces::ProductSpace>(p2, 2);
            ns::IncompressibleNavierStokesVMSOptions options;
            options.density = 1;
            options.viscosity = 0.1;
            options.enable_vms = false;
            options.enable_convection = true;
            options.jit_policy.enable = jit;
            options.jit_policy.enable_was_explicitly_set = true;
            ns::IncompressibleNavierStokesVMSModule(velocity, p1, std::move(options)).registerOn(system);
            system.setup();

            const auto u = system.findFieldByName("u");
            const auto cell_dofs = system.fieldDofHandler(u).getCellDofs(0);
            const auto offset = system.fieldDofOffset(u);
            const auto n = system.dofHandler().getNumDofs();
            std::vector<double> direction(n, 0), test(n, 0), local;
            const auto a = mesh->get_vertex_coords(vertices[0]);
            const auto b = mesh->get_vertex_coords(vertices[1]);
            const auto c = mesh->get_vertex_coords(vertices[2]);
            using Point = FE::spaces::FunctionSpace::Value;
            velocity->interpolate([&](const Point& xi) {
                if (quad) {
                    const double x = (1 + xi[0]) / 2, y = (1 + xi[1]) / 2;
                    return Point{x * y * y, 0, 0};
                }
                const double x = a[0] + xi[0] * (b[0] - a[0]) + xi[1] * (c[0] - a[0]);
                const double y = a[1] + xi[0] * (b[1] - a[1]) + xi[1] * (c[1] - a[1]);
                return Point{x * x, -2 * x * y, 0};
            }, local);
            ASSERT_EQ(local.size(), cell_dofs.size());
            for (std::size_t i = 0; i < local.size(); ++i) {
                direction[offset + cell_dofs[i]] = local[i];
                if (i < local.size() / 2) test[offset + cell_dofs[i]] = local[i];
            }

            FE::systems::SystemStateView field_state;
            field_state.u = direction;
            const auto point = system.evaluateFieldAtPoint(u, field_state, {0.2, 0.3, 0}, 0);
            ASSERT_TRUE(point.has_value());
            EXPECT_NEAR((*point)[0], quad ? 0.018 : 0.04, 1e-12);
            EXPECT_NEAR((*point)[1], quad ? 0.0 : -0.12, 1e-12);

            // Adding R(u) and R(-u) isolates the quadratic term. Subtracting
            // the two Jacobians also cancels the mass and viscous tangents.
            double convection = 0, tangent = 0;
            for (const double sign : {-1., 1.}) {
                auto values = direction;
                for (auto& value : values) value *= sign;
                FE::systems::SystemStateView state;
                state.dt = 1;
                state.u = state.u_prev = values;
                const auto integration = FE::systems::BackwardDifferenceIntegrator().buildContext(1, state);
                state.time_integration = &integration;
                FE::systems::AssemblyRequest request;
                request.op = "equations";
                request.want_matrix = request.want_vector = true;
                FE::assembly::DenseMatrixView matrix(n);
                FE::assembly::DenseVectorView residual(n);
                const auto result = system.assemble(request, state, &matrix, &residual);
                ASSERT_TRUE(result.success) << result.error_message;
                for (FE::GlobalIndex i = 0; i < n; ++i) {
                    convection += 0.5 * test[i] * residual.data()[i];
                    for (FE::GlobalIndex j = 0; j < n; ++j) {
                        tangent += 0.25 * sign * test[i] * matrix.getMatrixEntry(i, j) * direction[j];
                    }
                }
            }
            // The work density is 2x⁵ on the unit triangle and x²y⁶ on the unit
            // square. Both integrals equal 1/21.
            EXPECT_NEAR(convection, 1. / 21., 2e-12);
            EXPECT_NEAR(tangent, 1. / 21., 2e-12);
        }
    }
}

// Four triangles and a quadrilateral in a row, split in blocks over two ranks:
// the rank holding only triangles takes the degree 3p = 6 of the
// quadrilateral, so every cell of either rank is integrated alike.
TEST(NavierStokesVMSManufacturedMPI, ConvectionDegreeDoesNotDependOnThePartition)
{
#if !FE_HAS_MPI
    GTEST_SKIP() << "Requires MPI";
#else
    int initialized = 0;
    MPI_Initialized(&initialized);
    int size = 1;
    if (initialized) {
        MPI_Comm_size(MPI_COMM_WORLD, &size);
    }
    if (size != 2) {
        GTEST_SKIP() << "Requires two MPI ranks";
    }
    // [0,3] x [0,1]: vertices 0-3 along y = 0 and 4-7 along y = 1.
    const std::vector<real_t> coordinates{0, 0, 1, 0, 2, 0, 3, 0, 0, 1, 1, 1, 2, 1, 3, 1};
    const std::vector<index_t> vertices{0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 6};
    const std::vector<offset_t> offsets{0, 3, 6, 9, 12, 16};
    const CellShape triangle{CellFamily::Triangle, 3, 1};
    const CellShape quad{CellFamily::Quad, 4, 1};
    auto mesh = std::make_shared<Mesh>(MeshComm(MPI_COMM_WORLD));
    mesh->build_from_arrays_global_and_partition(2, coordinates, offsets, vertices,
                                                 {triangle, triangle, triangle, triangle, quad},
                                                 PartitionHint::Cells, /*ghost_layers=*/0,
                                                 {{"partition_method", "block"}});
    FE::systems::FESystem system(mesh);
    int holds_quad = 0;
    system.meshAccess().forEachCell([&](FE::GlobalIndex cell) {
        holds_quad |= system.meshAccess().getCellType(cell) == FE::ElementType::Quad4 ? 1 : 0;
    });
    int ranks_with_quad = 0;
    MPI_Allreduce(&holds_quad, &ranks_with_quad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    ASSERT_EQ(ranks_with_quad, 1);

    const auto velocity = [](int order) {
        return std::make_shared<FE::spaces::ProductSpace>(
            std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, order), 2);
    };
    EXPECT_EQ(ns::convectionCellQuadratureDegree(system, *velocity(2)), 6);
    EXPECT_EQ(ns::convectionCellQuadratureDegree(system, *velocity(1)), 0);
#endif
}

// On a coordinate-axis simplex with leg lengths h_i, the unit-determinant
// regular-simplex metric has G_ij = (1 + delta_ij) / ((dim+1)^(1/dim) h_i h_j).
// The two tau_C values use this closed form and the 1 ms physical step.
TEST(NavierStokesVMSManufactured, GradDivWorkScalesWithTheMassUnit)
{
    // The unit right triangle has tr(G) = 4/sqrt(3) and G:G = 10/3.
    // A mass-unit change multiplies rho, mu and pressure work by the same
    // factor while nu, the step and all inverse frequencies stay fixed.
    constexpr double nu = 0.00088733 / 997.0;
    constexpr double eps = 4e6;
    const double frequency = std::sqrt(4e6 + 36 * nu * nu * (10.0 / 3) + eps);
    for (double scale : {0.125, 1.0}) {
        const double tau_c = scale * 997 * frequency * std::sqrt(3.0) / 4;
        expectSimplexGradDivWork(2, {0, 0, 1, 0, 0, 1}, {{0, 1, 2}}, 0.5, tau_c,
                                 false, scale, eps);
    }
}

TEST(NavierStokesVMSManufactured, TriangleGradDivWorkIsInvariantToVertexOrdering)
{
    expectSimplexGradDivWork(2, {0, 0, 0.025, 0, 0, 0.0125},
                             {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}},
                             0.025 * 0.0125 / 2.0, 215.85683194317019);
}

TEST(NavierStokesVMSManufactured, TetrahedronGradDivWorkIsInvariantToVertexOrdering)
{
    expectSimplexGradDivWork(3, {0, 0, 0, 0.025, 0, 0, 0, 0.0125, 0, 0, 0, 0.05},
                             {{0, 1, 2, 3}, {1, 2, 0, 3}, {2, 3, 0, 1}, {3, 0, 2, 1}},
                             0.025 * 0.0125 * 0.05 / 6.0, 188.40938681709790);
}

TEST(NavierStokesVMSManufactured, CutTetrahedronGradDivWorkUsesTheFittedCellScaleAcrossReferenceOrigins)
{
    // A cell integrated on one side of a level set uses the fitted cell's
    // scales, so that an uncut phase restriction is the fitted operator: the
    // trace of the unit-determinant metric, sum_a |grad lambda_a|^2 / 4^(1/3),
    // with sum_a |grad lambda_a|^2 = 2 sum_i h_i^-2 on an axis-aligned tetrahedron.
    constexpr double hx = 0.025, hy = 0.0125, hz = 0.05;
    const double inverse_length_squared =
        2.0 * (1.0 / (hx * hx) + 1.0 / (hy * hy) + 1.0 / (hz * hz)) / std::cbrt(4.0);
    const std::array<double, 3> h{hx, hy, hz};
    double metric_norm_squared = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double gij = (i == j ? 2.0 : 1.0) / (std::cbrt(4.0) * h[i] * h[j]);
            metric_norm_squared += gij * gij;
        }
    }
    constexpr double nu = 0.00088733 / 997.0;
    const double tau_m = 1.0 / (997.0 * std::sqrt(4.0e6 + 36.0 * nu * nu * metric_norm_squared + 1.0e-12));
    const double expected_tau_c = 1.0 / (tau_m * inverse_length_squared);
    expectSimplexGradDivWork(3, {0, 0, 0, hx, 0, 0, 0, hy, 0, 0, 0, hz},
                             {{0, 1, 2, 3}, {1, 2, 0, 3}, {2, 3, 0, 1}, {3, 0, 2, 1}},
                             (7.0 / 8.0) * hx * hy * hz / 6.0, expected_tau_c, true);
}

TEST(NavierStokesVMSManufactured, CutTractionAnchorsUniformPressureDuringUniformAcceleration)
{
    namespace fs = FE::systems;
    // The wet part of the unit reference tetrahedron lies below z = 0.4.
    auto base = std::make_shared<MeshBase>();
    base->build_from_arrays(3, {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, {0, 4}, {0, 1, 2, 3},
                            {{CellFamily::Tetra, 4, 1}});
    base->finalize();
    const double diagonal = 1.0 / std::sqrt(3.0);
    const std::array<std::array<double, 3>, 4> normals{{
        {diagonal, diagonal, diagonal}, {-1, 0, 0}, {0, -1, 0}, {0, 0, -1}}};
    for (int v = 0; v < 4; ++v) {
        const int marker = v + 1;
        base->register_label("opposite_" + std::to_string(v), marker);
        for (auto face : base->boundary_faces()) {
            const auto vertices = base->face_vertices(face);
            if (std::find(vertices.begin(), vertices.end(), v) == vertices.end()) {
                base->set_boundary_label(face, marker);
            }
        }
    }
    const std::array<double, 4> nodal_phi{-0.4, -0.4, -0.4, 0.6};
    const auto attached = base->attach_field(EntityKind::Vertex, "phi", FieldScalarType::Float64, 1);
    std::copy(nodal_phi.begin(), nodal_phi.end(), base->field_data_as<real_t>(attached));
    auto mesh = create_mesh(base);
    fs::FESystem system(mesh);
    auto scalar = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Tetra4, 1);
    auto velocity = std::make_shared<FE::spaces::ProductSpace>(scalar, 3);
    const auto phi = system.addField({.name = "phi", .space = scalar, .source_kind = fs::FieldSourceKind::PrescribedData});
    constexpr int interface_marker = 27190;
    auto geometry = FE::level_set::cutGeometry(system, *mesh, {.level_set_field_name = "phi",
        .domain_id = "slab", .interface_marker = interface_marker});
    (void)geometry.side(FE::forms::CutVolumeSide::Negative);

    // sigma = -P I for a uniform velocity.  Apply its traction on each wetted
    // exterior face and the generated cut. No pressure pin or velocity constraint.
    const auto pressure = fs::timeFunction(system, "P", [](double t) { return 1.0 + 2.0 * t; });
    ns::IncompressibleNavierStokesVMSOptions options;
    options.density = 1.0;
    options.viscosity = 0.01;
    options.enable_convection = false;
    options.has_body_force_spacetime = true;
    options.body_force_spacetime = {0.1, 0.0, fs::timeFunction(system, "az", [](double) { return 0.2; })};
    options.free_surface.push_back({.implementation = ns::FreeSurfaceImplementation::UnfittedLevelSet,
        .interface_marker = interface_marker, .level_set_field_name = "phi", .generated_interface_domain_id = "slab",
        .active_domain = ns::FreeSurfaceActiveDomain::LevelSetNegative, .external_pressure = pressure,
        .surface_tension = 0.0, .small_cut_aggregation = false});
    for (int i = 0; i < 4; ++i) {
        const auto& normal = normals[i];
        options.traction_neumann.push_back({.boundary_marker = i + 1,
            .traction = {-normal[0] * pressure, -normal[1] * pressure, -normal[2] * pressure}});
    }
    ns::IncompressibleNavierStokesVMSModule(velocity, scalar, options).registerOn(system);
    system.setup();
    std::vector<double> coefficients(system.fieldDofHandler(phi).getNumDofs());
    (void)system.projectMeshVertexValuesToFieldCoefficients(phi, nodal_phi, 1, coefficients);
    system.setPrescribedFieldCoefficients(phi, coefficients);
    (void)geometry.refresh();
    const auto u = system.findFieldByName("u");
    const auto p = system.findFieldByName("p");
    const auto n = system.dofHandler().getNumDofs();
    const auto state_at = [&](double time, double pressure_error) {
        std::vector<double> values(n);
        const std::array<double, 3> velocity_value{0.45 + 0.1 * time, -0.2, 0.35 + 0.2 * time};
        for (int vertex = 0; vertex < 4; ++vertex) {
            const auto ud = system.fieldDofHandler(u).getEntityDofMap()->getVertexDofs(vertex);
            const auto pd = system.fieldDofHandler(p).getEntityDofMap()->getVertexDofs(vertex);
            for (int i = 0; i < 3; ++i) values[system.fieldDofOffset(u) + ud[i]] = velocity_value[i];
            values[system.fieldDofOffset(p) + pd[0]] = 1.0 + 2.0 * time + pressure_error;
        }
        return values;
    };
    constexpr double dt = 0.1;
    for (double t : {0.25, 0.75}) {
        const auto previous = state_at(t - dt, 0.0);
        for (double pressure_error : {0.0, 1.0}) {
            const auto state = state_at(t, pressure_error);
            fs::SystemStateView view{.time = t, .dt = dt, .u = state, .u_prev = previous};
            const auto integration = fs::BackwardDifferenceIntegrator().buildContext(1, view);
            view.time_integration = &integration;
            fs::AssemblyRequest request;
            request.op = "equations";
            request.want_vector = true;
            FE::assembly::DenseVectorView residual(n);
            const auto assembled = system.assemble(request, view, nullptr, &residual);
            ASSERT_TRUE(assembled.success) << assembled.error_message;
            // Test with v=(x,0,0), q=0. A unit pressure error gives -|Omega_wet|.
            const auto x_dofs = system.fieldDofHandler(u).getEntityDofMap()->getVertexDofs(1);
            const double wet_volume = (1.0 - std::pow(0.6, 3)) / 6.0;
            EXPECT_NEAR(residual.getVectorEntry(system.fieldDofOffset(u) + x_dofs[0]),
                        -pressure_error * wet_volume, 1e-12);
            if (pressure_error == 0.0) {
                for (auto r : residual.data()) EXPECT_NEAR(r, 0.0, 1e-12);
            }
        }
    }
}

TEST(NavierStokesVMSManufactured, SpatialConvergence)
{
    const auto coarse = norms(solve(12, 8).error);
    const auto fine = norms(solve(24, 8).error);
    const auto order = rates(coarse, fine);
    printRow("spatial_rate", 24, final_time / 8, order);
    EXPECT_GT(order[0], 1.4);
    EXPECT_GT(order[1], 0.7);
    EXPECT_GT(order[2], 0.6);
    EXPECT_GT(order[3], 0.5);
}

TEST(NavierStokesVMSManufactured, DISABLED_SpaceTimeGrid)
{
    std::cout << "quantity N dt velocity_L2 velocity_H1 pressure_L2 divergence_L2\n";
    std::array<FourNorms, 4> previous_mesh{};
    constexpr std::array mesh_sizes{12, 24, 48};
    for (int n : mesh_sizes) {
        FourNorms previous_dt{};
        int column = 0;
        for (int steps : {2, 4, 8, 16}) {
            const double dt = final_time / steps;
            const auto error = norms(solve(n, steps).error);
            printRow("error", n, dt, error);
            if (column != 0) {
                printRow("temporal_rate", n, dt, rates(previous_dt, error));
            }
            if (n != mesh_sizes.front()) {
                printRow("spatial_rate", n, dt, rates(previous_mesh[column], error));
            }
            previous_mesh[column++] = error;
            previous_dt = error;
        }
    }
}

TEST(NavierStokesVMSManufactured, DISABLED_SmallStepPressure)
{
    // The unit bulk velocity and side length give a unit convective time.
    constexpr int n = 12;
    std::cout << "quantity N dt velocity_L2 velocity_H1 pressure_L2 divergence_L2\n"
              << "pressure_metrics N dt spatial_ripple axial_extrema largest_reversal "
                 "max_time_ripple late_max_time_ripple\n";
    for (int steps : {25, 250, 2500}) {
        const double dt = final_time / steps;
        const auto result = solve(n, steps, true);
        printRow("small_step", n, dt, norms(result.error));
        EXPECT_TRUE(std::isfinite(result.spatial.ripple));
        EXPECT_TRUE(std::isfinite(result.temporal_peak));
        std::cout << std::setprecision(10) << "pressure_ripple " << n << ' ' << dt << ' '
                  << result.spatial.ripple << ' ' << result.spatial.extrema << ' '
                  << result.spatial.largest_reversal << ' ' << result.temporal_peak << ' '
                  << result.late_temporal_peak << '\n';
    }
}

TEST(NavierStokesVMSManufactured, ContinuousInteriorPenaltyAccuracyDoesNotDegradeAtSmallSteps)
{
    // The residual VMS tau_M holds 4 ct_m^2/dt^2, so at fixed h its pressure
    // stabilization fades as dt -> 0 and the error grows (review finding
    // T-M2).  The continuous interior penalty weights hold no time step: its
    // error at dt = 1e-3 equals the one at dt = 1e-2 and stays within 2x of
    // the VMS operator with tau free of the time step (ct_m = 0).
    constexpr int n = 12;
    const Stabilization cip{.method = ns::NavierStokesStabilization::ContinuousInteriorPenalty};
    const Stabilization tau_without_dt{.ct_m = 0.0};
    const auto cip_large = norms(solve(n, 25, false, cip).error);
    const auto cip_small = norms(solve(n, 250, false, cip).error);
    const auto reference_small = norms(solve(n, 250, false, tau_without_dt).error);
    printRow("cip", n, final_time / 25, cip_large);
    printRow("cip", n, final_time / 250, cip_small);
    printRow("tau_without_dt", n, final_time / 250, reference_small);
    for (const std::size_t norm : {0u, 1u, 2u}) {   // velocity L2, H1, pressure L2
        EXPECT_LE(cip_small[norm], 1.05 * cip_large[norm]) << "norm " << norm;
    }
    EXPECT_LE(cip_small[0], 2.0 * reference_small[0]);
    EXPECT_LE(cip_small[2], 2.0 * reference_small[2]);

    // The same gate separates the default VMS operator.
    const auto vms_small = norms(solve(n, 250, false, Stabilization{}).error);
    printRow("vms", n, final_time / 250, vms_small);
    EXPECT_GT(vms_small[2], 2.0 * reference_small[2]);
}

TEST(NavierStokesVMSManufactured, ContinuousInteriorPenaltySpatialConvergence)
{
    const Stabilization cip{.method = ns::NavierStokesStabilization::ContinuousInteriorPenalty};
    const auto coarse = norms(solve(12, 8, false, cip).error);
    const auto fine = norms(solve(24, 8, false, cip).error);
    const auto order = rates(coarse, fine);
    printRow("cip_spatial_rate", 24, final_time / 8, order);
    EXPECT_GT(order[0], 1.8);   // velocity L2
    EXPECT_GT(order[1], 0.9);   // velocity H1
    EXPECT_GT(order[2], 1.4);   // pressure L2
    EXPECT_GT(order[3], 0.9);   // divergence L2
}

TEST(NavierStokesVMSManufactured, ContinuousInteriorPenaltyRefusesACutActiveDomain)
{
    // The face penalties need the interior facets of the active mesh of a cut
    // phase, which no facet domain provides yet: the option is refused there.
    namespace fs = FE::systems;
    auto base = std::make_shared<MeshBase>();
    base->build_from_arrays(3, {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, {0, 4}, {0, 1, 2, 3},
                            {{CellFamily::Tetra, 4, 1}});
    base->finalize();
    auto mesh = create_mesh(base);
    fs::FESystem system(mesh);
    auto scalar = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Tetra4, 1);
    auto velocity = std::make_shared<FE::spaces::ProductSpace>(scalar, 3);
    (void)system.addField({.name = "phi", .space = scalar, .source_kind = fs::FieldSourceKind::PrescribedData});
    constexpr int interface_marker = 27191;
    auto geometry = FE::level_set::cutGeometry(system, *mesh, {.level_set_field_name = "phi",
        .domain_id = "slab", .interface_marker = interface_marker});
    (void)geometry.side(FE::forms::CutVolumeSide::Negative);
    ns::IncompressibleNavierStokesVMSOptions options;
    options.density = 1.0;
    options.viscosity = 0.01;
    options.enable_convection = false;
    options.stabilization = ns::NavierStokesStabilization::ContinuousInteriorPenalty;
    options.free_surface.push_back({.implementation = ns::FreeSurfaceImplementation::UnfittedLevelSet,
        .interface_marker = interface_marker, .level_set_field_name = "phi", .generated_interface_domain_id = "slab",
        .active_domain = ns::FreeSurfaceActiveDomain::LevelSetNegative, .surface_tension = 0.0,
        .small_cut_aggregation = false});
    try {
        ns::IncompressibleNavierStokesVMSModule(velocity, scalar, options).registerOn(system);
        ADD_FAILURE() << "the continuous interior penalty was accepted on a cut active domain";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("continuous interior penalty"), std::string::npos) << error.what();
    }
}

TEST(NavierStokesVMSManufactured, DISABLED_StabilizationSmallStepSweep)
{
    constexpr int n = 12;
    const Stabilization cip{.method = ns::NavierStokesStabilization::ContinuousInteriorPenalty};
    const Stabilization frozen{.ct_m = 0.0};
    const Stabilization vms{};
    std::cout << "quantity N dt velocity_L2 velocity_H1 pressure_L2 divergence_L2\n";
    for (int steps : {25, 250, 2500}) {
        const double dt = final_time / steps;
        printRow("cip", n, dt, norms(solve(n, steps, false, cip).error));
        printRow("vms_tau_without_dt", n, dt, norms(solve(n, steps, false, frozen).error));
        printRow("vms", n, dt, norms(solve(n, steps, false, vms).error));
    }
}

TEST(NavierStokesVMSManufactured, DISABLED_ContinuousInteriorPenaltyCoefficientSweep)
{
    constexpr int n = 12;
    constexpr int steps = 250;
    std::cout << "quantity gamma_b gamma_d gamma_p velocity_L2 velocity_H1 pressure_L2 divergence_L2\n";
    for (const double gp : {0.001, 0.003, 0.01, 0.03}) {
        for (const double gb : {0.003, 0.01, 0.03}) {
            Stabilization cip{.method = ns::NavierStokesStabilization::ContinuousInteriorPenalty};
            cip.penalty = {.streamline = gb, .divergence = 0.01, .pressure = gp};
            const auto e = norms(solve(n, steps, false, cip).error);
            std::cout << "sweep " << gb << ' ' << 0.01 << ' ' << gp << ' ' << e[0] << ' ' << e[1] << ' ' << e[2]
                      << ' ' << e[3] << '\n';
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic subgrid scales (Stabilization_method = DynamicASGS)
// ---------------------------------------------------------------------------

const Stabilization dynamic_subscales{.method = ns::NavierStokesStabilization::DynamicASGS};

void printSubscaleRow(const char* kind, double dt, double end_time, const Result& result)
{
    std::cout << std::setprecision(10) << kind << " dt=" << dt << " T=" << end_time
              << " velocity_L2=" << result.error.velocity_l2 << " velocity_H1=" << result.error.velocity_h1
              << " stage_pressure_L2=" << result.error.pressure_l2
              << " endpoint_pressure_L2=" << result.endpoint_pressure_l2
              << " divergence_L2=" << result.error.divergence_l2 << " newton=" << result.newton_iterations << '\n';
}

// The owner's small-step gate (phase 3 (b)): the residual VMS tau_M holds
// 4 ct_m^2/dt^2, so at fixed h its pressure control fades as dt -> 0 (spec
// section 3: e_u 0.2035, e_p 0.3793 at dt = 1e-4).  The dynamic subscale's
// damping holds no time step and its history keeps the pressure control: at
// dt = 1e-4 the errors stay within twice the operator with tau free of the
// time step (0.0083 / 0.0045), and they settle as dt -> 0 (dt = 1e-4 against
// 1e-5 at the matched time 0.025).  The default VMS fails the same gate.
TEST(NavierStokesVMSManufactured, DynamicSubgridScalesAccuracyDoesNotDegradeAtSmallSteps)
{
    constexpr int n = 12;
    constexpr double matched_time = 0.025;
    for (const int steps : {25, 250}) {
        printSubscaleRow("dasgs", final_time / steps, final_time,
                         solve(ManufacturedRun{.n = n, .steps = steps, .stabilization = dynamic_subscales}));
    }
    const auto small = solve(ManufacturedRun{.n = n, .steps = 2500, .stabilization = dynamic_subscales});
    printSubscaleRow("dasgs", final_time / 2500, final_time, small);
    EXPECT_LE(small.error.velocity_l2, 0.0166);
    EXPECT_LE(small.error.pressure_l2, 0.0090);

    const auto matched = solve(ManufacturedRun{.n = n, .steps = 250, .end_time = matched_time,
                                               .stabilization = dynamic_subscales});
    const auto smaller = solve(ManufacturedRun{.n = n, .steps = 2500, .end_time = matched_time,
                                               .stabilization = dynamic_subscales});
    printSubscaleRow("dasgs", matched_time / 250, matched_time, matched);
    printSubscaleRow("dasgs", matched_time / 2500, matched_time, smaller);
    EXPECT_LE(std::abs(smaller.error.velocity_l2 / matched.error.velocity_l2 - 1.0), 0.25);
    EXPECT_LE(std::abs(smaller.error.pressure_l2 / matched.error.pressure_l2 - 1.0), 0.25);

    const auto vms = solve(ManufacturedRun{.n = n, .steps = 2500});
    printSubscaleRow("vms", final_time / 2500, final_time, vms);
    EXPECT_TRUE(vms.error.velocity_l2 > 0.0166 || vms.error.pressure_l2 > 0.0090)
        << "the default VMS passes the small-step gate it is known to fail";
}

/// A DynamicASGS system on the unit square (Tri3 cells of degree @p order,
/// equal-order pressure) with the additive terms of its bulk residual
/// installed as term operators of the row-wise consistency harness.
struct SubscaleModel {
    std::shared_ptr<Mesh> mesh;
    std::unique_ptr<FE::systems::FESystem> system;
    std::shared_ptr<FE::spaces::FunctionSpace> scalar;
    std::shared_ptr<FE::spaces::ProductSpace> velocity;
    FE::FieldId u{FE::INVALID_FIELD_ID}, p{FE::INVALID_FIELD_ID}, z{FE::INVALID_FIELD_ID};
    std::vector<FE::systems::OperatorTag> terms;
    std::size_t n{0};
};

struct SubscaleSetup {
    int cells{4};
    int order{1};
    double rho{1.0};
    double mu{0.01};
    std::array<FE::forms::FormExpr, 2> force{};   // body acceleration
    std::array<FE::forms::FormExpr, 2> wall{};    // strong velocity values on the boundary
};

std::unique_ptr<SubscaleModel> buildSubscaleModel(const SubscaleSetup& setup)
{
    using namespace FE::forms;
    auto m = std::make_unique<SubscaleModel>();
    m->mesh = makeSquare(setup.cells);
    m->system = std::make_unique<FE::systems::FESystem>(m->mesh);
    m->scalar = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, setup.order);
    m->velocity = std::make_shared<FE::spaces::ProductSpace>(m->scalar, 2);
    ns::IncompressibleNavierStokesVMSOptions options;
    options.density = setup.rho;
    options.viscosity = setup.mu;
    options.enable_convection = true;
    options.enable_vms = true;
    options.stabilization = ns::NavierStokesStabilization::DynamicASGS;
    options.jit_policy.enable = true;
    options.jit_policy.enable_was_explicitly_set = true;
    options.has_body_force_spacetime = true;
    options.body_force_spacetime = {setup.force[0], setup.force[1], 0.0};
    options.velocity_dirichlet = {{.boundary_marker = boundary_marker, .value = {setup.wall[0], setup.wall[1], 0.0}}};
    options.node_pressure_constraints.id_type = ns::IncompressibleNavierStokesVMSOptions::
        NodePressureConstraintIdType::LocalVertexId;
    options.node_pressure_constraints.values = {{.node_id = 0, .pressure = 0.0}};
    ns::IncompressibleNavierStokesVMSModule(m->velocity, m->scalar, options).registerOn(*m->system);

    auto& system = *m->system;
    m->u = system.findFieldByName("u");
    m->p = system.findFieldByName("p");
    m->z = system.findFieldByName("u_subscale");
    if (m->z == FE::INVALID_FIELD_ID) {
        throw std::runtime_error("DynamicASGS registered no subscale field 'u_subscale'");
    }
    // The terms of the residual the module installed, from the same integrands.
    const auto& z_space = *system.fieldRecord(m->z).space;
    const auto u = StateField(m->u, *m->velocity, "u");
    const auto v = TestField(m->u, *m->velocity, "v");
    const auto p = StateField(m->p, *m->scalar, "p");
    const auto q = TestField(m->p, *m->scalar, "q");
    const auto z = StateField(m->z, z_space, "u_subscale");
    const auto w = TestField(m->z, z_space, "w");
    const auto rho = FormExpr::constant(setup.rho);
    const auto mu = FormExpr::constant(setup.mu);
    const auto f = FormExpr::asVector({setup.force[0], setup.force[1]});
    const auto damping = ns::dynamicSubscaleDampingCoefficients(FE::ElementType::Triangle3, setup.order);
    const auto r = ns::navierStokesVMSIntegrands(
        {u, p, v, q, rho, mu, f, 2},
        {.stabilization = ns::NavierStokesStabilization::DynamicASGS,
         .dynamic_subscale = {.z = z, .w = w, .damping = damping.value()}});
    // Additive terms, split finer than the integrands where the pieces of one
    // integrand cancel pointwise on the exact solution: the divergence by
    // component and the strong residual of the subscale row by operator.
    const auto half = FormExpr::constant(0.5);
    const auto& closure = r.dynamic_subscale.value();
    std::vector<FormExpr> terms{
        (rho * inner(dt(u + z), v)).dx(),
        r.convection.dx(),
        (FormExpr::constant(2.0) * mu * inner(symgrad(u), symgrad(v))).dx(),
        r.pressure.dx(),
        r.forcing.dx(),
        (q * component(grad(u), 0, 0)).dx(),
        (q * component(grad(u), 1, 1)).dx(),
        closure.coarse_correction.at(0),
        closure.coarse_correction.at(1),
        closure.subscale_rate,
        inner(rho * (advect(u, u) + half * div(u) * u), w).dx(),
        inner(-div(FormExpr::constant(2.0) * mu * symgrad(u)), w).dx(),
        inner(grad(p), w).dx(),
        inner(-rho * f, w).dx(),
        closure.subscale_damping};
    m->terms = FE::analysis::installTermOperators(system, "dasgs_term", terms);
    system.setup();
    m->n = static_cast<std::size_t>(system.dofHandler().getNumDofs());
    return m;
}

/// Values of exact fields at the DOFs of the velocity and pressure (by
/// interpolation on each cell); the subscale is zero.
using PointValue = std::function<std::array<double, 2>(double x, double y, double t)>;
using PointScalar = std::function<double(double x, double y, double t)>;

void interpolateFields(const SubscaleModel& m, double t, const PointValue& velocity, const PointScalar& pressure,
                       std::span<FE::Real> dofs)
{
    std::fill(dofs.begin(), dofs.end(), 0.0);
    using Point = FE::spaces::FunctionSpace::Value;
    const auto& base = m.mesh->base();
    std::vector<FE::Real> local;
    for (index_t cell = 0; cell < static_cast<index_t>(base.n_cells()); ++cell) {
        const auto* vertices = base.cell_vertices_span(cell).first;
        const auto a = m.mesh->get_vertex_coords(vertices[0]);
        const auto b = m.mesh->get_vertex_coords(vertices[1]);
        const auto c = m.mesh->get_vertex_coords(vertices[2]);
        const auto at = [&](const Point& xi) {
            return std::array<double, 2>{a[0] + xi[0] * (b[0] - a[0]) + xi[1] * (c[0] - a[0]),
                                         a[1] + xi[0] * (b[1] - a[1]) + xi[1] * (c[1] - a[1])};
        };
        m.velocity->interpolate([&](const Point& xi) {
            const auto x = at(xi);
            const auto value = velocity(x[0], x[1], t);
            return Point{value[0], value[1], 0.0};
        }, local);
        auto cell_dofs = m.system->fieldDofHandler(m.u).getCellDofs(cell);
        auto offset = m.system->fieldDofOffset(m.u);
        for (std::size_t i = 0; i < local.size(); ++i) dofs[offset + cell_dofs[i]] = local[i];
        m.scalar->interpolate([&](const Point& xi) {
            const auto x = at(xi);
            return Point{pressure(x[0], x[1], t), 0.0, 0.0};
        }, local);
        cell_dofs = m.system->fieldDofHandler(m.p).getCellDofs(cell);
        offset = m.system->fieldDofOffset(m.p);
        for (std::size_t i = 0; i < local.size(); ++i) dofs[offset + cell_dofs[i]] = local[i];
    }
}

FE::analysis::RowConsistencyReport checkSubscaleRows(SubscaleModel& m, const FE::analysis::ExactDiscreteTrajectory& exact,
                                                     ts::SchemeKind scheme, double k)
{
    ts::TimeLoopOptions loop;
    loop.scheme = scheme;
    loop.dt = k;
    loop.generalized_alpha_rho_inf = rho_inf;
    const auto step = ts::stepIntegrationForStep(loop, 1, k, k);
    FE::systems::TransientSystem transient(*m.system, step.integrator);
    FE::analysis::ConsistencyStep consistency;
    consistency.step_start_time = 0.35;
    consistency.step = k;
    consistency.previous_steps = {k, k};
    consistency.stage_map = step.stage_map;
    FE::analysis::RowConsistencyOptions options;
    options.residual_operator = "equations";
    options.term_operators = m.terms;
    return FE::analysis::checkRowConsistency(transient, exact, consistency, options);
}

void printRowReport(const std::string& label, const FE::analysis::RowConsistencyReport& report)
{
    std::cout << std::setprecision(3) << "rows " << label << " max_scaled=" << report.max_scaled_residual
              << " term_sum_defect=" << report.term_sum_defect;
    for (const auto& field : report.fields) {
        std::cout << ' ' << field.name << "=" << field.max_scaled_residual << " (checked " << field.checked_rows
                  << ", without scale " << field.rows_without_scale << ")";
    }
    std::cout << '\n';
    for (const auto& field : report.fields) {
        std::cout << "  worst " << field.name << " row " << field.worst_row << " residual " << field.worst_residual
                  << " scale " << field.worst_scale << '\n';
    }
}

// Phase 3 (a): u = (s0 y + e x + kappa x y + s2 y^2, b0 + b1 t - e y -
// kappa y^2 / 2), p = (c0 + c1 t) x and z = 0 solve the equations with the
// matching load; linear in t, they are exact for BDF2 and the carried-rate
// generalized-alpha step.  Every row of the installed operator (velocity,
// pressure and subscale rows) vanishes to round off, at a large and a small
// step.  Cases: the plain shear of the gate (e = kappa = s2 = 0; its
// continuity terms vanish one by one, so the pressure rows hold no term and
// are reported, not scaled), a strained shear (e != 0) and a quadratic shear
// (degree-2 velocity, D u = (2 mu s2, -mu kappa) exercises the stress
// divergence of the subscale row; kappa makes the divergence terms vary, so
// that they do not vanish against the zero-mean vertex functions of degree 2).
TEST(NavierStokesVMSManufactured, DynamicSubgridScalesRowsVanishOnARepresentableSolution)
{
    using FE::forms::FormExpr;
    constexpr double s0 = 0.7, b0 = 0.3, b1 = -0.4, c0 = 0.25, c1 = 0.6, rho = 1.3, mu = 0.02;
    const auto x = FE::forms::component(FE::forms::x(), 0);
    const auto y = FE::forms::component(FE::forms::x(), 1);
    const auto t = FE::forms::t();
    const auto c = [](double value) { return FormExpr::constant(value); };
    struct Case {
        const char* name;
        int order;
        double strain;
        double bend;
        double shear;
    };
    for (const Case& shape : {Case{"plain_shear", 1, 0.0, 0.0, 0.0}, Case{"strained_shear", 1, 0.45, 0.0, 0.0},
                              Case{"quadratic_shear", 2, 0.45, 0.35, 0.5}}) {
        const double e = shape.strain, kappa = shape.bend, s2 = shape.shear;
        SCOPED_TRACE(shape.name);
        SubscaleSetup setup{.order = shape.order, .rho = rho, .mu = mu};
        const auto lateral = c(b0) + c(b1) * t - c(e) * y - c(0.5 * kappa) * y * y;
        const auto stream = c(s0) * y + c(e) * x + c(kappa) * x * y + c(s2) * y * y;
        setup.force = {stream * (c(e) + c(kappa) * y) + lateral * (c(s0) + c(kappa) * x + c(2.0 * s2) * y) -
                           c(2.0 * s2 * mu / rho) + (c(c0) + c(c1) * t) / c(rho),
                       c(b1) - (c(e) + c(kappa) * y) * lateral + c(kappa * mu / rho)};
        setup.wall = {stream, lateral};
        auto m = buildSubscaleModel(setup);
        FE::analysis::ExactDiscreteTrajectory exact;
        const auto* model = m.get();
        exact.state = [model, e, kappa, s2](double time, std::span<FE::Real> dofs) {
            interpolateFields(*model, time,
                [e, kappa, s2](double px, double py, double tt) {
                    return std::array<double, 2>{s0 * py + e * px + kappa * px * py + s2 * py * py,
                                                 b0 + b1 * tt - e * py - 0.5 * kappa * py * py};
                },
                [](double px, double, double tt) { return (c0 + c1 * tt) * px; }, dofs);
        };
        exact.rate = [model](double time, std::span<FE::Real> dofs) {
            interpolateFields(*model, time,
                [](double, double, double) { return std::array<double, 2>{0.0, b1}; },
                [](double px, double, double) { return c1 * px; }, dofs);
        };
        for (const auto scheme : {ts::SchemeKind::BDF2, ts::SchemeKind::GeneralizedAlpha}) {
            for (const double k : {0.1, 1e-4}) {
                const auto report = checkSubscaleRows(*m, exact, scheme, k);
                const std::string label = std::string(shape.name) + ' ' +
                                          (scheme == ts::SchemeKind::BDF2 ? "bdf2" : "ga") + " k=" +
                                          std::to_string(k);
                printRowReport(label, report);
                // The row scale sums absolute element contributions.  Degree-2
                // vertex functions have zero mean, so on those rows the terms
                // cancel inside each element and the scale falls below the
                // size of the pointwise products: the pressure and subscale
                // rows of degree 2 hold 1e-12 (their round-off measured
                // 2.8e-13; a missing D u leaves O(1)), every other row 100 eps.
                constexpr double eps100 = 100.0 * std::numeric_limits<double>::epsilon();
                EXPECT_LE(report.term_sum_defect, shape.order == 1 ? eps100 : 1e-12) << label;
                ASSERT_EQ(report.fields.size(), 3u);
                for (const auto& field : report.fields) {
                    EXPECT_GT(field.checked_rows, 0) << label << ' ' << field.name;
                    if (field.field == m->p && e == 0.0) {
                        // No continuity term is nonzero: the rows are round-off sums of zeros.
                        double worst = 0.0;
                        for (auto row = field.first_row; row < field.first_row + field.rows; ++row) {
                            worst = std::max(worst, std::abs(report.residual[static_cast<std::size_t>(row)]));
                        }
                        std::cout << "rows " << label << " p (no nonzero term) max |r| = " << worst << '\n';
                        EXPECT_LE(worst, 1e-15) << label;
                        continue;
                    }
                    const double tolerance = shape.order == 2 && field.field != m->u ? 1e-12 : eps100;
                    EXPECT_LE(field.max_scaled_residual, tolerance) << label << ' ' << field.name;
                }
            }
        }
    }
}

// Phase 4 (F4) on the Navier-Stokes option: condensing the subscale cell by
// cell reproduces the monolithic Newton path (iterations, endpoint velocity,
// stage pressure, errors).  The loop runs dt = 1e-2 and dt = 1e-4.  At 1e-2
// every quantity agrees to 1e-10.  At 1e-4 the decisions and the velocity agree
// to 1e-10 and the stage pressures differ by ~6e-10 whatever the Newton
// stopping tolerance: that is the round-off sensitivity of the stage pressure
// in this problem (a one-ulp change of the initial velocity moves it by
// 4e-10 with the monolithic solve and 1e-9 with the condensed one), not an
// error of either algebra, so the pressure is asserted only at 1e-2 on purpose
// and printed at 1e-4.
TEST(NavierStokesVMSManufactured, DynamicSubgridScalesCondensedSolveEqualsTheMonolithicSolve)
{
    // (dt, Newton relative tolerance; 0 = absolute 3e-13, near the residual's round-off floor at dt = 1e-4)
    for (const auto& [dt, rel_tolerance] : {std::pair{1e-2, 1e-10}, std::pair{1e-4, 1e-10}, std::pair{1e-4, 0.0}}) {
        ManufacturedRun base{.n = 8, .steps = 5, .end_time = 5 * dt, .stabilization = dynamic_subscales};
        base.newton_rel_tolerance = rel_tolerance;
        base.newton_abs_tolerance = rel_tolerance == 0.0 ? 3e-13 : 1e-11;
        auto monolithic = base;
        monolithic.monolithic_subscale = true;
        const auto mono = solve(monolithic);
        const auto cond = solve(base);
        const auto rel = [](const auto& a, const auto& b) {
            double num = 0.0, den = 0.0;
            for (std::size_t i = 0; i < b.size(); ++i) {
                num = std::max(num, std::abs(a[i] - b[i]));
                den = std::max(den, std::abs(b[i]));
            }
            return den > 0.0 ? num / den : num;
        };
        std::vector<double> um, uc;
        for (std::size_t v = 0; v < mono.nodal_velocity.size(); ++v) {
            um.insert(um.end(), {mono.nodal_velocity[v][0], mono.nodal_velocity[v][1]});
            uc.insert(uc.end(), {cond.nodal_velocity[v][0], cond.nodal_velocity[v][1]});
        }
        const double du = rel(uc, um);
        const double dp = rel(cond.nodal_pressure, mono.nodal_pressure);
        const double eu = std::abs(cond.error.velocity_l2 - mono.error.velocity_l2) / mono.error.velocity_l2;
        const double ep = std::abs(cond.error.pressure_l2 - mono.error.pressure_l2) / mono.error.pressure_l2;
        std::printf("[ns condensed] dt=%.0e Newton rel tol %.0e: newton %d / %d, endpoint velocity %.2e, stage pressure "
                    "%.2e, e_u %.10e / %.10e, e_p %.10e / %.10e\n",
                    dt, rel_tolerance, cond.newton_iterations, mono.newton_iterations, du, dp, cond.error.velocity_l2,
                    mono.error.velocity_l2, cond.error.pressure_l2, mono.error.pressure_l2);
        EXPECT_EQ(cond.newton_iterations, mono.newton_iterations);
        EXPECT_LE(du, 1e-10);
        if (dt >= 1e-2) {
            EXPECT_LE(dp, 1e-10);
            EXPECT_LE(eu, 1e-10);
            EXPECT_LE(ep, 1e-10);
        }
    }
}

// Phase 3 (e): a discrete steady state of the DynamicASGS rows with a nonzero
// steady subscale (beta z = -Pi R_steady), inserted into every history slot
// with zero rates, solves the time-discrete rows at every step: dt = 1e-6 to
// 1e-2, BDF2 and generalized alpha.
TEST(NavierStokesVMSManufactured, DynamicSubgridScalesKeepASteadyStateAtEveryStep)
{
    using FE::forms::FormExpr;
    const auto x = FE::forms::component(FE::forms::x(), 0);
    const auto y = FE::forms::component(FE::forms::x(), 1);
    const auto c = [](double value) { return FormExpr::constant(value); };
    // The load of the steady manufactured field of amplitude 1 and pressure amplitude 0.5.
    const auto load = ns_mms::bodyAcceleration(x, y, c(1.0), c(0.0), c(0.5));
    SubscaleSetup setup{.cells = 8, .order = 1, .rho = ns_mms::kDensity, .mu = ns_mms::kViscosity};
    setup.force = {load[0], load[1]};
    setup.wall = {c(1.0), c(0.0)};
    auto m = buildSubscaleModel(setup);
    auto& system = *m->system;

    // The steady state: backward Euler at dt = 1e12 until the state settles.
    using namespace FE::backends;
    auto factory = BackendFactory::create(BackendKind::Eigen);
    SolverOptions linear_options;
    linear_options.method = SolverMethod::Direct;
    auto linear = factory->createLinearSolver(linear_options);
    auto history = ts::TimeHistory::allocate(*factory, system.dofHandler().getNumDofs());
    interpolateFields(*m, 0.0, [](double, double, double) { return std::array<double, 2>{1.0, 0.0}; },
                      [](double, double, double) { return 0.0; }, history.uSpan());
    for (int k = 1; k <= history.historyDepth(); ++k) history.uPrevK(k).copyFrom(history.u());
    constexpr double huge_step = 1e12;
    history.primeDtHistory(huge_step);
    FE::systems::TransientSystem transient(system, std::make_shared<FE::systems::BackwardDifferenceIntegrator>());
    ts::TimeLoopOptions options;
    options.scheme = ts::SchemeKind::BackwardEuler;
    options.dt = huge_step;
    options.t_end = 4 * huge_step;
    options.max_steps = 4;
    options.newton.residual_op = options.newton.jacobian_op = "equations";
    options.newton.abs_tolerance = 1e-15;
    options.newton.rel_tolerance = 1e-14;
    options.newton.max_iterations = 30;
    std::vector<double> change;
    ts::TimeLoopCallbacks callbacks;
    callbacks.on_step_accepted = [&](const ts::TimeHistory& h) {
        const auto now = h.uPrevKSpan(1);      // the accepted state (after the history shift)
        const auto before = h.uPrevKSpan(2);
        double diff = 0.0, size = 0.0;
        for (std::size_t i = 0; i < now.size(); ++i) {
            diff = std::max(diff, std::abs(now[i] - before[i]));
            size = std::max(size, std::abs(now[i]));
        }
        change.push_back(diff / size);
    };
    const auto report = ts::TimeLoop(options).run(transient, *factory, *linear, history, callbacks);
    ASSERT_TRUE(report.success) << report.message;
    ASSERT_FALSE(change.empty());
    std::cout << std::setprecision(3) << "steady state changes:";
    for (const double value : change) std::cout << ' ' << value;
    std::cout << '\n';
    EXPECT_LE(change.back(), 1e-14);

    const auto state = history.uPrevSpan();
    std::vector<FE::Real> steady(state.begin(), state.end());
    double z_size = 0.0, u_size = 0.0;
    for (std::size_t i = 0; i < system.fieldDofHandler(m->z).getNumDofs(); ++i) {
        z_size = std::max(z_size, std::abs(steady[system.fieldDofOffset(m->z) + i]));
    }
    for (std::size_t i = 0; i < system.fieldDofHandler(m->u).getNumDofs(); ++i) {
        u_size = std::max(u_size, std::abs(steady[system.fieldDofOffset(m->u) + i]));
    }
    std::cout << "steady |z|_max / |u|_max = " << z_size / u_size << '\n';
    EXPECT_GE(z_size / u_size, 1e-6) << "the steady subscale vanishes";

    FE::analysis::ExactDiscreteTrajectory exact;
    exact.state = [steady](double, std::span<FE::Real> dofs) { std::copy(steady.begin(), steady.end(), dofs.begin()); };
    exact.rate = [](double, std::span<FE::Real> dofs) { std::fill(dofs.begin(), dofs.end(), 0.0); };
    for (const auto scheme : {ts::SchemeKind::BDF2, ts::SchemeKind::GeneralizedAlpha}) {
        for (const double k : {1e-6, 1e-5, 1e-4, 1e-3, 1e-2}) {
            const auto rows = checkSubscaleRows(*m, exact, scheme, k);
            const std::string label =
                std::string(scheme == ts::SchemeKind::BDF2 ? "bdf2" : "ga") + " k=" + std::to_string(k);
            printRowReport(label, rows);
            // Two measures per field: each row against its own terms, over the
            // rows whose terms reach 1e-6 of the field's largest row scale, and
            // the largest residual against that field scale.  A row below the
            // threshold holds no term of size (a corner pressure row where u
            // and z vanish: its terms are 1e-20, and its residual is them).
            for (const auto& field : rows.fields) {
                double field_scale = 0.0;
                for (auto row = field.first_row; row < field.first_row + field.rows; ++row) {
                    if (!system.constraints().isConstrained(row)) {
                        field_scale = std::max(field_scale, rows.row_scale[static_cast<std::size_t>(row)]);
                    }
                }
                double row_scaled = 0.0, field_residual = 0.0;
                int small_rows = 0;
                for (auto row = field.first_row; row < field.first_row + field.rows; ++row) {
                    if (system.constraints().isConstrained(row)) continue;
                    const auto i = static_cast<std::size_t>(row);
                    field_residual = std::max(field_residual, std::abs(rows.residual[i]));
                    if (rows.row_scale[i] >= 1e-6 * field_scale) {
                        row_scaled = std::max(row_scaled, std::abs(rows.residual[i]) / rows.row_scale[i]);
                    } else {
                        ++small_rows;
                    }
                }
                std::cout << "steady " << label << ' ' << field.name << " row_scaled=" << row_scaled
                          << " field_scaled=" << field_residual / field_scale << " rows_without_terms_of_size="
                          << small_rows << '\n';
                EXPECT_LE(row_scaled, 1e-11) << label << ' ' << field.name;
                EXPECT_LE(field_residual / field_scale, 1e-11) << label << ' ' << field.name;
            }
        }
    }
}

// The overlapping-field initialization on the Navier-Stokes rows: data at
// t0 = 0.1 with the exact velocity and pressure, z = 0 and the exact velocity
// rate violate the split equation and the total-rate constraint of the
// subscale copy; the service makes them consistent and the run starts from
// them.  The same data without the service are recorded for comparison.
TEST(NavierStokesVMSManufactured, DynamicSubgridScalesStartThroughTheOverlapInitialization)
{
    ManufacturedRun run{.n = 12, .steps = 10, .end_time = 0.01, .stabilization = dynamic_subscales,
                        .initialize_overlap = true, .start_time = 0.1};
    const auto repaired = solve(run);
    const auto& start = repaired.start;
    std::cout << std::setprecision(3) << "start: split_before=" << start.split_defect_before
              << " constraint_before=" << start.constraint_defect_before << " split=" << start.split_defect
              << " constraint=" << start.constraint_defect << " rate=" << start.rate_defect
              << " rate_constraint=" << start.rate_constraint_defect << " rate_split=" << start.rate_split_defect
              << " state_change=" << start.state_change << " split_iterations=" << start.split_iterations << '\n';
    EXPECT_GT(start.split_defect_before, 1e-6) << "the given data already met the split";
    EXPECT_GT(start.state_change, 0.0);
    EXPECT_LE(start.split_defect, 1e-10);
    EXPECT_LE(start.constraint_defect, 1e-10);
    EXPECT_LE(start.rate_defect, 1e-10);
    EXPECT_LE(start.rate_split_defect, 1e-10);
    printSubscaleRow("dasgs_repaired_start", 1e-3, 0.11, repaired);
    run.initialize_overlap = false;
    const auto given = solve(run);
    printSubscaleRow("dasgs_given_start", 1e-3, 0.11, given);
    EXPECT_TRUE(std::isfinite(repaired.error.velocity_l2) && std::isfinite(repaired.error.pressure_l2));
    // The unrepaired data carry a start-up impulse: a larger endpoint pressure
    // error and more Newton iterations over the same steps.
    EXPECT_GT(given.endpoint_pressure_l2, 3.0 * repaired.endpoint_pressure_l2);
    EXPECT_GT(given.newton_iterations, repaired.newton_iterations);
}

// A DynamicASGS run (velocity, pressure and the cell-local subscale field)
// checkpointed at an accepted step (FE/TimeStepping/TimeHistoryCheckpoint.h)
// and restarted in a fresh system and history continues bit for bit as the
// uninterrupted run: states, carried rates, times and Newton iterations.
struct CheckpointedRun {
    std::vector<int> steps{};
    std::vector<double> times{};
    std::vector<int> newton{};
    std::vector<std::vector<double>> states{};
    std::vector<std::vector<double>> rates{};
};

CheckpointedRun runCheckpointed(int n, int steps, double end_time, double t0, int write_at,
                                const std::filesystem::path& dir, bool restart)
{
    const double dt = end_time / steps;
    const auto mesh = makeSquare(n);
    FE::systems::FESystem system(mesh);
    installFluid(system, dynamic_subscales);
    const auto dofs = vertexDofs(system, mesh->n_vertices());
    using namespace FE::backends;
    auto factory = BackendFactory::create(BackendKind::Eigen);
    SolverOptions linear_options;
    linear_options.method = SolverMethod::Direct;
    auto linear = factory->createLinearSolver(linear_options);
    auto history = ts::TimeHistory::allocate(*factory, system.dofHandler().getNumDofs());
    const auto ga = ts::utils::generalizedAlphaFirstOrderFromRhoInf(rho_inf);
    auto integrator = std::make_shared<ts::GeneralizedAlphaFirstOrderIntegrator>(
        ts::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m, .alpha_f = ga.alpha_f, .gamma = ga.gamma, .history_rate_order = 0});
    FE::systems::TransientSystem transient(system, integrator);
    ts::TimeLoopOptions options;
    options.scheme = ts::SchemeKind::GeneralizedAlpha;
    options.generalized_alpha_rho_inf = rho_inf;
    options.t0 = t0;
    options.t_end = t0 + end_time;
    options.dt = dt;
    options.max_steps = steps;
    options.newton.residual_op = options.newton.jacobian_op = "equations";
    options.newton.abs_tolerance = 1e-11;
    options.newton.rel_tolerance = 1e-10;
    if (restart) {
        const auto resume = ts::readTimeHistoryCheckpoint(transient, *factory, history, options, dir);
        options.t0 = resume.t0;
        options.dt = resume.dt;
    } else {
        history.ensureSecondOrderState(*factory);
        history.uDot().zero();
        history.u().zero();
        for (std::size_t v = 0; v < dofs.size(); ++v) {
            const auto x = mesh->get_vertex_coords(v);
            const auto u = ns_mms::velocity(x[0], x[1], t0);
            const auto rate = ns_mms::velocityRate(x[0], x[1], t0);
            const auto& d = dofs[v];
            history.uSpan()[d.ux] = u[0];
            history.uSpan()[d.uy] = u[1];
            history.uSpan()[d.p] = ns_mms::pressure(x[0], x[1], t0);
            history.uDotSpan()[d.ux] = rate[0];
            history.uDotSpan()[d.uy] = rate[1];
        }
        history.setTime(t0);
        for (int k = 1; k <= history.historyDepth(); ++k) {
            history.uPrevK(k).copyFrom(history.u());
        }
        history.primeDtHistory(dt);
        (void)ts::initializeOverlappingFields(system, *factory, *linear, history, {.time = t0});
    }
    CheckpointedRun out;
    int newton = 0;
    ts::TimeLoopCallbacks callbacks;
    callbacks.on_nonlinear_done = [&](const ts::TimeHistory&, const ts::NewtonReport& nr) { newton = nr.iterations; };
    callbacks.on_step_completed = [&](const ts::TimeHistory& h, const ts::StepResume& next) {
        out.steps.push_back(h.stepIndex());
        out.times.push_back(h.time());
        out.newton.push_back(newton);
        const auto u = h.uSpan();
        out.states.emplace_back(u.begin(), u.end());
        const auto r = h.uDotSpan();
        out.rates.emplace_back(r.begin(), r.end());
        if (h.stepIndex() == write_at) {
            ts::writeTimeHistoryCheckpoint(transient, h, options, next, dir);
        }
    };
    const auto report = ts::TimeLoop(options).run(transient, *factory, *linear, history, callbacks);
    if (!report.success) {
        throw std::runtime_error("checkpointed run failed: " + report.message);
    }
    expectCompiledDispatch(system, "equations");
    return out;
}

TEST(NavierStokesVMSManufactured, DynamicSubgridScalesRestartFromACheckpointContinuesBitwise)
{
    const char* tmp = std::getenv("TMPDIR");
    const auto dir = std::filesystem::path(tmp != nullptr ? tmp : "/tmp") / "svmp_ns_dasgs_checkpoint";
    std::filesystem::remove_all(dir);
    const int n = 8;
    const int steps = 10;
    const int write_at = 4;
    const auto full = runCheckpointed(n, steps, 0.1, 0.1, write_at, dir, false);
    const auto resumed = runCheckpointed(n, steps, 0.1, 0.1, -1, dir, true);
    ASSERT_EQ(full.steps.size(), static_cast<std::size_t>(steps));
    ASSERT_EQ(resumed.steps.size(), static_cast<std::size_t>(steps - write_at));
    double state_diff = 0.0;
    double rate_diff = 0.0;
    bool same = true;
    for (std::size_t s = 0; s < resumed.steps.size(); ++s) {
        const auto f = s + static_cast<std::size_t>(write_at);
        same = same && full.steps[f] == resumed.steps[s] && full.times[f] == resumed.times[s] &&
               full.newton[f] == resumed.newton[s];
        for (std::size_t i = 0; i < full.states[f].size(); ++i) {
            state_diff = std::max(state_diff, std::abs(full.states[f][i] - resumed.states[s][i]));
            rate_diff = std::max(rate_diff, std::abs(full.rates[f][i] - resumed.rates[s][i]));
        }
    }
    std::cout << "P1-H-7 DynamicASGS Tri3 N=" << n << " GA dt=1e-2 write_at=" << write_at
              << " resumed_steps=" << resumed.steps.size() << " max|state diff|=" << state_diff
              << " max|rate diff|=" << rate_diff << " same_steps_times_newton=" << same
              << " dofs=" << full.states.front().size() << '\n';
    EXPECT_TRUE(same);
    EXPECT_EQ(state_diff, 0.0);
    EXPECT_EQ(rate_diff, 0.0);
}

// A typical deck start: the fluid at rest inside (u = 0, z = 0, p = 0, zero
// rates) and the strong wall values u = (1, 0), with the overlapping-field
// initialization at its default options (as the driver calls it): the
// constraint and the self-advecting split are violated (relative 0.27 and
// 0.11); the projection and the split Newton repair them and the run starts
// from consistent data.
TEST(NavierStokesVMSManufactured, DynamicSubgridScalesStartFromRestWithMovingWalls)
{
    const auto result = solve(ManufacturedRun{.n = 12, .steps = 10, .end_time = 0.01,
                                              .stabilization = dynamic_subscales, .zero_interior = true});
    const auto& start = result.start;
    std::cout << std::setprecision(3) << "rest start with moving walls: constraint_before="
              << start.constraint_defect_before << " split_before=" << start.split_defect_before
              << " projection_iterations=" << start.projection_iterations
              << " split_iterations=" << start.split_iterations << " split=" << start.split_defect
              << " constraint=" << start.constraint_defect << " rate=" << start.rate_defect
              << " state_change=" << start.state_change << '\n';
    printSubscaleRow("dasgs_rest_start", 1e-3, 0.01, result);
    // The data violate the constraint and the split (projection and split Newton both act).
    EXPECT_GE(start.projection_iterations, 1);
    EXPECT_GT(start.split_defect_before, 1e-2);
    EXPECT_GE(start.split_iterations, 2);
    EXPECT_LE(start.split_defect, 1e-10);
    EXPECT_LE(start.constraint_defect, 1e-10);
    EXPECT_LE(start.rate_defect, 1e-10);
    EXPECT_TRUE(std::isfinite(result.error.velocity_l2) && std::isfinite(result.error.pressure_l2));
}

std::shared_ptr<Mesh> makeDistortedQuadSquare(int n)
{
    std::vector<real_t> coordinates;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            coordinates.push_back(static_cast<double>(i) / n + 0.03 * std::sin(1.0 + i * j));
            coordinates.push_back(static_cast<double>(j) / n + 0.02 * std::cos(2.0 + i + j));
        }
    }
    std::vector<index_t> vertices;
    std::vector<offset_t> offsets{0};
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const index_t sw = j * (n + 1) + i;
            const index_t nw = sw + n + 1;
            vertices.insert(vertices.end(), {sw, sw + 1, nw + 1, nw});
            offsets.push_back(offsets.back() + 4);
        }
    }
    auto base = std::make_shared<MeshBase>();
    const CellShape quad{.family = CellFamily::Quad, .num_corners = 4, .order = 1};
    base->build_from_arrays(2, coordinates, offsets, vertices, std::vector<CellShape>(n * n, quad));
    base->finalize();
    return create_mesh(std::move(base));
}

/// Identity (5) of the derivation on the installed operator: for a state and
/// history that solve nothing, the installed residual tested with the stage
/// state, y . R(y), equals (rho A*, U*) + A(u, u) + |beta^1/2 z|^2
/// - 2 (D u, z)_h - (rho f, U*), each piece installed from forms written from
/// the derivation (not from the module); the defect is normalized by the sum
/// of the magnitudes, the cancelling pairs (T_u u, z) and (p, div u) included.
/// Returns the defect; |(D u, z)| through @p du_z.
double energyIdentityDefect(FE::ElementType type, int order, ts::SchemeKind scheme, double k, bool convection,
                            double& du_z)
{
    using namespace FE::forms;
    const double rho_value = 1.3, mu_value = 0.02;
    auto mesh = type == FE::ElementType::Quad4 ? makeDistortedQuadSquare(3) : makeSquare(3);
    FE::systems::FESystem system(mesh);
    auto scalar = std::make_shared<FE::spaces::H1Space>(type, order);
    auto velocity = std::make_shared<FE::spaces::ProductSpace>(scalar, 2);
    const auto X = FormExpr::coordinate();
    const auto xx = component(X, 0), yy = component(X, 1);
    const auto c = [](double value) { return FormExpr::constant(value); };
    const std::array<FormExpr, 2> force{xx * yy + FE::forms::t(), xx - yy * yy + c(0.3)};
    ns::IncompressibleNavierStokesVMSOptions options;
    options.density = rho_value;
    options.viscosity = mu_value;
    options.enable_convection = convection;
    options.enable_vms = true;
    options.stabilization = ns::NavierStokesStabilization::DynamicASGS;
    options.jit_policy.enable = true;
    options.jit_policy.enable_was_explicitly_set = true;
    options.has_body_force_spacetime = true;
    options.body_force_spacetime = {force[0], force[1], 0.0};
    ns::IncompressibleNavierStokesVMSModule(velocity, scalar, options).registerOn(system);
    const auto u_id = system.findFieldByName("u");
    const auto p_id = system.findFieldByName("p");
    const auto z_id = system.findFieldByName("u_subscale");
    const auto& z_space = *system.fieldRecord(z_id).space;
    const auto u = StateField(u_id, *velocity, "u");
    const auto v = TestField(u_id, *velocity, "v");
    const auto q = TestField(p_id, *scalar, "q");
    const auto z = StateField(z_id, z_space, "u_subscale");
    const auto w = TestField(z_id, z_space, "w");
    const auto rho = c(rho_value), mu = c(mu_value), two = c(2.0), half = c(0.5);
    const auto damping = ns::dynamicSubscaleDampingCoefficients(type, order).value();
    const auto h = FE::forms::h();
    const auto viscous_rate = c(damping.viscous) * mu / (h * h);
    const auto advective_rate = c(damping.advective) * rho / h;
    const auto beta =
        convection ? sqrt(viscous_rate * viscous_rate + advective_rate * advective_rate * inner(u, u)) : viscous_rate;
    const auto f = FormExpr::asVector({force[0], force[1]});
    const std::vector<FormExpr> pieces{
        (rho * inner(dt(u), v)).dx() + (rho * inner(dt(z), v)).dx() + (rho * inner(dt(u), w)).dx() +
            (rho * inner(dt(z), w)).dx(),                           // 0: (rho A, U)
        (two * mu * inner(symgrad(u), symgrad(v))).dx(),            // 1: A(u, u)
        inner(beta * z, w).dx(),                                    // 2: |beta^1/2 z|^2
        inner(div(two * mu * symgrad(u)), w).dx(),                  // 3: (D u, z)
        (rho * inner(f, v)).dx() + (rho * inner(f, w)).dx(),        // 4: (rho f, U)
        inner(rho * (advect(u, u) + half * div(u) * u), w).dx(),    // 5: (T_u u, z), scale only
        (q * div(u)).dx()};                                         // 6: (p, div u), scale only
    const auto tags = FE::analysis::installTermOperators(system, "energy_piece", pieces);
    system.setup();
    const auto n = static_cast<std::size_t>(system.dofHandler().getNumDofs());
    std::vector<double> y0(n), y1(n), y2(n);
    unsigned long long seed = 12345;
    const auto random = [&] {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(seed >> 11) / 9007199254740992.0 * 2.0 - 1.0;
    };
    for (std::size_t i = 0; i < n; ++i) {
        y0[i] = random();
        y1[i] = random();
        y2[i] = random();
    }
    FE::analysis::ExactDiscreteTrajectory trajectory;
    trajectory.state = [&](double time, std::span<FE::Real> d) {
        for (std::size_t i = 0; i < n; ++i) d[i] = y0[i] + time * y1[i] + time * time * y2[i];
    };
    trajectory.rate = [&](double time, std::span<FE::Real> d) {
        for (std::size_t i = 0; i < n; ++i) d[i] = y1[i] + 2.0 * time * y2[i];
    };
    ts::TimeLoopOptions loop;
    loop.scheme = scheme;
    loop.dt = k;
    loop.generalized_alpha_rho_inf = rho_inf;
    const auto step = ts::stepIntegrationForStep(loop, 1, k, k);
    FE::systems::TransientSystem transient(system, step.integrator);
    FE::analysis::ConsistencyStep consistency;
    consistency.step_start_time = 0.35;
    consistency.step = k;
    consistency.previous_steps = {k, k};
    consistency.stage_map = step.stage_map;
    const auto residual_of = [&](const std::string& op) {
        FE::analysis::RowConsistencyOptions o;
        o.residual_operator = op;
        o.skip_constrained_rows = false;
        return FE::analysis::checkRowConsistency(transient, trajectory, consistency, o).residual;
    };
    // The stage state the operator saw.
    std::vector<double> y(n), x_n(n);
    trajectory.state(0.35 + k, y);
    trajectory.state(0.35, x_n);
    if (consistency.stage_map.transforms_stage) {
        for (std::size_t i = 0; i < n; ++i) {
            y[i] = (y[i] - consistency.stage_map.previous_scale * x_n[i]) / consistency.stage_map.stage_scale;
        }
    }
    const auto dot = [&](const std::vector<FE::Real>& r) {
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) sum += y[i] * r[i];
        return sum;
    };
    const double installed = dot(residual_of("equations"));
    std::array<double, 7> e{};
    for (std::size_t j = 0; j < tags.size(); ++j) e[j] = dot(residual_of(tags[j]));
    const double identity = e[0] + e[1] + e[2] - 2.0 * e[3] - e[4];
    const double scale = std::abs(e[0]) + std::abs(e[1]) + std::abs(e[2]) + 2.0 * std::abs(e[3]) + std::abs(e[4]) +
                         2.0 * std::abs(e[5]) + 2.0 * std::abs(e[6]);
    du_z = std::abs(e[3]);
    return std::abs(installed - identity) / scale;
}

// Identity (5) on the installed rows: the coarse pressure terms cancel, the
// skew convection does no work, the two transport cross terms cancel and the
// two stress-divergence cross terms add.  The row-wise consistency test sees
// none of the coarse correction (z = 0 there); this test fails when its
// transport sign is flipped.  Tri3 P1 (D v = 0), distorted Quad4 Q1 and Tri3
// P2 (D exercised); BDF2 and generalized alpha at a large and a small step.
// (P2 with convection is left out: there the installed operator integrates
// the non-polynomial damping with the convection's cell rule, a stand-alone
// piece with its own, a 1e-4 difference of the damping work, not a defect.)
// The installed operator and the pieces are separate compiled kernels, which
// may fuse a multiply into the add it feeds in different places, and the
// stage rate is a difference of states over the step: their rates agree to
// about the unit round-off over k, so the bound is 1e-13 plus eps / k.
TEST(NavierStokesVMSManufactured, DynamicSubgridScalesObeyTheEnergyIdentity)
{
    struct Cell {
        FE::ElementType type;
        int order;
    };
    for (const auto scheme : {ts::SchemeKind::BDF2, ts::SchemeKind::GeneralizedAlpha}) {
        for (const double k : {0.1, 1e-5}) {
            for (const bool convection : {true, false}) {
                for (const Cell cell : {Cell{FE::ElementType::Triangle3, 1}, Cell{FE::ElementType::Quad4, 1},
                                        Cell{FE::ElementType::Triangle3, 2}}) {
                    if (cell.order == 2 && convection) {
                        continue;
                    }
                    double du_z = 0.0;
                    const double defect = energyIdentityDefect(cell.type, cell.order, scheme, k, convection, du_z);
                    const std::string label = std::string(scheme == ts::SchemeKind::BDF2 ? "bdf2" : "ga") +
                                              " k=" + std::to_string(k) + " convection=" + std::to_string(convection) +
                                              " cell=" + std::to_string(static_cast<int>(cell.type)) +
                                              " order=" + std::to_string(cell.order);
                    std::cout << std::setprecision(3) << "energy " << label << " defect=" << defect
                              << " |(Du,z)|=" << du_z << '\n';
                    EXPECT_LE(defect, 1e-13 + std::numeric_limits<double>::epsilon() / k) << label;
                    if (cell.order == 2 || cell.type == FE::ElementType::Quad4) {
                        EXPECT_GT(du_z, 0.0) << label << ": the stress-divergence cross term is not exercised";
                    }
                }
            }
        }
    }
}

/// A small DynamicASGS registration on the unit square for the option checks.
std::unique_ptr<FE::systems::FESystem> registerSubscaleOptions(ns::IncompressibleNavierStokesVMSOptions options,
                                                               int order = 1)
{
    auto system = std::make_unique<FE::systems::FESystem>(makeSquare(2));
    auto scalar = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, order);
    auto velocity = std::make_shared<FE::spaces::ProductSpace>(scalar, 2);
    options.stabilization = ns::NavierStokesStabilization::DynamicASGS;
    ns::IncompressibleNavierStokesVMSModule(velocity, scalar, std::move(options)).registerOn(*system);
    return system;
}

void expectRefused(const std::function<void()>& action, const std::string& reason)
{
    try {
        action();
        ADD_FAILURE() << "accepted: " << reason;
    } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("DynamicASGS"), std::string::npos) << message;
        EXPECT_NE(message.find(reason), std::string::npos) << message;
    }
}

// What the derivation does not cover is refused before the system changes:
// a cut active domain, ALE, a viscosity law and a velocity cell without a
// derived damping constant.  (The two-fluid module has no stabilization
// option; its phases keep the residual VMS.)
TEST(NavierStokesVMSManufactured, DynamicSubgridScalesRefuseWhatTheDerivationDoesNotCover)
{
    namespace fs = FE::systems;
    {
        auto base = std::make_shared<MeshBase>();
        base->build_from_arrays(3, {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, {0, 4}, {0, 1, 2, 3},
                                {{CellFamily::Tetra, 4, 1}});
        base->finalize();
        auto mesh = create_mesh(base);
        fs::FESystem system(mesh);
        auto scalar = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Tetra4, 1);
        auto velocity = std::make_shared<FE::spaces::ProductSpace>(scalar, 3);
        (void)system.addField({.name = "phi", .space = scalar, .source_kind = fs::FieldSourceKind::PrescribedData});
        constexpr int interface_marker = 27192;
        auto geometry = FE::level_set::cutGeometry(system, *mesh, {.level_set_field_name = "phi",
            .domain_id = "slab", .interface_marker = interface_marker});
        (void)geometry.side(FE::forms::CutVolumeSide::Negative);
        ns::IncompressibleNavierStokesVMSOptions options;
        options.viscosity = 0.01;
        options.stabilization = ns::NavierStokesStabilization::DynamicASGS;
        options.free_surface.push_back({.implementation = ns::FreeSurfaceImplementation::UnfittedLevelSet,
            .interface_marker = interface_marker, .level_set_field_name = "phi", .generated_interface_domain_id = "slab",
            .active_domain = ns::FreeSurfaceActiveDomain::LevelSetNegative, .surface_tension = 0.0,
            .small_cut_aggregation = false});
        expectRefused([&] { ns::IncompressibleNavierStokesVMSModule(velocity, scalar, options).registerOn(system); },
                      "cut active domain");
        EXPECT_EQ(system.findFieldByName("u"), FE::INVALID_FIELD_ID) << "a refused registration changed the system";
        EXPECT_EQ(system.findFieldByName("u_subscale"), FE::INVALID_FIELD_ID);
    }
    {
        ns::IncompressibleNavierStokesVMSOptions options;
        options.viscosity = 0.01;
        options.enable_ale = true;
        expectRefused([&] { (void)registerSubscaleOptions(options); }, "ALE is refused");
    }
    {
        ns::IncompressibleNavierStokesVMSOptions options;
        options.viscosity_model = std::make_shared<materials::fluid::CarreauYasudaViscosity>(0.16, 0.0035, 8.2,
                                                                                            0.2128, 0.64);
        expectRefused([&] { (void)registerSubscaleOptions(options); }, "viscosity law is refused");
    }
    {
        ns::IncompressibleNavierStokesVMSOptions options;
        options.viscosity = 0.01;
        expectRefused([&] { (void)registerSubscaleOptions(options, 3); }, "no derived damping constant");
    }
    {
        // Natural or weak velocity boundaries: traction, weak Dirichlet, a partial strong condition.
        ns::IncompressibleNavierStokesVMSOptions traction;
        traction.viscosity = 0.01;
        traction.traction_neumann.push_back({.boundary_marker = boundary_marker, .traction = {0.0, 0.0, 0.0}});
        expectRefused([&] { (void)registerSubscaleOptions(traction); }, "natural or weak velocity boundary");
        ns::IncompressibleNavierStokesVMSOptions weak;
        weak.viscosity = 0.01;
        weak.velocity_dirichlet_weak = {{.boundary_marker = boundary_marker, .value = {1.0, 0.0, 0.0}}};
        expectRefused([&] { (void)registerSubscaleOptions(weak); }, "natural or weak velocity boundary");
        ns::IncompressibleNavierStokesVMSOptions partial;
        partial.viscosity = 0.01;
        partial.velocity_dirichlet = {{.boundary_marker = boundary_marker, .value = {0.0, 0.0, 0.0},
                                       .active_components = {false, true, true}}};
        expectRefused([&] { (void)registerSubscaleOptions(partial); }, "natural or weak velocity boundary");
    }
}

// The energy statement of the method holds for constant steps: the time loop
// refuses a step controller and the variable-step, variable-order BDF scheme
// for a system with the dynamic subgrid scales, before any step.
TEST(NavierStokesVMSManufactured, DynamicSubgridScalesRefuseStepChanges)
{
    ns::IncompressibleNavierStokesVMSOptions options;
    options.viscosity = 0.01;
    options.velocity_dirichlet = {{.boundary_marker = boundary_marker, .value = {1.0, 0.0, 0.0}}};
    options.node_pressure_constraints.id_type = ns::IncompressibleNavierStokesVMSOptions::
        NodePressureConstraintIdType::LocalVertexId;
    options.node_pressure_constraints.values = {{.node_id = 0, .pressure = 0.0}};
    auto system = registerSubscaleOptions(options);
    system->setup();
    using namespace FE::backends;
    auto factory = BackendFactory::create(BackendKind::Eigen);
    SolverOptions linear_options;
    linear_options.method = SolverMethod::Direct;
    auto linear = factory->createLinearSolver(linear_options);
    const auto refusal = [&](ts::SchemeKind scheme, std::shared_ptr<ts::StepController> controller) {
        auto history = ts::TimeHistory::allocate(*factory, system->dofHandler().getNumDofs());
        history.ensureSecondOrderState(*factory);
        history.primeDtHistory(1e-2);
        FE::systems::TransientSystem transient(*system, std::make_shared<FE::systems::BackwardDifferenceIntegrator>());
        ts::TimeLoopOptions loop;
        loop.scheme = scheme;
        loop.generalized_alpha_rho_inf = rho_inf;
        loop.dt = 1e-2;
        loop.t_end = 2e-2;
        loop.max_steps = 4;
        loop.step_controller = std::move(controller);
        loop.newton.residual_op = loop.newton.jacobian_op = "equations";
        int attempts = 0;
        ts::TimeLoopCallbacks callbacks;
        callbacks.on_step_start = [&](const ts::TimeHistory&) { ++attempts; };
        std::string message;
        try {
            const auto report = ts::TimeLoop(loop).run(transient, *factory, *linear, history, callbacks);
            message = report.success ? std::string{} : report.message;
        } catch (const std::exception& error) {
            message = error.what();
        }
        EXPECT_EQ(attempts, 0) << "a step was attempted";
        return message;
    };
    ts::SimpleStepControllerOptions simple;
    const auto adaptive = refusal(ts::SchemeKind::GeneralizedAlpha, std::make_shared<ts::SimpleStepController>(simple));
    EXPECT_NE(adaptive.find("requires constant steps"), std::string::npos) << adaptive;
    EXPECT_NE(adaptive.find("a step controller"), std::string::npos) << adaptive;
    ts::VSVO_BDF_ControllerOptions vsvo;
    const auto variable = refusal(ts::SchemeKind::VSVO_BDF, std::make_shared<ts::VSVO_BDF_Controller>(vsvo));
    EXPECT_NE(variable.find("requires constant steps"), std::string::npos) << variable;
    EXPECT_NE(variable.find("variable-step, variable-order BDF"), std::string::npos) << variable;
}

// The effective configuration records the method, the subscale field and the
// damping constants only when the option is selected.
TEST(NavierStokesVMSManufactured, DynamicSubgridScalesAppearInTheEffectiveConfigurationWhenSelected)
{
    const auto artifact = [](ns::NavierStokesStabilization method) {
        FE::systems::FESystem system(makeSquare(2));
        auto scalar = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
        auto velocity = std::make_shared<FE::spaces::ProductSpace>(scalar, 2);
        ns::IncompressibleNavierStokesVMSOptions options;
        options.viscosity = 0.01;
        options.stabilization = method;
        ns::IncompressibleNavierStokesVMSModule module(velocity, scalar, options);
        module.registerOn(system);
        const auto value = module.effectiveConfigurationArtifact();
        return value ? value->json : std::string{};
    };
    const auto selected = artifact(ns::NavierStokesStabilization::DynamicASGS);
    std::cout << "artifact stabilization: " << selected.substr(selected.find("\"stabilization\""), 420) << '\n';
    EXPECT_NE(selected.find("\"method\":\"DynamicASGS\""), std::string::npos);
    EXPECT_NE(selected.find("\"subscale_field\":\"u_subscale\""), std::string::npos);
    EXPECT_NE(selected.find("\"c_nu\":32,\"c_a\":2"), std::string::npos) << selected;
    for (const auto method : {ns::NavierStokesStabilization::ResidualVMS,
                              ns::NavierStokesStabilization::ContinuousInteriorPenalty}) {
        const auto other = artifact(method);
        ASSERT_FALSE(other.empty());
        EXPECT_EQ(other.find("DynamicASGS"), std::string::npos);
        EXPECT_EQ(other.find("dynamic_subgrid_scales"), std::string::npos);
    }
}

/// Errors between nodal P1 fields on the nested squares N and N_ref (N_ref a
/// multiple of N): the coarse fields, linear on each fine triangle, against
/// the fine ones; velocity L2 and H1 (with the L2 part), pressure L2 after
/// aligning the means.
std::array<double, 3> nestedErrors(int n, const Result& coarse, int n_ref, const Result& fine)
{
    const auto coarseAt = [&](double x, double y, int field) {
        // The square (i, j) and its triangle of makeSquare: (sw, se, ne) below the diagonal, (sw, ne, nw) above.
        const int i = std::min(static_cast<int>(std::floor(x * n)), n - 1);
        const int j = std::min(static_cast<int>(std::floor(y * n)), n - 1);
        const double a = x * n - i, b = y * n - j;
        const auto value = [&](int ii, int jj) {
            const auto v = static_cast<std::size_t>(jj * (n + 1) + ii);
            return field < 2 ? coarse.nodal_velocity[v][field] : coarse.nodal_pressure[v];
        };
        const double sw = value(i, j), se = value(i + 1, j), ne = value(i + 1, j + 1), nw = value(i, j + 1);
        return a >= b ? sw + a * (se - sw) + b * (ne - se) : sw + b * (nw - sw) + a * (ne - nw);
    };
    const int width = n_ref + 1;
    std::vector<std::array<double, 3>> difference(static_cast<std::size_t>(width * width));
    double mean_coarse = 0.0, mean_fine = 0.0;
    for (int j = 0; j <= n_ref; ++j) {
        for (int i = 0; i <= n_ref; ++i) {
            const auto v = static_cast<std::size_t>(j * width + i);
            const double x = static_cast<double>(i) / n_ref, y = static_cast<double>(j) / n_ref;
            for (int field = 0; field < 3; ++field) {
                const double f = field < 2 ? fine.nodal_velocity[v][field] : fine.nodal_pressure[v];
                difference[v][field] = coarseAt(x, y, field) - f;
            }
        }
    }
    // Means of the two pressures (P1, exact on each triangle: average of its vertices).
    const double area = 0.5 / (static_cast<double>(n_ref) * n_ref);
    const auto forTriangles = [&](const std::function<void(std::array<std::size_t, 3>)>& visit) {
        for (int j = 0; j < n_ref; ++j) {
            for (int i = 0; i < n_ref; ++i) {
                const auto sw = static_cast<std::size_t>(j * width + i);
                const auto se = sw + 1, nw = sw + static_cast<std::size_t>(width), ne = nw + 1;
                visit({sw, se, ne});
                visit({sw, ne, nw});
            }
        }
    };
    forTriangles([&](std::array<std::size_t, 3> t) {
        for (const auto v : t) mean_coarse += area * difference[v][2] / 3.0;
    });
    (void)mean_fine;
    double velocity_l2 = 0.0, gradient = 0.0, pressure_l2 = 0.0;
    const double h = 1.0 / n_ref;
    forTriangles([&](std::array<std::size_t, 3> t) {
        for (int field = 0; field < 3; ++field) {
            std::array<double, 3> e{};
            for (int k = 0; k < 3; ++k) e[k] = difference[t[k]][field] - (field == 2 ? mean_coarse : 0.0);
            // Exact L2 of a linear function: |K|/6 (sum e_k^2 + sum_{k<l} e_k e_l).
            const double sum2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
            const double cross = e[0] * e[1] + e[0] * e[2] + e[1] * e[2];
            const double l2 = area / 6.0 * (sum2 + cross);
            if (field < 2) {
                velocity_l2 += l2;
                // Both triangles are right triangles with legs h along x and y.
                const bool lower = t[1] == t[0] + 1;   // (sw, se, ne)
                const double gx = lower ? (e[1] - e[0]) / h : (e[1] - e[2]) / h;
                const double gy = lower ? (e[2] - e[1]) / h : (e[2] - e[0]) / h;
                gradient += area * (gx * gx + gy * gy);
            } else {
                pressure_l2 += l2;
            }
        }
    });
    return {std::sqrt(velocity_l2), std::sqrt(velocity_l2 + gradient), std::sqrt(pressure_l2)};
}

/// The rates of errors e_k on the nested squares sizes[k], each twice the
/// previous, in the three quantities of nestedErrors: log2(e_k / e_k+1) for
/// each pair, the finest pair's rate and the least-squares slope of -log2 e
/// over log2 N, printed as "rate <label> ...".
struct SpatialRates {
    std::array<double, 3> finest{};
    std::array<double, 3> least_squares{};
};

SpatialRates spatialRates(const std::string& label, const std::vector<int>& sizes,
                          const std::vector<std::array<double, 3>>& errors)
{
    SpatialRates result;
    std::cout << std::setprecision(6);
    for (int q = 0; q < 3; ++q) {
        for (std::size_t k = 0; k + 1 < errors.size(); ++k) {
            std::cout << "rate " << label << ' ' << sizes[k] << "->" << sizes[k + 1] << " quantity " << q << ' '
                      << std::log2(errors[k][q] / errors[k + 1][q]) << '\n';
        }
        result.finest[q] = std::log2(errors[errors.size() - 2][q] / errors.back()[q]);
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (std::size_t k = 0; k < errors.size(); ++k) {
            const double x = std::log2(static_cast<double>(sizes[k])), y = -std::log2(errors[k][q]);
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        }
        const double m = static_cast<double>(errors.size());
        result.least_squares[q] = (m * sxy - sx * sy) / (m * sxx - sx * sx);
    }
    std::cout << "rate " << label << " finest " << result.finest[0] << ' ' << result.finest[1] << ' '
              << result.finest[2] << " least_squares " << result.least_squares[0] << ' ' << result.least_squares[1]
              << ' ' << result.least_squares[2] << '\n';
    return result;
}

/// The rates of the errors against the exact solution between the squares N
/// and 2N: velocity L2, velocity H1, pressure L2.
void printExactRate(int n, const Result& coarse, int n_fine, const Result& fine)
{
    std::cout << "rate exact " << n << "->" << n_fine << ' '
              << std::log2(coarse.error.velocity_l2 / fine.error.velocity_l2) << ' '
              << std::log2(coarse.error.velocity_h1 / fine.error.velocity_h1) << ' '
              << std::log2(coarse.error.pressure_l2 / fine.error.pressure_l2) << '\n';
}

// Phase 3 (c): spatial rates at a fixed step (dt = 1e-2) from consecutive
// differences of nested solutions, d_N = |u_N - u_2N| (the time-discrete
// reference of each level is the next finer one), N = 8 ... 64 with N = 128 as
// the top level; the rates log2(d_N / d_2N), and the errors against the exact
// solution.  Long: run on demand.
TEST(NavierStokesVMSManufactured, DISABLED_DynamicSubgridScalesSpatialConvergence)
{
    constexpr int steps = 25;
    const std::vector<int> sizes{8, 16, 32, 64, 128};
    std::vector<Result> runs;
    for (const int n : sizes) {
        runs.push_back(solve(ManufacturedRun{.n = n, .steps = steps, .stabilization = dynamic_subscales}));
        std::cout << std::setprecision(6) << "spatial N=" << n << " exact: u_L2=" << runs.back().error.velocity_l2
                  << " u_H1=" << runs.back().error.velocity_h1 << " p_L2=" << runs.back().error.pressure_l2
                  << " newton=" << runs.back().newton_iterations << '\n';
    }
    std::vector<std::array<double, 3>> differences;
    for (std::size_t i = 0; i + 1 < sizes.size(); ++i) {
        differences.push_back(nestedErrors(sizes[i], runs[i], sizes[i + 1], runs[i + 1]));
        std::cout << std::setprecision(6) << "consecutive N=" << sizes[i] << " |u_N - u_2N|: u_L2="
                  << differences.back()[0] << " u_H1=" << differences.back()[1] << " p_L2=" << differences.back()[2]
                  << '\n';
    }
    const auto measured = spatialRates("consecutive", sizes, differences);
    for (std::size_t k = 0; k + 2 < sizes.size(); ++k) {
        printExactRate(sizes[k], runs[k], sizes[k + 1], runs[k + 1]);
    }
    for (const auto& rate : {measured.finest, measured.least_squares}) {
        EXPECT_GE(rate[0], 1.7);
        EXPECT_GE(rate[1], 0.85);
        EXPECT_GE(rate[2], 0.85);
    }
}

// Phase 3 (c) against a time-discrete fine reference: N = 8 ... 64 at the step
// of the consecutive test (dt = 1e-2, 25 steps), each against the same-step
// solution on N_ref = 256, four times the finest level; the rates per pair, the
// finest pair's rate and the least-squares rate, and the errors against the
// exact solution.  For errors C h^p of one sign the reference lowers e_N by the
// factor 1 - (N / N_ref)^p, which raises the finest pair's rate by
// log2((1 - 8^-p) / (1 - 4^-p)): 0.07 for p = 2 and 0.22 for p = 1 (0.32 and
// 0.58 with N_ref = 128).  The reference needs far more memory than the levels
// (its start-up solves peak at about 18.2 GB, where N = 128 peaks at 3.3 GB).
// Long: run on demand, by its full name, on a machine with the memory.
TEST(NavierStokesVMSManufactured, DISABLED_DynamicSubgridScalesSpatialConvergenceAgainstReference)
{
    constexpr int steps = 25;
    constexpr int reference_size = 256;
    const std::vector<int> sizes{8, 16, 32, 64};
    const auto run = [&](int n) {
        auto result = solve(ManufacturedRun{.n = n, .steps = steps, .stabilization = dynamic_subscales});
        std::cout << std::setprecision(6) << "spatial N=" << n << " exact: u_L2=" << result.error.velocity_l2
                  << " u_H1=" << result.error.velocity_h1 << " p_L2=" << result.error.pressure_l2
                  << " newton=" << result.newton_iterations << '\n';
        return result;
    };
    std::vector<Result> runs;
    for (const int n : sizes) {
        runs.push_back(run(n));
    }
    const auto reference = run(reference_size);
    std::vector<std::array<double, 3>> errors;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        errors.push_back(nestedErrors(sizes[i], runs[i], reference_size, reference));
        std::cout << std::setprecision(6) << "reference N=" << sizes[i] << " |u_N - u_" << reference_size
                  << "|: u_L2=" << errors.back()[0] << " u_H1=" << errors.back()[1] << " p_L2=" << errors.back()[2]
                  << '\n';
    }
    const auto measured = spatialRates("reference", sizes, errors);
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        printExactRate(sizes[k], runs[k], sizes[k + 1], runs[k + 1]);
    }
    for (const auto& [kind, rate] :
         {std::pair{"finest pair", measured.finest}, std::pair{"least squares", measured.least_squares}}) {
        EXPECT_GE(rate[0], 1.7) << "velocity L2, " << kind;
        EXPECT_GE(rate[1], 0.85) << "velocity H1, " << kind;
        EXPECT_GE(rate[2], 0.85) << "pressure L2, " << kind;
    }
}

// Phase 3 (d): h and dt refined together along dt = h^3 (h = 1/N, T = 1/128:
// 4, 32, 256, 2048 steps): the errors do not grow.  Long: run on demand.
TEST(NavierStokesVMSManufactured, DISABLED_DynamicSubgridScalesCubicStepRefinement)
{
    constexpr double end_time = 1.0 / 128.0;
    std::array<double, 2> previous{};
    for (const int n : {8, 16, 32, 64}) {
        const int steps = n * n * n / 128;   // dt = 1/N^3
        const auto result = solve(ManufacturedRun{.n = n, .steps = steps, .end_time = end_time,
                                                  .stabilization = dynamic_subscales});
        printSubscaleRow(("dasgs_h3 N=" + std::to_string(n)).c_str(), end_time / steps, end_time, result);
        if (previous[0] > 0.0) {
            EXPECT_LE(result.error.velocity_l2, 1.05 * previous[0]) << "N=" << n;
            EXPECT_LE(result.error.pressure_l2, 1.05 * previous[1]) << "N=" << n;
        }
        previous = {result.error.velocity_l2, result.error.pressure_l2};
    }
}

#if FE_HAS_MPI
/// The DOF values of a run, keyed by entity: (vertex gid, field, component)
/// for the velocity (field 0) and the pressure (field 1), (cell gid, 2, local
/// index) for the subscale.
using KeyedFields = std::map<std::tuple<long long, int, int>, double>;

struct RankRun {
    KeyedFields fields;
    std::vector<int> newton;     // Newton iterations of each accepted step
    int rejected{0};
    ts::OverlapInitializationReport start{};
};

/// The manufactured DynamicASGS problem from t0 = 0.1 (zero data except the
/// strong wall values, made consistent by the overlapping-field
/// initialization), 10 generalized-alpha steps of 1e-2 on the N x N square:
/// partitioned over MPI_COMM_WORLD (FSILS, gathered direct solve) or serial
/// on MPI_COMM_SELF (Eigen, direct).
RankRun runOnRanks(int n, bool partitioned, bool condensed = false, FE::testing::LoopCost* cost = nullptr)
{
    using namespace FE::backends;
    std::vector<real_t> coordinates;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            coordinates.push_back(static_cast<double>(i) / n);
            coordinates.push_back(static_cast<double>(j) / n);
        }
    }
    std::vector<index_t> vertices;
    std::vector<offset_t> offsets{0};
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const index_t sw = j * (n + 1) + i;
            const index_t nw = sw + n + 1;
            vertices.insert(vertices.end(), {sw, sw + 1, nw + 1, sw, nw + 1, nw});
            offsets.push_back(offsets.back() + 3);
            offsets.push_back(offsets.back() + 3);
        }
    }
    const CellShape tri{.family = CellFamily::Triangle, .num_corners = 3, .order = 1};
    const std::vector<CellShape> shapes(static_cast<std::size_t>(2 * n * n), tri);
    std::shared_ptr<Mesh> mesh;
    if (partitioned) {
        mesh = std::make_shared<Mesh>(MeshComm(MPI_COMM_WORLD));
        mesh->build_from_arrays_global_and_partition(2, coordinates, offsets, vertices, shapes,
                                                     PartitionHint::Cells, /*ghost_layers=*/1,
                                                     {{"partition_method", "block"}});
    } else {
        auto base = std::make_shared<MeshBase>();
        base->build_from_arrays(2, coordinates, offsets, vertices, shapes);
        std::vector<gid_t> vertex_gids(base->n_vertices());
        std::iota(vertex_gids.begin(), vertex_gids.end(), gid_t{0});
        std::vector<gid_t> cell_gids(base->n_cells());
        std::iota(cell_gids.begin(), cell_gids.end(), gid_t{0});
        base->set_vertex_gids(std::move(vertex_gids));
        base->set_cell_gids(std::move(cell_gids));
        base->finalize();
        mesh = create_mesh(std::move(base), MeshComm(MPI_COMM_SELF));
    }
    auto& local = mesh->local_mesh();
    const auto& X = local.X_ref();
    const auto on_side = [&](index_t a, index_t b) {
        const auto xa = X[2 * static_cast<std::size_t>(a)], ya = X[2 * static_cast<std::size_t>(a) + 1];
        const auto xb = X[2 * static_cast<std::size_t>(b)], yb = X[2 * static_cast<std::size_t>(b) + 1];
        const auto edge = [](double s) { return std::abs(s) < 1e-12 || std::abs(s - 1.0) < 1e-12; };
        return (std::abs(xa - xb) < 1e-12 && edge(xa)) || (std::abs(ya - yb) < 1e-12 && edge(ya));
    };
    for (const auto face : local.boundary_faces()) {
        const auto face_vertices = local.face_vertices(face);
        if (face_vertices.size() == 2u && on_side(face_vertices[0], face_vertices[1])) {
            mesh->set_boundary_label(face, boundary_marker);
        }
    }
    // Every wall face of the square is labelled, each counted once by its owner.
    long long owned_walls = 0;
    for (const auto face : svmp::DistributedTopology::global_boundary_faces(*mesh, /*owned_only=*/true)) {
        if (local.boundary_label(face) == boundary_marker) {
            ++owned_walls;
        }
    }
    if (partitioned) {
        MPI_Allreduce(MPI_IN_PLACE, &owned_walls, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    }
    EXPECT_EQ(owned_walls, 4 * n) << "the walls of the square are not labelled exactly once";

    FE::systems::FESystem system(mesh);
    {
        using namespace FE::forms;
        const auto coordinates_expr = FormExpr::coordinate();
        const auto force = ns_mms::bodyAcceleration(
            component(coordinates_expr, 0), component(coordinates_expr, 1),
            FE::systems::timeFunction(system, "mms_amplitude", ns_mms::velocityAmplitude),
            FE::systems::timeFunction(system, "mms_amplitude_rate", ns_mms::velocityAmplitudeRate),
            FE::systems::timeFunction(system, "mms_pressure", ns_mms::pressureAmplitude));
        ns::IncompressibleNavierStokesVMSOptions options;
        options.density = ns_mms::kDensity;
        options.viscosity = ns_mms::kViscosity;
        options.stabilization = ns::NavierStokesStabilization::DynamicASGS;
        options.jit_policy.enable = true;
        options.jit_policy.enable_was_explicitly_set = true;
        options.has_body_force_spacetime = true;
        options.body_force_spacetime = {force[0], force[1], 0.0};
        options.velocity_dirichlet = {{.boundary_marker = boundary_marker, .value = {1.0, 0.0, 0.0}}};
        options.node_pressure_constraints.id_type =
            ns::IncompressibleNavierStokesVMSOptions::NodePressureConstraintIdType::GlobalVertexGid;
        options.node_pressure_constraints.values = {{.node_id = 0, .pressure = 0.0}};
        auto p1 = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
        auto velocity = std::make_shared<FE::spaces::ProductSpace>(p1, 2);
        ns::IncompressibleNavierStokesVMSModule(velocity, p1, std::move(options)).registerOn(system);
        if (!condensed) {
            // The monolithic reference (the module condenses the subscale).
            system.keepCellLocalFieldsMonolithic("equations");
        }
    }
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    FE::systems::SetupOptions setup;
    setup.dof_options.my_rank = partitioned ? rank : 0;
    setup.dof_options.world_size = partitioned ? size : 1;
    setup.dof_options.mpi_comm = partitioned ? MPI_COMM_WORLD : MPI_COMM_SELF;
    system.setup(setup);
    {
        // The strong values: both velocity components at the 4 n wall
        // vertices, and the pressure node.
        const auto count_constrained = [&](FE::FieldId field) {
            const auto first = system.fieldDofOffset(field);
            const auto last = first + system.fieldDofHandler(field).getNumDofs();
            long long count = 0;
            for (const auto row : system.dofHandler().getPartition().locallyOwned().toVector()) {
                if (row >= first && row < last && system.constraints().isConstrained(row)) {
                    ++count;
                }
            }
            if (partitioned) {
                MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            }
            return count;
        };
        EXPECT_EQ(count_constrained(system.findFieldByName("u")), 8 * n);
        EXPECT_EQ(count_constrained(system.findFieldByName("p")), 1);
    }

    std::unique_ptr<BackendFactory> factory;
    const char* backend = std::getenv("SVMP_TEST_DASGS_RANKS_BACKEND");   // diagnosis: "eigen" or "fsils"
    const bool fsils = backend != nullptr ? std::string(backend) == "fsils" : partitioned;
    if (fsils) {
        // The system's backend layout: one row per DOF (a cell-local field
        // next to nodal ones) and its permutation.
        BackendFactory::CreateOptions create;
        const auto permutation = system.dofPermutation();
        create.dof_per_node = permutation && permutation->dof_per_node > 0 ? permutation->dof_per_node : 1;
        create.dof_permutation = permutation;
        create.mpi_comm = MPI_COMM_WORLD;
        factory = BackendFactory::create(BackendKind::FSILS, create);
    } else {
        factory = BackendFactory::create(BackendKind::Eigen);
    }
    SolverOptions linear_options;
    linear_options.method = SolverMethod::Direct;
    auto linear = factory->createLinearSolver(linear_options);
    FE::testing::TimedLinearSolver timed(*linear);
    if (cost != nullptr) {
        const auto* dist = condensed ? system.distributedCondensedSparsityIfAvailable("equations")
                                     : system.distributedSparsityIfAvailable("equations");
        long long nnz = partitioned && dist != nullptr
                            ? static_cast<long long>(dist->getLocalNnz())
                            : static_cast<long long>(condensed ? system.condensedSparsity("equations").getNnz()
                                                               : system.sparsity("equations").getNnz());
        if (partitioned && dist != nullptr) MPI_Allreduce(MPI_IN_PLACE, &nnz, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        cost->nnz = nnz;
    }

    constexpr double t0 = 0.1, dt = 1e-2;
    constexpr int steps = 10;
    const auto n_dofs = system.dofHandler().getNumDofs();
    auto history = ts::TimeHistory::allocate(*factory, n_dofs);
    history.u().zero();
    history.setTime(t0);
    system.updateConstraints(t0, dt);
    system.constraints().distribute(history.u());
    history.u().updateGhosts();
    for (int k = 1; k <= history.historyDepth(); ++k) history.uPrevK(k).copyFrom(history.u());
    history.primeDtHistory(dt);

    RankRun out;
    out.start = ts::initializeOverlappingFields(system, *factory, *linear, history, {.time = t0});

    const auto ga = ts::utils::generalizedAlphaFirstOrderFromRhoInf(rho_inf);
    auto integrator = std::make_shared<ts::GeneralizedAlphaFirstOrderIntegrator>(
        ts::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m, .alpha_f = ga.alpha_f, .gamma = ga.gamma, .history_rate_order = 0});
    FE::systems::TransientSystem transient(system, integrator);
    ts::TimeLoopOptions loop;
    loop.scheme = ts::SchemeKind::GeneralizedAlpha;
    loop.generalized_alpha_rho_inf = rho_inf;
    loop.t0 = t0;
    loop.t_end = t0 + steps * dt;
    loop.dt = dt;
    loop.max_steps = steps;
    loop.newton.residual_op = loop.newton.jacobian_op = "equations";
    loop.newton.abs_tolerance = 1e-11;
    loop.newton.rel_tolerance = 1e-10;
    ts::TimeLoopCallbacks callbacks;
    int iterations = 0;
    callbacks.on_nonlinear_done = [&](const ts::TimeHistory&, const ts::NewtonReport& newton) {
        iterations = newton.iterations;
    };
    callbacks.on_step_accepted = [&](const ts::TimeHistory&) { out.newton.push_back(iterations); };
    callbacks.on_step_rejected = [&](const ts::TimeHistory&, ts::StepRejectReason, const ts::NewtonReport&) {
        ++out.rejected;
    };
    MPI_Comm timing_comm = partitioned ? MPI_COMM_WORLD : MPI_COMM_SELF;
    MPI_Barrier(timing_comm);
    const auto t_start = std::chrono::steady_clock::now();
    const auto report = ts::TimeLoop(loop).run(transient, *factory, timed, history, callbacks);
    if (cost != nullptr) {
        double times[2] = {std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(),
                           timed.seconds};
        MPI_Allreduce(MPI_IN_PLACE, times, 2, MPI_DOUBLE, MPI_MAX, timing_comm);
        cost->loop_seconds = times[0];
        cost->solve_seconds = times[1];
        cost->solves = timed.solves;
        cost->steps = static_cast<int>(out.newton.size());
        cost->newton = 0;
        for (const auto k : out.newton) cost->newton += k;
    }
    EXPECT_TRUE(report.success) << report.message;
    EXPECT_EQ(report.steps_taken, steps);

    // The accepted endpoint, keyed by entity, from the owned entities of each rank.
    auto& endpoint = history.uPrevK(1);
    endpoint.updateGhosts();
    auto view = endpoint.createAssemblyView();
    const auto u_id = system.findFieldByName("u");
    const auto p_id = system.findFieldByName("p");
    const auto z_id = system.findFieldByName("u_subscale");
    std::vector<long long> keys;
    std::vector<double> values;
    const auto& vertex_gids = local.vertex_gids();
    for (index_t v = 0; v < static_cast<index_t>(local.n_vertices()); ++v) {
        if (partitioned && !mesh->is_owned_vertex(v)) continue;
        for (const auto& [field, which, count] : {std::tuple{u_id, 0, 2}, std::tuple{p_id, 1, 1}}) {
            const auto dofs = system.fieldDofHandler(field).getEntityDofMap()->getVertexDofs(
                static_cast<FE::GlobalIndex>(v));
            for (int c = 0; c < count; ++c) {
                const auto gid = vertex_gids.empty() ? static_cast<long long>(v)
                                                     : static_cast<long long>(vertex_gids[static_cast<std::size_t>(v)]);
                keys.insert(keys.end(), {gid, which, c});
                values.push_back(view->getVectorEntry(system.fieldDofOffset(field) + dofs[static_cast<std::size_t>(c)]));
            }
        }
    }
    const auto& cell_gids = local.cell_gids();
    for (index_t c = 0; c < static_cast<index_t>(local.n_cells()); ++c) {
        if (partitioned && !mesh->is_owned_cell(c)) continue;
        const auto dofs = system.fieldDofHandler(z_id).getCellDofs(static_cast<FE::GlobalIndex>(c));
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            const auto gid = cell_gids.empty() ? static_cast<long long>(c)
                                               : static_cast<long long>(cell_gids[static_cast<std::size_t>(c)]);
            keys.insert(keys.end(), {gid, 2, static_cast<long long>(i)});
            values.push_back(view->getVectorEntry(system.fieldDofOffset(z_id) + dofs[i]));
        }
    }
    if (partitioned) {
        int count = static_cast<int>(values.size());
        std::vector<int> counts(static_cast<std::size_t>(size)), displs(static_cast<std::size_t>(size), 0);
        MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        for (int r = 1; r < size; ++r) displs[r] = displs[r - 1] + counts[r - 1];
        const int total = displs.back() + counts.back();
        std::vector<double> all_values(static_cast<std::size_t>(total));
        MPI_Allgatherv(values.data(), count, MPI_DOUBLE, all_values.data(), counts.data(), displs.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);
        std::vector<int> key_counts(counts), key_displs(displs);
        for (auto& k : key_counts) k *= 3;
        for (auto& k : key_displs) k *= 3;
        std::vector<long long> all_keys(static_cast<std::size_t>(3 * total));
        MPI_Allgatherv(keys.data(), 3 * count, MPI_LONG_LONG, all_keys.data(), key_counts.data(), key_displs.data(),
                       MPI_LONG_LONG, MPI_COMM_WORLD);
        keys = std::move(all_keys);
        values = std::move(all_values);
    }
    for (std::size_t i = 0; i < values.size(); ++i) {
        out.fields[{keys[3 * i], static_cast<int>(keys[3 * i + 1]), static_cast<int>(keys[3 * i + 2])}] = values[i];
    }
    return out;
}

// Phase 3 (g): the same run partitioned over the ranks of mpiexec and serial
// on one rank: identical Newton iteration counts and acceptance, and fields
// within the solver tolerance.  Run under mpiexec with 1, 2 and 4 ranks.  The
// cell-local subscale next to the nodal fields gives the system one backend
// row per DOF, the DOFs of a cell owned by the cell's owner.
TEST(NavierStokesVMSManufacturedMPI, DynamicSubgridScalesDoNotDependOnTheRankCount)
{
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized == 0) {
        GTEST_SKIP() << "Run this test under mpiexec.";
    }
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    constexpr int n = 8;
    const auto distributed = runOnRanks(n, true);
    const auto serial = runOnRanks(n, false);
    EXPECT_EQ(distributed.newton, serial.newton);
    EXPECT_EQ(distributed.rejected, serial.rejected);
    EXPECT_EQ(distributed.fields.size(), serial.fields.size());
    std::array<double, 3> scale{}, worst{};
    for (const auto& [key, value] : serial.fields) {
        scale[static_cast<std::size_t>(std::get<1>(key))] =
            std::max(scale[static_cast<std::size_t>(std::get<1>(key))], std::abs(value));
    }
    for (const auto& [key, value] : serial.fields) {
        const auto it = distributed.fields.find(key);
        if (it == distributed.fields.end()) {
            ADD_FAILURE() << "missing entity " << std::get<0>(key) << " field " << std::get<1>(key);
            continue;
        }
        const auto f = static_cast<std::size_t>(std::get<1>(key));
        worst[f] = std::max(worst[f], std::abs(it->second - value) / scale[f]);
    }
    if (rank == 0) {
        std::cout << std::setprecision(3) << "ranks=" << size << " newton:";
        for (const int k : distributed.newton) std::cout << ' ' << k;
        std::cout << " (serial:";
        for (const int k : serial.newton) std::cout << ' ' << k;
        std::cout << ") rejected=" << distributed.rejected << " start split=" << distributed.start.split_defect
                  << " rate=" << distributed.start.rate_defect << " state_change=" << distributed.start.state_change
                  << " | max relative difference u=" << worst[0] << " p=" << worst[1] << " z=" << worst[2] << '\n';
    }
    for (const double difference : worst) {
        EXPECT_LE(difference, 1e-9);
    }
}

// F4 on the production path: the DynamicASGS subscale condensed, TimeLoop and
// Newton with FSILS on the partitioned mesh at the ranks of mpiexec, against
// the serial monolithic run (the reference) and the serial condensed run:
// identical Newton iterations and acceptance; fields within the band of the
// problem's own round-off sensitivity (P4-F-8R; 1e-9 here, as gate (g)).
TEST(NavierStokesVMSManufacturedMPI, DynamicSubgridScalesCondensedDoNotDependOnTheRankCount)
{
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized == 0) {
        GTEST_SKIP() << "Run this test under mpiexec.";
    }
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    constexpr int n = 8;
    const auto distributed = runOnRanks(n, /*partitioned=*/true, /*condensed=*/true);
    const auto serial = runOnRanks(n, /*partitioned=*/false, /*condensed=*/false);
    const auto serial_condensed = runOnRanks(n, /*partitioned=*/false, /*condensed=*/true);
    const auto compare = [&](const RankRun& a, const RankRun& b, const char* label) {
        EXPECT_EQ(a.newton, b.newton) << label;
        EXPECT_EQ(a.rejected, b.rejected) << label;
        EXPECT_EQ(a.fields.size(), b.fields.size()) << label;
        std::array<double, 3> scale{}, worst{};
        for (const auto& [key, value] : b.fields) {
            scale[static_cast<std::size_t>(std::get<1>(key))] =
                std::max(scale[static_cast<std::size_t>(std::get<1>(key))], std::abs(value));
        }
        for (const auto& [key, value] : b.fields) {
            const auto it = a.fields.find(key);
            if (it == a.fields.end()) {
                ADD_FAILURE() << label << ": missing entity " << std::get<0>(key) << " field " << std::get<1>(key);
                continue;
            }
            const auto f = static_cast<std::size_t>(std::get<1>(key));
            worst[f] = std::max(worst[f], std::abs(it->second - value) / scale[f]);
        }
        if (rank == 0) {
            std::cout << std::setprecision(3) << "[condensed ranks] ranks=" << size << " " << label << " newton:";
            for (const int k : a.newton) std::cout << ' ' << k;
            std::cout << " (reference:";
            for (const int k : b.newton) std::cout << ' ' << k;
            std::cout << ") rejected=" << a.rejected << " | max relative difference u=" << worst[0]
                      << " p=" << worst[1] << " z=" << worst[2] << '\n';
        }
        for (const double difference : worst) {
            EXPECT_LE(difference, 1e-9) << label;
        }
    };
    compare(distributed, serial, "distributed condensed vs serial monolithic");
    compare(serial_condensed, serial, "serial condensed vs serial monolithic");
}

/// The cost of the production path, condensed against monolithic: the
/// manufactured DynamicASGS case, 10 generalized-alpha steps on the N x N
/// square, FSILS at the ranks of mpiexec and Eigen on one rank, three
/// alternating repeats.  Per step: the time loop (Newton total), the linear
/// solves and the rest (assembly, condensation, vector updates).  Measurement
/// (run on demand).
TEST(NavierStokesVMSManufacturedMPI, DISABLED_DynamicSubgridScalesCondensedCost)
{
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized == 0) {
        GTEST_SKIP() << "Run this test under mpiexec.";
    }
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    constexpr int repeats = 3;
    using Costs = std::vector<FE::testing::LoopCost>;
    const auto best = [](const Costs& c, auto value, bool worst) {
        double out = worst ? 0.0 : 1e300;
        for (const auto& k : c) {
            const double v = value(k) / std::max(1, k.steps);
            out = worst ? std::max(out, v) : std::min(out, v);
        }
        return out;
    };
    const auto loop = [](const FE::testing::LoopCost& k) { return k.loop_seconds; };
    const auto solve = [](const FE::testing::LoopCost& k) { return k.solve_seconds; };
    const auto rest = [](const FE::testing::LoopCost& k) { return k.loop_seconds - k.solve_seconds; };
    for (const int n : {16, 32}) {
        for (const bool partitioned : {true, false}) {
            if (!partitioned && size != 1) continue;
            const std::string label = std::string(partitioned ? "FSILS" : "Eigen") + " ranks=" + std::to_string(size) +
                                      " N=" + std::to_string(n) + " 10 GA steps";
            Costs mono(repeats), cond(repeats);
            RankRun first_mono, first_cond;
            for (int r = 0; r < repeats; ++r) {
                auto m = runOnRanks(n, partitioned, /*condensed=*/false, &mono[static_cast<std::size_t>(r)]);
                auto c = runOnRanks(n, partitioned, /*condensed=*/true, &cond[static_cast<std::size_t>(r)]);
                if (r == 0) {
                    first_mono = std::move(m);
                    first_cond = std::move(c);
                }
            }
            EXPECT_EQ(first_cond.newton, first_mono.newton) << label;
            EXPECT_EQ(first_cond.rejected, first_mono.rejected) << label;
            if (rank != 0) continue;
            for (const auto& [path, c] : {std::pair<const char*, const Costs*>{"monolithic", &mono}, {"condensed", &cond}}) {
                std::cout << std::setprecision(4) << "[condensed-cost] NS " << label << " " << path
                          << ": nnz=" << c->front().nnz << " steps=" << c->front().steps
                          << " newton=" << c->front().newton << " solves=" << c->front().solves
                          << " | per step best s (spread): loop " << best(*c, loop, false) << " ("
                          << (best(*c, loop, true) - best(*c, loop, false)) / best(*c, loop, false) << "), solve "
                          << best(*c, solve, false) << " ("
                          << (best(*c, solve, true) - best(*c, solve, false)) / best(*c, solve, false) << "), rest "
                          << best(*c, rest, false) << " ("
                          << (best(*c, rest, true) - best(*c, rest, false)) / best(*c, rest, false) << ")\n";
            }
            std::cout << std::setprecision(4) << "[condensed-cost] NS " << label
                      << " condensed/monolithic (best per step): loop "
                      << best(cond, loop, false) / best(mono, loop, false) << ", solve "
                      << best(cond, solve, false) / best(mono, solve, false) << ", rest "
                      << best(cond, rest, false) / best(mono, rest, false) << ", nnz "
                      << static_cast<double>(cond.front().nnz) / static_cast<double>(mono.front().nnz) << "\n";
        }
    }
}
#endif

} // namespace
} // namespace svmp::Physics::test

#else

TEST(NavierStokesVMSManufactured, SpatialConvergence)
{
    GTEST_SKIP() << "Requires native meshes, Eigen and LLVM JIT";
}

#endif
