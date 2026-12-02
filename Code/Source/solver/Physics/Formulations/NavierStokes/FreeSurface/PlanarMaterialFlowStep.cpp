/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "PlanarMaterialFlowStep.h"
#include "PlanarMaterialFlowHistory.h"
#include "FE/Interfaces/PlanarMaterialCut.h"
#include "FE/LevelSet/LevelSetGeometryService.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/PlanarMaterialP1VertexTrace.h"
#include "FE/TimeStepping/TimeSteppingUtils.h"
#include <bit>
#include <cmath>

namespace svmp::Physics::formulations::navier_stokes::free_surface {
namespace {
namespace ts = FE::timestepping;
using FE::Real;
using FE::dofs::PlanarMaterialP1Layout;
using FE::interfaces::PlanarMaterialCut;
using FE::interfaces::PlanarMaterialTriangle;
using FE::interfaces::PlanarTriangleCoordinates;
using FE::systems::CollectiveCommunicator;

template<class F>
void prepareCollectively(const CollectiveCommunicator& comm, const char* phase, F&& prepare)
{
    std::exception_ptr failure;
    try { prepare(); } catch (...) { failure = std::current_exception(); }
    FE::systems::requireCollectivePhasePreparation(failure, comm, phase);
}

std::vector<Real> stageVelocity(const ts::CandidateStageObservation& observation,
                                const FE::systems::FESystem& system, FE::FieldId velocity,
                                const PlanarMaterialP1Layout& layout, const CollectiveCommunicator& comm)
{
    FE::systems::SystemStateView state;
    state.u_vector = observation.state_vector;
    const auto values = FE::systems::captureFeOrderedVectorCollectively(state, comm);
    std::vector<Real> field;
    prepareCollectively(comm, "read regional Newton stage", [&] {
        field.resize(2 * layout.numRows());
        const auto& map = system.fieldMap();
        const auto u = map.getFieldIndex(system.fieldRecord(velocity).name);
        for (FE::GlobalIndex row = 0; row < layout.numRows(); ++row)
            for (int d = 0; d < 2; ++d)
                field[2 * row + d] = values.at(map.componentToGlobal(u, d, row));
    });
    return field;
}
} // namespace

PlanarMaterialFlowStep advancePlanarMaterialFlow(FE::systems::TransientSystem& transient,
    FE::level_set::LevelSetGeometryService& geometry, const ts::TimeHistory& committed,
    const ts::TimeLoopOptions& requested, int max_geometry_iterations, Real displacement_tolerance,
    const std::function<PlanarMaterialFlowSolvers()>& create_solvers,
    const std::function<void(const ts::TimeHistory&)>& refresh_geometry)
{
    auto& system = transient.system();
    const auto& mesh = system.meshAccess();
#if FE_HAS_MPI
    const CollectiveCommunicator comm(system.activeMpiCommunicator());
#else
    const CollectiveCommunicator comm;
#endif
    const auto* fluid = system.findAttachment<PlanarMaterialFlowDomain>();
    const Real dt = requested.dt;
    const bool generalized_alpha = requested.scheme == ts::SchemeKind::GeneralizedAlpha;
    Real stage_elapsed = dt, gamma_dt = dt;
    prepareCollectively(comm, "prepare material fluid time step", [&] {
        if (!fluid || !create_solvers || !refresh_geometry || max_geometry_iterations <= 0 ||
            !std::isfinite(dt) || dt <= 0 || !std::isfinite(displacement_tolerance) || displacement_tolerance < 0 ||
            !std::isfinite(committed.time()+dt) || !(committed.time()+dt > committed.time()) ||
            system.temporalOrder() != 1 ||
            (!generalized_alpha && requested.scheme != ts::SchemeKind::BackwardEuler && requested.scheme != ts::SchemeKind::DG0))
            throw std::invalid_argument("invalid first-order planar material fluid step");
        if (generalized_alpha) {
            const Real previous = committed.stepIndex() > 0 && committed.hasUDotState() ? committed.dtPrev() : dt;
            const auto alpha = ts::utils::generalizedAlphaFirstOrderForStep(requested.generalized_alpha_rho_inf, previous, dt);
            stage_elapsed *= alpha.alpha_f;
            gamma_dt *= alpha.gamma;
        }
    });
    const std::array<std::uint64_t, 6> policy{static_cast<std::uint64_t>(requested.scheme),
        static_cast<std::uint64_t>(max_geometry_iterations), std::bit_cast<std::uint64_t>(dt),
        std::bit_cast<std::uint64_t>(stage_elapsed), std::bit_cast<std::uint64_t>(displacement_tolerance),
        std::bit_cast<std::uint64_t>(fluid->density)};
    if (!FE::systems::collectiveCanonicalWordsAgree(policy, comm, "material fluid step policy"))
        throw std::invalid_argument("ranks selected different material fluid step policies");

    const auto source = geometry.captureMaterialSource(fluid->domain_id);
    const auto source_layout = FE::dofs::buildPlanarMaterialP1Layout(*source, mesh, comm);
    const auto saved = capturePlanarMaterialFlowHistory(system, committed, fluid->velocity, fluid->pressure, source_layout, *source);
    const FE::systems::PlanarMaterialSourceDensity density = [rho = fluid->density](auto, auto, const auto&) { return rho; };
    std::vector<PlanarMaterialTriangle> images;
    std::vector<PlanarTriangleCoordinates> initial_velocity, trial_velocity;
    prepareCollectively(comm, "predict material motion from accepted velocity", [&] {
        images = source->mapP1Displacement(mesh, [](const auto&) { return PlanarTriangleCoordinates{}; });
        initial_velocity.resize(images.size());
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto& image = images[i];
            const auto& rows = source_layout.volumeRows(image.source_parent_global_id, image.source_region);
            PlanarTriangleCoordinates field{};
            for (std::size_t j = 0; j < 3; ++j)
                for (int d = 0; d < 2; ++d)
                    field[j][d] = saved.velocity(rows[j], d);
            initial_velocity[i] = image.sourceP1VertexValues(field);
        }
        trial_velocity = initial_velocity;
    });
    auto options = requested;
    options.t0 = committed.time();
    options.t_end = committed.time() + dt;
    options.max_steps = 1;
    options.step_controller.reset();
    const auto make_solvers = [&] {
        PlanarMaterialFlowSolvers solvers;
        prepareCollectively(comm, "prepare native solver for regional field layout", [&] {
            solvers = create_solvers();
            if (!solvers.factory || !solvers.linear)
                throw std::invalid_argument("material fluid step requires a receiving backend and linear solver");
        });
        return solvers;
    };
    Real defect = 0, vertex_correction = 0;
    for (int iteration = 1; iteration <= max_geometry_iterations; ++iteration) {
        auto transaction = geometry.beginTransaction();
        PlanarMaterialFlowStep result;
        try {
            std::vector<PlanarMaterialTriangle> trial;
            prepareCollectively(comm, "trace corrected material vertices", [&] {
                trial.reserve(images.size());
                for (std::size_t i = 0; i < images.size(); ++i) {
                    if (generalized_alpha) {
                        trial.push_back(images[i].withLinearVelocityInTime(stage_elapsed, initial_velocity[i],
                                                                           trial_velocity[i]));
                    } else {
                        auto displacement = trial_velocity[i];
                        for (auto& vertex : displacement)
                            for (Real& component : vertex)
                                component *= stage_elapsed;
                        trial.push_back(images[i].withVertexDisplacements(displacement));
                    }
                }
            });
            auto arriving = geometry.stageMaterialImages(*source, trial);
            auto install = [&](const PlanarMaterialCut& cut, Real elapsed, const ts::TimeHistory& previous) {
                prepareCollectively(comm, "refresh material geometry", [&] { refresh_geometry(previous); });
                auto stage = preparePlanarMaterialFlowStage(system, cut, elapsed, elapsed);
                system.setCutIntegrationContext(stage.context);
                system.rebindCutFieldLayout();
                return stage;
            };
            auto stage = install(*arriving, stage_elapsed, committed);
            auto solvers = make_solvers();
            auto candidate = restorePlanarMaterialFlowHistory(saved, source_layout, *stage.layout, *arriving,
                                                               system, *solvers.factory, 3, density);
            bool correction_requested = false;
            ts::TimeLoopCallbacks callbacks;
            callbacks.on_candidate_stage = [&](const ts::CandidateStageObservation& observed) {
                const auto field = stageVelocity(observed, system, fluid->velocity, *stage.layout, comm);
                const auto values = FE::systems::samplePlanarMaterialP1Vertices(trial, *arriving, *stage.layout, mesh, field, 2, comm);
                Real local_defect = 0, local_correction = 0;
                prepareCollectively(comm, "measure material kinematic defect", [&] {
                    local_defect = dt * arriving->maximumP1TrajectoryVelocityMismatch(stage_elapsed, [&](const auto& region) {
                        const auto& rows = stage.layout->volumeRows(mesh.getCellGlobalId(region.parent_cell), region.stable_id);
                        PlanarTriangleCoordinates coefficients{};
                        for (std::size_t j = 0; j < 3; ++j)
                            for (int d = 0; d < 2; ++d)
                                coefficients[j][d] = field.at(2 * rows[j] + d);
                        return coefficients;
                    });
                    // The generalized-alpha stage position integrates the two
                    // material velocities by the trapezoid rule on [0,s].
                    const Real position_scale = generalized_alpha ? stage_elapsed / 2 : stage_elapsed;
                    for (std::size_t i = 0; i < images.size(); ++i) {
                        for (std::size_t k = 0; k < 3; ++k) {
                            auto& velocity = trial_velocity[i][k];
                            const Real ux = values.at((3*i+k)*2), uy = values.at((3*i+k)*2+1);
                            local_correction = std::max(local_correction,
                                position_scale * std::hypot(ux - velocity[0], uy - velocity[1]));
                            velocity = {ux, uy, 0};
                        }
                    }
                });
                defect = FE::systems::collectiveMaxDouble(local_defect, comm);
                vertex_correction = FE::systems::collectiveMaxDouble(local_correction, comm);
            };
            callbacks.on_step_candidate_ready = [&](ts::TimeHistory&, const ts::NewtonReport&) -> std::optional<ts::StepRejectReason> {
                if (std::max(defect, vertex_correction) > displacement_tolerance) return ts::StepRejectReason::ErrorTooLarge;
                return {};
            };
            callbacks.on_step_commit_ready = [&](ts::TimeHistory& pending) {
                if (stage_elapsed == dt) return;
                const auto endpoint_fields = capturePlanarMaterialFlowHistory(system, pending, fluid->velocity,
                    fluid->pressure, *stage.layout, *arriving, PlanarMaterialFlowTimeLevel::CandidateEndpoint);
                // The native candidate still belongs to the stage backend until
                // the endpoint geometry, algebra and projection all succeed.
                try {
                    std::vector<PlanarMaterialTriangle> continuation;
                    prepareCollectively(comm, "continue converged material to the endpoint", [&] {
                        continuation = arriving->continueTrajectory(mesh, stage_elapsed, dt);
                    });
                    auto cut = geometry.stageMaterialImages(*arriving, continuation);
                    auto endpoint = install(*cut, dt - stage_elapsed, pending);
                    system.updateConstraints(committed.time() + dt, dt);
                    auto backend = make_solvers();
                    auto transferred = restorePlanarMaterialFlowHistory(endpoint_fields, *stage.layout,
                        *endpoint.layout, *cut, system, *backend.factory, 3, density);
                    if (FE::systems::collectiveAnyTrue(!system.constraints().empty(), comm))
                        ts::distributeTransferredGeneralizedAlphaEndpoint(system, transferred, options.newton.residual_op, gamma_dt);
                    result.layout = std::move(endpoint.layout);
                    result.material = std::move(cut);
                    result.solvers = std::move(backend);
                    pending = std::move(transferred);
                } catch (...) {
                    // Native rejection restores its stage-sized rate vectors.
                    geometry.setMaterialSource(fluid->domain_id, arriving);
                    system.setCutIntegrationContext(stage.context);
                    system.rebindCutFieldLayout();
                    throw;
                }
            };
            callbacks.on_step_rejected = [&](const auto&, auto reason, const auto&) {
                correction_requested = reason == ts::StepRejectReason::ErrorTooLarge &&
                                       std::max(defect, vertex_correction) > displacement_tolerance;
            };
            try {
                const auto report = ts::TimeLoop(options).run(transient, *solvers.factory, *solvers.linear, candidate, callbacks);
                if (!report.success || report.steps_taken != 1) throw std::runtime_error(report.message);
            } catch (...) {
                if (!correction_requested) throw;
            }
            if (correction_requested) {
                transaction->rollback();
                continue;
            }
            if (!result.material) {
                result.solvers = std::move(solvers);
                result.material = std::move(arriving);
                result.layout = std::move(stage.layout);
            }
            result.history = std::move(candidate);
            result.geometry_iterations = iteration;
            result.kinematic_defect = defect;
            result.stage_position_correction = vertex_correction;
        } catch (...) {
            transaction->rollback();
            throw;
        }
        transaction->commit();
        return result;
    }
    throw std::runtime_error("material interface did not converge within " + std::to_string(max_geometry_iterations)
                             + " geometry iterations, displacement defect " + std::to_string(defect));
}
} // namespace svmp::Physics::formulations::navier_stokes::free_surface
