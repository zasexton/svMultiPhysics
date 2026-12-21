/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "PlanarMaterialFlowStep.h"
#include "FE/Interfaces/PlanarMaterialCut.h"
#include "FE/LevelSet/LevelSetGeometryService.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/PlanarMaterialP1VertexTrace.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "FE/TimeStepping/StepIntegration.h"
#include "FE/TimeStepping/TimeSteppingUtils.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <iomanip>
#include <sstream>

namespace svmp::Physics::formulations::navier_stokes::free_surface {
namespace {
namespace ts = FE::timestepping;
using FE::Real;
using FE::dofs::PlanarMaterialP1Layout;
using FE::interfaces::PlanarMaterialCut;
using FE::interfaces::PlanarMaterialTriangle;
using FE::interfaces::PlanarTriangleCoordinates;
using FE::systems::CollectiveCommunicator;

// One frozen solve never retries internally. A new physical interval needs
// new charts, projected histories and solvers from the accepted geometry.
struct PhysicalAttempt final : ts::StepController {
    PhysicalAttempt(const ts::TimeLoopOptions& options, int step, int attempt)
        : options(options), step(step), attempt(attempt) {}
    const ts::TimeLoopOptions& options;
    int step, attempt;
    std::optional<ts::StepRejectReason> reason;
    ts::StepAttemptInfo info;
    std::optional<ts::StepDecision> decision;
    int maxRetries() const noexcept override { return 0; }
    void record(ts::StepAttemptInfo native)
    {
        info = std::move(native);
        info.t_end = options.t_end;
        info.step_index = step;
        info.attempt_index = attempt;
    }
    ts::StepDecision onRejected(const ts::StepAttemptInfo& native, ts::StepRejectReason why) override
    {
        record(native);
        reason = why;
        return {.accept=false, .retry=false};
    }
    ts::StepDecision onAccepted(const ts::StepAttemptInfo& native) override
    {
        record(native);
        decision = options.step_controller->onAccepted(info);
        if (!decision->accept) reason = ts::StepRejectReason::ErrorTooLarge;
        auto stop = *decision;
        stop.retry = false;
        return stop;
    }
};

struct HostLayout {
    ts::TimeHistory& history;
    std::unique_ptr<FE::backends::BackendFactory>& factory;
    std::unique_ptr<FE::backends::LinearSolver>& linear;
};

struct ScopedFlowLayout {
    HostLayout host;
    ts::TimeHistory& incoming;
    PlanarMaterialFlowSolvers& solvers;
    ScopedFlowLayout(HostLayout h, ts::TimeHistory& state, PlanarMaterialFlowSolvers& backend)
        : host(h), incoming(state), solvers(backend) { exchange(); }
    ~ScopedFlowLayout() { exchange(); }
    void exchange() noexcept
    {
        std::swap(host.history, incoming);
        host.factory.swap(solvers.factory);
        host.linear.swap(solvers.linear);
    }
};

struct LocalizedContact {
    FE::interfaces::PlanarMaterialContact event;
    std::string description;
};

struct RunAttempt {
    HostLayout host;
    const ts::TimeLoopCallbacks& observers;
    std::shared_ptr<PhysicalAttempt> policy;
    int& next_observation_attempt;
    const LocalizedContact* required_contact;
    std::vector<FE::systems::PlanarMaterialFieldBalance>* balances;

    int startObservation(const ts::TimeHistory& history)
    {
        if (next_observation_attempt == std::numeric_limits<int>::max())
            throw std::overflow_error("material solver attempt index overflow");
        const int index = next_observation_attempt++;
        if (observers.on_step_start) observers.on_step_start(history);
        return index;
    }
};

struct RejectedMaterialStep : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct RejectedMaterialClock : RejectedMaterialStep { using RejectedMaterialStep::RejectedMaterialStep; };

// Only conflicts reported by materializing a trial image use the physical retry.
struct RejectedMaterialImage : RejectedMaterialStep {
    using RejectedMaterialStep::RejectedMaterialStep;
    // A solved stage has already delivered its native start observation.
    std::optional<ts::NewtonReport> solved_stage;
    std::optional<FE::interfaces::PlanarMaterialContact> contact;

};

} // namespace

FE::systems::PlanarMaterialHistorySlots planarMaterialHistorySlots(const ts::TimeHistory& history)
{
    FE::systems::PlanarMaterialHistorySlots slots{
        .rates = history.hasUDotState(),
        .clock = {.step_index = history.stepIndex(), .time = history.time(), .dt = history.dt(),
                  .dt_prev = history.dtPrev(), .dt_history = {history.dtHistory().begin(), history.dtHistory().end()}}};
    history.forEachSlot([&](ts::TimeHistorySlot, const FE::backends::GenericVector& vector) {
        slots.vectors.push_back(&vector);
    });
    return slots;
}

ts::TimeHistory restorePlanarMaterialHistory(const FE::systems::PlanarMaterialSlotSnapshot& snapshot,
    const PlanarMaterialP1Layout& source_layout, const PlanarMaterialP1Layout& target_layout,
    const PlanarMaterialCut& arriving, const FE::systems::FESystem& receiving_system,
    const FE::backends::BackendFactory& receiving_factory, int quadrature_order,
    const FE::systems::PlanarMaterialSourceWeight& weight)
{
    ts::TimeHistory receiving;
    FE::systems::restorePlanarMaterialSlots(snapshot, source_layout, target_layout, arriving, receiving_system,
        receiving_factory, [&](const FE::systems::PlanarMaterialHistoryClock& clock, bool rates) {
            receiving = ts::TimeHistory::allocate(receiving_factory, receiving_system.dofHandler().getNumDofs(),
                                                  static_cast<int>(clock.dt_history.size()), rates);
            receiving.setTime(clock.time);
            receiving.setStepIndex(clock.step_index);
            receiving.setDt(clock.dt);
            receiving.setDtHistory(clock.dt_history);
            receiving.setPrevDt(clock.dt_prev);
            std::vector<FE::backends::GenericVector*> slots;
            receiving.forEachSlot([&](ts::TimeHistorySlot, FE::backends::GenericVector& vector) {
                slots.push_back(&vector);
            });
            return slots;
        }, quadrature_order, weight);
    return receiving;
}

namespace {

PlanarMaterialFlowStep advanceInterval(FE::systems::TransientSystem& transient,
    FE::level_set::LevelSetGeometryService& geometry, const ts::TimeHistory& committed,
    const ts::TimeLoopOptions& requested, int max_geometry_iterations, Real displacement_tolerance,
    const std::function<PlanarMaterialFlowSolvers()>& create_solvers,
    const std::function<void(const ts::TimeHistory&)>& refresh_geometry, RunAttempt* run)
{
    auto& system = transient.system();
    const auto& mesh = system.meshAccess();
    const auto comm = FE::systems::activeCollectiveCommunicator(system);
    const auto* region = system.findAttachment<FE::systems::PlanarMaterialRegion>();
    const Real start_time = committed.time();
    const Real dt = requested.dt;
    const Real end_time = run ? requested.t_end : start_time + dt;
    // The integrator's level of this attempt: where its stage lies, whether the stage is interior (exact capture
    // with a carried rate) and the rate update of the endpoint transfer.
    FE::systems::OperatorStageMeasurementMetadata level;
    Real stage_elapsed = dt;
    bool interior = false;
    FE::systems::runCollectivePreparation(comm, "prepare material fluid time step", [&] {
        if (!region || !create_solvers || !refresh_geometry || max_geometry_iterations <= 0 ||
            !std::isfinite(dt) || dt <= 0 || !std::isfinite(displacement_tolerance) || displacement_tolerance < 0 ||
            !std::isfinite(committed.time()+dt) || !(committed.time()+dt > committed.time()) ||
            system.temporalOrder() != 1 || !ts::operatorStageCapabilities(requested).observation_available)
            throw std::invalid_argument("invalid first-order planar material fluid step");
        level = ts::nextAttemptTimeLevel(requested, system.temporalOrder(), committed, dt, end_time, 0u);
        stage_elapsed = dt * level.stage_fraction;
        interior = level.capabilities.exact_capture_required;
    });
    const std::array<std::uint64_t, 6> policy{static_cast<std::uint64_t>(requested.scheme),
        static_cast<std::uint64_t>(max_geometry_iterations), std::bit_cast<std::uint64_t>(dt),
        std::bit_cast<std::uint64_t>(stage_elapsed), std::bit_cast<std::uint64_t>(displacement_tolerance),
        std::bit_cast<std::uint64_t>(region->transfer_weight)};
    if (!FE::systems::collectiveCanonicalWordsAgree(policy, comm, "material fluid step policy"))
        throw std::invalid_argument("ranks selected different material fluid step policies");

    auto options = requested;
    options.t0 = committed.time();
    options.t_end = end_time;
    options.max_steps = 1;
    options.step_controller = run ? run->policy : nullptr;
    const Real native_tolerance = options.clockTolerance();
    if (start_time + native_tolerance >= end_time || end_time - start_time <= native_tolerance) {
        std::ostringstream message;
        message << std::setprecision(std::numeric_limits<Real>::max_digits10)
                << "unresolved native flow clock from " << start_time << " to " << end_time;
        throw RejectedMaterialClock(message.str());
    }
    const auto source = geometry.captureMaterialSource(region->generated_domain_id);
    std::optional<FE::interfaces::PlanarMaterialContact> endpoint_contact;
    FE::interfaces::PlanarMaterialContact retained_contact{};
    const auto source_layout = FE::dofs::buildPlanarMaterialP1Layout(*source, mesh, comm);
    std::optional<std::vector<FE::GlobalIndex>> components;
    const auto check_sweep = [&](std::span<const PlanarMaterialTriangle> trial, Real begin, Real end,
                                 std::span<const FE::interfaces::PlanarMaterialSourceId> origins) {
        const auto event = FE::systems::firstDistributedPlanarMaterialContact(trial, start_time, begin, end, comm,
            [&](auto parent, auto region) {
                if (!components) components = source_layout.componentRows();
                return components->at(source_layout.ownerVolumeRows(parent,region)[0]);
            },origins);
        if (!event) return;
        if (event->positive_span && event->at_leg_end && end == dt &&
            event->time[0] == end_time && event->time[1] == end_time) {
            endpoint_contact = event;
            return;
        }
        RejectedMaterialImage rejection(event->description());
        rejection.contact = event;
        throw rejection;
    };
    const auto verify_contact_support = [&](const PlanarMaterialCut& cut, const PlanarMaterialP1Layout& layout) {
        if (!endpoint_contact) return;
        FE::interfaces::PlanarMaterialContact failed;
        if (FE::systems::planarMaterialContactSharesSupport(*endpoint_contact,cut,layout,mesh,comm,&failed,
                run && run->required_contact ? &retained_contact : nullptr)) return;
        std::ostringstream message;
        message << std::setprecision(std::numeric_limits<Real>::max_digits10)
                << "unresolved material contact between " << failed.sources[0].description() << " and "
                << failed.sources[1].description() << " at time " << end_time
                << ": no positive shared wet trace in [" << failed.bounds[0] << ", "
                << failed.bounds[1] << ", " << failed.bounds[2] << ", "
                << failed.bounds[3] << "]";
        throw RejectedMaterialImage(message.str());
    };
    const auto stage_images = [&](const PlanarMaterialCut& from, std::span<const PlanarMaterialTriangle> trial,
                                  Real begin, Real end, std::span<const FE::interfaces::PlanarMaterialSourceId> origins = {}) {
        // A stage may itself land on the merged layout. Check the incoming
        // trajectories before installing it or invoking a Newton solve there.
        check_sweep(trial, begin, end, origins);
        try {
            return geometry.stageMaterialImages(from, trial);
        } catch (const FE::interfaces::PlanarMaterialImageConflict& conflict) {
            throw RejectedMaterialImage(conflict.what());
        }
    };
    const auto saved = FE::systems::capturePlanarMaterialSlots(system, planarMaterialHistorySlots(committed), *region,
        source_layout, *source);
    // The transport field's place in the region's list.
    const auto transport = static_cast<std::size_t>(std::find_if(region->fields.begin(), region->fields.end(),
        [&](const auto& field) { return field.field == region->transport_field; }) - region->fields.begin());
    const FE::systems::PlanarMaterialSourceWeight density = [rho = region->transfer_weight](auto, auto, const auto&) { return rho; };
    auto images = FE::systems::conformingPlanarMaterialSources(*source, mesh, comm);
    const auto acceptedVelocities = [&](const std::vector<PlanarMaterialTriangle>& sources) {
        std::vector<PlanarTriangleCoordinates> result;
        FE::systems::runCollectivePreparation(comm, "predict material motion from accepted velocity", [&] {
            result.reserve(sources.size());
            for (const auto& image : sources) {
                const auto& rows = source_layout.volumeRows(image.source_parent_global_id, image.source_region);
                PlanarTriangleCoordinates field{};
                for (std::size_t j = 0; j < 3; ++j)
                    for (int d = 0; d < 2; ++d)
                        field[j][d] = saved.value(transport, rows[j], d);
                result.push_back(image.sourceP1VertexValues(field));
            }
        });
        return result;
    };
    auto initial_velocity = acceptedVelocities(images);
    auto trial_velocity = initial_velocity;
    const auto make_solvers = [&] {
        PlanarMaterialFlowSolvers solvers;
        FE::systems::runCollectivePreparation(comm, "prepare native solver for regional field layout", [&] {
            solvers = create_solvers();
            if (!solvers.factory || !solvers.linear)
                throw std::invalid_argument("material fluid step requires a receiving backend and linear solver");
        });
        return solvers;
    };
    Real defect = 0, vertex_correction = 0;
    using CorrectionStatus = FE::systems::PlanarMaterialCorrectionStatus;
    // Refined sources retain their exact time maps. A subsequent iteration
    // must not reconstruct a thin child from rounded vertex velocities.
    std::optional<std::vector<PlanarMaterialTriangle>> refined_trial;
    for (int iteration = 1; iteration <= max_geometry_iterations; ++iteration) {
        endpoint_contact.reset();
        auto transaction = geometry.beginTransaction();
        PlanarMaterialFlowStep result;
        try {
            std::vector<PlanarMaterialTriangle> trial;
            FE::systems::runCollectivePreparation(comm, "trace corrected material vertices", [&] {
                if (refined_trial) {
                    trial = std::move(*refined_trial);
                    return;
                }
                trial.reserve(images.size());
                for (std::size_t i = 0; i < images.size(); ++i) {
                    if (interior) {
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
            auto arriving = stage_images(*source, trial, 0, stage_elapsed);
            auto install = [&](const PlanarMaterialCut& cut, Real elapsed, const ts::TimeHistory& previous) {
                FE::systems::runCollectivePreparation(comm, "refresh material geometry", [&] { refresh_geometry(previous); });
                auto stage = FE::systems::preparePlanarMaterialStage(system, cut, elapsed, elapsed);
                system.setCutIntegrationContext(stage.context);
                system.rebindCutFieldLayout();
                return stage;
            };
            auto stage = install(*arriving, stage_elapsed, committed);
            verify_contact_support(*arriving, *stage.layout);
            auto solvers = make_solvers();
            auto candidate = restorePlanarMaterialHistory(saved, source_layout, *stage.layout, *arriving,
                                                          system, *solvers.factory, 3, density);
            bool correction_requested = false;
            bool endpoint_install_started = false;
            std::optional<RejectedMaterialImage> endpoint_conflict;
            std::optional<ts::TimeHistory> transferred;
            std::vector<PlanarMaterialTriangle> endpoint_motion;
            std::vector<Real> measured_stage_velocity;
            std::vector<Real> refinement_field;
            FE::systems::PlanarMaterialP1Correction refined_update;
            bool fit_facets = false;
            const auto coefficients = [&](const std::vector<Real>& field, const auto& region) {
                const auto& rows = stage.layout->volumeRows(mesh.getCellGlobalId(region.parent_cell), region.stable_id);
                PlanarTriangleCoordinates values{};
                for (std::size_t j = 0; j < 3; ++j)
                    for (int d = 0; d < 2; ++d)
                        values[j][d] = field.at(2*rows[j]+d);
                return values;
            };
            const ts::TimeLoopCallbacks empty;
            const auto& observers = run ? run->observers : empty;
            auto callbacks = observers;
            int stage_attempt = 0;
            callbacks.on_step_start = [&](const ts::TimeHistory& h) {
                if (run) stage_attempt = run->startObservation(h);
            };
            // Publish only after the accepted history, solver and cut have
            // all been adopted by the host.
            callbacks.on_step_accepted = {};
            callbacks.on_step_completed = {};
            callbacks.on_dt_updated = {};
            const auto restore_stage = [&] {
                if (!endpoint_install_started) return;
                geometry.setMaterialSource(region->generated_domain_id, arriving);
                system.setCutIntegrationContext(stage.context);
                system.rebindCutFieldLayout();
                endpoint_install_started = false;
            };
            const auto on_endpoint = [&](ts::TimeHistory& pending, const auto& observe) -> decltype(auto) {
                if (run && transferred) {
                    ScopedFlowLayout endpoint_host(run->host, *transferred, result.solvers);
                    return observe(run->host.history);
                }
                return observe(transferred ? *transferred : pending);
            };
            callbacks.on_candidate_stage = [&](const ts::CandidateStageObservation& observed) {
                auto field = FE::systems::restrictedFieldComponentValues(system, observed.state_vector,
                                                                         region->transport_field, *stage.layout, comm);
                std::vector<Real> values;
                if (refined_trial) {
                    refined_update = FE::systems::correctPlanarMaterialP1Trajectories(
                        trial, *arriving, *stage.layout, mesh, field, stage_elapsed, comm,
                        FE::systems::PlanarMaterialFoldDetail::SourceIds);
                } else {
                    values = FE::systems::samplePlanarMaterialP1Vertices(trial, *arriving, *stage.layout,
                                                                       mesh, field, 2, comm);
                }
                Real local_defect = 0, velocity_change = refined_update.maximum_velocity_change;
                FE::systems::runCollectivePreparation(comm, "measure material kinematic defect", [&] {
                    local_defect = dt * arriving->maximumP1TrajectoryVelocityMismatch(stage_elapsed, [&](const auto& region) {
                        return coefficients(field, region);
                    });
                    if (refined_trial) return;
                    for (std::size_t i = 0; i < images.size(); ++i) {
                        for (std::size_t k = 0; k < 3; ++k) {
                            auto& velocity = trial_velocity[i][k];
                            const Real ux = values.at((3*i+k)*2), uy = values.at((3*i+k)*2+1);
                            velocity_change = std::max(velocity_change, std::hypot(ux - velocity[0], uy - velocity[1]));
                            velocity = {ux, uy, 0};
                        }
                    }
                });
                defect = FE::systems::collectiveMaxDouble(local_defect, comm);
                velocity_change = FE::systems::collectiveMaxDouble(velocity_change, comm);
                vertex_correction = (interior ? stage_elapsed / 2 : stage_elapsed) * velocity_change;
                // Before adding a new mode, measure the ordinary corner
                // residual in the same units as the full supremum defect.
                fit_facets = defect > displacement_tolerance && dt * velocity_change <= displacement_tolerance &&
                             refined_update.status != CorrectionStatus::MissingTrace && iteration < max_geometry_iterations;
                if (fit_facets || (refined_update.status == CorrectionStatus::Folded &&
                                   std::max(defect, vertex_correction) > displacement_tolerance))
                    refinement_field = std::move(field);
                else if (run && run->balances && stage_elapsed != dt)
                    measured_stage_velocity = std::move(field);
                if (observers.on_candidate_stage) {
                    auto stage_observation = observed;
                    stage_observation.time_level.prospective_attempt = static_cast<std::uint64_t>(stage_attempt);
                    observers.on_candidate_stage(stage_observation);
                }
            };
            const auto prepare_endpoint = [&](ts::TimeHistory& pending) {
                if (stage_elapsed == dt) return;
                const auto endpoint_fields = FE::systems::capturePlanarMaterialSlots(system,
                    planarMaterialHistorySlots(pending), *region, *stage.layout, *arriving,
                    FE::systems::PlanarMaterialSourceSlot::CandidateEndpoint);
                // The native candidate still belongs to the stage backend until
                // the endpoint geometry, algebra and projection all succeed.
                try {
                    std::vector<PlanarMaterialTriangle> continuation;
                    std::vector<FE::interfaces::PlanarMaterialSourceId> origins;
                    FE::systems::runCollectivePreparation(comm, "continue converged material to the endpoint", [&] {
                        continuation = arriving->continueTrajectory(mesh, stage_elapsed, dt, &origins);
                    });
                    endpoint_install_started = true;
                    auto cut = stage_images(*arriving, continuation, stage_elapsed, dt, origins);
                    if (run && run->balances) endpoint_motion = std::move(continuation);
                    auto endpoint = install(*cut, dt - stage_elapsed, pending);
                    verify_contact_support(*cut, *endpoint.layout);
                    system.updateConstraints(end_time, dt);
                    auto backend = make_solvers();
                    auto history = restorePlanarMaterialHistory(endpoint_fields, *stage.layout,
                        *endpoint.layout, *cut, system, *backend.factory, 3, density);
                    if (FE::systems::collectiveAnyTrue(!system.constraints().empty(), comm))
                        ts::distributeTransferredEndpoint(system, history, options.newton.residual_op, level);
                    result.layout = std::move(endpoint.layout);
                    result.material = std::move(cut);
                    result.map_elapsed = dt - stage_elapsed;
                    result.solvers = std::move(backend);
                    history.setAttemptInterval(dt, end_time);
                    transferred.emplace(std::move(history));
                } catch (...) {
                    restore_stage();
                    throw;
                }
            };
            callbacks.on_step_candidate_ready = [&](ts::TimeHistory& pending, const ts::NewtonReport& nr)
                -> std::optional<ts::StepRejectReason> {
                if (refined_update.status == CorrectionStatus::MissingTrace ||
                    std::max(defect, vertex_correction) > displacement_tolerance) {
                    correction_requested = true;
                    return ts::StepRejectReason::ErrorTooLarge;
                }
                try {
                    prepare_endpoint(pending);
                    if (run && run->required_contact) {
                        bool same=false;
                        FE::systems::runCollectivePreparation(comm,"match the localized material span on the corrected endpoint",[&] {
                            const auto& required=run->required_contact->event;
                            same=endpoint_contact && endpoint_contact->coversMaterialEvent(required) &&
                                retained_contact.intersectsEachMaterialSpan(required);
                        });
                        if (!same) {
                            auto message = "the corrected endpoint did not realize " + run->required_contact->description;
                            if (endpoint_contact) message += ". The corrected event was " + endpoint_contact->description();
                            throw RejectedMaterialImage(message);
                        }
                    }
                } catch (const RejectedMaterialImage& conflict) {
                    endpoint_conflict = conflict;
                    endpoint_conflict->solved_stage = nr;
                    return ts::StepRejectReason::CutTopologyChanged;
                }
                if (!observers.on_step_candidate_ready) return {};
                return on_endpoint(pending, [&](auto& end) { return observers.on_step_candidate_ready(end, nr); });
            };
            callbacks.on_step_candidate_discarded = [&](ts::TimeHistory& pending) {
                if (observers.on_step_candidate_discarded)
                    on_endpoint(pending, [&](auto& end) { observers.on_step_candidate_discarded(end); });
                restore_stage();
            };
            callbacks.on_step_commit_ready = [&](ts::TimeHistory& pending) {
                if (observers.on_step_commit_ready)
                    on_endpoint(pending, [&](auto& end) { observers.on_step_commit_ready(end); });
                if (run && run->balances) {
                    auto& balances = *run->balances;
                    const auto& end = transferred ? *transferred : pending;
                    const auto& end_layout = transferred ? *result.layout : *stage.layout;
                    const auto endpoint = FE::systems::restrictedFieldComponentValues(system, &end.u(),
                                                                                      region->transport_field, end_layout, comm);
                    const auto& first = transferred ? measured_stage_velocity : endpoint;
                    const auto from_source = [&](auto row, auto d) { return saved.value(transport, row, d); };
                    const auto from_first = [&](auto row, auto d) { return first.at(2 * row + d); };
                    const auto first_end = stage_elapsed == dt ? end_time : start_time + stage_elapsed;
                    balances.push_back(FE::systems::measurePlanarMaterialFieldBalance(*source, source_layout,
                        *arriving, *stage.layout, trial, mesh, mesh, start_time, first_end, stage_elapsed,
                        {2, region->transfer_weight, from_source, from_first}, region->texts.balance, comm));
                    if (transferred) {
                        const auto at_end = [&](auto row, auto d) { return endpoint.at(2 * row + d); };
                        balances.push_back(FE::systems::measurePlanarMaterialFieldBalance(*arriving, *stage.layout,
                            *result.material, *result.layout, endpoint_motion, mesh, mesh, first_end, end_time,
                            dt - stage_elapsed, {2, region->transfer_weight, from_first, at_end}, region->texts.balance, comm));
                    }
                }
                if (transferred) pending = std::move(*transferred);
            };
            callbacks.on_step_rejected = [&](const auto& h, auto reason, const auto& nr) {
                // The native gate has discarded the endpoint. Unwind the
                // stage transaction before reporting this physical rejection.
                if (endpoint_conflict) throw *endpoint_conflict;
                if (observers.on_step_rejected) observers.on_step_rejected(h, reason, nr);
                // The fixed-step native loop otherwise raises a generic final
                // gate error. Only our own completed rejection is a geometry iteration.
                if (correction_requested && !options.step_controller)
                    throw RejectedMaterialStep("material kinematic correction requested");
            };
            try {
                ts::TimeLoopReport report;
                if (run) {
                    ScopedFlowLayout active(run->host, candidate, solvers);
                    report = ts::TimeLoop(options).run(transient, *run->host.factory, *run->host.linear,
                                                        run->host.history, callbacks);
                } else {
                    report = ts::TimeLoop(options).run(transient, *solvers.factory, *solvers.linear, candidate, callbacks);
                }
                if (!report.success || report.steps_taken != 1)
                    throw RejectedMaterialStep(report.message);
            } catch (const RejectedMaterialStep&) {
                if (!correction_requested) throw;
            }
            if (correction_requested) {
                transaction->rollback();
                std::vector<std::uint64_t> demand;
                if (fit_facets) {
                    std::vector<std::uint64_t> local;
                    FE::systems::runCollectivePreparation(comm, "locate unresolved receiving facets", [&] {
                        local = arriving->trajectoryCorrectionKnots(stage_elapsed, displacement_tolerance / dt,
                            [&](const auto& region) { return coefficients(refinement_field, region); });
                    });
                    demand = FE::systems::collectiveGatherWords(local, comm, "exchange material refinement knots");
                }
                auto* vertex_update = refined_trial && iteration < max_geometry_iterations ? &refined_update : nullptr;
                using RefitStatus = FE::systems::PlanarMaterialTrajectoryRefit::Status;
                auto fit = FE::systems::refitPlanarMaterialTrajectories(trial, *arriving, *stage.layout, mesh,
                    refinement_field, stage_elapsed, std::move(demand), vertex_update, comm);
                if (fit.status == RefitStatus::Rejected)
                    throw RejectedMaterialStep("material velocity correction lacks a complete admissible map");
                if (fit.status == RefitStatus::Updated)
                    refined_trial = std::move(fit.trajectories);
                if (run && run->policy && iteration < max_geometry_iterations) {
                    run->policy->reason.reset();
                    run->policy->decision.reset();
                }
                continue;
            }
            if (!result.material) {
                result.solvers = std::move(solvers);
                result.material = std::move(arriving);
                result.layout = std::move(stage.layout);
                result.map_elapsed = stage_elapsed;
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
    throw RejectedMaterialStep("material interface did not converge within " + std::to_string(max_geometry_iterations)
                             + " geometry iterations, displacement defect " + std::to_string(defect));
}
} // namespace

PlanarMaterialFlowStep advancePlanarMaterialFlow(FE::systems::TransientSystem& transient,
    FE::level_set::LevelSetGeometryService& geometry, const ts::TimeHistory& committed,
    const ts::TimeLoopOptions& options, int max_iterations, Real tolerance,
    const std::function<PlanarMaterialFlowSolvers()>& make_solvers,
    const std::function<void(const ts::TimeHistory&)>& refresh)
{
    try {
        return advanceInterval(transient, geometry, committed, options, max_iterations, tolerance,
                               make_solvers, refresh, nullptr);
    } catch (const RejectedMaterialImage& conflict) {
        throw FE::interfaces::PlanarMaterialImageConflict(conflict.what());
    }
}

ts::TimeLoopReport runPlanarMaterialFlow(FE::systems::TransientSystem& transient,
    FE::level_set::LevelSetGeometryService& geometry, ts::TimeHistory& committed,
    std::unique_ptr<FE::backends::BackendFactory>& factory, std::unique_ptr<FE::backends::LinearSolver>& linear,
    const ts::TimeLoopOptions& schedule, int max_iterations, Real tolerance,
    const std::function<PlanarMaterialFlowSolvers()>& make_solvers,
    const std::function<void(const ts::TimeHistory&)>& refresh, const ts::TimeLoopCallbacks& observers,
    const std::function<void(const PlanarMaterialCut&, const PlanarMaterialP1Layout&, Real, Real)>& on_material_accepted,
    const PlanarMaterialFlowBalanceObserver& on_component_balance, Real initial_step_ceiling)
{
    const auto comm = FE::systems::activeCollectiveCommunicator(transient.system());
    FE::systems::runCollectivePreparation(comm, "validate carried flow schedule", [&] {
        const ts::TimeLoop validated(schedule);
    });
    const std::array<std::uint64_t, 12> schedule_words{
        std::bit_cast<std::uint64_t>(schedule.t0), std::bit_cast<std::uint64_t>(schedule.t_end), std::bit_cast<std::uint64_t>(schedule.dt),
        static_cast<std::uint64_t>(schedule.max_steps), schedule.adjust_last_step,
        std::bit_cast<std::uint64_t>(schedule.last_step_absorb_fraction), bool(schedule.step_controller),
        std::bit_cast<std::uint64_t>(committed.time()), std::bit_cast<std::uint64_t>(committed.dtPrev()),
        static_cast<std::uint64_t>(committed.stepIndex()),
        bool(observers.on_step_completed), std::bit_cast<std::uint64_t>(initial_step_ceiling)};
    if (!FE::systems::collectiveCanonicalWordsAgree(schedule_words, comm, "carried flow schedule"))
        throw std::invalid_argument("ranks selected different physical carried flow schedules");
    const bool refresh_after_accept = FE::systems::collectiveAnyTrue(bool(observers.on_step_accepted), comm);
    const bool measure_components = FE::systems::collectiveAnyTrue(static_cast<bool>(on_component_balance), comm);
    ts::TimeLoopReport report;
    Real next_dt = schedule.dt;
    const auto reached_end = [&] { return committed.time() >= schedule.t_end; };
    while (!reached_end() && report.steps_taken < schedule.max_steps) {
        const int physical_step = committed.stepIndex();
        const auto retries = schedule.step_controller ? schedule.step_controller->maxRetries() : 0;
        const auto bounds = FE::systems::collectiveMinMaxUint64(static_cast<std::uint64_t>(retries), comm);
        if (bounds.first != bounds.second || retries < 0)
            throw std::invalid_argument("invalid or inconsistent physical retry limit for carried flow");
        // Observers open a transaction on each native solve, including a
        // correction at the same physical dt. The controller counts dt retries.
        int next_observation_attempt = 0;
        std::optional<LocalizedContact> localized_contact;
        std::optional<Real> contact_dt;
        std::optional<std::pair<Real,int>> rejected_interval;
        int controller_attempt = 0, localizations = 0;
        for (;;) {
            const int attempt = controller_attempt;
            Real dt = contact_dt.value_or(next_dt);
            const auto remaining = schedule.t_end - committed.time();
            // The schedule's one terminal rule, skipped while a proposed interval is active; the first-step
            // ceiling holds until a step is accepted. A step that takes the remainder solves to the schedule's end,
            // so the stage, accepted histories, scalar outputs and checkpoint all observe the same epoch.
            if (!contact_dt)
                dt = ts::adjustStepToFinalInterval(schedule, committed.time(), dt, schedule.t_end,
                                                   report.steps_taken ? 0. : initial_step_ceiling);
            const bool terminal = !contact_dt && schedule.adjust_last_step && dt == remaining;
            if (rejected_interval && observers.on_dt_updated) {
                const auto [prior_dt,prior_attempt] = *rejected_interval;
                observers.on_dt_updated(prior_dt,dt,physical_step,prior_attempt);
            }
            rejected_interval.reset();
            auto options = schedule;
            options.dt = dt;
            options.t_end = terminal ? schedule.t_end : committed.time() + dt;
            auto policy = schedule.step_controller
                ? std::make_shared<PhysicalAttempt>(schedule, physical_step, attempt) : nullptr;
            std::vector<FE::systems::PlanarMaterialFieldBalance> balances;
            if (measure_components)
                FE::systems::runCollectivePreparation(comm, "allocate accepted material interval balances", [&] { balances.reserve(2); });
            RunAttempt run{{committed, factory, linear}, observers, policy, next_observation_attempt,
                           contact_dt ? &*localized_contact : nullptr,
                           measure_components ? &balances : nullptr};
            PlanarMaterialFlowStep step;
            std::optional<std::string> rejection;
            std::optional<Real> retry_at_contact;
            try {
                step = advanceInterval(transient, geometry, committed, options, max_iterations, tolerance,
                                       make_solvers, refresh, &run);
            } catch (const RejectedMaterialImage& conflict) {
                // Notify on the restored host using the interval chosen before geometry preparation.
                struct RestoreAcceptedInterval {
                    ts::TimeHistory& history;
                    Real dt, end_time;
                    ~RestoreAcceptedInterval() { history.setAttemptInterval(dt, end_time); }
                } restore_interval{committed, committed.dt(), committed.attemptEndTime()};
                committed.setAttemptInterval(dt, options.t_end);
                constexpr auto reason = ts::StepRejectReason::CutTopologyChanged;
                const ts::NewtonReport pre_newton;
                const auto& newton = conflict.solved_stage ? *conflict.solved_stage : pre_newton;
                // Both observers see the rolled-back host and the trial clock.
                // A predictor that failed before Newton still opens one attempt.
                struct RestoreDt {
                    ts::TimeHistory& history;
                    Real saved;
                    ~RestoreDt() { history.setDt(saved); }
                } restore{committed, committed.dt()};
                committed.setDt(dt);
                if (!conflict.solved_stage)
                    FE::systems::runCollectivePreparation(comm, "start rejected material predictor attempt", [&] {
                        run.startObservation(committed);
                    });
                FE::systems::runCollectivePreparation(comm, "observe rejected material image", [&] {
                    if (observers.on_step_rejected) observers.on_step_rejected(committed, reason, newton);
                });
                if (conflict.contact) {
                    const auto& e = *conflict.contact;
                    const Real localized = e.step_elapsed[0];
                    if (e.positive_span && localized == e.step_elapsed[1] && e.time[0] == e.time[1] &&
                        localized > 0 && localized < dt && e.time[0] > committed.time() &&
                        committed.time()+localized == e.time[0]) {
                        if (++localizations > max_iterations)
                            return {false, report.steps_taken, committed.time(),
                                    std::string("could not converge the physical contact clock: ") + conflict.what()};
                        retry_at_contact = localized;
                        localized_contact = LocalizedContact{e,conflict.what()};
                    }
                }
                if (!retry_at_contact) {
                    if (!policy) return {false, report.steps_taken, committed.time(), conflict.what()};
                    policy->onRejected({.time=committed.time(), .dt=dt, .dt_prev=committed.dtPrev(),
                                        .nonlinear_converged=newton.converged, .newton=newton}, reason);
                    rejection = conflict.what();
                }
            } catch (const RejectedMaterialClock& clock) {
                return {false, report.steps_taken, committed.time(), localized_contact
                    ? localized_contact->description + ": " + clock.what() : clock.what()};
            } catch (const RejectedMaterialStep& e) {
                if (!policy || !policy->reason) {
                    if (localized_contact)
                        return {false, report.steps_taken, committed.time(), localized_contact->description + ": " + e.what()};
                    throw;
                }
                rejection = e.what();
            }
            if (retry_at_contact) {
                rejected_interval.emplace(dt,attempt);
                contact_dt = retry_at_contact;
                continue;
            }
            if (rejection) {
                ts::StepDecision decision;
                FE::systems::runCollectivePreparation(comm, "decide physical carried flow retry", [&] {
                    decision = policy->decision ? *policy->decision
                        : schedule.step_controller->onRejected(policy->info, *policy->reason);
                });
                const std::array<std::uint64_t, 2> decision_words{
                    decision.retry, decision.retry ? std::bit_cast<std::uint64_t>(decision.next_dt) : 0};
                if (!FE::systems::collectiveCanonicalWordsAgree(decision_words, comm, "carried flow retry"))
                    throw std::invalid_argument("ranks selected different physical carried flow retries");
                if (!decision.retry || attempt >= retries)
                    return {false, report.steps_taken, committed.time(), decision.message.empty() ? *rejection : *rejection + ": " + decision.message};
                if (!std::isfinite(decision.next_dt) || decision.next_dt <= 0)
                    throw std::invalid_argument("invalid physical retry interval for carried flow");
                rejected_interval.emplace(dt,attempt);
                ++controller_attempt;
                if (!contact_dt || decision.next_dt < *contact_dt) {
                    contact_dt.reset();
                    localized_contact.reset();
                }
                next_dt = decision.next_dt;
                continue;
            }
            committed = std::move(step.history);
            linear = std::move(step.solvers.linear);
            factory = std::move(step.solvers.factory);
            if (observers.on_step_accepted) observers.on_step_accepted(committed);
            if (refresh_after_accept) ts::utils::distributeAcceptedMasterBearingState(transient.system(), committed);
            if (measure_components)
                FE::systems::runCollectivePreparation(comm, "publish accepted material component balance", [&] {
                    if (on_component_balance) on_component_balance(committed.stepIndex(), balances);
                });
            if (policy && policy->decision && policy->decision->next_dt > 0) {
                const Real next = policy->decision->next_dt;
                if (!std::isfinite(next)) throw std::invalid_argument("invalid next carried flow interval");
                if (observers.on_dt_updated && next != dt)
                    observers.on_dt_updated(dt, next, physical_step, attempt);
                next_dt = next;
            }
            if (on_material_accepted)
                on_material_accepted(*step.material, *step.layout, step.map_elapsed, next_dt);
            if (observers.on_step_completed)
                observers.on_step_completed(committed, {.next_dt=next_dt, .next_order=0, .step_index=committed.stepIndex()});
            ++report.steps_taken;
            break;
        }
    }
    report.success = reached_end();
    report.final_time = committed.time();
    if (!report.success) report.message = "carried flow reached its step limit";
    return report;
}
} // namespace svmp::Physics::formulations::navier_stokes::free_surface
