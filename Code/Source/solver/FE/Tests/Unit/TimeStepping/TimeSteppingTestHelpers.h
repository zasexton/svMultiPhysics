#ifndef SVMP_FE_TESTS_UNIT_TIMESTEPPING_TIMESTEPPING_TEST_HELPERS_H
#define SVMP_FE_TESTS_UNIT_TIMESTEPPING_TIMESTEPPING_TEST_HELPERS_H

#include <gtest/gtest.h>

#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/BackendKind.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Backends/Interfaces/LinearSolver.h"
#include "Backends/Utils/BackendOptions.h"

#include "Core/Types.h"
#include "Dofs/DofHandler.h"
#include "Forms/FormCompiler.h"
#include "Forms/FormKernels.h"
#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"
#include "Systems/OperatorStageMetadata.h"
#include "Systems/SystemCollectives.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"
#include "TimeStepping/GeneratedState.h"
#include "TimeStepping/StepIntegration.h"
#include "TimeStepping/StepParticipants.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"
#include "TimeStepping/TimeSteppingUtils.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp::FE::timestepping::test {

/// The requests the Application's solves selected the generated-state
/// schedule from, before the schedule was compiled from declarations.
struct TranscribedGeneratedStateRequests {
    bool cut_geometry{false};
    bool maintenance{false};
    bool extension{false};
    bool monolithic_extension{false};
};

/// That selection (the driver lines of the steady and transient solves),
/// transcribed with its variable names: the reference the compiled schedule
/// is checked against.
[[nodiscard]] inline GeneratedStateSelection transcribedGeneratedStateSelection(
    const TranscribedGeneratedStateRequests& r,
    GeneratedStateSolve solve,
    bool per_step_only_generated_state)
{
    GeneratedStateSelection s;
    if (solve == GeneratedStateSolve::Steady) {
        const bool steady_has_generated_state = r.cut_geometry || r.maintenance || r.extension;
        const bool use_steady_external_state_fixed_point = steady_has_generated_state;
        s.generated_state = steady_has_generated_state;
        s.accepted_state_sync_invalidates_residual =
            steady_has_generated_state && !use_steady_external_state_fixed_point;
        s.jacobian_check_refreshes_geometry_within_solve = !use_steady_external_state_fixed_point;
        s.jacobian_check_frozen_algebraic_extension = false;
        s.policy = GeneratedStatePolicy{.solve = GeneratedStateSolve::Steady,
                                        .outer_fixed_point = use_steady_external_state_fixed_point};
        s.track_cut_topology = false;
        return s;
    }
    const bool has_frozen_algebraic_level_set_extension = r.monolithic_extension;
    const bool has_transient_generated_state = r.cut_geometry || r.maintenance || r.extension;
    const bool use_transient_external_state_fixed_point =
        has_transient_generated_state && !per_step_only_generated_state;
    const bool refresh_generated_geometry_within_solve =
        has_transient_generated_state && !use_transient_external_state_fixed_point &&
        !has_frozen_algebraic_level_set_extension;
    const bool accepted_state_sync_invalidates_residual =
        refresh_generated_geometry_within_solve && has_transient_generated_state;
    const bool synchronize_line_search_trials =
        synchronizeTransientLineSearchTrials(accepted_state_sync_invalidates_residual);
    s.generated_state = has_transient_generated_state;
    s.accepted_state_sync_invalidates_residual = accepted_state_sync_invalidates_residual;
    s.policy = GeneratedStatePolicy{.solve = GeneratedStateSolve::Transient,
                                    .outer_fixed_point = use_transient_external_state_fixed_point,
                                    .refresh_within_solve = refresh_generated_geometry_within_solve,
                                    .synchronize_line_search_trials = synchronize_line_search_trials,
                                    .per_step_only = per_step_only_generated_state};
    s.track_cut_topology = r.cut_geometry;
    s.jacobian_check_refreshes_geometry_within_solve = refresh_generated_geometry_within_solve;
    s.jacobian_check_frozen_algebraic_extension = has_frozen_algebraic_level_set_extension;
    return s;
}

[[nodiscard]] inline svmp::FE::dofs::MeshTopologyInfo singleTetraTopology()
{
    svmp::FE::dofs::MeshTopologyInfo topo;
    topo.n_cells = 1;
    topo.n_vertices = 4;
    topo.dim = 3;
    topo.cell2vertex_offsets = {0, 4};
    topo.cell2vertex_data = {0, 1, 2, 3};
    topo.vertex_gids = {0, 1, 2, 3};
    topo.cell_gids = {0};
    topo.cell_owner_ranks = {0};
    return topo;
}

inline void setVectorByDof(svmp::FE::backends::GenericVector& vec, const std::vector<Real>& values)
{
    ASSERT_EQ(static_cast<std::size_t>(vec.size()), values.size());
    auto view = vec.createAssemblyView();
    ASSERT_NE(view.get(), nullptr);
    view->beginAssemblyPhase();
    for (GlobalIndex i = 0; i < vec.size(); ++i) {
        view->addVectorEntry(i, values[static_cast<std::size_t>(i)], svmp::FE::assembly::AddMode::Insert);
    }
    view->finalizeAssembly();
}

[[nodiscard]] inline std::vector<Real> getVectorByDof(svmp::FE::backends::GenericVector& vec)
{
    std::vector<Real> out(static_cast<std::size_t>(vec.size()), 0.0);
    auto view = vec.createAssemblyView();
    EXPECT_NE(view.get(), nullptr);
    for (GlobalIndex i = 0; i < vec.size(); ++i) {
        out[static_cast<std::size_t>(i)] = view->getVectorEntry(i);
    }
    return out;
}

[[nodiscard]] inline double relativeL2Error(const std::vector<Real>& approx, const std::vector<Real>& exact)
{
    EXPECT_EQ(approx.size(), exact.size());
    double err2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < approx.size(); ++i) {
        const double diff = static_cast<double>(approx[i] - exact[i]);
        err2 += diff * diff;
        ref2 += static_cast<double>(exact[i]) * static_cast<double>(exact[i]);
    }
    const double denom = (ref2 > 0.0) ? std::sqrt(ref2) : 1.0;
    return std::sqrt(err2) / denom;
}

[[nodiscard]] inline std::unique_ptr<svmp::FE::backends::BackendFactory> createTestFactory()
{
#if defined(FE_HAS_EIGEN) && FE_HAS_EIGEN
    return svmp::FE::backends::BackendFactory::create(svmp::FE::backends::BackendKind::Eigen);
#else
    return nullptr;
#endif
}

[[nodiscard]] inline svmp::FE::backends::SolverOptions directSolve()
{
    svmp::FE::backends::SolverOptions opts;
    opts.method = svmp::FE::backends::SolverMethod::Direct;
    opts.preconditioner = svmp::FE::backends::PreconditionerType::None;
    opts.rel_tol = 1e-14;
    opts.abs_tol = 1e-14;
    opts.max_iter = 1;
    return opts;
}

/// The bit word of a double: equal words mean bitwise-equal values, signed zeros included.
[[nodiscard]] inline std::uint64_t bits(double value)
{
    return std::bit_cast<std::uint64_t>(value);
}

/// The bit words of a sequence of doubles, in order.
[[nodiscard]] inline std::vector<std::uint64_t> bits(std::span<const double> values)
{
    std::vector<std::uint64_t> words(values.size());
    std::transform(values.begin(), values.end(), words.begin(), [](double value) { return bits(value); });
    return words;
}

[[nodiscard]] inline double fromBits(std::uint64_t word)
{
    return std::bit_cast<double>(word);
}

/// The text of the exception @p call throws, or "none" when it returns.
template <class Call>
[[nodiscard]] std::string thrownText(Call&& call)
{
    try {
        call();
    } catch (const std::exception& error) {
        return error.what();
    }
    return "none";
}

/// Every integrator the time loop offers, in SchemeKind order.
inline constexpr std::array<SchemeKind, 13> kSchemeKinds{
    SchemeKind::BackwardEuler, SchemeKind::BDF2, SchemeKind::ThetaMethod, SchemeKind::TRBDF2,
    SchemeKind::GeneralizedAlpha, SchemeKind::Newmark, SchemeKind::VSVO_BDF, SchemeKind::DG0,
    SchemeKind::DG1, SchemeKind::DG, SchemeKind::CG1, SchemeKind::CG2, SchemeKind::CG};

[[nodiscard]] inline TimeLoopOptions schemeOptions(SchemeKind scheme, double rho_inf = 1.0)
{
    TimeLoopOptions options;
    options.scheme = scheme;
    options.generalized_alpha_rho_inf = rho_inf;
    return options;
}

/// What the integrator stamps on every level it issues under a run's options:
/// its capability row and the record name of its levels, and the source of
/// what it issues for each attempt.
struct IssuedRow {
    systems::OperatorStageCapabilities capabilities{};
    std::string_view record_name{};
    StepIntegrationSource integration_source{};
};

/// The row of the integrator of @p scheme for a system of temporal order
/// @p temporal_order (one unless a test says otherwise):
/// operatorStageCapabilities, operatorStageRecordName and
/// stepIntegrationSource of schemeOptions(scheme).  The record name views
/// static storage.
[[nodiscard]] inline IssuedRow issuedRow(SchemeKind scheme, int temporal_order = 1)
{
    const auto options = schemeOptions(scheme);
    return {operatorStageCapabilities(options, temporal_order), operatorStageRecordName(options),
            stepIntegrationSource(options)};
}

// The bit words of every real of a level, in member order, then its
// parameter values: equal words mean bitwise-equal times.
[[nodiscard]] inline std::vector<std::uint64_t> realWords(const systems::OperatorStageMeasurementMetadata& level)
{
    std::vector<std::uint64_t> words{bits(level.step_start_time), bits(level.step_end_time), bits(level.state_time),
                                     bits(level.rate_time),       bits(level.dt),            bits(level.stage_fraction),
                                     bits(level.rate_fraction),   bits(level.rate_stencil_time)};
    for (const auto& [name, value] : level.integrator_parameters) {
        words.push_back(bits(value));
    }
    return words;
}

/// The attempt an issued test level belongs to: its step, its attempt and the
/// interval [start, end] of length dt.  The default is attempt 0 of step 1
/// from t = 1 to 1.1 with dt = 0.1.
struct IssuedAttempt {
    std::uint64_t step{1u};
    std::uint64_t attempt{0u};
    double start{1.0};
    double end{1.1};
    double dt{0.1};
};

/// The level the integrator issues under the options of @p scheme for the
/// attempt @p a at temporal order one: the endpoint body with the capability
/// row and record name of those options.
[[nodiscard]] inline systems::OperatorStageMeasurementMetadata issuedEndpointLevel(SchemeKind scheme,
                                                                                   const IssuedAttempt& a = {})
{
    const auto row = issuedRow(scheme);
    return endpointTimeLevel(row.capabilities, row.record_name, 1, a.step, a.attempt, a.start, a.end, a.dt);
}

/// The level the integrator issues with the parameters @p p for the attempt
/// @p a at temporal order one, with the state time @p state_time and the rate
/// time @p rate_time: the parameter body with the capability row and record
/// name of the parameter scheme's options.
[[nodiscard]] inline systems::OperatorStageMeasurementMetadata
issuedParameterLevel(const utils::GeneralizedAlphaFirstOrderParams& p, const IssuedAttempt& a, double state_time,
                     double rate_time)
{
    const auto row = issuedRow(SchemeKind::GeneralizedAlpha);
    return generalizedAlphaTimeLevel(row.capabilities, row.record_name, p, 1, a.step, a.attempt, a.start, a.end,
                                     a.dt, state_time, rate_time);
}

/// The same, with the stage and rate times of the time loop
/// (utils::stageCoordinateTime).
[[nodiscard]] inline systems::OperatorStageMeasurementMetadata
issuedParameterLevel(const utils::GeneralizedAlphaFirstOrderParams& p, const IssuedAttempt& a = {})
{
    return issuedParameterLevel(p, a, utils::stageCoordinateTime(p.alpha_f, a.start, a.dt, a.end),
                                utils::stageCoordinateTime(p.alpha_m, a.start, a.dt, a.end));
}

/// The same, with the parameters of the spectral radius @p rho_inf on equal steps.
[[nodiscard]] inline systems::OperatorStageMeasurementMetadata issuedParameterLevel(double rho_inf,
                                                                                    const IssuedAttempt& a = {})
{
    return issuedParameterLevel(utils::generalizedAlphaFirstOrderFromRhoInf(rho_inf), a);
}

/// The energy law and the level that the integrator of @p scheme issues for the attempt @p a of a run on equal
/// steps, as an energy participant holds them when it records the attempt's accepted state; neither for a step of
/// zero length, and no law when the integrator issues none.  For an integrator whose row certifies an endpoint stage
/// (the level is its endpoint level).
struct IssuedAttemptLaw {
    std::optional<DiscreteEnergyLaw> law{};
    systems::OperatorStageMeasurementMetadata level{};
    [[nodiscard]] const DiscreteEnergyLaw* lawOrNull() const noexcept { return law.has_value() ? &*law : nullptr; }
    [[nodiscard]] const systems::OperatorStageMeasurementMetadata* levelOrNull() const noexcept
    {
        return law.has_value() ? &level : nullptr;
    }
};
[[nodiscard]] inline IssuedAttemptLaw issuedAttemptLaw(SchemeKind scheme, const IssuedAttempt& a)
{
    if (!issuedRow(scheme).capabilities.endpoint_stage) {
        throw std::invalid_argument("issuedAttemptLaw: the row certifies no endpoint stage");
    }
    IssuedAttemptLaw out;
    if (!(a.dt > 0.0)) {
        return out;
    }
    out.law = issuedEnergyLaw(schemeOptions(scheme), 1, a.dt, a.dt).law;
    out.level = issuedEndpointLevel(scheme, a);
    return out;
}

/// @p value moved by @p ulps machine epsilons of its scale, with the moved
/// distance checked against the stores' factor of 64.
[[nodiscard]] inline double movedByEpsilons(double value, double ulps)
{
    const double eps = std::numeric_limits<double>::epsilon();
    const double out = value + ulps * eps * std::max(1.0, std::abs(value));
    const double distance = std::abs(out - value) / (eps * std::max({1.0, std::abs(out), std::abs(value)}));
    EXPECT_EQ(distance > 64.0, ulps > 64.0) << value << " moved by " << ulps;
    return out;
}

/// A candidate-stage observation as the time loop issues it with @p level:
/// the level with the stage stamp @p stamp and the derivative fields
/// @p fields, and the state and rate vectors.
[[nodiscard]] inline CandidateStageObservation
issuedObservation(systems::OperatorStageMeasurementMetadata level, const std::vector<FieldId>& fields,
                  const backends::GenericVector* state, const backends::GenericVector* rate,
                  const CandidateStageMeshRevision& stamp = {})
{
    CandidateStageObservation observation;
    observation.state_vector = state;
    observation.rate_vector = rate;
    level.expected_stage_geometry = stamp;
    level.derivative_fields = fields;
    observation.time_level = std::move(level);
    return observation;
}

class RevisionTrackingSingleTetraMeshAccess final
    : public svmp::FE::forms::test::SingleTetraMeshAccess {
public:
    explicit RevisionTrackingSingleTetraMeshAccess(
        std::array<std::uint64_t, 8> revisions)
        : revisions_(revisions)
    {
    }

    [[nodiscard]] bool revisionTrackingAvailable() const override
    {
        return true;
    }
    [[nodiscard]] std::uint64_t geometryRevision() const override
    {
        return revisions_[0];
    }
    [[nodiscard]] std::uint64_t topologyRevision() const override
    {
        return revisions_[1];
    }
    [[nodiscard]] std::uint64_t ownershipRevision() const override
    {
        return revisions_[2];
    }
    [[nodiscard]] std::uint64_t numberingRevision() const override
    {
        return revisions_[3];
    }
    [[nodiscard]] std::uint64_t fieldLayoutRevision() const override
    {
        return revisions_[4];
    }
    [[nodiscard]] std::uint64_t labelRevision() const override
    {
        return revisions_[5];
    }
    [[nodiscard]] std::uint64_t activeConfigurationEpoch() const override
    {
        return revisions_[6];
    }
    [[nodiscard]] std::uint64_t coordinateConfigurationKey() const override
    {
        return revisions_[7];
    }

    void setGeometryRevision(std::uint64_t revision) noexcept
    {
        revisions_[0] = revision;
    }

private:
    std::array<std::uint64_t, 8> revisions_{};
};

/// Installs on @p system, before its setup, an operator "first_order" whose
/// residual holds the first time derivative of @p field (dt(s) v), so that the
/// system is of temporal order one.
inline void addFirstOrderOperator(systems::FESystem& system, FieldId field,
                                  const std::shared_ptr<spaces::FunctionSpace>& space)
{
    system.addOperator("first_order");
    const auto s = forms::FormExpr::trialFunction(*space, "s");
    const auto v = forms::FormExpr::testFunction(*space, "v");
    auto ir = forms::FormCompiler{}.compileResidual((forms::dt(s) * v).dx());
    system.addCellKernel("first_order", field, field,
                         std::make_shared<forms::NonlinearFormKernel>(std::move(ir), forms::ADMode::Forward));
}

/// @p context of a run that declares a captured stage, with the row, record
/// name and integration source of the integrator of @p scheme at temporal
/// order one (issuedRow); by default an integrator that captures every stage
/// exactly (GeneralizedAlpha).
[[nodiscard]] inline AttemptStageContext declaredStageContext(AttemptStageContext context,
                                                              SchemeKind scheme = SchemeKind::GeneralizedAlpha)
{
    const auto row = issuedRow(scheme);
    context.declared = true;
    context.run.transient_scheme.stage_capabilities = row.capabilities;
    context.run.transient_scheme.stage_record_name = row.record_name;
    context.run.transient_scheme.integration_source = row.integration_source;
    return context;
}

/// The mesh, FE system and participant of an attempt-stage test: one
/// tetrahedron whose revisions are those of a stage stamp, one scalar field
/// (4 DOFs) of a system of temporal order one (addFirstOrderOperator), and an
/// AttemptStageParticipant of that field (declaredStageContext with @p scheme,
/// armed for every integrator whose row observes its attempts) with the
/// caller's texts, the identity factor 512 and a boundary fingerprint of 1.
struct AttemptStageRun {
    std::shared_ptr<RevisionTrackingSingleTetraMeshAccess> mesh{};
    std::unique_ptr<systems::FESystem> system{};
    FieldId field{INVALID_FIELD_ID};
    std::shared_ptr<AttemptStageParticipant> participant{};
};

[[nodiscard]] inline AttemptStageRun attemptStageRun(const AttemptStageTexts& texts,
                                                     const systems::FieldSliceTexts& slice_texts,
                                                     const CandidateStageMeshRevision& stamp = {},
                                                     SchemeKind scheme = SchemeKind::GeneralizedAlpha)
{
    AttemptStageRun run;
    run.mesh = std::make_shared<RevisionTrackingSingleTetraMeshAccess>(std::array<std::uint64_t, 8>{
        stamp.geometry_revision, stamp.topology_revision, stamp.ownership_revision, stamp.numbering_revision,
        stamp.field_layout_revision, stamp.label_revision, stamp.active_configuration_epoch,
        stamp.coordinate_configuration_key});
    run.system = std::make_unique<systems::FESystem>(run.mesh);
    const auto space = std::make_shared<spaces::H1Space>(ElementType::Tetra4, 1);
    run.field = run.system->addField(systems::FieldSpec{.name = "s", .space = space, .components = 1});
    addFirstOrderOperator(*run.system, run.field, space);
    run.system->setup();
    run.participant = std::make_shared<AttemptStageParticipant>(declaredStageContext(AttemptStageContext{
        .system = run.system.get(),
        .run = {},
        .state_size = run.system->dofHandler().getNumDofs(),
        .captured_fields = {run.field},
        .boundary_fingerprint = [](const assembly::IMeshAccess&) { return std::uint64_t{1u}; },
        .identity_factor = 512.0,
        .texts = texts,
        .slice_texts = slice_texts,
    }, scheme));
    return run;
}

/// Begins the attempts 0 to that of @p observation (at most ten) of one step
/// and hands @p observation to the run's participant; returns the snapshot it
/// then holds (what the participant throws propagates).
inline AttemptStageSnapshot attemptStageSnapshotOf(AttemptStageRun& run,
                                                   const CandidateStageObservation& observation)
{
    TimeHistory history;
    history.setStepIndex(0);
    const auto attempts = std::min<std::uint64_t>(observation.time_level.prospective_attempt, 9u) + 1u;
    for (std::uint64_t attempt = 0u; attempt < attempts; ++attempt) {
        run.participant->beginAttempt(history);
    }
    run.participant->onCandidateStage(observation);
    return *run.participant->pendingCapture();
}

} // namespace svmp::FE::timestepping::test

#endif // SVMP_FE_TESTS_UNIT_TIMESTEPPING_TIMESTEPPING_TEST_HELPERS_H

