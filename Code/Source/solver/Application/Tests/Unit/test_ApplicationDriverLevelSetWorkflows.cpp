#include "Application/Tests/Support/ConservativePhaseRegionKinds.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"

#include <gtest/gtest.h>

#include "Application/Translators/EquationTranslator.h"
#include "Application/Translators/LevelSetConfigurationParsing.h"
#include "Application/Translators/LevelSetEquationTranslator.h"

#include "Application/Core/LevelSetMaintenanceConfiguration.h"

// The workflow helpers exercised here currently live in ApplicationDriver.cpp's
// anonymous namespace; include the implementation to test them without
// widening the production API.
#include "../../Core/ApplicationDriver.cpp"

#include "../Support/FreeSurfaceLifecycleReferenceCapture.h"
#include "FE/Tests/Support/CapturedLogLines.h"
#include "FE/Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"

#include "FE/Assembly/AssemblyContext.h"
#include "FE/Assembly/GlobalSystemView.h"
#include "FE/Assembly/AssemblyKernel.h"
#include "FE/Backends/Interfaces/BackendFactory.h"
#include "FE/Backends/Interfaces/BackendKind.h"
#include "FE/Constraints/MultiPointConstraint.h"
#include "FE/Geometry/CutQuadratureMapping.h"
#include "FE/Interfaces/LevelSetInterfaceBuilder.h"
#include "FE/Interfaces/SnapshotFieldEvaluator.h"
#include "FE/LevelSet/Extension/LevelSetVelocityExtensionSeed.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Spaces/SpaceFactory.h"
#include "FE/Systems/SnapshotFieldAccess.h"
#include "FE/Systems/FormsInstaller.h"
#include "FE/Systems/TimeIntegrator.h"
#include "FE/Systems/TransientSystem.h"
#include "FE/Forms/Vocabulary.h"
#include "Mesh/Core/MeshBase.h"
#include "Mesh/Fields/MeshFields.h"
#include "Mesh/Mesh.h"
#include "Parameters.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "tinyxml2.h"

#include <algorithm>
#include <array>
#include <bit>
#include <random>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#include "FE/Constraints/SmallCutAggregationConstraint.h"
#include "Physics/Tests/Support/FunctionalGroupRecordBuilder.h"
#include "../Support/DeclaredFreeSurfaceFunctionals.h"
#include "FE/Systems/FunctionalFormEvaluator.h"
#include "FE/Systems/FunctionalForms.h"
#include "FE/Systems/MeshBoundaryRecordSupport.h"
#include "FE/Systems/SystemCollectives.h"
#include "FE/Systems/SystemState.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

// The positions of the maintenance ledger's channels in its rows (catalogue position constants, NavierStokesPostProcessing.h).
using MaintenanceChannel = svmp::Physics::formulations::navier_stokes::post::MaintenanceLedgerInterfaceChannel;
using MaintenanceEndpointChannel = svmp::Physics::formulations::navier_stokes::post::MaintenanceLedgerEndpointChannel;
using MaintenanceRow = std::vector<std::optional<svmp::FE::Real>>;

// The level-set velocity extension refresh and its known set are FE services
// (FE/LevelSet/Extension).
using svmp::FE::level_set::configuredInterfaceVelocityMarker;
using svmp::FE::level_set::hasAuthoritativeInterfaceVelocityContext;
using svmp::FE::level_set::interfaceVelocitySampleCandidateCells;
using svmp::FE::level_set::nodalVelocityExtensionInterfaceCells;
using svmp::FE::level_set::orientedLevelSetForVelocityExtension;

// Catalogue positions of the free-surface records (NavierStokesPostProcessing.h data).
using StageWall = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceContactStageBoundaryChannel;
using StageTotal = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceContactStageChannel;
using GroupChannel = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceFunctionalChannel;
using svmp::Physics::formulations::navier_stokes::free_surface::functionalGroupCoverageTexts;
using svmp::Physics::test::rowHolds;
using svmp::Physics::test::rowValue;

namespace {
// The energy law and the level of the attempt of step length @p dt ending at
// @p time at step @p step of a run on equal steps, as the energy participant
// passes them when it records the attempt's accepted state
// (timestepping::test::issuedAttemptLaw for the run's integrator).
svmp::FE::timestepping::test::IssuedAttemptLaw recordedAttemptLaw(std::uint64_t step, svmp::FE::Real time,
                                                                  svmp::FE::Real dt)
{
  return svmp::FE::timestepping::test::issuedAttemptLaw(
      svmp::FE::timestepping::SchemeKind::BackwardEuler,
      {.step = step, .attempt = 0u, .start = time - dt, .end = time, .dt = dt});
}

// The capture context of the contact stage of @p system's declared functional
// groups, as the driver builds it (level_set::stageCaptureContext), for a run
// of temporal order one with the row and integration source the integrator of
// @p scheme answers (by default a row that requires exact capture of its
// stages).  The context of the contact stage alone: the run's energy
// participant evaluates no energy law for it, so no law sample is captured.
svmp::FE::timestepping::AttemptStageContext contactCaptureContext(
    const svmp::FE::systems::FESystem& system,
    svmp::FE::timestepping::SchemeKind scheme =
        svmp::FE::timestepping::SchemeKind::GeneralizedAlpha)
{
  const auto row = svmp::FE::timestepping::test::issuedRow(scheme);
  return svmp::FE::level_set::stageCaptureContext(
      system,
      {.transient_scheme = {.stage_capabilities = row.capabilities,
                            .stage_record_name = row.record_name,
                            .integration_source = row.integration_source},
       .comm = activeFESystemCommunicator(system)},
      svmp::FE::level_set::functionalGroupHistory(system).declarations(),
      system.dofHandler().getNumDofs(), /*energy_laws_evaluated=*/false);
}

// The context of the contact-stage participant of a run with step context
// @p context, as the driver builds it (level_set::stageCaptureContext), for the
// contact stage alone (no energy law evaluated, so no law sample captured).
svmp::FE::timestepping::AttemptStageContext contactStageContext(
    const svmp::FE::timestepping::StepContext& context,
    std::span<const svmp::FE::level_set::FunctionalGroupDeclaration> declarations,
    svmp::FE::GlobalIndex state_size)
{
  return svmp::FE::level_set::stageCaptureContext(
      *context.sim.fe_system,
      svmp::FE::timestepping::candidateStageRun(context), declarations,
      state_size, /*energy_laws_evaluated=*/false);
}

// The declarations of @p system with a dynamic contact wall on boundary 1, as
// a run with a contact stage declares them.
std::vector<svmp::FE::level_set::FunctionalGroupDeclaration> contactDeclarations(
    const svmp::FE::systems::FESystem& system)
{
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  const auto recorded = svmp::FE::level_set::functionalGroupHistory(system).declarations();
  std::vector<svmp::FE::level_set::FunctionalGroupDeclaration> declarations(recorded.begin(), recorded.end());
  for (auto& declaration : declarations) {
    declaration = svmp::Physics::test::FunctionalGroupDeclarationBuilder(declaration)
                      .contactWall(1, 0.0, fs::FreeSurfaceContactLaw::DynamicRenE, 0.0, 0.0, 0.0)
                      .build();
  }
  return declarations;
}

// @p capture as the optional capture of an attempt.
std::optional<svmp::FE::timestepping::AttemptStageSnapshot> captureOf(
    const svmp::FE::timestepping::AttemptStageSnapshot* capture)
{
  return capture != nullptr
             ? std::optional<svmp::FE::timestepping::AttemptStageSnapshot>(*capture)
             : std::nullopt;
}

// The own stage block of each stage-only record of a contact-stage candidate
// that carries one, in record order.
std::vector<svmp::FE::level_set::AcceptedInterfaceStage> ownStageBlocks(
    const ConservativePhaseContactStageCandidate& candidate)
{
  std::vector<svmp::FE::level_set::AcceptedInterfaceStage> blocks;
  for (const auto& record : candidate.records) {
    if (const auto* own_stage = svmp::FE::level_set::ownStage(record)) {
      blocks.push_back(*own_stage);
    }
  }
  return blocks;
}

// The state of a contact-stage candidate's own stage.
const std::vector<svmp::FE::Real>& ownStageState(
    const ConservativePhaseContactStageCandidate& candidate)
{
  return candidate.evidence.stage_states.back().state;
}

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


namespace {

// What the certificate of a static-capillary probe recorded in its report,
// read through the certificate.
const svmp::FE::analysis::ConstraintRangeReport& probeRecord(
    const StaticCapillaryPressureCertificate& probe)
{
  return probe.certificate->record(probe.report);
}

using MaintenanceConfiguration = application::core::
    ResolvedLevelSetMaintenanceCompatibilityConfiguration;

LevelSetMaintenanceRequest freezeMaintenanceConfiguration(
    MaintenanceConfiguration configuration)
{
  return LevelSetMaintenanceRequest(
      std::make_shared<const MaintenanceConfiguration>(std::move(configuration)));
}

// The physical point of a reference-frame cut quadrature point (moved from
// the driver, whose curvature samples were its other user).
std::optional<std::array<svmp::FE::Real, 3>> physicalCellPointAtReference(
    const svmp::FE::geometry::GeometryMapping& mapping,
    const std::array<svmp::FE::Real, 3>& reference_point)
{
  svmp::FE::math::Vector<svmp::FE::Real, 3> xi{};
  xi[0] = reference_point[0];
  xi[1] = reference_point[1];
  xi[2] = reference_point[2];
  const auto physical = mapping.map_to_physical(xi);
  return std::array<svmp::FE::Real, 3>{
      physical[0], physical[1], physical[2]};
}

template <typename Configure>
LevelSetMaintenanceRequest withMaintenanceConfiguration(
    const LevelSetMaintenanceRequest& request, Configure configure)
{
  auto configuration = *request.configuration;
  configure(configuration);
  auto result = freezeMaintenanceConfiguration(std::move(configuration));
  result.runtime = request.runtime;
  return result;
}


void expectMaintenanceCompatibilityFieldsEqual(
    const MaintenanceConfiguration& actual,
    const MaintenanceConfiguration& expected)
{
  EXPECT_EQ(actual.installation.get(), expected.installation.get());
  const auto& actual_transport = actual.transport;
  const auto& expected_transport = expected.transport;
  EXPECT_EQ(actual_transport.level_set.field_name,
            expected_transport.level_set.field_name);
  EXPECT_EQ(actual_transport.transport_form, expected_transport.transport_form);
  EXPECT_EQ(actual_transport.advection.source, expected_transport.advection.source);
  EXPECT_EQ(actual_transport.advection.auto_register_field,
            expected_transport.advection.auto_register_field);
  EXPECT_EQ(actual_transport.advection.algebraic_extension_source_field_name,
            expected_transport.advection.algebraic_extension_source_field_name);
  EXPECT_EQ(actual_transport.advection.space.get(),
            expected_transport.advection.space.get());
  EXPECT_EQ(actual_transport.advection.constant_value,
            expected_transport.advection.constant_value);
  EXPECT_EQ(actual_transport.conservative_phase.enabled,
            expected_transport.conservative_phase.enabled);
  EXPECT_EQ(actual_transport.conservative_phase.active_side,
            expected_transport.conservative_phase.active_side);
  EXPECT_EQ(actual.isovalue, expected.isovalue);
  ASSERT_EQ(actual.open_boundaries.size(), expected.open_boundaries.size());
  for (std::size_t index = 0u; index < expected.open_boundaries.size(); ++index) {
    const auto& actual_boundary = actual.open_boundaries[index];
    const auto& expected_boundary = expected.open_boundaries[index];
    EXPECT_EQ(actual_boundary.face_name, expected_boundary.face_name);
    EXPECT_EQ(actual_boundary.incoming, expected_boundary.incoming);
    ASSERT_EQ(actual_boundary.literal_incoming_value.has_value(),
              expected_boundary.literal_incoming_value.has_value());
    if (expected_boundary.literal_incoming_value) {
      EXPECT_EQ(*actual_boundary.literal_incoming_value,
                *expected_boundary.literal_incoming_value);
    }
  }
  ASSERT_EQ(actual.volume_cut_request.has_value(),
            expected.volume_cut_request.has_value());
  if (expected.volume_cut_request) {
    EXPECT_EQ(actual.volume_cut_request->level_set_field_name,
              expected.volume_cut_request->level_set_field_name);
    EXPECT_EQ(actual.volume_cut_request->domain_id,
              expected.volume_cut_request->domain_id);
    EXPECT_EQ(actual.volume_cut_request->isovalue,
              expected.volume_cut_request->isovalue);
  }
  EXPECT_EQ(actual.static_capillary_equilibrium_enabled,
            expected.static_capillary_equilibrium_enabled);
}

void expectMaintenanceConfigurationUnchanged(
    const LevelSetMaintenanceRequest& request,
    const MaintenanceConfiguration& before)
{
  expectMaintenanceCompatibilityFieldsEqual(*request.configuration, before);
  EXPECT_EQ(request.configuration->static_capillary_equilibrium.target_active_measure,
            before.static_capillary_equilibrium.target_active_measure);
}

std::vector<LevelSetMaintenanceRequest> legacyMaintenanceRequestsForTest(
    const Parameters& parameters)
{
  const auto active_requests = activeCutVolumeRequests(parameters);
  std::vector<LevelSetMaintenanceRequest> requests;
  for (const auto* equation : parameters.equation_parameters) {
    if (equation == nullptr) {
      continue;
    }
    const auto input = application::translators::EquationTranslator::
        snapshotLegacyLevelSetMaintenanceInput(*equation);
    // A level-set equation is maintained from the keys of its equation
    // element, as the translator resolves them.
    std::shared_ptr<application::core::ResolvedLevelSetEquationConfiguration>
        installation;
    const auto type = normalized_token(input.equation_type);
    if (type == "levelset" || type == "levelsettransport") {
      namespace parsing = application::translators::level_set::configuration;
      installation = std::make_shared<
          application::core::ResolvedLevelSetEquationConfiguration>();
      installation->equation_keys =
          parsing::resolveLevelSetEquationKeys(
              parsing::levelSetEquationInput(*equation))
              .value;
    }
    const auto configuration = application::core::
        resolveLegacyLevelSetMaintenanceConfiguration(input, active_requests,
                                                      installation);
    if (configuration) {
      requests.emplace_back(*configuration);
    }
  }
  return requests;
}

namespace lifecycle_capture =
    application_test::free_surface_lifecycle_capture;

namespace channel_ns =
    svmp::Physics::formulations::navier_stokes;

class CommaDecimalPoint : public std::numpunct<char> {
protected:
  char do_decimal_point() const override { return ','; }
};

using DiagnosticFields = std::map<std::string, std::string>;

void recordMaintenanceSchedule(
    std::string_view property_prefix,
    const CanonicalLevelSetMaintenanceSchedule& schedule,
    std::optional<double> measured_target = std::nullopt,
    std::optional<bool> initialized = std::nullopt)
{
  const auto word_hex = [](std::uint64_t word) {
    std::ostringstream stream;
    stream << "0x" << std::hex << std::nouppercase << std::setfill('0')
           << std::setw(16) << word;
    return stream.str();
  };
  std::ostringstream words;
  for (std::size_t index = 0u; index < schedule.words.size(); ++index) {
    if (index != 0u) {
      words << ' ';
    }
    words << word_hex(schedule.words[index]);
  }
  const std::string prefix(property_prefix);
  testing::Test::RecordProperty(
      prefix + "_supported", schedule.supported ? "true" : "false");
  testing::Test::RecordProperty(
      prefix + "_word_count", std::to_string(schedule.words.size()));
  testing::Test::RecordProperty(prefix + "_words_v4", words.str());
  if (measured_target.has_value()) {
    testing::Test::RecordProperty(
        prefix + "_measured_target_word",
        word_hex(std::bit_cast<std::uint64_t>(*measured_target)));
  }
  if (initialized.has_value()) {
    testing::Test::RecordProperty(
        prefix + "_initialized", *initialized ? "true" : "false");
  }
}

std::vector<DiagnosticFields> parseDiagnosticRecords(
    std::string_view message,
    std::string_view record_name)
{
  const std::string marker = std::string(record_name) + "={";
  std::vector<DiagnosticFields> records;
  std::size_t search = 0u;
  while ((search = message.find(marker, search)) != std::string_view::npos) {
    const auto begin = search + marker.size();
    const auto end = message.find('}', begin);
    if (end == std::string_view::npos) {
      throw std::runtime_error("unterminated diagnostic record");
    }
    DiagnosticFields fields;
    std::size_t field_begin = begin;
    while (field_begin < end) {
      const auto field_end = message.find(',', field_begin);
      const auto bounded_end =
          field_end == std::string_view::npos || field_end > end
              ? end
              : field_end;
      const auto separator = message.find('=', field_begin);
      if (separator == std::string_view::npos || separator >= bounded_end) {
        throw std::runtime_error("malformed diagnostic field");
      }
      fields.emplace(
          std::string(message.substr(field_begin, separator - field_begin)),
          std::string(message.substr(
              separator + 1u, bounded_end - separator - 1u)));
      field_begin = bounded_end + 1u;
    }
    records.push_back(std::move(fields));
    search = end + 1u;
  }
  return records;
}

std::uint64_t parseDiagnosticUnsigned(const std::string& text)
{
  std::size_t consumed = 0u;
  const auto value = std::stoull(text, &consumed);
  if (consumed != text.size()) {
    throw std::runtime_error("diagnostic unsigned value has trailing text");
  }
  return value;
}

svmp::FE::Real parseDiagnosticReal(const std::string& text)
{
  std::istringstream parser(text);
  parser.imbue(std::locale::classic());
  svmp::FE::Real value = std::numeric_limits<svmp::FE::Real>::quiet_NaN();
  parser >> value;
  if (!parser || parser.peek() != std::char_traits<char>::eof()) {
    throw std::runtime_error("diagnostic real value is not round-trip text");
  }
  return value;
}

svmp::FE::level_set::LevelSetVolumeConstrainedFailureState
availableStaticCapillaryFailureState()
{
  using State =
      svmp::FE::level_set::LevelSetVolumeConstrainedFailureState;
  using Status =
      svmp::FE::level_set::LevelSetVolumeConstrainedFailureStateStatus;
  State state;
  state.status = Status::Available;
  state.coefficient_count = 5u;
  state.active_coefficient_count = 2u;
  state.accepted_iteration_index = 7u;
  state.snapshot_revision_key = 9007199254740997ull;
  state.cut_topology_key = 9007199254740999ull;
  state.constraint_semantics_key = 9007199254741001ull;
  state.current_merit = std::nextafter(
      svmp::FE::Real{1.0}, svmp::FE::Real{2.0});
  state.merit_penalty = std::nextafter(
      svmp::FE::Real{3.0}, svmp::FE::Real{4.0});
  state.coefficients = {
      std::nextafter(svmp::FE::Real{1.0}, svmp::FE::Real{2.0}),
      std::nextafter(svmp::FE::Real{-1.0}, svmp::FE::Real{-2.0}),
      svmp::FE::Real{0.125},
      svmp::FE::Real{-19.5},
      std::nextafter(svmp::FE::Real{17.0}, svmp::FE::Real{18.0})};
  state.active_coefficient_indices = {1u, 4u};
  state.energy_gradient = {
      std::nextafter(svmp::FE::Real{-1.0}, svmp::FE::Real{-2.0}),
      std::nextafter(svmp::FE::Real{0.0}, svmp::FE::Real{1.0})};
  state.volume_gradient = {
      std::nextafter(svmp::FE::Real{1.0}, svmp::FE::Real{2.0}),
      std::nextafter(svmp::FE::Real{1.0}, svmp::FE::Real{0.0})};
  state.direction = {
      std::nextafter(svmp::FE::Real{0.5}, svmp::FE::Real{1.0}),
      std::nextafter(svmp::FE::Real{-0.5}, svmp::FE::Real{-1.0})};
  return state;
}

TEST(ApplicationDriverLevelSetWorkflows,
     StaticCapillaryFailureStateDiagnosticUsesRoundTripIndexedValues)
{
  const auto state = availableStaticCapillaryFailureState();
  std::ostringstream stream;
  const std::locale caller_locale(
      std::locale::classic(), new CommaDecimalPoint);
  stream.imbue(caller_locale);
  stream << std::hex << std::scientific << std::setprecision(3);
  const auto flags_before = stream.flags();
  const auto precision_before = stream.precision();
  const auto locale_before = stream.getloc();

  appendStaticCapillaryFailureState(stream, state);

  EXPECT_EQ(stream.flags(), flags_before);
  EXPECT_EQ(stream.precision(), precision_before);
  EXPECT_EQ(stream.getloc(), locale_before);
  const auto text = stream.str();
  const auto summaries = parseDiagnosticRecords(
      text, "line_search_failure_state_summary");
  ASSERT_EQ(summaries.size(), 1u);
  const auto& summary = summaries.front();
  EXPECT_EQ(summary.at("status"), "available");
  EXPECT_EQ(parseDiagnosticUnsigned(summary.at("coefficient_count")), 5u);
  EXPECT_EQ(parseDiagnosticUnsigned(summary.at("active_count")), 2u);
  EXPECT_EQ(
      parseDiagnosticUnsigned(summary.at("capacity")),
      svmp::FE::level_set::
          kLevelSetVolumeConstrainedFailureStateCoefficientCapacity);
  EXPECT_EQ(
      parseDiagnosticUnsigned(summary.at("accepted_iteration_index")), 7u);
  EXPECT_EQ(
      parseDiagnosticUnsigned(summary.at("snapshot_revision_key")),
      state.snapshot_revision_key);
  EXPECT_EQ(
      parseDiagnosticUnsigned(summary.at("cut_topology_key")),
      state.cut_topology_key);
  EXPECT_EQ(
      parseDiagnosticUnsigned(summary.at("constraint_semantics_key")),
      state.constraint_semantics_key);
  EXPECT_EQ(
      parseDiagnosticReal(summary.at("current_merit")),
      state.current_merit);
  EXPECT_EQ(
      parseDiagnosticReal(summary.at("merit_penalty")),
      state.merit_penalty);

  const auto coefficients = parseDiagnosticRecords(
      text, "line_search_failure_coefficient");
  ASSERT_EQ(coefficients.size(), state.coefficients.size());
  for (std::size_t index = 0u; index < coefficients.size(); ++index) {
    EXPECT_EQ(
        parseDiagnosticUnsigned(coefficients[index].at("index")), index);
    EXPECT_EQ(
        parseDiagnosticReal(coefficients[index].at("value")),
        state.coefficients[index]);
  }

  const auto active = parseDiagnosticRecords(
      text, "line_search_failure_active");
  ASSERT_EQ(active.size(), state.active_coefficient_indices.size());
  for (std::size_t index = 0u; index < active.size(); ++index) {
    EXPECT_EQ(parseDiagnosticUnsigned(active[index].at("index")), index);
    EXPECT_EQ(
        parseDiagnosticUnsigned(active[index].at("coefficient_index")),
        state.active_coefficient_indices[index]);
    EXPECT_EQ(
        parseDiagnosticReal(active[index].at("energy_gradient")),
        state.energy_gradient[index]);
    EXPECT_EQ(
        parseDiagnosticReal(active[index].at("volume_gradient")),
        state.volume_gradient[index]);
    EXPECT_EQ(
        parseDiagnosticReal(active[index].at("direction")),
        state.direction[index]);
  }
}

TEST(ApplicationDriverLevelSetWorkflows,
     StaticCapillaryFailureStateDiagnosticRejectsMalformedOrOversizedRecords)
{
  using Status =
      svmp::FE::level_set::LevelSetVolumeConstrainedFailureStateStatus;
  std::vector<std::pair<std::string,
                        svmp::FE::level_set::
                            LevelSetVolumeConstrainedFailureState>>
      invalid;

  auto mismatched = availableStaticCapillaryFailureState();
  mismatched.direction.pop_back();
  invalid.emplace_back("mismatched lengths", mismatched);
  auto out_of_range = availableStaticCapillaryFailureState();
  out_of_range.active_coefficient_indices = {1u, 5u};
  invalid.emplace_back("out-of-range active index", out_of_range);
  auto duplicated = availableStaticCapillaryFailureState();
  duplicated.active_coefficient_indices = {1u, 1u};
  invalid.emplace_back("duplicate active index", duplicated);
  auto unsorted = availableStaticCapillaryFailureState();
  unsorted.active_coefficient_indices = {4u, 1u};
  invalid.emplace_back("unsorted active indices", unsorted);
  auto nonfinite_scalar = availableStaticCapillaryFailureState();
  nonfinite_scalar.current_merit =
      std::numeric_limits<svmp::FE::Real>::infinity();
  invalid.emplace_back("nonfinite scalar", nonfinite_scalar);
  auto nonfinite_vector = availableStaticCapillaryFailureState();
  nonfinite_vector.energy_gradient[0] =
      std::numeric_limits<svmp::FE::Real>::quiet_NaN();
  invalid.emplace_back("nonfinite vector", nonfinite_vector);
  auto oversized_count = availableStaticCapillaryFailureState();
  oversized_count.coefficient_count =
      svmp::FE::level_set::
          kLevelSetVolumeConstrainedFailureStateCoefficientCapacity +
      1u;
  invalid.emplace_back("oversized count", oversized_count);

  for (const auto& [label, state] : invalid) {
    SCOPED_TRACE(label);
    std::ostringstream stream;
    appendStaticCapillaryFailureState(stream, state);
    const auto text = stream.str();
    const auto summaries = parseDiagnosticRecords(
        text, "line_search_failure_state_summary");
    ASSERT_EQ(summaries.size(), 1u);
    EXPECT_EQ(summaries.front().at("status"), "invalid_record");
    EXPECT_TRUE(parseDiagnosticRecords(
                    text, "line_search_failure_coefficient")
                    .empty());
    EXPECT_TRUE(parseDiagnosticRecords(
                    text, "line_search_failure_active")
                    .empty());
  }

  const std::array<std::pair<Status, std::string_view>, 3> unavailable{{
      {Status::NotApplicable, "not_applicable"},
      {Status::CapacityExceeded, "capacity_exceeded"},
      {Status::RecordingFailed, "recording_failed"},
  }};
  for (const auto& [status, spelling] : unavailable) {
    svmp::FE::level_set::LevelSetVolumeConstrainedFailureState state;
    state.status = status;
    std::ostringstream stream;
    appendStaticCapillaryFailureState(stream, state);
    const auto text = stream.str();
    const auto summaries = parseDiagnosticRecords(
        text, "line_search_failure_state_summary");
    ASSERT_EQ(summaries.size(), 1u);
    EXPECT_EQ(summaries.front().at("status"), spelling);
    EXPECT_TRUE(parseDiagnosticRecords(
                    text, "line_search_failure_coefficient")
                    .empty());
    EXPECT_TRUE(parseDiagnosticRecords(
                    text, "line_search_failure_active")
                    .empty());
  }
}

TEST(ApplicationDriverTwoFluidAcceptedStageTelemetry,
     ExactEntryConvergenceMarksTheUnattemptedLinearSolveConverged)
{
  svmp::FE::timestepping::NewtonReport report;
  report.converged = true;
  report.outer_iterations = 1;

  const auto telemetry = acceptedSolveTelemetry(report);

  EXPECT_TRUE(telemetry.nonlinear.converged);
  EXPECT_FALSE(telemetry.linear.attempted);
  EXPECT_TRUE(telemetry.linear.converged);
  EXPECT_EQ(telemetry.linear.reason,
            "not_required_exact_entry_convergence");
}

/// The two-fluid momentum reconciliation of interface @p marker between two
/// snapshots of one level set: the negative phase (density 1000, volume
/// 0.25) moves from momentum (100, 0) to (@p corrected_negative_momentum,
/// 0), the positive phase (density 1, volume 0.75) keeps (0.5, 0); every
/// printed value is exact.
svmp::FE::level_set::PhaseIntegralAudit
twoFluidMomentumReconciliation(int marker, svmp::FE::Real corrected_negative_momentum,
                               svmp::FE::Real tolerance)
{
  svmp::FE::interfaces::LevelSetGeometryRevision raw_geometry;
  raw_geometry.source_id = "field:0";
  raw_geometry.domain_id = "material_interface";
  raw_geometry.interface_marker = marker;
  raw_geometry.source_value_revision = 11u;
  raw_geometry.snapshot_revision_key = 301u;
  svmp::FE::level_set::PhaseIntegralState raw{
      .geometry_revision = raw_geometry,
      .evaluated_snapshot_revision_key = 301u,
      .algebraic_revision = 401u,
      .sides = {{{.side = svmp::FE::geometry::CutIntegrationSide::Negative,
                  .coefficient = 1000.0,
                  .measure = 0.25,
                  .weighted_measure = 250.0,
                  .integral = {{100.0, 0.0, 0.0}}},
                 {.side = svmp::FE::geometry::CutIntegrationSide::Positive,
                  .coefficient = 1.0,
                  .measure = 0.75,
                  .weighted_measure = 0.75,
                  .integral = {{0.5, 0.0, 0.0}}}}}};
  auto corrected = raw;
  corrected.geometry_revision.source_value_revision = 12u;
  corrected.geometry_revision.snapshot_revision_key = 302u;
  corrected.evaluated_snapshot_revision_key = 302u;
  corrected.algebraic_revision = 402u;
  corrected.sides[0].integral[0] = corrected_negative_momentum;
  return svmp::FE::level_set::auditPhaseIntegral(
      marker, raw, corrected, tolerance,
      svmp::Physics::formulations::navier_stokes::twoFluidPhaseIntegralAuditTexts);
}

// CL0 rule 6 (R1.180): the candidate gate prints the record of every
// reconciliation, then rejects the candidate with the reason
// momentum_reconciliation_rejection when one is not satisfied.  The record
// of the rejected interface ends status=rejected, and the records leave the
// console at 17 digits.  The rejection callback is the gate's rollback of the
// pending candidate (rollback_and_reject_pending_phase); the time loop that
// calls the gate restores the accepted state when it returns false
// (TimeLoopAcceptedState.RejectedCandidateRestoresStoredSolutionsAndRatesBeforeObservers).
TEST(ApplicationDriverTwoFluidMomentumReconciliation,
     AnUnsatisfiedReconciliationPrintsRejectedAndRejectsTheCandidate)
{
  std::vector<svmp::FE::level_set::PhaseIntegralAudit> batch;
  batch.push_back(twoFluidMomentumReconciliation(71, 100.0, 1.0e-12));
  // A delta of 0.5 against 2^-8 times the larger momentum norm, 100.5.
  batch.push_back(twoFluidMomentumReconciliation(72, 100.5, 0.00390625));
  ASSERT_TRUE(batch[0].satisfied);
  ASSERT_FALSE(batch[1].satisfied);

  std::vector<std::string> rejections;
  bool accepted = true;
  const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange(
      [&] {
        accepted = reportTwoFluidMomentumReconciliations(
            batch, [&](std::string_view reason) { rejections.emplace_back(reason); });
      },
      svmp::FE::test::kDefaultConsolePrecision);
  EXPECT_FALSE(accepted);
  EXPECT_EQ(rejections, (std::vector<std::string>{"momentum_reconciliation_rejection"}));
  svmp::FE::test::expectSameLines(
      lines,
      {"[INFO] TwoFluidAcceptedStage: momentum reconciliation "
       "diagnostic=two_fluid_momentum_reconciliation marker=71 raw_snapshot=301 corrected_snapshot=302 "
       "raw_algebraic_revision=401 corrected_algebraic_revision=402 tolerance=1e-12 "
       "negative_delta_norm=0 negative_momentum_scale=0 negative_allowed_delta=1e-10 "
       "positive_delta_norm=0 positive_momentum_scale=0 positive_allowed_delta=5e-13 "
       "velocity_update_applied=false status=satisfied",
       "[INFO] TwoFluidAcceptedStage: momentum reconciliation "
       "diagnostic=two_fluid_momentum_reconciliation marker=72 raw_snapshot=301 corrected_snapshot=302 "
       "raw_algebraic_revision=401 corrected_algebraic_revision=402 tolerance=0.00390625 "
       "negative_delta_norm=0.5 negative_momentum_scale=0 negative_allowed_delta=0.392578125 "
       "positive_delta_norm=0 positive_momentum_scale=0 positive_allowed_delta=0.001953125 "
       "velocity_update_applied=false status=rejected",
       svmp::FE::test::kConsoleLineAfterPrecisionChange},
      "R1.180 of a satisfied and an unsatisfied reconciliation");

  // Every reconciliation satisfied: the records print and the candidate is kept.
  batch.pop_back();
  rejections.clear();
  accepted = false;
  const auto kept = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
    accepted = reportTwoFluidMomentumReconciliations(
        batch, [&](std::string_view reason) { rejections.emplace_back(reason); });
  });
  EXPECT_TRUE(accepted);
  EXPECT_TRUE(rejections.empty());
  ASSERT_EQ(lines.size(), 3u);
  EXPECT_EQ(kept, (std::vector<std::string>{
                      lines[0], svmp::FE::test::kConsoleLineAfterPrecisionChange}));
}

std::shared_ptr<svmp::Mesh> makeWorkflowTriangleMesh()
{
  auto base = std::make_shared<svmp::MeshBase>();

  const std::vector<svmp::real_t> x_ref = {
      0.0, 0.0,
      1.0, 0.0,
      0.0, 1.0,
  };
  const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 3};
  const std::vector<svmp::index_t> cell2vertex = {0, 1, 2};

  svmp::CellShape shape{};
  shape.family = svmp::CellFamily::Triangle;
  shape.num_corners = 3;
  shape.order = 1;
  base->build_from_arrays(
      /*spatial_dim=*/2,
      x_ref,
      cell2vertex_offsets,
      cell2vertex,
      {shape});
  base->finalize();

  return svmp::create_mesh(std::move(base));
}

std::shared_ptr<svmp::Mesh> makeWorkflowBiquadraticQuadMesh()
{
  auto base = std::make_shared<svmp::MeshBase>();

  const std::vector<svmp::real_t> x_ref = {
      0.0, 0.0,
      1.0, 0.0,
      1.0, 1.0,
      0.0, 1.0,
      0.5, 0.0,
      1.0, 0.5,
      0.5, 1.0,
      0.0, 0.5,
      0.5, 0.5,
  };
  const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 9};
  const std::vector<svmp::index_t> cell2vertex = {
      0, 1, 2, 3, 4, 5, 6, 7, 8};

  svmp::CellShape shape{};
  shape.family = svmp::CellFamily::Quad;
  shape.num_corners = 4;
  shape.order = 2;
  base->build_from_arrays(
      /*spatial_dim=*/2,
      x_ref,
      cell2vertex_offsets,
      cell2vertex,
      {shape});
  base->finalize();

  return svmp::create_mesh(std::move(base));
}

std::shared_ptr<svmp::Mesh> makeWorkflowThreeQuadStripMesh()
{
  auto base = std::make_shared<svmp::MeshBase>();

  const std::vector<svmp::real_t> x_ref = {
      0.0, 0.0,
      1.0, 0.0,
      2.0, 0.0,
      3.0, 0.0,
      0.0, 1.0,
      1.0, 1.0,
      2.0, 1.0,
      3.0, 1.0,
  };
  const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 4, 8, 12};
  const std::vector<svmp::index_t> cell2vertex = {
      0, 1, 5, 4,
      1, 2, 6, 5,
      2, 3, 7, 6,
  };

  svmp::CellShape shape{};
  shape.family = svmp::CellFamily::Quad;
  shape.num_corners = 4;
  shape.order = 1;
  base->build_from_arrays(
      /*spatial_dim=*/2,
      x_ref,
      cell2vertex_offsets,
      cell2vertex,
      {shape, shape, shape});
  base->finalize();

  return svmp::create_mesh(std::move(base));
}

// The three-quad strip with biquadratic (Quad9) cells: the corners, edge
// midpoints and centres of [0,3]x[0,1] on a half-unit lattice, in the VTK
// node order.
std::shared_ptr<svmp::Mesh> makeWorkflowBiquadraticQuadStripMesh()
{
  auto base = std::make_shared<svmp::MeshBase>();

  std::vector<svmp::real_t> x_ref;
  for (int j = 0; j <= 2; ++j) {
    for (int i = 0; i <= 6; ++i) {
      x_ref.push_back(static_cast<svmp::real_t>(0.5 * i));
      x_ref.push_back(static_cast<svmp::real_t>(0.5 * j));
    }
  }
  const auto vid = [](int i, int j) {
    return static_cast<svmp::index_t>(j * 7 + i);
  };
  std::vector<svmp::offset_t> cell2vertex_offsets = {0};
  std::vector<svmp::index_t> cell2vertex;
  for (int cell = 0; cell < 3; ++cell) {
    const int i = 2 * cell;
    for (const auto vertex :
         {vid(i, 0), vid(i + 2, 0), vid(i + 2, 2), vid(i, 2), vid(i + 1, 0),
          vid(i + 2, 1), vid(i + 1, 2), vid(i, 1), vid(i + 1, 1)}) {
      cell2vertex.push_back(vertex);
    }
    cell2vertex_offsets.push_back(
        static_cast<svmp::offset_t>(cell2vertex.size()));
  }

  svmp::CellShape shape{};
  shape.family = svmp::CellFamily::Quad;
  shape.num_corners = 4;
  shape.order = 2;
  base->build_from_arrays(
      /*spatial_dim=*/2,
      x_ref,
      cell2vertex_offsets,
      cell2vertex,
      {shape, shape, shape});
  base->finalize();

  return svmp::create_mesh(std::move(base));
}

// The three-quad strip with every quad split along its lower-left to
// upper-right diagonal (the PDE velocity extension needs simplices).
std::shared_ptr<svmp::Mesh> makeWorkflowThreeQuadStripTriangleMesh()
{
  auto base = std::make_shared<svmp::MeshBase>();

  const std::vector<svmp::real_t> x_ref = {
      0.0, 0.0,
      1.0, 0.0,
      2.0, 0.0,
      3.0, 0.0,
      0.0, 1.0,
      1.0, 1.0,
      2.0, 1.0,
      3.0, 1.0,
  };
  const std::vector<svmp::offset_t> cell2vertex_offsets = {
      0, 3, 6, 9, 12, 15, 18};
  const std::vector<svmp::index_t> cell2vertex = {
      0, 1, 5,
      0, 5, 4,
      1, 2, 6,
      1, 6, 5,
      2, 3, 7,
      2, 7, 6,
  };

  svmp::CellShape shape{};
  shape.family = svmp::CellFamily::Triangle;
  shape.num_corners = 3;
  shape.order = 1;
  base->build_from_arrays(
      /*spatial_dim=*/2,
      x_ref,
      cell2vertex_offsets,
      cell2vertex,
      std::vector<svmp::CellShape>(6u, shape));
  base->finalize();

  return svmp::create_mesh(std::move(base));
}

// The reduced D38 stencil behind a cut cell: vertex 0 is wet, the cut cell
// (0, 1, 2) puts vertices 1 and 2 in the known set, and the only dry vertex
// 3 belongs to the thin triangle (1, 3, 2) alone.  Its harmonic weights are
// (1 + eps) / eps and -1 / eps, so O(0.04) data become O(10^3).
std::shared_ptr<svmp::Mesh> makeWorkflowReducedD38ExtensionMesh(double eps)
{
  auto base = std::make_shared<svmp::MeshBase>();

  const std::vector<svmp::real_t> x_ref = {
      -1.0, 1.0,
      0.0, 1.0,
      0.0, 1.0 + eps,
      1.0, 0.0,
  };
  const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 3, 6};
  const std::vector<svmp::index_t> cell2vertex = {
      0, 1, 2,
      1, 3, 2,
  };

  svmp::CellShape shape{};
  shape.family = svmp::CellFamily::Triangle;
  shape.num_corners = 3;
  shape.order = 1;
  base->build_from_arrays(
      /*spatial_dim=*/2,
      x_ref,
      cell2vertex_offsets,
      cell2vertex,
      {shape, shape});
  base->finalize();

  return svmp::create_mesh(std::move(base));
}

std::shared_ptr<svmp::Mesh> makeWorkflowFlatCapillaryFanMesh(int normal_axis)
{
  if (normal_axis != 0 && normal_axis != 1) {
    throw std::invalid_argument(
        "flat capillary fan normal axis must be zero or one");
  }
  auto base = std::make_shared<svmp::MeshBase>();

  // The off-interface interior vertex gives the order-one velocity space an
  // unconstrained volume-variation direction.  The optional proper rotation
  // exchanges the interface-normal coordinate without reversing cell
  // orientation.  The matrix selects the level-set sign so every triangle
  // retains liquid support and the active pressure space contains a constant.
  std::vector<svmp::real_t> x_ref = {
      0.0, 0.0,
      3.0, 0.0,
      3.0, 1.0,
      0.0, 1.0,
      1.5, 0.25,
  };
  if (normal_axis == 0) {
    for (std::size_t vertex = 0u; vertex < x_ref.size() / 2u; ++vertex) {
      const auto x = x_ref[2u * vertex];
      const auto y = x_ref[2u * vertex + 1u];
      x_ref[2u * vertex] = y;
      x_ref[2u * vertex + 1u] = 3.0 - x;
    }
  }
  const std::vector<svmp::offset_t> cell2vertex_offsets = {
      0, 3, 6, 9, 12};
  const std::vector<svmp::index_t> cell2vertex = {
      0, 1, 4,
      1, 2, 4,
      2, 3, 4,
      3, 0, 4,
  };

  svmp::CellShape shape{};
  shape.family = svmp::CellFamily::Triangle;
  shape.num_corners = 3;
  shape.order = 1;
  base->build_from_arrays(
      /*spatial_dim=*/2,
      x_ref,
      cell2vertex_offsets,
      cell2vertex,
      {shape, shape, shape, shape});
  base->finalize();

  return svmp::create_mesh(std::move(base));
}

std::shared_ptr<svmp::Mesh> makeWorkflowHydrostaticPressureMesh(
    int normal_axis)
{
  if (normal_axis != 0 && normal_axis != 1) {
    throw std::invalid_argument(
        "hydrostatic pressure mesh normal axis must be zero or one");
  }
  auto base = std::make_shared<svmp::MeshBase>();

  // Use several active vertex layers and mildly irregular interior tangent
  // coordinates so the fixed-gauge P1 pressure field has more admissible
  // velocity-test rows than pressure unknowns and no fan-mesh checkerboard
  // mode.  The coordinate layers remain aligned with the selected normal so
  // the hydrostatic pressure field is represented exactly.
  constexpr std::size_t columns = 5u;
  const std::array<std::array<svmp::real_t, columns>, 5> x_rows{{
      {{0.0, 0.75, 1.50, 2.25, 3.0}},
      {{0.0, 0.68, 1.47, 2.29, 3.0}},
      {{0.0, 0.81, 1.55, 2.18, 3.0}},
      {{0.0, 0.72, 1.42, 2.33, 3.0}},
      {{0.0, 0.75, 1.50, 2.25, 3.0}},
  }};
  constexpr std::array<svmp::real_t, 5> y_rows{{
      0.0, 0.2, 0.4, 0.7, 1.0}};

  std::vector<svmp::real_t> x_ref;
  x_ref.reserve(2u * columns * y_rows.size());
  for (std::size_t row = 0u; row < y_rows.size(); ++row) {
    for (std::size_t column = 0u; column < columns; ++column) {
      x_ref.push_back(x_rows[row][column]);
      x_ref.push_back(y_rows[row]);
    }
  }
  if (normal_axis == 0) {
    for (std::size_t vertex = 0u; vertex < x_ref.size() / 2u; ++vertex) {
      const auto tangent_coordinate = x_ref[2u * vertex];
      const auto normal_coordinate = x_ref[2u * vertex + 1u];
      x_ref[2u * vertex] = normal_coordinate;
      x_ref[2u * vertex + 1u] = 3.0 - tangent_coordinate;
    }
  }

  std::vector<svmp::offset_t> cell2vertex_offsets{0};
  std::vector<svmp::index_t> cell2vertex;
  std::vector<svmp::CellShape> cell_shapes;
  svmp::CellShape shape{};
  shape.family = svmp::CellFamily::Triangle;
  shape.num_corners = 3;
  shape.order = 1;
  for (std::size_t row = 0u; row + 1u < y_rows.size(); ++row) {
    for (std::size_t column = 0u; column + 1u < columns; ++column) {
      const auto lower_left =
          static_cast<svmp::index_t>(row * columns + column);
      const auto lower_right = lower_left + 1;
      const auto upper_left = lower_left +
                              static_cast<svmp::index_t>(columns);
      const auto upper_right = upper_left + 1;
      if ((row + column) % 2u == 0u) {
        cell2vertex.insert(cell2vertex.end(),
                           {lower_left, lower_right, upper_right,
                            lower_left, upper_right, upper_left});
      } else {
        cell2vertex.insert(cell2vertex.end(),
                           {lower_left, lower_right, upper_left,
                            lower_right, upper_right, upper_left});
      }
      cell2vertex_offsets.push_back(
          static_cast<svmp::offset_t>(cell2vertex.size() - 3u));
      cell2vertex_offsets.push_back(
          static_cast<svmp::offset_t>(cell2vertex.size()));
      cell_shapes.push_back(shape);
      cell_shapes.push_back(shape);
    }
  }

  base->build_from_arrays(
      /*spatial_dim=*/2,
      x_ref,
      cell2vertex_offsets,
      cell2vertex,
      cell_shapes);
  base->finalize();
  return svmp::create_mesh(std::move(base));
}

std::shared_ptr<svmp::Mesh> makeWorkflowHydrostaticPressureMesh3D(
    int normal_axis)
{
  if (normal_axis < 0 || normal_axis >= 3) {
    throw std::invalid_argument(
        "three-dimensional hydrostatic pressure mesh normal axis must be "
        "zero, one, or two");
  }

  constexpr std::array<svmp::real_t, 3> first_tangent_coordinates{{
      0.0, 1.5, 3.0}};
  constexpr std::array<svmp::real_t, 3> second_tangent_coordinates{{
      0.0, 1.0, 2.0}};
  constexpr std::array<svmp::real_t, 5> normal_coordinates{{
      0.0, 0.2, 0.4, 0.7, 1.0}};
  constexpr std::array<std::array<std::size_t, 4>, 6> tetrahedra{{
      {{0, 1, 2, 6}},
      {{0, 2, 3, 6}},
      {{0, 3, 7, 6}},
      {{0, 7, 4, 6}},
      {{0, 4, 5, 6}},
      {{0, 5, 1, 6}},
  }};

  const int first_tangent_axis = (normal_axis + 1) % 3;
  const int second_tangent_axis = (normal_axis + 2) % 3;
  const auto vertex_index = [&](std::size_t first_tangent,
                                std::size_t second_tangent,
                                std::size_t normal) {
    return static_cast<svmp::index_t>(
        first_tangent +
        first_tangent_coordinates.size() *
            (second_tangent +
             second_tangent_coordinates.size() * normal));
  };

  std::vector<svmp::real_t> coordinates;
  coordinates.reserve(
      3u * first_tangent_coordinates.size() *
      second_tangent_coordinates.size() * normal_coordinates.size());
  // Keep every exterior wall planar while perturbing the interior tangent
  // line across normal layers to avoid a tensor-product pressure mode.
  for (std::size_t normal = 0u;
       normal < normal_coordinates.size();
       ++normal) {
    for (std::size_t second_tangent = 0u;
         second_tangent < second_tangent_coordinates.size();
         ++second_tangent) {
      for (std::size_t first_tangent = 0u;
           first_tangent < first_tangent_coordinates.size();
           ++first_tangent) {
        auto first_tangent_coordinate =
            first_tangent_coordinates[first_tangent];
        auto second_tangent_coordinate =
            second_tangent_coordinates[second_tangent];
        if (first_tangent > 0u &&
            first_tangent + 1u < first_tangent_coordinates.size()) {
          const auto phase = static_cast<int>(
              (3u * normal + 2u * second_tangent + first_tangent) % 5u) -
                             2;
          first_tangent_coordinate +=
              svmp::real_t{0.035} * static_cast<svmp::real_t>(phase);
        }
        if (second_tangent > 0u &&
            second_tangent + 1u < second_tangent_coordinates.size()) {
          const auto phase = static_cast<int>(
              (2u * normal + first_tangent + second_tangent) % 5u) -
                             2;
          second_tangent_coordinate +=
              svmp::real_t{0.04} * static_cast<svmp::real_t>(phase);
        }
        std::array<svmp::real_t, 3> point{};
        point[static_cast<std::size_t>(normal_axis)] =
            normal_coordinates[normal];
        point[static_cast<std::size_t>(first_tangent_axis)] =
            first_tangent_coordinate;
        point[static_cast<std::size_t>(second_tangent_axis)] =
            second_tangent_coordinate;
        coordinates.insert(coordinates.end(), point.begin(), point.end());
      }
    }
  }

  std::vector<svmp::offset_t> cell_offsets{0};
  std::vector<svmp::index_t> cell_vertices;
  std::vector<svmp::CellShape> cell_shapes;
  const auto cell_count =
      (first_tangent_coordinates.size() - 1u) *
      (second_tangent_coordinates.size() - 1u) *
      (normal_coordinates.size() - 1u) * tetrahedra.size();
  cell_offsets.reserve(cell_count + 1u);
  cell_vertices.reserve(4u * cell_count);
  cell_shapes.reserve(cell_count);
  for (std::size_t normal = 0u;
       normal + 1u < normal_coordinates.size();
       ++normal) {
    for (std::size_t second_tangent = 0u;
         second_tangent + 1u < second_tangent_coordinates.size();
         ++second_tangent) {
      for (std::size_t first_tangent = 0u;
           first_tangent + 1u < first_tangent_coordinates.size();
           ++first_tangent) {
        const std::array<svmp::index_t, 8> nodes{{
            vertex_index(first_tangent, second_tangent, normal),
            vertex_index(first_tangent + 1u, second_tangent, normal),
            vertex_index(
                first_tangent + 1u, second_tangent + 1u, normal),
            vertex_index(first_tangent, second_tangent + 1u, normal),
            vertex_index(first_tangent, second_tangent, normal + 1u),
            vertex_index(
                first_tangent + 1u, second_tangent, normal + 1u),
            vertex_index(first_tangent + 1u,
                         second_tangent + 1u,
                         normal + 1u),
            vertex_index(
                first_tangent, second_tangent + 1u, normal + 1u),
        }};
        for (const auto& tetrahedron : tetrahedra) {
          for (const auto local_vertex : tetrahedron) {
            cell_vertices.push_back(nodes[local_vertex]);
          }
          cell_offsets.push_back(
              static_cast<svmp::offset_t>(cell_vertices.size()));
          cell_shapes.push_back(
              svmp::CellShape{svmp::CellFamily::Tetra, 4, 1});
        }
      }
    }
  }

  auto base = std::make_shared<svmp::MeshBase>();
  base->build_from_arrays(
      /*spatial_dim=*/3,
      coordinates,
      cell_offsets,
      cell_vertices,
      cell_shapes);
  base->finalize();
  return svmp::create_mesh(std::move(base));
}

struct WorkflowRadialSimplexMesh {
  std::shared_ptr<svmp::Mesh> mesh{};
  int dimension{0};
  int wall_marker{-1};
  int anchor_marker{-1};
  int free_boundary_marker{-1};
  std::array<svmp::FE::Real, 3> wall_origin{{0.0, 0.0, 0.0}};
  std::array<svmp::FE::Real, 3> wall_normal{{0.0, 0.0, 0.0}};
};

WorkflowRadialSimplexMesh makeWorkflowRadialCapillaryMesh(
    int dimension,
    bool sessile,
    int wall_marker,
    int anchor_marker,
    int free_boundary_marker,
    bool anchor_entire_exterior,
    int resolution,
    svmp::FE::Real rotation_radians,
    const std::array<svmp::FE::Real, 3>& translation)
{
  if ((dimension != 2 && dimension != 3) ||
      (sessile && wall_marker < 0) || anchor_marker < 0 ||
      free_boundary_marker < 0 || resolution < 1) {
    throw std::invalid_argument("invalid radial capillary mesh request");
  }

  std::vector<svmp::real_t> coordinates;
  std::vector<svmp::offset_t> cell_offsets{0};
  std::vector<svmp::index_t> cell_vertices;
  std::vector<svmp::CellShape> cell_shapes;
  if (dimension == 2) {
    constexpr svmp::FE::Real pi =
        svmp::FE::Real{3.141592653589793238462643383279502884};
    const int segment_count =
        (sessile ? 8 : 12) * resolution;
    coordinates.insert(coordinates.end(), {0.0, 0.0});
    const svmp::FE::Real angular_extent =
        sessile ? pi : svmp::FE::Real{2.0} * pi;
    const int outer_vertex_count =
        sessile ? segment_count + 1 : segment_count;
    for (int segment = 0; segment < outer_vertex_count; ++segment) {
      const auto angle = angular_extent *
                         static_cast<svmp::FE::Real>(segment) /
                         static_cast<svmp::FE::Real>(segment_count);
      coordinates.push_back(std::cos(angle));
      coordinates.push_back(std::sin(angle));
    }
    const int cell_count = segment_count;
    for (int cell = 0; cell < cell_count; ++cell) {
      const auto first = static_cast<svmp::index_t>(cell + 1);
      const auto second = static_cast<svmp::index_t>(
          sessile ? cell + 2 : (cell + 1) % segment_count + 1);
      cell_vertices.insert(cell_vertices.end(), {0, first, second});
      cell_offsets.push_back(
          static_cast<svmp::offset_t>(cell_vertices.size()));
      cell_shapes.push_back(
          svmp::CellShape{svmp::CellFamily::Triangle, 3, 1});
    }
  } else {
    if (resolution > 1) {
      using Point = std::array<svmp::FE::Real, 3>;
      constexpr std::array<Point, 6> outer_vertices{{
          {{1.0, 0.0, 0.0}},
          {{0.0, 1.0, 0.0}},
          {{-1.0, 0.0, 0.0}},
          {{0.0, -1.0, 0.0}},
          {{0.0, 0.0, 1.0}},
          {{0.0, 0.0, -1.0}},
      }};
      constexpr std::array<std::array<int, 3>, 8> faces{{
          {{0, 1, 4}},
          {{1, 2, 4}},
          {{2, 3, 4}},
          {{3, 0, 4}},
          {{1, 0, 5}},
          {{2, 1, 5}},
          {{3, 2, 5}},
          {{0, 3, 5}},
      }};
      coordinates = {0.0, 0.0, 0.0};
      std::map<std::array<long long, 3>, svmp::index_t> vertex_by_point;
      const auto add_outer_vertex = [&](Point point) {
        const auto norm = std::sqrt(
            point[0] * point[0] + point[1] * point[1] +
            point[2] * point[2]);
        for (auto& value : point) {
          value /= norm;
        }
        const std::array<long long, 3> key{{
            std::llround(point[0] * 1.0e12),
            std::llround(point[1] * 1.0e12),
            std::llround(point[2] * 1.0e12),
        }};
        const auto found = vertex_by_point.find(key);
        if (found != vertex_by_point.end()) {
          return found->second;
        }
        const auto vertex = static_cast<svmp::index_t>(
            coordinates.size() / 3u);
        coordinates.insert(coordinates.end(), point.begin(), point.end());
        vertex_by_point.emplace(key, vertex);
        return vertex;
      };
      const int face_count = sessile ? 4 : 8;
      for (int face_index = 0; face_index < face_count; ++face_index) {
        const auto& face = faces[static_cast<std::size_t>(face_index)];
        const auto& a = outer_vertices[static_cast<std::size_t>(face[0])];
        const auto& b = outer_vertices[static_cast<std::size_t>(face[1])];
        const auto& c = outer_vertices[static_cast<std::size_t>(face[2])];
        std::vector<svmp::index_t> local_vertices(
            static_cast<std::size_t>((resolution + 1) * (resolution + 1)),
            svmp::index_t{-1});
        const auto local_index = [&](int i, int j) {
          return static_cast<std::size_t>(i * (resolution + 1) + j);
        };
        for (int i = 0; i <= resolution; ++i) {
          for (int j = 0; j <= resolution - i; ++j) {
            const auto wa = static_cast<svmp::FE::Real>(
                                resolution - i - j) /
                            static_cast<svmp::FE::Real>(resolution);
            const auto wb = static_cast<svmp::FE::Real>(i) /
                            static_cast<svmp::FE::Real>(resolution);
            const auto wc = static_cast<svmp::FE::Real>(j) /
                            static_cast<svmp::FE::Real>(resolution);
            Point point{{
                wa * a[0] + wb * b[0] + wc * c[0],
                wa * a[1] + wb * b[1] + wc * c[1],
                wa * a[2] + wb * b[2] + wc * c[2],
            }};
            local_vertices[local_index(i, j)] = add_outer_vertex(point);
          }
        }
        const auto add_tetrahedron =
            [&](svmp::index_t first,
                svmp::index_t second,
                svmp::index_t third) {
              cell_vertices.insert(
                  cell_vertices.end(), {0, first, second, third});
              cell_offsets.push_back(
                  static_cast<svmp::offset_t>(cell_vertices.size()));
              cell_shapes.push_back(
                  svmp::CellShape{svmp::CellFamily::Tetra, 4, 1});
            };
        for (int i = 0; i < resolution; ++i) {
          for (int j = 0; j < resolution - i; ++j) {
            const auto v00 = local_vertices[local_index(i, j)];
            const auto v10 = local_vertices[local_index(i + 1, j)];
            const auto v01 = local_vertices[local_index(i, j + 1)];
            add_tetrahedron(v00, v10, v01);
            if (i + j < resolution - 1) {
              const auto v11 =
                  local_vertices[local_index(i + 1, j + 1)];
              add_tetrahedron(v10, v11, v01);
            }
          }
        }
      }
    } else if (sessile) {
      coordinates = {
          0.0, 0.0, 0.0,
          1.0, 0.0, 0.0,
          0.0, 1.0, 0.0,
          -1.0, 0.0, 0.0,
          0.0, -1.0, 0.0,
          0.0, 0.0, 1.0,
          0.0, 0.0, 0.25,
      };
      constexpr std::array<std::array<svmp::index_t, 4>, 8> tetrahedra{{
          {{0, 1, 2, 6}},
          {{6, 1, 2, 5}},
          {{0, 2, 3, 6}},
          {{6, 2, 3, 5}},
          {{0, 3, 4, 6}},
          {{6, 3, 4, 5}},
          {{0, 4, 1, 6}},
          {{6, 4, 1, 5}},
      }};
      for (const auto& tetrahedron : tetrahedra) {
        cell_vertices.insert(
            cell_vertices.end(), tetrahedron.begin(), tetrahedron.end());
        cell_offsets.push_back(
            static_cast<svmp::offset_t>(cell_vertices.size()));
        cell_shapes.push_back(
            svmp::CellShape{svmp::CellFamily::Tetra, 4, 1});
      }
    } else {
      coordinates = {
          0.0, 0.0, 0.0,
          1.0, 0.0, 0.0,
          0.0, 1.0, 0.0,
          -1.0, 0.0, 0.0,
          0.0, -1.0, 0.0,
          0.0, 0.0, 1.0,
          0.0, 0.0, -1.0,
      };
      constexpr std::array<std::array<svmp::index_t, 4>, 8> tetrahedra{{
          {{0, 1, 2, 5}},
          {{0, 2, 3, 5}},
          {{0, 3, 4, 5}},
          {{0, 4, 1, 5}},
          {{0, 2, 1, 6}},
          {{0, 3, 2, 6}},
          {{0, 4, 3, 6}},
          {{0, 1, 4, 6}},
      }};
      for (const auto& tetrahedron : tetrahedra) {
        cell_vertices.insert(
            cell_vertices.end(), tetrahedron.begin(), tetrahedron.end());
        cell_offsets.push_back(
            static_cast<svmp::offset_t>(cell_vertices.size()));
        cell_shapes.push_back(
            svmp::CellShape{svmp::CellFamily::Tetra, 4, 1});
      }
    }
  }

  const auto cosine = std::cos(rotation_radians);
  const auto sine = std::sin(rotation_radians);
  std::array<svmp::FE::Real, 3> wall_normal{{0.0, 0.0, 0.0}};
  if (dimension == 2) {
    wall_normal = {{sine, -cosine, 0.0}};
    for (std::size_t vertex = 0u;
         vertex < coordinates.size() / 2u;
         ++vertex) {
      const auto x = coordinates[2u * vertex];
      const auto y = coordinates[2u * vertex + 1u];
      coordinates[2u * vertex] =
          cosine * x - sine * y + translation[0];
      coordinates[2u * vertex + 1u] =
          sine * x + cosine * y + translation[1];
    }
  } else {
    wall_normal = {{-sine, 0.0, -cosine}};
    for (std::size_t vertex = 0u;
         vertex < coordinates.size() / 3u;
         ++vertex) {
      const auto x = coordinates[3u * vertex];
      const auto y = coordinates[3u * vertex + 1u];
      const auto z = coordinates[3u * vertex + 2u];
      coordinates[3u * vertex] =
          cosine * x + sine * z + translation[0];
      coordinates[3u * vertex + 1u] = y + translation[1];
      coordinates[3u * vertex + 2u] =
          -sine * x + cosine * z + translation[2];
    }
  }

  auto base = std::make_shared<svmp::MeshBase>();
  base->build_from_arrays(
      dimension, coordinates, cell_offsets, cell_vertices, cell_shapes);
  base->finalize();
  auto mesh = svmp::create_mesh(std::move(base));
  std::size_t wall_faces = 0u;
  std::size_t anchor_faces = 0u;
  std::size_t free_faces = 0u;
  for (const auto face : mesh->local_mesh().boundary_faces()) {
    bool on_wall = sessile;
    for (const auto vertex : mesh->local_mesh().face_vertices(face)) {
      const auto point = mesh->local_mesh().get_vertex_coords(vertex);
      svmp::FE::Real wall_distance = 0.0;
      for (int component = 0; component < dimension; ++component) {
        wall_distance +=
            (point[static_cast<std::size_t>(component)] -
             translation[static_cast<std::size_t>(component)]) *
            wall_normal[static_cast<std::size_t>(component)];
      }
      on_wall = on_wall &&
                std::abs(wall_distance) <= svmp::FE::Real{1.0e-12};
    }
    if (on_wall) {
      mesh->set_boundary_label(face, wall_marker);
      ++wall_faces;
    } else if (anchor_entire_exterior || anchor_faces == 0u) {
      mesh->set_boundary_label(face, anchor_marker);
      ++anchor_faces;
    } else {
      mesh->set_boundary_label(face, free_boundary_marker);
      ++free_faces;
    }
  }
  if (anchor_faces == 0u || (sessile && wall_faces == 0u) ||
      (!anchor_entire_exterior && free_faces == 0u)) {
    throw std::runtime_error(
        "radial capillary mesh boundary classification failed");
  }
  WorkflowRadialSimplexMesh result;
  result.mesh = std::move(mesh);
  result.dimension = dimension;
  result.wall_marker = sessile ? wall_marker : -1;
  result.anchor_marker = anchor_marker;
  result.free_boundary_marker = free_boundary_marker;
  result.wall_origin = translation;
  result.wall_normal = wall_normal;
  return result;
}

std::shared_ptr<svmp::Mesh> makeWorkflowQuadPatch2x2Mesh()
{
  auto base = std::make_shared<svmp::MeshBase>();

  const std::vector<svmp::real_t> x_ref = {
      0.0, 0.0,
      1.0, 0.0,
      2.0, 0.0,
      0.0, 1.0,
      1.0, 1.0,
      2.0, 1.0,
      0.0, 2.0,
      1.0, 2.0,
      2.0, 2.0,
  };
  const std::vector<svmp::offset_t> cell2vertex_offsets = {
      0, 4, 8, 12, 16};
  const std::vector<svmp::index_t> cell2vertex = {
      0, 1, 4, 3,
      1, 2, 5, 4,
      3, 4, 7, 6,
      4, 5, 8, 7,
  };

  svmp::CellShape shape{};
  shape.family = svmp::CellFamily::Quad;
  shape.num_corners = 4;
  shape.order = 1;
  base->build_from_arrays(
      /*spatial_dim=*/2,
      x_ref,
      cell2vertex_offsets,
      cell2vertex,
      {shape, shape, shape, shape});
  base->finalize();

  return svmp::create_mesh(std::move(base));
}

constexpr int kNativeChannelInterfaceMarker = 27410;
constexpr int kNativeChannelInletMarker = 27411;
constexpr int kNativeChannelOutletMarker = 27412;
constexpr int kNativeChannelSideWallMarker = 27413;
constexpr int kNativeChannelAnchorMarker = 27414;
constexpr int kNativeChannelOtherMarker = 27415;
constexpr svmp::FE::Real kNativeChannelLength = 2.0;
constexpr svmp::FE::Real kNativeChannelWindowHeight = 1.0;
constexpr svmp::FE::Real kNativeChannelDepth = 1.0;

std::shared_ptr<svmp::Mesh> makeNativeManufacturedChannelMesh(
    int upper_subdivisions)
{
  if (upper_subdivisions < 2) {
    throw std::invalid_argument(
        "native manufactured channel requires at least two upper layers");
  }

  constexpr int cells_x = 2;
  constexpr int cells_z = 1;
  std::vector<svmp::real_t> y_coordinates;
  y_coordinates.reserve(static_cast<std::size_t>(upper_subdivisions + 4));
  y_coordinates.push_back(-2.0);
  y_coordinates.push_back(-1.0);
  for (int layer = 0; layer <= upper_subdivisions; ++layer) {
    y_coordinates.push_back(
        static_cast<svmp::real_t>(layer) /
        static_cast<svmp::real_t>(upper_subdivisions));
  }
  y_coordinates.push_back(2.0);

  const int nodes_x = cells_x + 1;
  const int nodes_y = static_cast<int>(y_coordinates.size());
  const int nodes_z = cells_z + 1;
  const auto vertex_index =
      [nodes_x, nodes_y](int i, int j, int k) {
        return static_cast<svmp::index_t>(
            i + nodes_x * (j + nodes_y * k));
      };

  std::vector<svmp::real_t> coordinates;
  coordinates.reserve(
      static_cast<std::size_t>(nodes_x * nodes_y * nodes_z * 3));
  for (int k = 0; k < nodes_z; ++k) {
    for (int j = 0; j < nodes_y; ++j) {
      for (int i = 0; i < nodes_x; ++i) {
        coordinates.push_back(
            kNativeChannelLength *
            static_cast<svmp::real_t>(i) /
            static_cast<svmp::real_t>(cells_x));
        coordinates.push_back(y_coordinates[static_cast<std::size_t>(j)]);
        coordinates.push_back(
            kNativeChannelDepth *
            static_cast<svmp::real_t>(k) /
            static_cast<svmp::real_t>(cells_z));
      }
    }
  }

  constexpr std::array<std::array<std::size_t, 4>, 6> tetrahedra{{
      {{0, 1, 2, 6}},
      {{0, 2, 3, 6}},
      {{0, 3, 7, 6}},
      {{0, 7, 4, 6}},
      {{0, 4, 5, 6}},
      {{0, 5, 1, 6}},
  }};
  constexpr std::array<std::array<std::size_t, 4>, 6>
      inlet_tetrahedra{{
          {{1, 0, 3, 7}},
          {{1, 0, 4, 7}},
          {{1, 2, 3, 7}},
          {{1, 2, 6, 7}},
          {{1, 5, 4, 7}},
          {{1, 5, 6, 7}},
      }};
  std::vector<svmp::offset_t> cell_offsets{0};
  std::vector<svmp::index_t> cell_vertices;
  std::vector<svmp::CellShape> cell_shapes;
  const int cells_y = nodes_y - 1;
  const auto cell_count = static_cast<std::size_t>(
      cells_x * cells_y * cells_z *
      static_cast<int>(tetrahedra.size()));
  cell_offsets.reserve(cell_count + 1u);
  cell_vertices.reserve(4u * cell_count);
  cell_shapes.reserve(cell_count);
  for (int k = 0; k < cells_z; ++k) {
    for (int j = 0; j < cells_y; ++j) {
      for (int i = 0; i < cells_x; ++i) {
        const std::array<svmp::index_t, 8> nodes{{
            vertex_index(i, j, k),
            vertex_index(i + 1, j, k),
            vertex_index(i + 1, j + 1, k),
            vertex_index(i, j + 1, k),
            vertex_index(i, j, k + 1),
            vertex_index(i + 1, j, k + 1),
            vertex_index(i + 1, j + 1, k + 1),
            vertex_index(i, j + 1, k + 1),
        }};
        // Mirror the left-half body diagonal so the leading inlet wet strip
        // is backed by a cut volume whose fraction is linear in strip width.
        // The right half uses the opposite orientation for the outlet.  Their
        // shared-face diagonal remains identical, and the side-wall strip is
        // linear on both halves.  This lets the production pruning policy
        // remove only higher-order corner remnants at the smallest samples.
        const auto& cell_tetrahedra =
            i == 0 ? inlet_tetrahedra : tetrahedra;
        for (const auto& tetrahedron : cell_tetrahedra) {
          for (const auto local_vertex : tetrahedron) {
            cell_vertices.push_back(nodes[local_vertex]);
          }
          cell_offsets.push_back(
              static_cast<svmp::offset_t>(cell_vertices.size()));
          cell_shapes.push_back(
              svmp::CellShape{svmp::CellFamily::Tetra, 4, 1});
        }
      }
    }
  }

  auto base = std::make_shared<svmp::MeshBase>();
  base->build_from_arrays(
      /*spatial_dim=*/3,
      coordinates,
      cell_offsets,
      cell_vertices,
      cell_shapes);
  base->finalize();
  base->register_label(
      "native_channel_inlet",
      static_cast<svmp::label_t>(kNativeChannelInletMarker));
  base->register_label(
      "native_channel_outlet",
      static_cast<svmp::label_t>(kNativeChannelOutletMarker));
  base->register_label(
      "native_channel_side_wall",
      static_cast<svmp::label_t>(kNativeChannelSideWallMarker));
  base->register_label(
      "native_channel_anchor",
      static_cast<svmp::label_t>(kNativeChannelAnchorMarker));
  base->register_label(
      "native_channel_other",
      static_cast<svmp::label_t>(kNativeChannelOtherMarker));

  constexpr svmp::FE::Real tolerance = 1.0e-12;
  const auto on_plane = [tolerance](svmp::FE::Real value,
                                    svmp::FE::Real target) {
    return std::abs(value - target) <= tolerance;
  };
  std::array<std::size_t, 5> marker_counts{};
  for (const auto face : base->boundary_faces()) {
    const auto vertices = base->face_vertices(face);
    if (vertices.size() != 3u) {
      throw std::runtime_error(
          "native manufactured channel has a nontriangular boundary face");
    }
    bool on_inlet = true;
    bool on_outlet = true;
    bool on_side_wall = true;
    bool on_anchor = true;
    svmp::FE::Real minimum_y =
        std::numeric_limits<svmp::FE::Real>::infinity();
    svmp::FE::Real maximum_y =
        -std::numeric_limits<svmp::FE::Real>::infinity();
    for (const auto vertex : vertices) {
      const auto point = base->get_vertex_coords(vertex);
      on_inlet = on_inlet && on_plane(point[0], 0.0);
      on_outlet =
          on_outlet && on_plane(point[0], kNativeChannelLength);
      on_side_wall =
          on_side_wall && on_plane(point[2], kNativeChannelDepth);
      on_anchor = on_anchor && on_plane(point[1], -2.0);
      minimum_y = std::min(
          minimum_y, static_cast<svmp::FE::Real>(point[1]));
      maximum_y = std::max(
          maximum_y, static_cast<svmp::FE::Real>(point[1]));
    }
    const bool in_measured_window =
        minimum_y >= -tolerance &&
        maximum_y <= kNativeChannelWindowHeight + tolerance;

    int marker = kNativeChannelOtherMarker;
    std::size_t marker_index = 4u;
    if (on_inlet && in_measured_window) {
      marker = kNativeChannelInletMarker;
      marker_index = 0u;
    } else if (on_outlet && in_measured_window) {
      marker = kNativeChannelOutletMarker;
      marker_index = 1u;
    } else if (on_side_wall && in_measured_window) {
      marker = kNativeChannelSideWallMarker;
      marker_index = 2u;
    } else if (on_anchor) {
      marker = kNativeChannelAnchorMarker;
      marker_index = 3u;
    }
    base->set_boundary_label(
        face, static_cast<svmp::label_t>(marker));
    ++marker_counts[marker_index];
  }

  const auto expected_end_faces =
      static_cast<std::size_t>(2 * upper_subdivisions);
  const auto expected_side_faces =
      static_cast<std::size_t>(
          2 * cells_x * upper_subdivisions);
  const auto expected_anchor_faces =
      static_cast<std::size_t>(2 * cells_x * cells_z);
  if (marker_counts[0] != expected_end_faces ||
      marker_counts[1] != expected_end_faces ||
      marker_counts[2] != expected_side_faces ||
      marker_counts[3] != expected_anchor_faces ||
      marker_counts[4] == 0u) {
    throw std::runtime_error(
        "native manufactured channel boundary labeling is incomplete");
  }

  const auto phi_handle = svmp::MeshFields::attach_field(
      *base,
      svmp::EntityKind::Vertex,
      "phi_native_channel",
      svmp::FieldScalarType::Float64,
      1);
  auto* phi_values =
      svmp::MeshFields::field_data_as<svmp::real_t>(
          *base, phi_handle);
  if (phi_values == nullptr) {
    throw std::runtime_error(
        "native manufactured channel level-set field allocation failed");
  }
  for (svmp::index_t vertex = 0;
       vertex < static_cast<svmp::index_t>(base->n_vertices());
       ++vertex) {
    phi_values[static_cast<std::size_t>(vertex)] =
        base->get_vertex_coords(vertex)[1] - 0.5;
  }

  return svmp::create_mesh(std::move(base));
}

std::array<svmp::FE::Real, 3> workflowVertexPoint(const svmp::Mesh& mesh,
                                                  std::size_t vertex)
{
  const auto& coords = mesh.X_ref();
  const int dim = mesh.dim();
  std::array<svmp::FE::Real, 3> point{0.0, 0.0, 0.0};
  for (int d = 0; d < dim; ++d) {
    point[static_cast<std::size_t>(d)] =
        static_cast<svmp::FE::Real>(
            coords[vertex * static_cast<std::size_t>(dim) +
                   static_cast<std::size_t>(d)]);
  }
  return point;
}

svmp::FE::Real workflowPhi(const svmp::Mesh& mesh, std::size_t vertex)
{
  const auto point = workflowVertexPoint(mesh, vertex);
  return point[0] - svmp::FE::Real{0.25};
}

svmp::FE::Real workflowVerticalPhi(const svmp::Mesh& mesh, std::size_t vertex)
{
  const auto point = workflowVertexPoint(mesh, vertex);
  return point[1] - svmp::FE::Real{0.75};
}

std::array<svmp::FE::Real, 2> workflowVelocity(const svmp::Mesh& mesh,
                                               std::size_t vertex)
{
  const auto point = workflowVertexPoint(mesh, vertex);
  const auto x = point[0];
  const auto y = point[1];
  return {svmp::FE::Real{2.0} + svmp::FE::Real{3.0} * x - y +
              svmp::FE::Real{0.25} * x * y,
          svmp::FE::Real{-1.0} + svmp::FE::Real{0.5} * x +
              svmp::FE::Real{2.0} * y};
}

std::vector<svmp::FE::Real> projectWorkflowVertexValues(
    const svmp::FE::systems::FESystem& system,
    svmp::FE::FieldId field,
    std::span<const svmp::FE::Real> vertex_values,
    std::size_t components,
    std::string_view context)
{
  const auto n_dofs =
      static_cast<std::size_t>(system.fieldDofHandler(field).getNumDofs());
  std::vector<svmp::FE::Real> coefficients(n_dofs, 0.0);
  std::vector<std::uint8_t> assigned(n_dofs, 0u);
  const auto projection = system.projectMeshVertexValuesToFieldCoefficients(
      field,
      vertex_values,
      components,
      std::span<svmp::FE::Real>(coefficients.data(), coefficients.size()),
      std::span<std::uint8_t>(assigned.data(), assigned.size()),
      context);
  if (projection.unassigned_dofs != 0u ||
      projection.values_written != n_dofs) {
    throw std::runtime_error(
        std::string(context) + ": incomplete workflow projection");
  }
  return coefficients;
}

void writeWorkflowFieldSlice(
    const svmp::FE::systems::FESystem& system,
    svmp::FE::FieldId field,
    std::span<const svmp::FE::Real> coefficients,
    std::vector<svmp::FE::Real>& solution)
{
  const auto offset = system.fieldDofOffset(field);
  if (offset < 0 ||
      static_cast<std::size_t>(offset) + coefficients.size() >
          solution.size()) {
    throw std::runtime_error("workflow test field slice is outside solution");
  }
  for (std::size_t i = 0; i < coefficients.size(); ++i) {
    solution[static_cast<std::size_t>(offset) + i] = coefficients[i];
  }
}

std::unique_ptr<Parameters> parseWorkflowParametersXml(const char* xml)
{
  tinyxml2::XMLDocument doc;
  const auto status = doc.Parse(xml);
  if (status != tinyxml2::XML_SUCCESS) {
    throw std::runtime_error(doc.ErrorStr());
  }
  auto* root = doc.FirstChildElement(Parameters::FSI_FILE.c_str());
  if (root == nullptr) {
    throw std::runtime_error("missing root solver element");
  }
  auto params = std::make_unique<Parameters>();
  params->set_equation_values(root);
  return params;
}

template <typename ExpectedException, typename Action>
std::string maintenanceCompatibilityExceptionMessage(Action&& action)
{
  try {
    std::forward<Action>(action)();
  } catch (const ExpectedException& error) {
    return error.what();
  } catch (const std::exception& error) {
    ADD_FAILURE() << "Unexpected exception category: " << error.what();
    return {};
  } catch (...) {
    ADD_FAILURE() << "Unexpected non-standard exception category.";
    return {};
  }
  ADD_FAILURE() << "Expected an exception.";
  return {};
}

class WorkflowScopedEnvVar {
public:
  WorkflowScopedEnvVar(const char* key, std::optional<std::string> value)
      : key_(key)
  {
    if (const char* old = std::getenv(key)) {
      original_ = std::string(old);
    }
    set(std::move(value));
  }

  ~WorkflowScopedEnvVar() { set(original_); }

private:
  void set(const std::optional<std::string>& value) const
  {
    if (value.has_value()) {
      ::setenv(key_, value->c_str(), 1);
    } else {
      ::unsetenv(key_);
    }
  }

  const char* key_;
  std::optional<std::string> original_{};
};

// Unsets every declared environment name for the lifetime of the guard.
class WorkflowUnsetEnvironmentNames {
public:
  WorkflowUnsetEnvironmentNames()
  {
    for (const auto& use :
         svmp::FE::environment::EnvironmentNameRegistry::solver().setNames()) {
      unset_.push_back(std::make_unique<WorkflowScopedEnvVar>(
          use.declaration->name, std::nullopt));
    }
  }

private:
  std::vector<std::unique_ptr<WorkflowScopedEnvVar>> unset_{};
};

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH

struct CutOptionRefreshCase {
  std::string label{};
  int dimension{2};
  std::optional<int> quadrature_order{};
  std::optional<int> interface_quadrature_order{};
  std::optional<int> volume_quadrature_order{};
  std::optional<double> root_coordinate_tolerance{};
  bool allow_corner_linearized_geometry{false};
};

enum class CutOptionRefreshException {
  None,
  InvalidArgument,
  FiniteElement,
  Other,
};

struct CutOptionRefreshRun {
  bool refresh_completed{false};
  bool report_refreshed{false};
  bool context_installed{false};
  std::uint64_t lifecycle_revision{0u};
  CutOptionRefreshException exception{CutOptionRefreshException::None};
  svmp::FE::FEStatus finite_element_status{svmp::FE::FEStatus::Unknown};
  std::string diagnostic{};
  std::optional<svmp::FE::interfaces::CutInterfaceDomainRequest>
      effective_request{};
};

std::string activeCutOptionXml(const CutOptionRefreshCase& current_case)
{
  std::ostringstream xml;
  xml.imbue(std::locale::classic());
  xml << R"xml(<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="cut_option_reference">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi_cut_reference</Level_set_field_name>
      <Generated_interface_domain_id>)xml"
      << "cut_option_" + current_case.label
      << R"xml(</Generated_interface_domain_id>
      <Small_cut_aggregation>false</Small_cut_aggregation>
      <Active_domain>LevelSetNegative</Active_domain>
)xml";

  if (current_case.quadrature_order.has_value()) {
    xml << "      <Cut_quadrature_order>"
        << *current_case.quadrature_order
        << "</Cut_quadrature_order>\n";
  }
  if (current_case.interface_quadrature_order.has_value()) {
    xml << "      <Interface_quadrature_order>"
        << *current_case.interface_quadrature_order
        << "</Interface_quadrature_order>\n";
  }
  if (current_case.volume_quadrature_order.has_value()) {
    xml << "      <Volume_quadrature_order>"
        << *current_case.volume_quadrature_order
        << "</Volume_quadrature_order>\n";
  }
  if (current_case.root_coordinate_tolerance.has_value()) {
    xml << "      <Implicit_cut_root_coordinate_tolerance>"
        << std::setprecision(std::numeric_limits<double>::max_digits10)
        << *current_case.root_coordinate_tolerance
        << "</Implicit_cut_root_coordinate_tolerance>\n";
  }
  if (current_case.allow_corner_linearized_geometry) {
    xml << "      <Allow_corner_linearized_cut_geometry>true"
           "</Allow_corner_linearized_cut_geometry>\n";
  }

  xml << R"xml(    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>)xml";
  return xml.str();
}

CutOptionRefreshRun runCutOptionRefreshCase(
    const CutOptionRefreshCase& current_case)
{
  if (current_case.dimension != 2 && current_case.dimension != 3) {
    throw std::invalid_argument("cut-option refresh fixture dimension is invalid");
  }
  WorkflowScopedEnvVar retention_override(
      "SVMP_CUT_RETENTION_FORCE", std::nullopt);
  auto mesh = current_case.dimension == 2
                  ? makeWorkflowTriangleMesh()
                  : makeWorkflowHydrostaticPressureMesh3D(2);
  const auto mesh_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi_cut_reference",
      svmp::FieldScalarType::Float64,
      1);
  if (svmp::MeshFields::field_data_as<svmp::real_t>(
          mesh->local_mesh(), mesh_field) == nullptr) {
    throw std::runtime_error(
        "cut-option refresh fixture could not attach its level-set field");
  }

  const auto element_type =
      current_case.dimension == 2
          ? svmp::FE::ElementType::Triangle3
          : svmp::FE::ElementType::Tetra4;
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      element_type, /*order=*/1);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto field = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi_cut_reference",
      .space = scalar_space,
      .components = 1,
  });
  system->setup({});

  std::vector<svmp::FE::Real> vertex_values(
      mesh->n_vertices(), svmp::FE::Real{0.0});
  for (std::size_t vertex = 0u; vertex < mesh->n_vertices(); ++vertex) {
    const auto point = workflowVertexPoint(*mesh, vertex);
    vertex_values[vertex] =
        current_case.dimension == 2
            ? point[0] - svmp::FE::Real{0.25}
            : point[2] - svmp::FE::Real{0.35};
  }
  const auto coefficients = projectWorkflowVertexValues(
      *system,
      field,
      vertex_values,
      /*components=*/1u,
      "ApplicationDriver cut-option refresh projection");
  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()),
      svmp::FE::Real{0.0});
  writeWorkflowFieldSlice(*system, field, coefficients, solution);

  application::core::SimulationComponents simulation;
  simulation.primary_mesh = mesh;
  simulation.fe_system = std::move(system);
  const auto xml = activeCutOptionXml(current_case);
  auto parameters = parseWorkflowParametersXml(xml.c_str());

  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  CutOptionRefreshRun run;
  try {
    const auto report = refreshActiveCutIntegrationContextFromSolution(
        simulation,
        *parameters,
        solution,
        lifecycle,
        "application-driver-cut-option-contract");
    run.refresh_completed = true;
    run.report_refreshed = report.refreshed;
  } catch (const std::invalid_argument& error) {
    run.exception = CutOptionRefreshException::InvalidArgument;
    run.diagnostic = error.what();
  } catch (const svmp::FE::FEException& error) {
    run.exception = CutOptionRefreshException::FiniteElement;
    run.finite_element_status = error.status();
    run.diagnostic = error.message();
  } catch (const std::exception& error) {
    run.exception = CutOptionRefreshException::Other;
    run.diagnostic = error.what();
  } catch (...) {
    run.exception = CutOptionRefreshException::Other;
    run.diagnostic = "non-standard exception";
  }

  run.lifecycle_revision = lifecycle.valueRevision();
  const auto* context = simulation.fe_system->cutIntegrationContext();
  run.context_installed = context != nullptr;
  if (run.refresh_completed && context != nullptr) {
    const auto& snapshots = context->levelSetGeometrySnapshots();
    const auto snapshot = std::find_if(
        snapshots.begin(), snapshots.end(), [](const auto& candidate) {
          return candidate != nullptr;
        });
    if (snapshot != snapshots.end()) {
      run.effective_request = (*snapshot)->interfaceDomain().request();
    }
  }
  return run;
}

#endif

struct NativeManufacturedChannelSample {
  svmp::FE::Real target_wet_fraction{0.0};
  std::array<svmp::FE::Real, 3> active_measures{};
  std::array<svmp::FE::Real, 3> parent_measures{};
  std::array<std::size_t, 3> active_rule_counts{};
  std::array<std::size_t, 3> retained_active_rule_counts{};
  std::array<int, 3> active_markers{{-1, -1, -1}};
  std::array<svmp::FE::Real, 3> operator_work{};
  std::array<std::size_t, 3> generated_route_term_counts{};
  std::size_t physical_role_boundary_term_count{0u};
  std::size_t trace_certificate_count{0u};
  std::size_t trace_patch_count{0u};
  std::size_t trace_localized_support_patch_count{0u};
  std::size_t trace_localized_root_patch_count{0u};
  std::size_t trace_maximum_factorized_input_dimension{0u};
  std::size_t trace_boundary_rule_count{0u};
  std::uint64_t trace_certificate_digest{0u};
  svmp::FE::Real trace_global_conservative_upper_bound{0.0};
  svmp::FE::Real trace_maximum_patch_conservative_upper_bound{0.0};
  svmp::FE::Real trace_to_penalty_ratio{0.0};
  svmp::FE::Real trace_grouped_symmetric_ratio{0.0};
  svmp::FE::Real trace_symmetric_energy_floor{0.0};
  std::size_t trace_maximum_support_overlap{0u};
  bool trace_revision_match{false};
  bool trace_factorized_proof_valid{false};
};

class NativeManufacturedChannelHarness {
public:
  using ActiveSide = svmp::FE::geometry::CutIntegrationSide;

  inline static constexpr svmp::FE::Real inlet_traction = 1.25;
  inline static constexpr svmp::FE::Real outlet_pressure = 1.2;
  inline static constexpr svmp::FE::Real prescribed_side_velocity = 0.4;
  inline static constexpr svmp::FE::Real viscosity = 0.02;
  inline static constexpr svmp::FE::Real nitsche_gamma = 16.0;
  inline static constexpr svmp::FE::Real side_facet_normal_scale = 2.0 / 3.0;

  NativeManufacturedChannelHarness(ActiveSide active_side,
                                   int upper_subdivisions)
      : active_side_(active_side),
        upper_subdivisions_(upper_subdivisions),
        mesh_(makeNativeManufacturedChannelMesh(upper_subdivisions)),
        system_(std::make_unique<svmp::FE::systems::FESystem>(mesh_))
  {
    if (active_side_ != ActiveSide::Negative &&
        active_side_ != ActiveSide::Positive) {
      throw std::invalid_argument(
          "native manufactured channel requires a volume active side");
    }

    auto pressure_space = svmp::FE::spaces::SpaceFactory::create_h1(
        svmp::FE::ElementType::Tetra4,
        /*order=*/1);
    auto velocity_space =
        svmp::FE::spaces::SpaceFactory::create_vector_h1(
            svmp::FE::ElementType::Tetra4,
            /*order=*/1,
            /*components=*/3);
    level_set_ = system_->addField(svmp::FE::systems::FieldSpec{
        .name = "phi_native_channel",
        .space = pressure_space,
        .components = 1,
    });

    channel_ns::IncompressibleNavierStokesVMSOptions options;
    options.velocity_field_name = "u_native_channel";
    options.pressure_field_name = "p_native_channel";
    options.density = 1.0;
    options.viscosity = viscosity;
    options.enable_convection = false;
    options.enable_vms = false;
    options.jit_policy.enable = false;
    options.velocity_dirichlet.push_back(
        channel_ns::IncompressibleNavierStokesVMSOptions::
            VelocityDirichletBC{
                .boundary_marker = kNativeChannelAnchorMarker,
                .value = {0.0, 0.0, 0.0},
            });
    options.velocity_dirichlet_weak.push_back(
        channel_ns::IncompressibleNavierStokesVMSOptions::
            VelocityDirichletBC{
                .boundary_marker = kNativeChannelSideWallMarker,
                .value = {0.0, 0.0, prescribed_side_velocity},
            });
    options.traction_neumann.push_back(
        channel_ns::IncompressibleNavierStokesVMSOptions::
            TractionNeumannBC{
                .boundary_marker = kNativeChannelInletMarker,
                .traction = {0.0, inlet_traction, 0.0},
            });
    options.pressure_outflow.push_back(
        channel_ns::IncompressibleNavierStokesVMSOptions::
            PressureOutflowBC{
                .boundary_marker = kNativeChannelOutletMarker,
                .pressure = outlet_pressure,
                .backflow_beta = 0.0,
            });
    options.free_surface.push_back(
        channel_ns::IncompressibleNavierStokesVMSOptions::
            FreeSurfaceBoundary{
                .implementation =
                    channel_ns::FreeSurfaceImplementation::UnfittedLevelSet,
                .interface_marker = kNativeChannelInterfaceMarker,
                .level_set_field_name = "phi_native_channel",
                .generated_interface_domain_id =
                    "native_manufactured_channel",
                .generated_interface_geometry =
                    channel_ns::FreeSurfaceGeneratedInterfaceGeometry::LinearCorner,
                .level_set_isovalue = 0.0,
                .active_domain =
                    active_side_ == ActiveSide::Negative
                        ? channel_ns::FreeSurfaceActiveDomain::LevelSetNegative
                        : channel_ns::FreeSurfaceActiveDomain::LevelSetPositive,
                .external_pressure = 0.0,
                .surface_tension = 0.0,
                .cut_cell_stabilization = {
                    .enabled = false,
                },
                .small_cut_aggregation = true,
            });
    options.nitsche_gamma = nitsche_gamma;
    options.nitsche_symmetric = true;
    options.nitsche_scale_with_p = false;

    channel_ns::IncompressibleNavierStokesVMSModule module(
        velocity_space, pressure_space, std::move(options));
    module.registerOn(*system_);
    system_->setup({});
    velocity_ = system_->findFieldByName("u_native_channel");
    pressure_ = system_->findFieldByName("p_native_channel");
    if (velocity_ == svmp::FE::INVALID_FIELD_ID ||
        pressure_ == svmp::FE::INVALID_FIELD_ID) {
      throw std::runtime_error(
          "native manufactured channel fluid fields are unavailable");
    }

    solution_.assign(
        static_cast<std::size_t>(system_->dofHandler().getNumDofs()),
        0.0);
    previous_ = solution_;
    probes_[0] = constantVelocityProbe({0.0, 1.0, 0.0});
    probes_[1] = constantVelocityProbe({1.0, 0.0, 0.0});
    probes_[2] = constantVelocityProbe({0.0, 0.0, 1.0});

    const char* active_side_token =
        active_side_ == ActiveSide::Negative
            ? "LevelSetNegative"
            : "LevelSetPositive";
    const std::string xml =
        std::string(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="native_channel_free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi_native_channel</Level_set_field_name>
      <Generated_interface_domain_id>native_manufactured_channel</Generated_interface_domain_id>
      <Interface_marker>27410</Interface_marker>
      <Generated_interface_geometry>LinearCorner</Generated_interface_geometry>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>)xml") +
        active_side_token +
        R"xml(</Active_domain>
      <Small_cut_aggregation>true</Small_cut_aggregation>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml";
    params_ = parseWorkflowParametersXml(xml.c_str());

    sim_.primary_mesh = mesh_;
    sim_.fe_system = std::move(system_);
  }

  [[nodiscard]] NativeManufacturedChannelSample sample(
      svmp::FE::Real wet_fraction)
  {
    if (!(wet_fraction >= 0.0) || !(wet_fraction <= 1.0) ||
        !std::isfinite(wet_fraction)) {
      throw std::invalid_argument(
          "native manufactured channel wet fraction is outside [0,1]");
    }
    const svmp::FE::Real exterior_offset =
        0.05 / static_cast<svmp::FE::Real>(upper_subdivisions_);
    const svmp::FE::Real interface_height =
        wet_fraction == 0.0
            ? -exterior_offset
            : wet_fraction == 1.0
                  ? kNativeChannelWindowHeight + exterior_offset
                  : wet_fraction;
    std::vector<svmp::FE::Real> level_set_vertex_values(
        mesh_->n_vertices(), 0.0);
    for (std::size_t vertex = 0; vertex < mesh_->n_vertices(); ++vertex) {
      const auto y = workflowVertexPoint(*mesh_, vertex)[1];
      level_set_vertex_values[vertex] =
          active_side_ == ActiveSide::Negative
              ? y - interface_height
              : interface_height - y;
    }
    const auto level_set_coefficients = projectWorkflowVertexValues(
        *sim_.fe_system,
        level_set_,
        level_set_vertex_values,
        1u,
        "native manufactured channel level set");
    writeWorkflowFieldSlice(
        *sim_.fe_system,
        level_set_,
        level_set_coefficients,
        solution_);
    previous_ = solution_;

    const auto refresh_report =
        refreshActiveCutIntegrationContextFromSolution(
            sim_,
            *params_,
            solution_,
            lifecycle_,
            "native-manufactured-channel-test");
    if (!refresh_report.refreshed ||
        refresh_report.value_revision == 0u) {
      throw std::runtime_error(
          "native manufactured channel refresh produced no revision");
    }
    const auto* context = sim_.fe_system->cutIntegrationContext();
    if (context == nullptr ||
        context->levelSetGeometrySnapshots().size() != 1u) {
      throw std::runtime_error(
          "native manufactured channel has no unique geometry snapshot");
    }
    const auto snapshot =
        context->levelSetGeometrySnapshots().front();
    if (!snapshot) {
      throw std::runtime_error(
          "native manufactured channel geometry snapshot is null");
    }
    if (snapshot->interfaceDomain()
            .request()
            .aligned_zero_interface_parent_side != active_side_) {
      throw std::runtime_error(
          "native manufactured channel aligned interface parent side is stale");
    }

    NativeManufacturedChannelSample result;
    result.target_wet_fraction = wet_fraction;
    constexpr std::array<int, 3> physical_markers{{
        kNativeChannelInletMarker,
        kNativeChannelOutletMarker,
        kNativeChannelSideWallMarker,
    }};
    for (std::size_t role = 0u; role < physical_markers.size(); ++role) {
      const svmp::FE::interfaces::GeneratedActiveBoundaryDomain*
          negative = nullptr;
      const svmp::FE::interfaces::GeneratedActiveBoundaryDomain*
          positive = nullptr;
      for (const auto& active : snapshot->activeBoundaryDomains()) {
        if (active.request().boundary_marker != physical_markers[role]) {
          continue;
        }
        if (active.request().side == ActiveSide::Negative) {
          negative = &active;
        } else if (active.request().side == ActiveSide::Positive) {
          positive = &active;
        }
      }
      if (negative == nullptr || positive == nullptr) {
        throw std::runtime_error(
            "native manufactured channel boundary partition is incomplete");
      }
      const auto& selected =
          active_side_ == ActiveSide::Negative ? *negative : *positive;
      const auto selected_rule_role =
          active_side_ == ActiveSide::Negative
              ? svmp::FE::interfaces::
                    LevelSetGeometryRuleRole::NegativeExteriorBoundary
              : svmp::FE::interfaces::
                    LevelSetGeometryRuleRole::PositiveExteriorBoundary;
      for (const auto& record : snapshot->rules()) {
        if (record.physical_boundary_marker != physical_markers[role] ||
            (record.role != svmp::FE::interfaces::
                                LevelSetGeometryRuleRole::
                                    NegativeExteriorBoundary &&
             record.role != svmp::FE::interfaces::
                                LevelSetGeometryRuleRole::
                                    PositiveExteriorBoundary)) {
          continue;
        }
        result.parent_measures[role] +=
            record.physical_rule.physical_measure;
        if (record.role == selected_rule_role) {
          result.active_measures[role] +=
              record.physical_rule.physical_measure;
        }
      }
      result.active_rule_counts[role] =
          selected.boundaryQuadratureRules().size();
      result.active_markers[role] = selected.marker();
      result.retained_active_rule_counts[role] =
          context->interfaceRulesForMarker(
              result.active_markers[role]).size();
    }

    const auto& definition =
        sim_.fe_system->operatorDefinition("equations");
    for (const auto& term : definition.boundary) {
      result.physical_role_boundary_term_count +=
          static_cast<std::size_t>(
              std::find(
                  physical_markers.begin(),
                  physical_markers.end(),
                  term.marker) != physical_markers.end());
    }
    for (const auto& term : definition.interface_faces) {
      for (std::size_t role = 0u; role < physical_markers.size(); ++role) {
        result.generated_route_term_counts[role] +=
            static_cast<std::size_t>(
                term.marker == result.active_markers[role]);
      }
    }

    const auto trace_records =
        sim_.fe_system->generatedBoundaryNitscheTraceCertificates();
    const auto production_trace_count =
        static_cast<std::size_t>(std::count_if(
            trace_records.begin(),
            trace_records.end(),
            [](const auto& record) {
              return record.policy.op == "equations";
            }));
    result.trace_certificate_count = production_trace_count;
    if (production_trace_count != 1u) {
      throw std::runtime_error(
          "native manufactured channel requires one production trace certificate");
    }
    const auto production_trace = std::find_if(
        trace_records.begin(),
        trace_records.end(),
        [](const auto& record) {
          return record.policy.op == "equations";
        });
    const auto& trace = *production_trace;
    result.trace_patch_count =
        trace.certificate.certified_patch_count;
    result.trace_localized_support_patch_count =
        trace.certificate.localized_support_patch_count;
    for (const auto& patch : trace.certificate.patches) {
      result.trace_localized_root_patch_count +=
          static_cast<std::size_t>(
              patch.localized_support_patch &&
              patch.support_cell_gids.size() > 1u);
      result.trace_maximum_factorized_input_dimension =
          std::max(
              result.trace_maximum_factorized_input_dimension,
              patch.generalized_bound.exact_dyadic
                  .factorized_input_dimension);
    }
    result.trace_boundary_rule_count =
        trace.certificate.generated_boundary_rule_count;
    result.trace_certificate_digest =
        trace.certificate.canonical_certificate_digest;
    result.trace_global_conservative_upper_bound =
        trace.certificate.global_conservative_upper_bound;
    result.trace_maximum_patch_conservative_upper_bound =
        trace.certificate.maximum_patch_conservative_upper_bound;
    result.trace_to_penalty_ratio =
        trace.trace_to_penalty_ratio;
    result.trace_grouped_symmetric_ratio =
        trace.grouped_symmetric_trace_to_penalty_ratio;
    result.trace_symmetric_energy_floor =
        trace.symmetric_energy_ratio_lower_bound.value_or(0.0);
    result.trace_maximum_support_overlap =
        trace.certificate.maximum_support_overlap;
    result.trace_revision_match =
        trace.policy.physical_boundary_marker ==
            kNativeChannelSideWallMarker &&
        trace.policy.generated_active_boundary_marker ==
            result.active_markers[2] &&
        trace.certificate.cut_context_content_revision ==
            context->contentRevision() &&
        trace.certificate.level_set_snapshot_revision ==
            snapshot->revision().snapshot_revision_key &&
        trace.certificate.source_value_revision ==
            refresh_report.value_revision &&
        trace.aggregation_report != nullptr;
    result.trace_factorized_proof_valid =
        trace.certificate.patches.size() ==
            trace.certificate.certified_patch_count &&
        result.trace_localized_support_patch_count ==
            static_cast<std::size_t>(std::count_if(
                trace.certificate.patches.begin(),
                trace.certificate.patches.end(),
                [](const auto& patch) {
                  return patch.localized_support_patch;
                })) &&
        std::all_of(
            trace.certificate.patches.begin(),
            trace.certificate.patches.end(),
            [](const auto& patch) {
              const auto& exact = patch.generalized_bound.exact_dyadic;
              return exact.applied &&
                     exact.denominator_positive_definite_proven &&
                     exact.numerator_positive_semidefinite_proven &&
                     exact.upper_inequality_proven &&
                     exact.proof_input ==
                         svmp::FE::math::DenseExactDyadicProofInput::
                             FactorizedBinary64PositiveForm &&
                     exact.exact_factorized_materialization_proven &&
                     exact.exact_sparse_map_applied &&
                     exact.factorized_input_digest != 0u &&
                     exact.exact_common_kernel_proven;
            });

    const auto dof_count = sim_.fe_system->dofHandler().getNumDofs();
    svmp::FE::assembly::DenseVectorView residual(dof_count);
    residual.zero();
    svmp::FE::systems::SystemStateView state;
    state.dt = 1.0;
    state.u = solution_;
    state.u_prev = previous_;
    const svmp::FE::systems::BackwardDifferenceIntegrator integrator;
    const auto time_context = integrator.buildContext(1, state);
    state.time_integration = &time_context;
    svmp::FE::systems::AssemblyRequest request;
    request.op = "equations";
    request.want_matrix = false;
    request.want_vector = true;
    const auto assembly =
        sim_.fe_system->assemble(request, state, nullptr, &residual);
    if (!assembly.success) {
      throw std::runtime_error(
          "native manufactured channel assembly failed: " +
          assembly.error_message);
    }
    for (std::size_t role = 0u; role < probes_.size(); ++role) {
      if (probes_[role].size() !=
          static_cast<std::size_t>(dof_count)) {
        throw std::runtime_error(
            "native manufactured channel probe size is stale");
      }
      for (svmp::FE::GlobalIndex row = 0; row < dof_count; ++row) {
        result.operator_work[role] +=
            residual[row] *
            probes_[role][static_cast<std::size_t>(row)];
      }
    }
    return result;
  }

  [[nodiscard]] static constexpr svmp::FE::Real
  expectedFullForceWork() noexcept
  {
    return -inlet_traction * kNativeChannelWindowHeight *
           kNativeChannelDepth;
  }

  [[nodiscard]] static constexpr svmp::FE::Real
  expectedFullFluxWork() noexcept
  {
    return outlet_pressure * kNativeChannelWindowHeight *
           kNativeChannelDepth;
  }

  [[nodiscard]] static constexpr svmp::FE::Real
  expectedFullPenaltyWork() noexcept
  {
    return -nitsche_gamma * viscosity / side_facet_normal_scale *
           prescribed_side_velocity * kNativeChannelLength *
           kNativeChannelWindowHeight;
  }

private:
  [[nodiscard]] std::vector<svmp::FE::Real> constantVelocityProbe(
      const std::array<svmp::FE::Real, 3>& value) const
  {
    std::vector<svmp::FE::Real> vertex_values(
        3u * mesh_->n_vertices(), 0.0);
    for (std::size_t vertex = 0; vertex < mesh_->n_vertices(); ++vertex) {
      for (std::size_t component = 0u; component < value.size(); ++component) {
        vertex_values[3u * vertex + component] = value[component];
      }
    }
    const auto coefficients = projectWorkflowVertexValues(
        *system_,
        velocity_,
        vertex_values,
        3u,
        "native manufactured channel velocity probe");
    std::vector<svmp::FE::Real> probe(
        static_cast<std::size_t>(system_->dofHandler().getNumDofs()),
        0.0);
    writeWorkflowFieldSlice(*system_, velocity_, coefficients, probe);
    return probe;
  }

  ActiveSide active_side_{ActiveSide::Negative};
  int upper_subdivisions_{2};
  std::shared_ptr<svmp::Mesh> mesh_{};
  std::unique_ptr<svmp::FE::systems::FESystem> system_{};
  svmp::FE::FieldId level_set_{svmp::FE::INVALID_FIELD_ID};
  svmp::FE::FieldId velocity_{svmp::FE::INVALID_FIELD_ID};
  svmp::FE::FieldId pressure_{svmp::FE::INVALID_FIELD_ID};
  std::vector<svmp::FE::Real> solution_{};
  std::vector<svmp::FE::Real> previous_{};
  std::array<std::vector<svmp::FE::Real>, 3> probes_{};
  application::core::SimulationComponents sim_{};
  std::unique_ptr<Parameters> params_{};
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle_{};
};

class WorkflowNoOpCellKernel final : public svmp::FE::assembly::AssemblyKernel {
public:
  [[nodiscard]] svmp::FE::assembly::RequiredData getRequiredData()
      const override
  {
    return svmp::FE::assembly::RequiredData::None;
  }

  void computeCell(const svmp::FE::assembly::AssemblyContext&,
                   svmp::FE::assembly::KernelOutput&) override
  {
  }

  [[nodiscard]] std::string name() const override
  {
    return "WorkflowNoOpCellKernel";
  }
};

class WorkflowScaledMassKernel final
    : public svmp::FE::assembly::AssemblyKernel {
public:
  WorkflowScaledMassKernel(svmp::FE::Real matrix_scale,
                           svmp::FE::Real vector_scale)
      : matrix_scale_(matrix_scale),
        vector_scale_(vector_scale)
  {
  }

  [[nodiscard]] svmp::FE::assembly::RequiredData getRequiredData()
      const override
  {
    using svmp::FE::assembly::RequiredData;
    return RequiredData::BasisValues |
           RequiredData::IntegrationWeights;
  }

  [[nodiscard]] bool hasStateIndependentMatrix()
      const noexcept override
  {
    return true;
  }

  void computeCell(
      const svmp::FE::assembly::AssemblyContext& context,
      svmp::FE::assembly::KernelOutput& output) override
  {
    const auto test_dofs = context.numTestDofs();
    const auto trial_dofs = context.numTrialDofs();
    bool want_matrix =
        output.has_matrix || !output.local_matrix.empty();
    bool want_vector =
        output.has_vector || !output.local_vector.empty();
    if (!want_matrix && !want_vector) {
      want_matrix = true;
      want_vector = true;
    }
    output.reserve(
        test_dofs,
        trial_dofs,
        want_matrix,
        want_vector);

    for (svmp::FE::LocalIndex q = 0;
         q < context.numQuadraturePoints();
         ++q) {
      const auto weight = context.integrationWeight(q);
      for (svmp::FE::LocalIndex i = 0; i < test_dofs; ++i) {
        const auto test_value = context.basisValue(i, q);
        if (want_vector) {
          output.vectorEntry(i) +=
              vector_scale_ * weight * test_value;
        }
        if (!want_matrix) {
          continue;
        }
        for (svmp::FE::LocalIndex j = 0;
             j < trial_dofs;
             ++j) {
          output.matrixEntry(i, j) +=
              matrix_scale_ * weight * test_value *
              context.trialBasisValue(j, q);
        }
      }
    }
  }

  [[nodiscard]] std::string name() const override
  {
    return "WorkflowScaledMassKernel";
  }

private:
  svmp::FE::Real matrix_scale_{0.0};
  svmp::FE::Real vector_scale_{0.0};
};

void installWorkflowExactConstantPressureCertificate(
    svmp::FE::systems::FESystem& system,
    svmp::FE::FieldId velocity,
    svmp::FE::FieldId pressure)
{
  constexpr std::array<const char*, 6> diagnostic_operators{
      "equations_diagnostic_ns_free_surface_pressure_virtual_work",
      "equations_diagnostic_ns_free_surface_surface_energy_virtual_work",
      "equations_diagnostic_ns_free_surface_gravitational_potential_virtual_work",
      "equations_diagnostic_ns_free_surface_physical_potential_virtual_work",
      "equations_diagnostic_ns_free_surface_pressure_representability_load_virtual_work",
      "equations_diagnostic_ns_free_surface_conservative_balance",
  };
  constexpr std::array<svmp::FE::Real, 6> vector_scales{
      -2.0, 2.0, 0.0, 2.0, 2.0, 0.0};
  for (std::size_t i = 0u;
       i < diagnostic_operators.size();
       ++i) {
    system.addOperator(diagnostic_operators[i]);
    system.addCellKernel(
        diagnostic_operators[i],
        velocity,
        velocity,
        std::make_shared<WorkflowScaledMassKernel>(
            /*matrix_scale=*/0.0,
            vector_scales[i]));
  }

  constexpr const char* pair_operator =
      "equations_diagnostic_ns_free_surface_pressure_representability_pair";
  system.addOperator(pair_operator);
  // Declared as a formulation declares the certificate's operators.
  constexpr const char* set = "workflow_constraint_range";
  auto& registry = svmp::FE::systems::diagnosticRegistry(system);
  registry.declareSet(set, {});
  const auto handle = [&](const char* tag) { return registry.handle(set, tag); };
  registry.declare(
      set,
      svmp::FE::analysis::ConstraintRangeDeclaration{
          .primary_field = velocity,
          .constraint_field = pressure,
          .constraint_work = handle(diagnostic_operators[0]),
          .potential_work_parts = {handle(diagnostic_operators[1]),
                                   handle(diagnostic_operators[2])},
          .potential_work = handle(diagnostic_operators[3]),
          .load = handle(diagnostic_operators[4]),
          .balance = handle(diagnostic_operators[5]),
          .pair = handle(pair_operator)});
  system.addCellKernel(
      pair_operator,
      velocity,
      pressure,
      std::make_shared<WorkflowScaledMassKernel>(
          /*matrix_scale=*/1.0,
          /*vector_scale=*/0.0));
  system.addCellKernel(
      pair_operator,
      pressure,
      velocity,
      std::make_shared<WorkflowScaledMassKernel>(
          /*matrix_scale=*/1.0,
          /*vector_scale=*/0.0));
}

class WorkflowEffectiveConfigurationModule final
    : public svmp::Physics::PhysicsModule {
public:
  WorkflowEffectiveConfigurationModule(std::string component,
                                       std::string json)
      : artifact_{.component = std::move(component),
                  .json = std::move(json)}
  {
  }

  void registerOn(svmp::FE::systems::FESystem&) const override {}

  [[nodiscard]] std::optional<svmp::Physics::EffectiveConfigurationArtifact>
  effectiveConfigurationArtifact() const override
  {
    return artifact_;
  }

private:
  svmp::Physics::EffectiveConfigurationArtifact artifact_{};
};

} // namespace

TEST(ApplicationDriverLevelSetWorkflows,
     WritesOneDeterministicallyOrderedEffectiveConfigurationArtifact)
{
  const WorkflowUnsetEnvironmentNames unset_environment_names;
  const auto unique = std::chrono::steady_clock::now()
                          .time_since_epoch()
                          .count();
  const auto output_directory =
      std::filesystem::temp_directory_path() /
      ("svmp-effective-configuration-" + std::to_string(unique));
  std::filesystem::create_directories(output_directory);

  Parameters params;
  params.general_simulation_parameters.save_results_in_folder.set(
      output_directory.string());
  application::core::SimulationComponents sim;
  sim.physics_modules.push_back(
      std::make_unique<WorkflowEffectiveConfigurationModule>(
          "z_component",
          R"({"artifact_schema_version":1,"component":"z_component"})"));
  sim.physics_modules.push_back(
      std::make_unique<WorkflowEffectiveConfigurationModule>(
          "a_component",
          R"({"artifact_schema_version":1,"component":"a_component"})"));

  writeEffectiveConfigurationArtifact(
      sim, params, svmp::MeshComm::world());

  const auto artifact_path =
      output_directory / "effective_configuration.json";
  std::ifstream input(artifact_path);
  ASSERT_TRUE(input.is_open());
  const std::string contents{
      std::istreambuf_iterator<char>{input},
      std::istreambuf_iterator<char>{}};
  EXPECT_EQ(
      contents,
      "{\"artifact_schema_version\":1,\"modules\":["
      "{\"artifact_schema_version\":1,\"component\":\"a_component\"},"
      "{\"artifact_schema_version\":1,\"component\":\"z_component\"}]}\n");
  EXPECT_FALSE(std::filesystem::exists(
      output_directory / "effective_configuration.json.tmp"));

  std::error_code cleanup_error;
  std::filesystem::remove_all(output_directory, cleanup_error);
  EXPECT_FALSE(cleanup_error);
}

TEST(ApplicationDriverLevelSetWorkflows,
     EffectiveConfigurationRecordsSetEnvironmentNamesOtherThanDiagnostics)
{
  const WorkflowUnsetEnvironmentNames unset_environment_names;
  const WorkflowScopedEnvVar restart("SVMP_FSILS_GMRES_SD", std::string("40"));
  const WorkflowScopedEnvVar trace("SVMP_FSILS_TRACE", std::string("1"));
  const auto unique = std::chrono::steady_clock::now()
                          .time_since_epoch()
                          .count();
  const auto output_directory =
      std::filesystem::temp_directory_path() /
      ("svmp-effective-configuration-environment-" + std::to_string(unique));
  std::filesystem::create_directories(output_directory);

  Parameters params;
  params.general_simulation_parameters.save_results_in_folder.set(
      output_directory.string());
  application::core::SimulationComponents sim;
  sim.physics_modules.push_back(
      std::make_unique<WorkflowEffectiveConfigurationModule>(
          "a_component",
          R"({"artifact_schema_version":1,"component":"a_component"})"));

  writeEffectiveConfigurationArtifact(
      sim, params, svmp::MeshComm::world());

  std::ifstream input(output_directory / "effective_configuration.json");
  ASSERT_TRUE(input.is_open());
  const std::string contents{
      std::istreambuf_iterator<char>{input},
      std::istreambuf_iterator<char>{}};
  EXPECT_EQ(
      contents,
      "{\"artifact_schema_version\":1,\"modules\":["
      "{\"artifact_schema_version\":1,\"component\":\"a_component\"}],"
      "\"environment_names\":{\"reference_run\":false,\"set\":["
      "{\"name\":\"SVMP_FSILS_GMRES_SD\",\"value\":\"40\","
      "\"kind\":\"numerical_override\",\"value_type\":\"integer\","
      "\"owner\":\"FE/Backends/FSILS\",\"marks_non_reference\":true}]}}\n");

  std::error_code cleanup_error;
  std::filesystem::remove_all(output_directory, cleanup_error);
  EXPECT_FALSE(cleanup_error);
}

TEST(ApplicationDriverLevelSetWorkflows,
     MonolithicNewtonControlsHonorEveryCoupledEquation)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Coupled>true</Coupled>
    <Min_iterations>2</Min_iterations>
    <Max_iterations>4</Max_iterations>
    <Tolerance>1.0e-4</Tolerance>
  </Add_equation>
  <Add_equation type="fluid">
    <Coupled>true</Coupled>
    <Min_iterations>1</Min_iterations>
    <Max_iterations>12</Max_iterations>
    <Tolerance>2.0e-2</Tolerance>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  svmp::FE::timestepping::NewtonOptions options{};
  applyMonolithicEquationNewtonControls(*params, options);

  EXPECT_EQ(options.min_iterations, 2);
  EXPECT_EQ(options.max_iterations, 12);
  EXPECT_DOUBLE_EQ(options.rel_tolerance, 2.0e-2);
  EXPECT_DOUBLE_EQ(options.abs_tolerance, 1.0e-10);
}

TEST(ApplicationDriverLevelSetWorkflows,
     GeneralizedAlphaContactStageProvenanceIsAuthenticAndAttemptBound)
{
  std::unique_ptr<svmp::FE::backends::BackendFactory> factory;
  try {
    factory = svmp::FE::backends::BackendFactory::create(
        svmp::FE::backends::BackendKind::FSILS);
  } catch (const std::exception&) {
    GTEST_SKIP() << "Requires an available FE vector backend.";
  }
  auto history = svmp::FE::timestepping::TimeHistory::allocate(
      *factory,
      /*size=*/4,
      /*history_depth=*/2,
      /*allocate_second_order_state=*/true);
  history.setTime(0.3);
  history.setDt(0.1);
  history.setPrevDt(0.1);
  history.setStepIndex(3);

  constexpr double rho_inf = 0.2;
  const auto parameters =
      svmp::FE::timestepping::utils::
          generalizedAlphaFirstOrderFromRhoInf(rho_inf);
  ASSERT_GT(parameters.alpha_m, 1.0);
  namespace ts = svmp::FE::timestepping;
  // The level the generalized-alpha integrator issues for attempt 2 of step 4
  // with parameters p, as a candidate-stage observation.
  const auto observe = [&](const ts::utils::GeneralizedAlphaFirstOrderParams& p) {
    return ts::test::issuedObservation(
        ts::test::issuedParameterLevel(
            p, {.step = 4u, .attempt = 2u, .start = 0.3, .end = 0.4, .dt = 0.1},
            0.3 + parameters.alpha_f * 0.1, 0.3 + parameters.alpha_m * 0.1),
        {}, &history.u(), &history.uDot());
  };
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  // The contact-stage participant's capture path: FE's attempt-stage
  // participant with the contact stage's texts on a one-field system of four
  // DOFs.
  const auto capture_of = [](const ts::CandidateStageObservation& issued) {
    auto run = ts::test::attemptStageRun(
        svmp::Physics::formulations::navier_stokes::free_surface::contactAttemptStageTexts, svmp::Physics::formulations::navier_stokes::free_surface::contactStageSliceTexts);
    return ts::test::attemptStageSnapshotOf(run, issued);
  };
  const auto resolve =
      [&](ts::SchemeKind scheme, int expected_attempt_index,
          const std::optional<ts::CandidateStageObservation>& issued) {
        auto run = ts::test::attemptStageRun(
            svmp::Physics::formulations::navier_stokes::free_surface::contactAttemptStageTexts,
            svmp::Physics::formulations::navier_stokes::free_surface::contactStageSliceTexts);
        if (issued.has_value()) {
          (void)ts::test::attemptStageSnapshotOf(run, *issued);
        }
        const auto run_row = ts::test::issuedRow(scheme);
        return run.participant->attemptTimeLevel(
            run_row.capabilities, run_row.record_name, 1, history,
            expected_attempt_index);
      };
  const auto observation = observe(parameters);
  const auto captured = capture_of(observation);
  const auto& captured_parameters = captured.time_level.integrator_parameters;
  ASSERT_EQ(captured_parameters.size(), 4u);
  EXPECT_EQ(captured.time_level.prospective_attempt, 2u);
  EXPECT_DOUBLE_EQ(captured_parameters[0].second, parameters.alpha_m);
  EXPECT_DOUBLE_EQ(captured_parameters[1].second, parameters.alpha_f);
  EXPECT_DOUBLE_EQ(captured_parameters[2].second, parameters.gamma);
  EXPECT_DOUBLE_EQ(captured_parameters[3].second, 0.1);

  const auto resolved = resolve(ts::SchemeKind::GeneralizedAlpha,
                                /*expected_attempt_index=*/2, observation);
  EXPECT_DOUBLE_EQ(resolved.state_time, observation.time_level.state_time);
  EXPECT_DOUBLE_EQ(resolved.stage_fraction, parameters.alpha_f);
  ASSERT_FALSE(resolved.integrator_parameters.empty());
  EXPECT_EQ(resolved.integrator_parameters, captured_parameters);
  EXPECT_THROW(
      (void)resolve(ts::SchemeKind::GeneralizedAlpha,
                    /*expected_attempt_index=*/3, observation),
      std::logic_error);

  auto invalid_parameters = parameters;
  invalid_parameters.gamma += 0.125;
  EXPECT_THROW(
      (void)capture_of(observe(invalid_parameters)),
      std::invalid_argument);
  // alpha_m = 0.75, alpha_f = 0.75, gamma = 0.5 at dt = 0.1.
  EXPECT_FALSE(ts::generalizedAlphaFirstOrderFamilyContains(
      0.75, 0.75, 0.5, 0.1));
  for (const double supported_rho : {0.0, 0.2, 1.0}) {
    const auto supported =
        svmp::FE::timestepping::utils::
            generalizedAlphaFirstOrderFromRhoInf(supported_rho);
    EXPECT_TRUE(ts::generalizedAlphaFirstOrderFamilyContains(
        supported.alpha_m, supported.alpha_f, supported.gamma, 0.1));
  }

  for (const auto endpoint_scheme : {
           svmp::FE::timestepping::SchemeKind::BackwardEuler,
           svmp::FE::timestepping::SchemeKind::BDF2,
           svmp::FE::timestepping::SchemeKind::VSVO_BDF}) {
    const auto endpoint = resolve(endpoint_scheme,
                                  /*expected_attempt_index=*/2,
                                  std::nullopt);
    EXPECT_DOUBLE_EQ(endpoint.state_time, 0.4);
    EXPECT_DOUBLE_EQ(endpoint.stage_fraction, 1.0);
    EXPECT_TRUE(endpoint.integrator_parameters.empty());
  }
}

TEST(ApplicationDriverLevelSetWorkflows,
     GeneralizedAlphaContactStageMeshProvenanceSeparatesGeneratedState)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int contact_wall_marker = 1701;
  constexpr int unrelated_marker = 2718;
  auto mesh = makeWorkflowTriangleMesh();
  ASSERT_GE(mesh->local_mesh().boundary_faces().size(), 2u);
  const auto contact_face =
      mesh->local_mesh().boundary_faces().front();
  const auto unrelated_face =
      mesh->local_mesh().boundary_faces()[1u];
  mesh->local_mesh().set_boundary_label(
      contact_face, contact_wall_marker);
  svmp::FE::systems::FESystem system(mesh);
  const auto& live_mesh = system.meshAccess();
  const svmp::FE::timestepping::CandidateStageMeshRevision captured{
      .geometry_revision = live_mesh.geometryRevision(),
      .topology_revision = live_mesh.topologyRevision(),
      .ownership_revision = live_mesh.ownershipRevision(),
      .numbering_revision = live_mesh.numberingRevision(),
      .field_layout_revision = live_mesh.fieldLayoutRevision(),
      .label_revision = live_mesh.labelRevision(),
      .active_configuration_epoch = live_mesh.activeConfigurationEpoch(),
      .coordinate_configuration_key =
          live_mesh.coordinateConfigurationKey(),
  };
  // A contact-stage wall without a Young angle.
  auto declaration =
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(
          -1, svmp::FE::INVALID_FIELD_ID, "", "")
          .velocityField(svmp::FE::INVALID_FIELD_ID)
          .contactWall(contact_wall_marker, svmp::FE::Real{1.0},
                       svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceContactLaw::DynamicRenE,
                       svmp::FE::Real{1.0}, svmp::FE::Real{1.0},
                       svmp::FE::Real{1.0})
          .build();
  declaration.boundaries.front().coefficients
      [svmp::Physics::formulations::navier_stokes::post::FreeSurfaceBoundaryCoefficient::equilibrium_contact_angle_radians] =
          std::nullopt;
  const std::vector<
      svmp::FE::level_set::FunctionalGroupDeclaration>
      declarations{declaration};
  const svmp::FE::timestepping::AttemptStageSnapshot observation{
      .stamp = captured,
      .boundary_fingerprint =
          svmp::FE::level_set::interfaceStageBoundaryFingerprint(live_mesh, declarations, svmp::Physics::formulations::navier_stokes::free_surface::freeSurfaceFunctionalGroupTexts().stage_capture, {}),
  };
  // The base-mesh match and the provenance check of the attempt-stage
  // participant with the live wall fingerprint of the declarations.
  const auto base_matches = [&] {
    return svmp::FE::systems::record_support::operatorStageBaseGeometryMatches(
        captured, live_mesh);
  };
  const auto provenance_matches = [&] {
    return svmp::FE::timestepping::attemptStageProvenanceMatches(
        observation, live_mesh, [&] {
          return svmp::FE::level_set::interfaceStageBoundaryFingerprint(live_mesh, declarations, svmp::Physics::formulations::navier_stokes::free_surface::freeSurfaceFunctionalGroupTexts().stage_capture, {});
        });
  };
  EXPECT_TRUE(base_matches());
  EXPECT_TRUE(provenance_matches());

  // Endpoint cut-domain publication owns generated mesh fields and labels.
  // Those epochs may advance between exact stage capture and reconstruction;
  // retained FE slices validate their own layout separately.
  const auto field_layout_revision = live_mesh.fieldLayoutRevision();
  (void)svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "dynamic_contact_generated_state_probe",
      svmp::FieldScalarType::Float64,
      1);
  EXPECT_GT(live_mesh.fieldLayoutRevision(), field_layout_revision);
  EXPECT_TRUE(base_matches());
  EXPECT_TRUE(provenance_matches());

  const auto label_revision = live_mesh.labelRevision();
  mesh->local_mesh().set_boundary_label(
      unrelated_face, unrelated_marker);
  EXPECT_GT(live_mesh.labelRevision(), label_revision);
  EXPECT_TRUE(base_matches());
  EXPECT_TRUE(provenance_matches());

  // A global label epoch is too coarse to distinguish generated-domain
  // publication from a physical contact-wall change. The targeted boundary
  // fingerprint keeps the latter fail-closed.
  mesh->local_mesh().set_boundary_label(
      contact_face, unrelated_marker);
  EXPECT_TRUE(base_matches());
  EXPECT_FALSE(provenance_matches());
  mesh->local_mesh().set_boundary_label(
      contact_face, contact_wall_marker);
  EXPECT_TRUE(provenance_matches());

  // This system is bound to reference coordinates. A mutation confined to
  // the unused current frame must not invalidate its stage provenance.
  mesh->local_mesh().mark_current_geometry_changed();
  EXPECT_TRUE(base_matches());
  EXPECT_TRUE(provenance_matches());

  // Mutating the coordinate frame selected by MeshAccess must invalidate the
  // captured stage immediately.
  mesh->local_mesh().mark_reference_geometry_changed();
  EXPECT_FALSE(base_matches());
  EXPECT_FALSE(provenance_matches());
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     ActiveCutTopologyFingerprintUsesOnlySemanticGlobalRuleIdentity)
{
  ActiveCutVolumeRequest request;
  request.level_set_field_name = "phi";
  request.domain_id = "semantic-topology-a";
  request.requested_interface_marker = 713;
  request.active_side = LevelSetActiveSide::Negative;

  svmp::FE::interfaces::LevelSetGeometryRevision revision;
  revision.source_id = "field:phi";
  revision.domain_id = request.domain_id;
  revision.interface_marker = request.requested_interface_marker;
  revision.isovalue = request.isovalue;
  revision.source_layout_revision = 3u;
  revision.source_value_revision = 5u;
  revision.mesh_geometry_revision = 7u;
  revision.mesh_topology_revision = 11u;
  revision.ownership_revision = 13u;
  revision.numbering_revision = 17u;
  revision.snapshot_revision_key = 19u;
  const auto request_identity =
      activeCutTopologyRequestIdentity(request, revision);

  auto changed_epochs = revision;
  changed_epochs.source_layout_revision += 101u;
  changed_epochs.source_value_revision += 103u;
  changed_epochs.mesh_geometry_revision += 107u;
  changed_epochs.mesh_topology_revision += 109u;
  changed_epochs.ownership_revision += 113u;
  changed_epochs.numbering_revision += 127u;
  changed_epochs.snapshot_revision_key += 131u;
  EXPECT_EQ(
      activeCutTopologyRequestIdentity(request, changed_epochs),
      request_identity);

  auto other_request = request;
  other_request.domain_id = "semantic-topology-b";
  auto other_revision = revision;
  other_revision.domain_id = other_request.domain_id;
  const auto other_request_identity =
      activeCutTopologyRequestIdentity(other_request, other_revision);
  EXPECT_NE(other_request_identity, request_identity);
  auto positive_request = request;
  positive_request.active_side = LevelSetActiveSide::Positive;
  EXPECT_NE(
      activeCutTopologyRequestIdentity(positive_request, revision),
      request_identity);

  svmp::FE::interfaces::LevelSetGeometryRuleRecord rule;
  rule.role = svmp::FE::interfaces::LevelSetGeometryRuleRole::Interface;
  rule.retention =
      svmp::FE::interfaces::LevelSetGeometryRetention::Retained;
  rule.physical_boundary_marker = -1;
  rule.locally_owned = true;
  rule.topology_id = "cell-101-segment-0";
  rule.source_topology_key = 29u;
  rule.component_id = 31;
  rule.source_fragment_stable_ids = {37u, 41u};
  rule.reference_rule.kind =
      svmp::FE::geometry::CutQuadratureKind::Interface;
  rule.reference_rule.side =
      svmp::FE::geometry::CutIntegrationSide::Interface;
  rule.reference_rule.geometric_dimension = 1;
  rule.reference_rule.full_cell_equivalent = false;
  rule.reference_rule.measure = 2.0;
  rule.reference_rule.provenance.parent_entity = 2;
  rule.reference_rule.provenance.parent_boundary_entity = -1;
  rule.reference_rule.provenance.parent_entity_global_id = 101;
  rule.reference_rule.provenance.parent_boundary_entity_global_id =
      svmp::FE::INVALID_GLOBAL_INDEX;
  rule.reference_rule.provenance.owner_rank = 0;
  rule.reference_rule.provenance.marker = 713;
  rule.reference_rule.provenance.cut_topology_id = rule.topology_id;
  rule.reference_rule.provenance.cut_topology_revision = 43u;
  rule.reference_rule.provenance.source_value_revision = 47u;
  rule.reference_rule.provenance.source_stable_id = 53u;
  rule.reference_rule.provenance.level_set_snapshot_revision_key = 59u;
  rule.physical_rule.cut_topology_revision = 61u;
  rule.physical_rule.source_value_revision = 67u;
  rule.physical_rule.level_set_snapshot_revision_key = 71u;
  rule.physical_rule.physical_measure = 3.0;

  const auto rule_fingerprint =
      freeSurfaceRuleSemanticTopologyFingerprint(
          rule, request_identity);
  auto changed_content = rule;
  changed_content.component_id += 1;
  std::reverse(
      changed_content.source_fragment_stable_ids.begin(),
      changed_content.source_fragment_stable_ids.end());
  changed_content.reference_rule.provenance.parent_entity = 99;
  changed_content.reference_rule.provenance.owner_rank = 7;
  changed_content.reference_rule.provenance.cut_topology_revision += 1u;
  changed_content.reference_rule.provenance.source_value_revision += 1u;
  changed_content.reference_rule.provenance.source_stable_id += 1u;
  changed_content.reference_rule.provenance
      .level_set_snapshot_revision_key += 1u;
  changed_content.reference_rule.measure += 1.0;
  changed_content.physical_rule.cut_topology_revision += 1u;
  changed_content.physical_rule.source_value_revision += 1u;
  changed_content.physical_rule.level_set_snapshot_revision_key += 1u;
  changed_content.physical_rule.physical_measure += 1.0;
  EXPECT_EQ(
      freeSurfaceRuleSemanticTopologyFingerprint(
          changed_content, request_identity),
      rule_fingerprint);

  auto changed_parent = rule;
  changed_parent.reference_rule.provenance.parent_entity_global_id = 102;
  EXPECT_NE(
      freeSurfaceRuleSemanticTopologyFingerprint(
          changed_parent, request_identity),
      rule_fingerprint);
  auto changed_boundary_parent = rule;
  changed_boundary_parent.reference_rule.provenance
      .parent_boundary_entity_global_id = 211;
  EXPECT_NE(
      freeSurfaceRuleSemanticTopologyFingerprint(
          changed_boundary_parent, request_identity),
      rule_fingerprint);
  auto changed_retention = rule;
  changed_retention.retention =
      svmp::FE::interfaces::LevelSetGeometryRetention::PrunedSmallVolume;
  EXPECT_NE(
      freeSurfaceRuleSemanticTopologyFingerprint(
          changed_retention, request_identity),
      rule_fingerprint);
  auto changed_topology = rule;
  changed_topology.topology_id = "cell-101-segment-1";
  changed_topology.reference_rule.provenance.cut_topology_id =
      changed_topology.topology_id;
  const auto changed_topology_fingerprint =
      freeSurfaceRuleSemanticTopologyFingerprint(
          changed_topology, request_identity);
  EXPECT_EQ(changed_topology_fingerprint, rule_fingerprint);

  auto changed_source_topology = rule;
  changed_source_topology.source_topology_key += 1u;
  EXPECT_NE(
      freeSurfaceRuleSemanticTopologyFingerprint(
          changed_source_topology, request_identity),
      rule_fingerprint);

  const std::array<std::uint64_t, 2> request_order_a{
      request_identity, other_request_identity};
  const std::array<std::uint64_t, 2> request_order_b{
      other_request_identity, request_identity};
  const auto other_rule_fingerprint =
      freeSurfaceRuleSemanticTopologyFingerprint(
          rule, other_request_identity);
  const std::array<std::uint64_t, 3> rule_order_a{
      rule_fingerprint,
      changed_topology_fingerprint,
      other_rule_fingerprint};
  const std::array<std::uint64_t, 3> rule_order_b{
      other_rule_fingerprint,
      rule_fingerprint,
      changed_topology_fingerprint};
  const auto comm = svmp::MeshComm::self();
  const auto fingerprint_a =
      collectivePartitionIndependentCutTopologyFingerprint(
          request_order_a, rule_order_a, comm);
  EXPECT_NE(fingerprint_a, 0u);
  EXPECT_EQ(
      collectivePartitionIndependentCutTopologyFingerprint(
          request_order_b, rule_order_b, comm),
      fingerprint_a);
  const std::array<std::uint64_t, 4> duplicated_rule{
      rule_fingerprint,
      changed_topology_fingerprint,
      other_rule_fingerprint,
      rule_fingerprint};
  EXPECT_NE(
      collectivePartitionIndependentCutTopologyFingerprint(
          request_order_a, duplicated_rule, comm),
      fingerprint_a);
}

TEST(ApplicationDriverLevelSetWorkflows,
     TransientCutTopologyFingerprintIsQualifiedForLinearCornerAndImplicitBackends)
{
  using Mode =
      svmp::FE::level_set::GeneratedInterfaceGeometryMode;
  ActiveCutVolumeRequest linear_request;
  linear_request.geometry_mode = Mode::LinearCorner;
  ActiveCutVolumeRequest high_order_request = linear_request;
  high_order_request.geometry_mode = Mode::HighOrderImplicit;
  // An implicit backend without fallback is qualified (cut-structure key);
  // the LinearCorner backend under HighOrderImplicit geometry is not.
  high_order_request.implicit_cut_backend =
      svmp::FE::level_set::ImplicitCutQuadratureBackend::SayeHyperrectangle;
  EXPECT_TRUE(transientCutTopologyFingerprintSupportsRequests(
      std::span<const ActiveCutVolumeRequest>{&high_order_request, 1u}));
  high_order_request.implicit_cut_backend =
      svmp::FE::level_set::ImplicitCutQuadratureBackend::LinearCorner;

  EXPECT_TRUE(transientCutTopologyFingerprintSupportsRequests(
      std::span<const ActiveCutVolumeRequest>{}));
  EXPECT_TRUE(transientCutTopologyFingerprintSupportsRequests(
      std::span<const ActiveCutVolumeRequest>{&linear_request, 1u}));
  const std::array<ActiveCutVolumeRequest, 2> mixed_requests{
      linear_request, high_order_request};
  EXPECT_FALSE(transientCutTopologyFingerprintSupportsRequests(
      mixed_requests));
}

TEST(ApplicationDriverLevelSetWorkflows,
     ActiveCutTopologyFingerprintFailsClosedOnIncompleteLocalPreparation)
{
  const std::array<ActiveCutTopologySnapshotBinding, 1> bindings{{}};
  EXPECT_THROW(
      activeCutContextTopologyFingerprint(
          bindings, svmp::MeshComm::self()),
      std::runtime_error);
}

TEST(ApplicationDriverLevelSetWorkflows,
     ProductionCutSourceTopologyDetectsReusedIdTransitions)
{
  svmp::FE::interfaces::CutInterfaceDomainRequest request;
  request.source =
      svmp::FE::interfaces::LevelSetInterfaceSource::fromEvaluator(
          "topology-source-test", 1u, 1u);
  request.interface_marker = 713;
  request.isovalue = 0.0;
  request.tolerance = 1.0e-12;
  request.quadrature_order = 1;

  const auto make_record =
      [&](svmp::FE::interfaces::CutInterfaceFragment fragment,
          svmp::FE::ElementType type) {
        fragment.parent_cell_global_id = 101;
        fragment.owner_rank = 0;
        svmp::FE::interfaces::LevelSetGeometryRuleRecord record;
        record.role =
            svmp::FE::interfaces::LevelSetGeometryRuleRole::Interface;
        record.retention =
            svmp::FE::interfaces::LevelSetGeometryRetention::Retained;
        record.locally_owned = true;
        record.topology_id = fragment.topology_id;
        record.source_topology_key =
            svmp::FE::interfaces::levelSetGeometrySourceTopologyKey(
                fragment, type, request.tolerance);
        record.reference_rule = fragment.toCutQuadratureRule(request);
        return record;
      };

  svmp::FE::interfaces::LevelSetCellCutInput quad_input;
  quad_input.parent_cell = 2;
  quad_input.element_type = svmp::FE::ElementType::Quad4;
  quad_input.node_coordinates = {
      {{-1.0, -1.0, 0.0}},
      {{1.0, -1.0, 0.0}},
      {{1.0, 1.0, 0.0}},
      {{-1.0, 1.0, 0.0}}};
  quad_input.level_set_values = {-1.0, 1.0, 1.0, -1.0};
  const auto vertical =
      svmp::FE::interfaces::cutLinearLevelSetCell2D(request, quad_input);
  // Move the interface while preserving the same canonical corner signs and
  // parent-edge incidences.  An epoch-free topology descriptor must not turn
  // this ordinary value/coordinate change into a topology event.
  quad_input.level_set_values = {-2.0, 0.5, 0.5, -2.0};
  const auto moved_vertical =
      svmp::FE::interfaces::cutLinearLevelSetCell2D(request, quad_input);
  quad_input.level_set_values = {-1.0, -1.0, 1.0, 1.0};
  const auto horizontal =
      svmp::FE::interfaces::cutLinearLevelSetCell2D(request, quad_input);
  quad_input.level_set_values = {0.0, 1.0, 1.0, -1.0};
  const auto vertex_touch =
      svmp::FE::interfaces::cutLinearLevelSetCell2D(request, quad_input);
  ASSERT_EQ(vertical.fragments.size(), 1u);
  ASSERT_EQ(moved_vertical.fragments.size(), 1u);
  ASSERT_EQ(horizontal.fragments.size(), 1u);
  ASSERT_EQ(vertex_touch.fragments.size(), 1u);
  EXPECT_EQ(vertical.fragments.front().topology_id,
            moved_vertical.fragments.front().topology_id);
  EXPECT_EQ(vertical.fragments.front().topology_id,
            horizontal.fragments.front().topology_id);
  EXPECT_EQ(vertical.fragments.front().topology_id,
            vertex_touch.fragments.front().topology_id);
  EXPECT_EQ(vertical.fragments.front().degeneracy,
            svmp::FE::interfaces::CutInterfaceDegeneracy::None);
  EXPECT_EQ(horizontal.fragments.front().degeneracy,
            svmp::FE::interfaces::CutInterfaceDegeneracy::None);
  EXPECT_EQ(vertex_touch.fragments.front().degeneracy,
            svmp::FE::interfaces::CutInterfaceDegeneracy::VertexTouch);

  const auto vertical_record = make_record(
      vertical.fragments.front(), svmp::FE::ElementType::Quad4);
  const auto moved_vertical_record = make_record(
      moved_vertical.fragments.front(), svmp::FE::ElementType::Quad4);
  const auto horizontal_record = make_record(
      horizontal.fragments.front(), svmp::FE::ElementType::Quad4);
  const auto vertex_touch_record = make_record(
      vertex_touch.fragments.front(), svmp::FE::ElementType::Quad4);
  constexpr std::uint64_t request_identity = 0x12345678u;
  const auto vertical_fingerprint =
      freeSurfaceRuleSemanticTopologyFingerprint(
          vertical_record, request_identity);
  EXPECT_EQ(moved_vertical_record.source_topology_key,
            vertical_record.source_topology_key);
  EXPECT_EQ(
      freeSurfaceRuleSemanticTopologyFingerprint(
          moved_vertical_record, request_identity),
      vertical_fingerprint);
  EXPECT_NE(
      freeSurfaceRuleSemanticTopologyFingerprint(
          horizontal_record, request_identity),
      vertical_fingerprint);
  EXPECT_NE(
      freeSurfaceRuleSemanticTopologyFingerprint(
          vertex_touch_record, request_identity),
      vertical_fingerprint);

  svmp::FE::interfaces::LevelSetCellCutInput tetra_input;
  tetra_input.parent_cell = 2;
  tetra_input.element_type = svmp::FE::ElementType::Tetra4;
  tetra_input.node_coordinates = {
      {{0.0, 0.0, 0.0}},
      {{1.0, 0.0, 0.0}},
      {{0.0, 1.0, 0.0}},
      {{0.0, 0.0, 1.0}}};
  tetra_input.level_set_values = {-1.0, 1.0, 1.0, 1.0};
  const auto triangle =
      svmp::FE::interfaces::cutLinearLevelSetCell3D(request, tetra_input);
  tetra_input.level_set_values = {-1.0, -1.0, 1.0, 1.0};
  const auto quadrilateral =
      svmp::FE::interfaces::cutLinearLevelSetCell3D(request, tetra_input);
  ASSERT_EQ(triangle.fragments.size(), 1u);
  ASSERT_EQ(quadrilateral.fragments.size(), 1u);
  EXPECT_EQ(triangle.fragments.front().topology_id,
            quadrilateral.fragments.front().topology_id);
  EXPECT_EQ(triangle.fragments.front().vertices.size(), 3u);
  EXPECT_EQ(quadrilateral.fragments.front().vertices.size(), 4u);
  const auto triangle_record = make_record(
      triangle.fragments.front(), svmp::FE::ElementType::Tetra4);
  const auto quadrilateral_record = make_record(
      quadrilateral.fragments.front(), svmp::FE::ElementType::Tetra4);
  EXPECT_NE(
      freeSurfaceRuleSemanticTopologyFingerprint(
          triangle_record, request_identity),
      freeSurfaceRuleSemanticTopologyFingerprint(
          quadrilateral_record, request_identity));
}

TEST(ApplicationDriverLevelSetWorkflows,
     TransientCutTopologyAttemptIsMonotoneAndResetsOnlyPerAttempt)
{
  constexpr std::uint64_t accepted_key = 0x1234u;
  constexpr std::uint64_t trial_key = 0x5678u;
  const auto report = [](std::uint64_t topology_key) {
    ActiveCutContextRefreshReport result;
    result.topology_key = topology_key;
    return result;
  };

  TransientCutTopologyAttemptTracker tracker;
  tracker.observe(report(accepted_key), "before_physics_solve");
  EXPECT_FALSE(tracker.attemptActive());
  EXPECT_FALSE(tracker.acceptedTopologyKey().has_value());

  tracker.beginAttempt();
  tracker.observe(report(accepted_key), "before_physics_solve");
  ASSERT_NO_THROW(tracker.requireAcceptedBaseline());
  ASSERT_TRUE(tracker.acceptedTopologyKey().has_value());
  EXPECT_EQ(*tracker.acceptedTopologyKey(), accepted_key);
  EXPECT_FALSE(tracker.attemptTainted());

  tracker.observe(report(trial_key), "line_search_trial_residual");
  tracker.observe(
      report(accepted_key), "final_candidate_topology_gate");
  EXPECT_TRUE(tracker.attemptTainted());
  ASSERT_TRUE(tracker.firstMismatchedTopologyKey().has_value());
  EXPECT_EQ(*tracker.firstMismatchedTopologyKey(), trial_key);
  EXPECT_EQ(
      tracker.firstMismatchProvenance(),
      "line_search_trial_residual");
  EXPECT_TRUE(tracker.candidateMustReject(accepted_key));

  tracker.discardAttempt();
  EXPECT_FALSE(tracker.attemptActive());
  tracker.observe(report(trial_key), "accepted_step");
  EXPECT_EQ(*tracker.acceptedTopologyKey(), accepted_key);

  tracker.beginAttempt();
  EXPECT_FALSE(tracker.attemptTainted());
  EXPECT_FALSE(tracker.firstMismatchedTopologyKey().has_value());
  tracker.observe(report(accepted_key), "before_physics_solve");
  tracker.observe(
      report(accepted_key), "final_candidate_topology_gate");
  EXPECT_FALSE(tracker.candidateMustReject(accepted_key));
  ASSERT_NO_THROW(tracker.completeAttempt(accepted_key));
  EXPECT_FALSE(tracker.attemptActive());
  ASSERT_TRUE(tracker.acceptedTopologyKey().has_value());
  EXPECT_EQ(*tracker.acceptedTopologyKey(), accepted_key);

  TransientCutTopologyAttemptTracker fixed_storage_tracker;
  fixed_storage_tracker.beginAttempt();
  fixed_storage_tracker.observe(
      report(accepted_key), "before_physics_solve");
  std::string caller_owned_provenance(512u, 'p');
  fixed_storage_tracker.observe(
      report(trial_key), caller_owned_provenance);
  const std::string retained_provenance{
      fixed_storage_tracker.firstMismatchProvenance()};
  caller_owned_provenance.assign(512u, 'q');
  EXPECT_EQ(
      fixed_storage_tracker.firstMismatchProvenance(),
      std::string_view{retained_provenance});
  EXPECT_LE(
      fixed_storage_tracker.firstMismatchProvenance().size(), 128u);
}

TEST(ApplicationDriverLevelSetWorkflows,
     TransientCutTopologyBaselineSeedsOnlyAtBeforeSolveAndFailsClosed)
{
  const auto report = [](std::uint64_t topology_key) {
    ActiveCutContextRefreshReport result;
    result.topology_key = topology_key;
    return result;
  };

  TransientCutTopologyAttemptTracker wrong_provenance;
  wrong_provenance.beginAttempt();
  wrong_provenance.observe(report(0x91u), "initial");
  EXPECT_FALSE(wrong_provenance.acceptedTopologyKey().has_value());
  EXPECT_TRUE(wrong_provenance.attemptTainted());
  EXPECT_THROW(
      wrong_provenance.requireAcceptedBaseline(), std::runtime_error);
  wrong_provenance.observe(
      report(0x91u), "final_candidate_topology_gate");
  EXPECT_TRUE(wrong_provenance.candidateMustReject(0x91u));

  TransientCutTopologyAttemptTracker missing_key;
  missing_key.beginAttempt();
  missing_key.observe(report(0u), "before_physics_solve");
  EXPECT_FALSE(missing_key.acceptedTopologyKey().has_value());
  EXPECT_TRUE(missing_key.attemptTainted());
  EXPECT_THROW(missing_key.requireAcceptedBaseline(), std::runtime_error);
}

TEST(ApplicationDriverLevelSetWorkflows,
     TransientCutTopologyStageSchemeEndpointMayStartANewTopology)
{
  // Generalized-alpha converges at the operator stage and then finalizes the
  // endpoint.  An interface that passes a mesh vertex between the stage and
  // the endpoint puts the endpoint in a new topology; that endpoint is
  // accepted and becomes the committed topology of the next step.
  constexpr std::uint64_t accepted_key = 0x3a11u;
  constexpr std::uint64_t endpoint_key = 0x3a12u;
  constexpr std::uint64_t other_key = 0x3a13u;
  const auto report = [](std::uint64_t topology_key) {
    ActiveCutContextRefreshReport result;
    result.topology_key = topology_key;
    return result;
  };

  TransientCutTopologyAttemptTracker tracker;
  tracker.beginAttempt();
  tracker.observe(report(accepted_key), "before_physics_solve");
  tracker.observe(report(accepted_key), "outer_fixed_point");
  EXPECT_FALSE(tracker.endpointPhase());
  tracker.observe(report(endpoint_key), "endpoint_candidate");
  EXPECT_TRUE(tracker.endpointPhase());
  tracker.observe(report(endpoint_key), "projected_endpoint_candidate");
  tracker.observe(report(endpoint_key), "final_candidate_topology_gate");
  EXPECT_FALSE(tracker.attemptTainted());
  EXPECT_FALSE(tracker.candidateMustReject(endpoint_key));
  // The gate still requires the cached key to be the last observation.
  EXPECT_TRUE(tracker.candidateMustReject(other_key));
  ASSERT_NO_THROW(tracker.completeAttempt(endpoint_key));
  ASSERT_TRUE(tracker.acceptedTopologyKey().has_value());
  EXPECT_EQ(*tracker.acceptedTopologyKey(), endpoint_key);

  // The next attempt starts from the new committed topology, and an
  // unacknowledged stage change still taints it.
  tracker.beginAttempt();
  EXPECT_FALSE(tracker.endpointPhase());
  tracker.observe(report(endpoint_key), "before_physics_solve");
  tracker.observe(report(other_key), "outer_fixed_point");
  EXPECT_TRUE(tracker.attemptTainted());
  tracker.observe(report(other_key), "endpoint_candidate");
  tracker.observe(report(other_key), "final_candidate_topology_gate");
  EXPECT_TRUE(tracker.candidateMustReject(other_key));

  // An invalid (zero) endpoint topology fails closed.
  TransientCutTopologyAttemptTracker invalid_endpoint;
  invalid_endpoint.beginAttempt();
  invalid_endpoint.observe(report(accepted_key), "before_physics_solve");
  invalid_endpoint.observe(report(0u), "endpoint_candidate");
  EXPECT_TRUE(invalid_endpoint.attemptTainted());

  // A solved-state scheme (no endpoint refresh) still requires the gate
  // topology to equal the epoch the solve converged in.
  TransientCutTopologyAttemptTracker solved_state;
  solved_state.beginAttempt();
  solved_state.observe(report(accepted_key), "before_physics_solve");
  solved_state.observe(
      report(endpoint_key), "final_candidate_topology_gate");
  EXPECT_TRUE(solved_state.candidateMustReject(endpoint_key));
}

TEST(ApplicationDriverLevelSetWorkflows,
     TransientCutTopologyCycleFinishesOnFrozenEpoch)
{
  // The outer fixed point alternates A -> B -> A across a switching
  // surface.  The return to A is reported as a revisit; after the frozen
  // epoch is acknowledged the candidate is accepted although its gate
  // topology is B, and B becomes the committed topology.
  constexpr std::uint64_t a_key = 0x7a01u;
  constexpr std::uint64_t b_key = 0x7a02u;
  const auto report = [](std::uint64_t topology_key) {
    ActiveCutContextRefreshReport result;
    result.topology_key = topology_key;
    return result;
  };

  TransientCutTopologyAttemptTracker tracker;
  tracker.beginAttempt();
  tracker.observe(report(a_key), "before_physics_solve");
  tracker.observe(report(a_key), "outer_fixed_point");
  EXPECT_FALSE(tracker.revisitPending());
  tracker.observe(report(b_key), "outer_fixed_point");
  EXPECT_TRUE(tracker.attemptTainted());
  EXPECT_FALSE(tracker.revisitPending());
  ASSERT_NO_THROW(tracker.acknowledgeNonlinearRestart());
  tracker.observe(report(a_key), "outer_fixed_point");
  EXPECT_TRUE(tracker.revisitPending());
  ASSERT_NO_THROW(tracker.acknowledgeNonlinearRestart());
  EXPECT_FALSE(tracker.revisitPending());
  EXPECT_EQ(*tracker.attemptTopologyKey(), a_key);
  ASSERT_NO_THROW(tracker.acknowledgeFrozenEpoch());
  EXPECT_TRUE(tracker.frozenEpoch());
  tracker.observe(report(b_key), "final_candidate_topology_gate");
  EXPECT_FALSE(tracker.attemptTainted());
  EXPECT_FALSE(tracker.candidateMustReject(b_key));
  ASSERT_NO_THROW(tracker.completeAttempt(b_key));
  EXPECT_EQ(*tracker.acceptedTopologyKey(), b_key);

  // The frozen state does not carry over to the next attempt.
  tracker.beginAttempt();
  EXPECT_FALSE(tracker.frozenEpoch());
  tracker.observe(report(b_key), "before_physics_solve");
  tracker.observe(report(a_key), "final_candidate_topology_gate");
  EXPECT_TRUE(tracker.candidateMustReject(a_key));

  // A frozen epoch cannot be acknowledged on a tainted attempt.
  TransientCutTopologyAttemptTracker tainted;
  tainted.beginAttempt();
  tainted.observe(report(a_key), "before_physics_solve");
  tainted.observe(report(b_key), "outer_fixed_point");
  EXPECT_THROW(tainted.acknowledgeFrozenEpoch(), std::logic_error);
}

TEST(ApplicationDriverLevelSetWorkflows,
     TransientCutTopologyRestartAdvancesAttemptEpochOnlyAtCommit)
{
  constexpr std::uint64_t accepted_key = 0x51a7u;
  constexpr std::uint64_t trial_key = 0x91b3u;
  constexpr std::uint64_t discarded_key = 0xd271u;
  const auto report = [](std::uint64_t topology_key) {
    ActiveCutContextRefreshReport result;
    result.topology_key = topology_key;
    return result;
  };

  TransientCutTopologyAttemptTracker tracker;
  tracker.beginAttempt();
  tracker.observe(report(accepted_key), "before_physics_solve");
  ASSERT_TRUE(tracker.acceptedTopologyKey().has_value());
  ASSERT_TRUE(tracker.attemptTopologyKey().has_value());
  EXPECT_EQ(*tracker.acceptedTopologyKey(), accepted_key);
  EXPECT_EQ(*tracker.attemptTopologyKey(), accepted_key);

  tracker.observe(report(trial_key), "outer_fixed_point");
  ASSERT_TRUE(tracker.attemptTainted());
  ASSERT_TRUE(tracker.firstMismatchedTopologyKey().has_value());
  EXPECT_EQ(*tracker.firstMismatchedTopologyKey(), trial_key);
  EXPECT_EQ(tracker.firstMismatchProvenance(), "outer_fixed_point");

  ASSERT_NO_THROW(tracker.acknowledgeNonlinearRestart());
  EXPECT_FALSE(tracker.attemptTainted());
  ASSERT_TRUE(tracker.attemptTopologyKey().has_value());
  EXPECT_EQ(*tracker.attemptTopologyKey(), trial_key);
  EXPECT_EQ(*tracker.acceptedTopologyKey(), accepted_key);
  EXPECT_EQ(*tracker.firstMismatchedTopologyKey(), trial_key);
  EXPECT_EQ(tracker.firstMismatchProvenance(), "outer_fixed_point");
  EXPECT_TRUE(tracker.candidateMustReject(trial_key));

  tracker.observe(report(trial_key), "final_candidate_topology_gate");
  EXPECT_FALSE(tracker.candidateMustReject(trial_key));
  ASSERT_NO_THROW(tracker.completeAttempt(trial_key));
  EXPECT_FALSE(tracker.attemptActive());
  ASSERT_TRUE(tracker.acceptedTopologyKey().has_value());
  EXPECT_EQ(*tracker.acceptedTopologyKey(), trial_key);

  tracker.beginAttempt();
  ASSERT_TRUE(tracker.attemptTopologyKey().has_value());
  EXPECT_EQ(*tracker.attemptTopologyKey(), trial_key);
  tracker.observe(report(trial_key), "before_physics_solve");
  tracker.observe(report(discarded_key), "outer_fixed_point");
  ASSERT_NO_THROW(tracker.acknowledgeNonlinearRestart());
  ASSERT_TRUE(tracker.attemptTopologyKey().has_value());
  EXPECT_EQ(*tracker.attemptTopologyKey(), discarded_key);
  EXPECT_EQ(*tracker.acceptedTopologyKey(), trial_key);
  tracker.discardAttempt();
  EXPECT_EQ(*tracker.acceptedTopologyKey(), trial_key);

  tracker.beginAttempt();
  ASSERT_TRUE(tracker.attemptTopologyKey().has_value());
  EXPECT_EQ(*tracker.attemptTopologyKey(), trial_key);
  tracker.discardAttempt();
}

TEST(ApplicationDriverLevelSetWorkflows,
     PostacceptMaintenanceTopologyEvidenceMakesEqualNonzeroKeysCommitEligible)
{
  constexpr std::uint64_t accepted_topology_key = 0x51a7u;

  const auto evidence = postacceptMaintenanceTopologyEvidence(
      std::optional<std::uint64_t>{accepted_topology_key},
      std::optional<std::uint64_t>{accepted_topology_key});

  EXPECT_TRUE(evidence.baseline_present);
  EXPECT_EQ(evidence.baseline_key, accepted_topology_key);
  EXPECT_TRUE(evidence.final_present);
  EXPECT_EQ(evidence.final_key, accepted_topology_key);
  EXPECT_TRUE(evidence.keys_equal);
  EXPECT_EQ(
      classifyPostacceptMaintenanceTopologyEvidence(evidence),
      PostacceptMaintenanceTopologyDecision::Commit);
}

TEST(ApplicationDriverLevelSetWorkflows,
     PostacceptMaintenanceTopologyEvidenceRejectsOnlyACompleteMismatch)
{
  constexpr std::uint64_t baseline_key = 0x51a7u;
  constexpr std::uint64_t changed_key = 0x62b8u;
  const auto mismatch = postacceptMaintenanceTopologyEvidence(
      std::optional<std::uint64_t>{baseline_key},
      std::optional<std::uint64_t>{changed_key});
  EXPECT_TRUE(mismatch.baseline_present);
  EXPECT_TRUE(mismatch.final_present);
  EXPECT_FALSE(mismatch.keys_equal);
  EXPECT_EQ(
      classifyPostacceptMaintenanceTopologyEvidence(mismatch),
      PostacceptMaintenanceTopologyDecision::RejectMaintenance);

  const std::array<PostacceptMaintenanceTopologyEvidence, 7>
      invalid_evidence{{
          postacceptMaintenanceTopologyEvidence(
              std::nullopt,
              std::optional<std::uint64_t>{baseline_key}),
          postacceptMaintenanceTopologyEvidence(
              std::optional<std::uint64_t>{baseline_key},
              std::nullopt),
          postacceptMaintenanceTopologyEvidence(
              std::optional<std::uint64_t>{0u},
              std::optional<std::uint64_t>{baseline_key}),
          postacceptMaintenanceTopologyEvidence(
              std::optional<std::uint64_t>{baseline_key},
              std::optional<std::uint64_t>{0u}),
          PostacceptMaintenanceTopologyEvidence{
              .baseline_present = true,
              .baseline_key = baseline_key,
              .final_present = true,
              .final_key = baseline_key,
              .keys_equal = false,
          },
          PostacceptMaintenanceTopologyEvidence{
              .baseline_present = true,
              .baseline_key = baseline_key,
              .final_present = true,
              .final_key = changed_key,
              .keys_equal = true,
          },
          PostacceptMaintenanceTopologyEvidence{
              .baseline_present = false,
              .baseline_key = baseline_key,
              .final_present = true,
              .final_key = baseline_key,
              .keys_equal = true,
          },
      }};
  for (const auto& evidence : invalid_evidence) {
    EXPECT_EQ(
        classifyPostacceptMaintenanceTopologyEvidence(evidence),
        PostacceptMaintenanceTopologyDecision::InvariantFailure);
  }
}

TEST(ApplicationDriverLevelSetWorkflows,
     PostacceptMaintenanceRejectionEvidenceWaitsForCompleteRecovery)
{
  for (unsigned int readiness_mask = 0u;
       readiness_mask < 16u;
       ++readiness_mask) {
    const bool geometry_restored = (readiness_mask & 1u) != 0u;
    const bool checkpoint_restored = (readiness_mask & 2u) != 0u;
    const bool restored_topology_verified =
        (readiness_mask & 4u) != 0u;
    const bool ledger_rejection_preflight_ready =
        (readiness_mask & 8u) != 0u;
    EXPECT_EQ(
        postacceptMaintenanceRejectionEvidenceMayPublish(
            geometry_restored,
            checkpoint_restored,
            restored_topology_verified,
            ledger_rejection_preflight_ready),
        readiness_mask == 15u)
        << "readiness_mask=" << readiness_mask;
  }
}

TEST(ApplicationDriverLevelSetWorkflows,
     ContactStageEndpointRestorePreservesTheOriginalStageFailure)
{
  const auto stage_failure = std::make_exception_ptr(
      std::runtime_error("original contact-stage failure"));
  bool endpoint_restore_attempted = false;

  try {
    restoreAcceptedContactStageEndpointAndRequireCollectiveSuccess(
        stage_failure,
        [&] {
          endpoint_restore_attempted = true;
          throw std::runtime_error("secondary endpoint-restore failure");
        },
        svmp::MeshComm::self());
    FAIL() << "Expected the saved contact-stage failure to be rethrown";
  } catch (const std::runtime_error& error) {
    EXPECT_EQ(std::string(error.what()),
              "original contact-stage failure");
  }
  EXPECT_TRUE(endpoint_restore_attempted);
}

TEST(ApplicationDriverLevelSetWorkflows,
     ActiveCutRefreshInvalidationPreservesItsObserver)
{
  ActiveCutContextRefreshCache cache;
  cache.last_signature = ActiveCutContextRefreshSignature{};
  cache.last_vector_signature = ActiveCutContextRefreshSignature{};
  cache.evaluated_state_source_revisions.emplace(3, 7u);
  cache.topology_key = 11u;
  std::size_t observations = 0u;
  cache.observer =
      [&](const ActiveCutContextRefreshReport&, std::string_view provenance) {
        EXPECT_EQ(provenance, "after_invalidation");
        ++observations;
      };

  cache.invalidateGeneratedState();
  EXPECT_FALSE(cache.last_signature.has_value());
  EXPECT_FALSE(cache.last_vector_signature.has_value());
  EXPECT_TRUE(cache.evaluated_state_source_revisions.empty());
  EXPECT_FALSE(cache.topology_key.has_value());
  ASSERT_TRUE(static_cast<bool>(cache.observer));

  observeActiveCutContextRefresh(
      cache, ActiveCutContextRefreshReport{}, "after_invalidation");
  EXPECT_EQ(observations, 1u);
}

TEST(ApplicationDriverLevelSetWorkflows,
     StaticCapillaryActiveSupportUnionDeduplicatesAndRejectsInvalidIndices)
{
  const auto gathered = communicatorWideIndexUnion(
      {3u, 1u, 3u, 2u},
      /*upper_bound=*/4u,
      svmp::MeshComm::self(),
      "static-capillary serial test support");
  EXPECT_EQ(
      gathered,
      (std::vector<std::size_t>{1u, 2u, 3u}));
  EXPECT_THROW(
      (void)communicatorWideIndexUnion(
          {4u},
          /*upper_bound=*/4u,
          svmp::MeshComm::self(),
          "static-capillary serial invalid support"),
      std::runtime_error);
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceCompatibilityReadsOnlyTheEquationParameterLayer)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi_equation</Level_set_field_name>
    <Transport_form>advective</Transport_form>
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
    <Conservative_phase_flux_artifact_cadence_steps>2</Conservative_phase_flux_artifact_cadence_steps>
    <Domain id="liquid">
      <Level_set_field_name>phi_domain</Level_set_field_name>
      <Transport_form>conservative_divergence</Transport_form>
      <Conservative_phase_flux_artifact_cadence_steps>7</Conservative_phase_flux_artifact_cadence_steps>
    </Domain>
  </Add_equation>
  <Add_equation type="level_set">
    <Level_set_field_name>phi_domain_only</Level_set_field_name>
    <Domain id="liquid">
      <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
    </Domain>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  const auto requests = legacyMaintenanceRequestsForTest(*params);

  ASSERT_EQ(requests.size(), 1u);
  const auto& request = requests.front();
  EXPECT_EQ(request.configuration->transport.level_set.field_name, "phi_equation");
  EXPECT_EQ(request.configuration->transport.transport_form,
            svmp::FE::level_set::LevelSetTransportForm::Advective);
  EXPECT_TRUE(request.configuration->transport.kinematic_reconciliation.enabled);
  EXPECT_EQ(request.configuration->transport.conservative_phase
                .flux_artifact_cadence_steps,
            2);
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceReadsOnlyDefinedEquationKeys)
{
  Parameters params;
  auto* equation = new EquationParameters();
  equation->type.set("level_set");
  params.equation_parameters.push_back(equation);
  Parameter<std::string> undefined_enable("Enable_kinematic_reconciliation",
                                          "true", false);
  equation->params_map[undefined_enable.name()] = &undefined_enable;

  EXPECT_FALSE(undefined_enable.defined());
  EXPECT_TRUE(legacyMaintenanceRequestsForTest(params).empty());
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceReadsTheResolvedEquationKeys)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi_comma</Level_set_field_name>
    <Velocity_source>constant</Velocity_source>
    <Constant_velocity>1.25, -0.5, 3.0</Constant_velocity>
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
    <Conservative_phase_flux_artifact_cadence_steps>-1</Conservative_phase_flux_artifact_cadence_steps>
    <Static_capillary_max_iterations>2</Static_capillary_max_iterations>
    <Conservative_phase_momentum_relative_tolerance>1.25</Conservative_phase_momentum_relative_tolerance>
    <Enable_sign_definite_patch_bounds>unrecognized</Enable_sign_definite_patch_bounds>
    <Static_capillary_volume_tolerance>nan</Static_capillary_volume_tolerance>
  </Add_equation>
  <Add_equation type="level_set">
    <Level_set_field_name>phi_whitespace</Level_set_field_name>
    <Velocity_source>constant</Velocity_source>
    <Constant_velocity>4.0 5.0 6.0</Constant_velocity>
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  // Set a whitespace-only value at the direct parameter boundary (the XML
  // reader rejects whitespace-only elements): it counts as absent.
  params->equation_parameters[1]->set_extra_parameter_value(
      "Conservative_phase_flux_artifact_cadence_steps", "   ");

  const auto requests = legacyMaintenanceRequestsForTest(*params);

  ASSERT_EQ(requests.size(), 2u);
  EXPECT_EQ(requests[0].configuration->transport.advection.constant_value,
            (std::array<svmp::FE::Real, 3>{1.25, -0.5, 3.0}));
  const auto& first_phase =
      requests[0].configuration->transport.conservative_phase;
  EXPECT_EQ(first_phase.flux_artifact_cadence_steps, -1);
  EXPECT_EQ(
      requests[0].configuration->static_capillary_equilibrium.max_iterations, 2);
  EXPECT_DOUBLE_EQ(first_phase.phase_integral_relative_tolerance, 1.25);
  EXPECT_FALSE(
      requests[0].configuration->transport.sign_definite_patch_bounds.enabled);
  EXPECT_TRUE(std::isnan(
      requests[0].configuration->static_capillary_equilibrium.volume_tolerance));
  EXPECT_EQ(requests[1].configuration->transport.advection.constant_value,
            (std::array<svmp::FE::Real, 3>{4.0, 5.0, 6.0}));
  EXPECT_EQ(requests[1].configuration->transport.conservative_phase
                .flux_artifact_cadence_steps,
            1);

  params->equation_parameters[1]->set_extra_parameter_value(
      "Conservative_phase_flux_artifact_cadence_steps", "3");
  const auto first_alias_requests = legacyMaintenanceRequestsForTest(*params);
  ASSERT_EQ(first_alias_requests.size(), 2u);
  EXPECT_EQ(first_alias_requests[1].configuration->transport.conservative_phase
                .flux_artifact_cadence_steps,
            3);
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceKeysReportTheSchemaTexts)
{
  const auto make_params = [] {
    return parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Velocity_source>constant</Velocity_source>
    <Constant_velocity>0.0 0.0 0.0</Constant_velocity>
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  };

  const auto expect_vector_error = [&](std::string value, std::string reason) {
    auto invalid = make_params();
    invalid->equation_parameters.front()->set_extra_parameter_value(
        "Constant_velocity", value);
    EXPECT_EQ((maintenanceCompatibilityExceptionMessage<std::runtime_error>(
                  [&] { (void)legacyMaintenanceRequestsForTest(*invalid); })),
              "[Level-set equation] Constant_velocity: " + reason);
  };
  expect_vector_error("1.0 2.0", "expected three numbers, got '1.0 2.0'");
  expect_vector_error("1.0 2.0 3.0 4.0",
                      "expected three numbers, got '1.0 2.0 3.0 4.0'");
  expect_vector_error("1.0 nan 3.0", "expected a finite number, got 'nan'");

  const auto expect_key_error = [&](const char* key, std::string value,
                                    std::string reason) {
    auto invalid = make_params();
    invalid->equation_parameters.front()->set_extra_parameter_value(key, value);
    EXPECT_EQ((maintenanceCompatibilityExceptionMessage<std::runtime_error>(
                  [&] { (void)legacyMaintenanceRequestsForTest(*invalid); })),
              "[Level-set equation] " + std::string(key) + ": " + reason);
  };
  expect_key_error("Conservative_phase_momentum_relative_tolerance", "invalid",
                   "expected a number, got 'invalid'");
  expect_key_error("Conservative_phase_momentum_relative_tolerance", "1e9999",
                   "expected a number, got '1e9999'");
  expect_key_error("Conservative_phase_flux_artifact_cadence_steps",
                   "999999999999999999999",
                   "integer '999999999999999999999' out of range");
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceCompatibilityKeepsVelocityPromotionAndIgnoredKeys)
{
  auto wet_extension = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Velocity_field_name>extended_velocity</Velocity_field_name>
    <Velocity_source>prescribed_data</Velocity_source>
    <Source_velocity_field_name>physical_velocity</Source_velocity_field_name>
    <Advection_velocity_extension_method>pde_harmonic</Advection_velocity_extension_method>
    <Advection_velocity_extension_coupling>monolithic</Advection_velocity_extension_coupling>
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  auto requests = legacyMaintenanceRequestsForTest(*wet_extension);
  ASSERT_EQ(requests.size(), 1u);
  EXPECT_EQ(requests.front().configuration->transport.advection.source,
            svmp::FE::level_set::LevelSetAdvectionSource::CoupledField);
  EXPECT_FALSE(requests.front().configuration->transport.advection.auto_register_field);
  EXPECT_TRUE(
      requests.front().configuration->transport.advection.algebraic_extension_source_field_name.empty());
  EXPECT_EQ(requests.front().configuration->transport.advection.space, nullptr);

  wet_extension->equation_parameters.front()->set_extra_parameter_value(
      "Constant_velocity", "7.0, 8.0, 9.0");
  requests = legacyMaintenanceRequestsForTest(*wet_extension);
  ASSERT_EQ(requests.size(), 1u);
  EXPECT_EQ(requests.front().configuration->transport.advection.source,
            svmp::FE::level_set::LevelSetAdvectionSource::ConstantVector);
  EXPECT_EQ(requests.front().configuration->transport.advection.constant_value,
            (std::array<svmp::FE::Real, 3>{7.0, 8.0, 9.0}));
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceCompatibilityRejectsNavierStokesVelocityToken)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Velocity_source>navier_stokes</Velocity_source>
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  EXPECT_EQ(
      (maintenanceCompatibilityExceptionMessage<std::runtime_error>(
          [&] { (void)legacyMaintenanceRequestsForTest(*params); })),
      "[Level-set equation] Velocity_source: expected one of coupled_field | "
      "prescribed_data | constant_vector | material_interface_phase_pair, "
      "got 'navier_stokes'");
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceCompatibilityPreservesValidationOrder)
{
  // The keys fail in the order of the schema (the phase keys before the
  // velocity keys, as the installation read them), before the boundaries.
  auto phase_before_velocity = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Velocity_source>invalid_velocity</Velocity_source>
    <Conservative_phase_boundary_flux_policy>invalid_phase</Conservative_phase_boundary_flux_policy>
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  EXPECT_EQ(
      (maintenanceCompatibilityExceptionMessage<std::runtime_error>(
          [&] { (void)legacyMaintenanceRequestsForTest(*phase_before_velocity); })),
      "[Level-set equation] Conservative_phase_boundary_flux_policy: expected "
      "one of closed_domain_discrete_q_flux_only | "
      "globally_balanced_discrete_q_flux, got 'invalid_phase'");

  auto invalid_boundary = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
    <Add_BC name="inlet">
      <Type>LevelSetInflow</Type>
      <Value>0.0</Value>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  invalid_boundary->equation_parameters.front()
      ->boundary_conditions.front()
      ->set_extra_parameter_value("Value", "invalid");
  EXPECT_EQ(
      (maintenanceCompatibilityExceptionMessage<std::invalid_argument>([&] {
        (void)legacyMaintenanceRequestsForTest(*invalid_boundary);
      })),
      "stod");
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceCompatibilityUsesInputEquationOrderForFailures)
{
  auto velocity_first = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Velocity_source>invalid_velocity</Velocity_source>
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
  </Add_equation>
  <Add_equation type="level_set">
    <Conservative_phase_boundary_flux_policy>invalid_phase</Conservative_phase_boundary_flux_policy>
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  EXPECT_EQ(
      (maintenanceCompatibilityExceptionMessage<std::runtime_error>(
          [&] { (void)legacyMaintenanceRequestsForTest(*velocity_first); })),
      "[Level-set equation] Velocity_source: expected one of coupled_field | "
      "prescribed_data | constant_vector | material_interface_phase_pair, "
      "got 'invalid_velocity'");

  auto phase_first = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Conservative_phase_boundary_flux_policy>invalid_phase</Conservative_phase_boundary_flux_policy>
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
  </Add_equation>
  <Add_equation type="level_set">
    <Velocity_source>invalid_velocity</Velocity_source>
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  EXPECT_EQ(
      (maintenanceCompatibilityExceptionMessage<std::runtime_error>(
          [&] { (void)legacyMaintenanceRequestsForTest(*phase_first); })),
      "[Level-set equation] Conservative_phase_boundary_flux_policy: expected "
      "one of closed_domain_discrete_q_flux_only | "
      "globally_balanced_discrete_q_flux, got 'invalid_phase'");
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceCompatibilityValidatesActiveCutBeforeMaintenance)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Enable_level_set_cut_domain>true</Enable_level_set_cut_domain>
    <Level_set_field_name>phi</Level_set_field_name>
  </Add_equation>
  <Add_equation type="level_set">
    <Velocity_source>invalid_velocity</Velocity_source>
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  EXPECT_EQ(
      (maintenanceCompatibilityExceptionMessage<std::runtime_error>(
          [&] { (void)legacyMaintenanceRequestsForTest(*params); })),
      "[svMultiPhysics::Application] Level-set cut-domain request requires "
      "Active_domain.");
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceCompatibilityPreservesBoundaryAliasesAndLiteralOrder)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
    <Add_BC name="inlet">
      <Type>LevelSetDirichlet</Type>
      <Value>0.0</Value>
      <Level_set_value>9.0</Level_set_value>
    </Add_BC>
    <Add_BC name="outlet">
      <Type>outflow</Type>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  auto* equation = params->equation_parameters.front();
  equation->boundary_conditions.insert(equation->boundary_conditions.begin(),
                                       nullptr);
  equation->boundary_conditions.insert(equation->boundary_conditions.begin() +
                                           1,
                                       new BoundaryConditionParameters());
  auto* inflow = equation->boundary_conditions[2];
  auto* outflow = equation->boundary_conditions[3];
  inflow->name.set_raw_value("  inlet  ");
  inflow->set_extra_parameter_value("Value", "1.25tail");
  outflow->set_extra_parameter_value("Value", "invalid");

  const auto requests = legacyMaintenanceRequestsForTest(*params);

  ASSERT_EQ(requests.size(), 1u);
  ASSERT_EQ(requests.front().configuration->open_boundaries.size(), 2u);
  EXPECT_EQ(requests.front().configuration->open_boundaries[0].face_name, "inlet");
  EXPECT_TRUE(requests.front().configuration->open_boundaries[0].incoming);
  ASSERT_TRUE(
      requests.front().configuration->open_boundaries[0].literal_incoming_value.has_value());
  EXPECT_DOUBLE_EQ(*requests.front().configuration->open_boundaries[0].literal_incoming_value,
                   1.25);
  EXPECT_EQ(requests.front().configuration->open_boundaries[1].face_name, "outlet");
  EXPECT_FALSE(requests.front().configuration->open_boundaries[1].incoming);
  EXPECT_FALSE(
      requests.front().configuration->open_boundaries[1].literal_incoming_value.has_value());
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceRequestSeparatesConfigurationAndRuntimeOwnership)
{
  using Configuration = application::core::
      ResolvedLevelSetMaintenanceCompatibilityConfiguration;
  using ConfigurationHandle =
      application::core::LevelSetMaintenanceConfigurationHandle;

  Configuration configured;
  configured.isovalue = 0.375;
  const ConfigurationHandle configuration =
      std::make_shared<const Configuration>(std::move(configured));
  LevelSetMaintenanceRequest accepted(configuration);

  static_assert(std::is_const_v<
                std::remove_reference_t<decltype(*configuration)>>);
  ASSERT_NE(accepted.configuration, nullptr);
  EXPECT_EQ(accepted.configuration.get(), configuration.get());
  EXPECT_DOUBLE_EQ(accepted.configuration->isovalue, 0.375);

  accepted.runtime.redistancing_calls = 3u;
  accepted.runtime.redistancing_accumulated_displacement = 1.25;
  auto trial = accepted;
  trial.runtime.redistancing_accumulated_displacement = 2.5;

  EXPECT_EQ(trial.configuration.get(), accepted.configuration.get());
  EXPECT_EQ(trial.runtime.redistancing_calls, 3u);
  EXPECT_DOUBLE_EQ(accepted.runtime.redistancing_accumulated_displacement, 1.25);
  EXPECT_DOUBLE_EQ(trial.runtime.redistancing_accumulated_displacement, 2.5);
  EXPECT_THROW(
      (void)LevelSetMaintenanceRequest(ConfigurationHandle{}),
      std::invalid_argument);
}

TEST(ApplicationDriverLevelSetWorkflows, RedistancingSummaryReportsAcceptedCountsPerField)
{
  using Configuration = application::core::ResolvedLevelSetMaintenanceCompatibilityConfiguration;
  std::vector<LevelSetMaintenanceRequest> requests;
  for (const std::string_view name : {"phi", "psi", "inactive"}) {
    auto config = std::make_shared<Configuration>();
    config->transport.level_set.field_name = name;
    config->transport.interface_preserving_redistancing.enabled = name != "inactive";
    requests.emplace_back(config);
  }
  requests[0].runtime.redistancing_calls = 3;
  requests[0].runtime.redistancing_skips = 2;
  requests[0].runtime.redistancing_restoration_failures = 1;

  testing::internal::CaptureStdout();
  logAcceptedRedistancingSummary(requests);
  const auto output = testing::internal::GetCapturedStdout();
  EXPECT_NE(output.find("field='phi' completed_triggers=3 skipped_triggers=2 failed_restorations=1"),
            std::string::npos);
  EXPECT_NE(output.find("field='psi' completed_triggers=0 skipped_triggers=0 failed_restorations=0"),
            std::string::npos);
  EXPECT_EQ(output.find("field='inactive'"), std::string::npos);
}

TEST(ApplicationDriverLevelSetWorkflows,
     ParsesAndCanonicalizesStaticCapillaryInitializationControls)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Enable_static_capillary_equilibrium_initialization>true</Enable_static_capillary_equilibrium_initialization>
    <Static_capillary_volume_tolerance>2.0e-9</Static_capillary_volume_tolerance>
    <Static_capillary_projected_gradient_tolerance>3.0e-8</Static_capillary_projected_gradient_tolerance>
    <Static_capillary_pressure_representability_max_residual_norm>3.5e-10</Static_capillary_pressure_representability_max_residual_norm>
    <Static_capillary_pressure_representability_max_relative_distance>3.75e-9</Static_capillary_pressure_representability_max_relative_distance>
    <Static_capillary_physical_equilibrium_max_residual_norm>3.875e-10</Static_capillary_physical_equilibrium_max_residual_norm>
    <Static_capillary_constant_pressure_kkt_max_residual_norm>4.0e-10</Static_capillary_constant_pressure_kkt_max_residual_norm>
    <Static_capillary_constant_pressure_kkt_max_relative_distance>5.0e-9</Static_capillary_constant_pressure_kkt_max_relative_distance>
    <Static_capillary_finite_difference_relative_step>6.0e-6</Static_capillary_finite_difference_relative_step>
    <Static_capillary_max_iterations>9</Static_capillary_max_iterations>
    <Static_capillary_max_topology_epoch_transitions>11</Static_capillary_max_topology_epoch_transitions>
    <Static_capillary_limited_memory_history_size>6</Static_capillary_limited_memory_history_size>
    <Static_capillary_limited_memory_curvature_tolerance>1.25e-11</Static_capillary_limited_memory_curvature_tolerance>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  auto requests = legacyMaintenanceRequestsForTest(*params);
  ASSERT_EQ(requests.size(), 1u);
  // The step and line-search controls of the minimizer are C++ options
  // (decision 18A): set them on the resolved configuration.
  requests.front() = withMaintenanceConfiguration(
      requests.front(), [](auto& configured) {
        auto& minimizer = configured.static_capillary_equilibrium;
        minimizer.finite_difference_reference_coefficient_scale = 0.25;
        minimizer.minimum_finite_difference_step = 7.0e-12;
        minimizer.finite_difference_max_shrinks = 8;
        minimizer.max_line_search_iterations = 10;
        minimizer.projected_gradient_inverse_stiffness = 0.75;
        minimizer.tangent_trust_radius = 0.125;
        minimizer.maximum_coefficient_update_linf = 0.375;
        minimizer.line_search_shrink = 0.4;
        minimizer.armijo_fraction = 2.0e-4;
        minimizer.minimum_volume_merit_penalty = 2.5;
      });
  const auto& request = requests.front();
  EXPECT_TRUE(request.configuration->static_capillary_equilibrium_enabled);
  EXPECT_FALSE(request.runtime.static_capillary_equilibrium_initialized);
  const auto& options = effectiveStaticCapillaryEquilibriumOptions(request);
  EXPECT_DOUBLE_EQ(options.volume_tolerance, 2.0e-9);
  EXPECT_DOUBLE_EQ(options.projected_gradient_tolerance, 3.0e-8);
  EXPECT_DOUBLE_EQ(
      options.pressure_representability_max_residual_norm, 3.5e-10);
  EXPECT_DOUBLE_EQ(
      options.pressure_representability_max_relative_distance, 3.75e-9);
  EXPECT_DOUBLE_EQ(
      options.physical_equilibrium_max_residual_norm, 3.875e-10);
  EXPECT_DOUBLE_EQ(
      options.constant_pressure_kkt_max_residual_norm, 4.0e-10);
  EXPECT_DOUBLE_EQ(
      options.constant_pressure_kkt_max_relative_distance, 5.0e-9);
  EXPECT_DOUBLE_EQ(
      options.finite_difference_reference_coefficient_scale, 0.25);
  EXPECT_DOUBLE_EQ(options.finite_difference_relative_step, 6.0e-6);
  EXPECT_DOUBLE_EQ(options.minimum_finite_difference_step, 7.0e-12);
  EXPECT_EQ(options.finite_difference_max_shrinks, 8);
  EXPECT_EQ(options.max_iterations, 9);
  EXPECT_EQ(options.max_line_search_iterations, 10);
  EXPECT_EQ(options.max_topology_epoch_transitions, 11);
  EXPECT_DOUBLE_EQ(
      options.projected_gradient_inverse_stiffness, 0.75);
  EXPECT_DOUBLE_EQ(options.tangent_trust_radius, 0.125);
  EXPECT_DOUBLE_EQ(options.maximum_coefficient_update_linf, 0.375);
  EXPECT_DOUBLE_EQ(options.line_search_shrink, 0.4);
  EXPECT_DOUBLE_EQ(options.armijo_fraction, 2.0e-4);
  EXPECT_EQ(options.limited_memory_history_size, 6);
  EXPECT_DOUBLE_EQ(options.limited_memory_curvature_tolerance, 1.25e-11);
  EXPECT_DOUBLE_EQ(options.minimum_volume_merit_penalty, 2.5);

  const auto canonical =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests,
          LevelSetMaintenanceScheduleStage::
              TransientInitialization,
          /*completed_step=*/0);
  ASSERT_TRUE(canonical.supported);
  ASSERT_FALSE(canonical.words.empty());
  EXPECT_EQ(canonical.words.front(), 4u);
  recordMaintenanceSchedule(
      "r1_static_controls_baseline", canonical);
  auto changed_requests = requests;
  changed_requests.front() = withMaintenanceConfiguration(
      changed_requests.front(), [&](auto& configured) {
        configured.static_capillary_equilibrium
            .physical_equilibrium_max_residual_norm *= 2.0;
      });
  const auto changed =
      canonicalLevelSetMaintenanceRequestSchedule(
          changed_requests,
          LevelSetMaintenanceScheduleStage::
              TransientInitialization,
          /*completed_step=*/0);
  EXPECT_NE(canonical.words, changed.words);
  recordMaintenanceSchedule(
      "r1_static_controls_physical_residual", changed);
  changed_requests = requests;
  changed_requests.front() = withMaintenanceConfiguration(
      changed_requests.front(), [&](auto& configured) {
        ++configured.static_capillary_equilibrium
            .limited_memory_history_size;
      });
  const auto changed_history =
      canonicalLevelSetMaintenanceRequestSchedule(
          changed_requests,
          LevelSetMaintenanceScheduleStage::
              TransientInitialization,
          /*completed_step=*/0);
  EXPECT_NE(canonical.words, changed_history.words);
  recordMaintenanceSchedule(
      "r1_static_controls_history_size", changed_history);
  changed_requests = requests;
  changed_requests.front() = withMaintenanceConfiguration(
      changed_requests.front(), [&](auto& configured) {
        configured.static_capillary_equilibrium
            .limited_memory_curvature_tolerance *= 2.0;
      });
  const auto changed_curvature_tolerance =
      canonicalLevelSetMaintenanceRequestSchedule(
          changed_requests,
          LevelSetMaintenanceScheduleStage::
              TransientInitialization,
          /*completed_step=*/0);
  EXPECT_NE(canonical.words, changed_curvature_tolerance.words);
  recordMaintenanceSchedule(
      "r1_static_controls_curvature_tolerance",
      changed_curvature_tolerance);

  const auto accepted_before =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests,
          LevelSetMaintenanceScheduleStage::TransientInitialization,
          /*completed_step=*/0);
  auto trial_requests = requests;
  trial_requests.front().runtime.measured_static_capillary_target = 1.25;
  trial_requests.front().runtime.static_capillary_equilibrium_initialized = true;
  const auto trial = canonicalLevelSetMaintenanceRequestSchedule(
      trial_requests,
      LevelSetMaintenanceScheduleStage::TransientInitialization,
      /*completed_step=*/0);
  const auto accepted_after =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests,
          LevelSetMaintenanceScheduleStage::TransientInitialization,
          /*completed_step=*/0);
  EXPECT_NE(accepted_before.words, trial.words);
  EXPECT_EQ(accepted_before.words, accepted_after.words);
  EXPECT_TRUE(accepted_before.supported);
  EXPECT_TRUE(trial.supported);
  EXPECT_TRUE(accepted_after.supported);
  recordMaintenanceSchedule(
      "r1_static_state_accepted_before", accepted_before);
  recordMaintenanceSchedule("r1_static_state_trial", trial);
  recordMaintenanceSchedule(
      "r1_static_state_accepted_after", accepted_after);
}

TEST(ApplicationDriverLevelSetWorkflows,
     GeometryTransactionRestoresTrackedPrescribedFieldCoefficients)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeWorkflowTriangleMesh();
  (void)svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi_prescribed_transaction",
      svmp::FieldScalarType::Float64,
      1);
  auto scalar_space = svmp::FE::spaces::SpaceFactory::create_h1(
      svmp::FE::ElementType::Triangle3, /*order=*/1);
  auto system =
      std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "phi_prescribed_transaction",
          .space = scalar_space,
          .components = 1,
      });
  const auto kappa = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "kappa_prescribed_transaction",
          .space = scalar_space,
          .components = 1,
          .source_kind =
              svmp::FE::systems::FieldSourceKind::PrescribedData,
      });
  ASSERT_NO_THROW(system->setup({}));

  const std::vector<svmp::FE::Real> phi_vertex_values{
      -0.25, 0.75, -0.25};
  const auto phi_coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      phi_vertex_values,
      /*components=*/1u,
      "ApplicationDriver prescribed transaction phi");
  std::vector<svmp::FE::Real> current(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()),
      svmp::FE::Real{0.0});
  writeWorkflowFieldSlice(*system, phi, phi_coefficients, current);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi_prescribed_transaction</Level_set_field_name>
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="prescribed_transaction">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi_prescribed_transaction</Level_set_field_name>
      <Generated_interface_domain_id>prescribed_transaction</Generated_interface_domain_id>
      <Interface_marker>734</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  const auto active_requests = activeCutVolumeRequests(*params);
  ASSERT_EQ(active_requests.size(), 1u);
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  ActiveCutContextRefreshCache refresh_cache;
  const auto initial_report =
      refreshActiveCutIntegrationContextFromSolutionCached(
          sim,
          *params,
          current,
          lifecycle,
          refresh_cache,
          "prescribed_transaction_initial",
          "test_fe_solution");
  ASSERT_TRUE(initial_report.refreshed);

  const auto coefficient_count = static_cast<std::size_t>(
      sim.fe_system->fieldDofHandler(kappa).getNumDofs());
  const std::vector<svmp::FE::Real> sentinel(
      coefficient_count, svmp::FE::Real{7.25});
  const std::vector<svmp::FE::Real> trial(
      coefficient_count, svmp::FE::Real{-3.5});
  const std::array<svmp::FE::FieldId, 1> tracked_fields{{kappa}};

  sim.fe_system->setPrescribedFieldCoefficients(kappa, sentinel);
  const auto assigned_revision =
      sim.fe_system->prescribedFieldRevision(kappa);
  {
    LevelSetMaintenanceGeometryTransaction transaction(
        sim,
        lifecycle,
        refresh_cache,
        active_requests,
        tracked_fields);
    sim.fe_system->setPrescribedFieldCoefficients(kappa, trial);
    ASSERT_NO_THROW(transaction.rollback());
  }
  EXPECT_EQ(
      std::vector<svmp::FE::Real>(
          sim.fe_system->prescribedFieldCoefficients(kappa).begin(),
          sim.fe_system->prescribedFieldCoefficients(kappa).end()),
      sentinel);
  EXPECT_GT(
      sim.fe_system->prescribedFieldRevision(kappa), assigned_revision);

  sim.fe_system->clearPrescribedFieldCoefficients(kappa);
  const auto unassigned_revision =
      sim.fe_system->prescribedFieldRevision(kappa);
  {
    LevelSetMaintenanceGeometryTransaction transaction(
        sim,
        lifecycle,
        refresh_cache,
        active_requests,
        tracked_fields);
    sim.fe_system->setPrescribedFieldCoefficients(kappa, trial);
    ASSERT_NO_THROW(transaction.rollback());
  }
  EXPECT_TRUE(
      sim.fe_system->prescribedFieldCoefficients(kappa).empty());
  EXPECT_GT(
      sim.fe_system->prescribedFieldRevision(kappa), unassigned_revision);
  EXPECT_FALSE(
      sim.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle.transactionActive());
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     UncoupledNewtonControlsRetainPrimaryEquationCompatibility)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Min_iterations>2</Min_iterations>
    <Max_iterations>4</Max_iterations>
    <Tolerance>1.0e-4</Tolerance>
  </Add_equation>
  <Add_equation type="fluid">
    <Min_iterations>1</Min_iterations>
    <Max_iterations>12</Max_iterations>
    <Tolerance>2.0e-2</Tolerance>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  svmp::FE::timestepping::NewtonOptions options{};
  applyMonolithicEquationNewtonControls(*params, options);

  EXPECT_EQ(options.min_iterations, 1);
  EXPECT_EQ(options.max_iterations, 12);
  EXPECT_DOUBLE_EQ(options.rel_tolerance, 2.0e-2);
  EXPECT_DOUBLE_EQ(options.abs_tolerance, 1.0e-10);
}

TEST(ApplicationDriverLevelSetWorkflows,
     CoupledLevelSetEquationsDeclareTheirFieldCriteria)
{
  // A Coupled level-set equation with a positive Tolerance declares the
  // criterion of its field through its input snapshot: rel = Tolerance, abs =
  // its linear solver's Absolute_tolerance (1e-10 when unstated).  Declared
  // in deck order, equations of one field merge to the strictest tolerances;
  // an uncoupled equation and the fluid declare nothing.
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Coupled>true</Coupled>
    <Tolerance>1.0e-3</Tolerance>
    <Level_set_field_name>phi</Level_set_field_name>
    <LS type="GMRES">
      <Absolute_tolerance>2.0e-12</Absolute_tolerance>
    </LS>
  </Add_equation>
  <Add_equation type="level_set_transport">
    <Coupled>true</Coupled>
    <Tolerance>1.0e-5</Tolerance>
    <Level_set_field_name>phi</Level_set_field_name>
  </Add_equation>
  <Add_equation type="level_set">
    <Coupled>true</Coupled>
    <Tolerance>1.0e-4</Tolerance>
    <Level_set_field_name>psi</Level_set_field_name>
  </Add_equation>
  <Add_equation type="level_set">
    <Tolerance>1.0e-6</Tolerance>
    <Level_set_field_name>psi</Level_set_field_name>
  </Add_equation>
  <Add_equation type="fluid">
    <Coupled>true</Coupled>
    <Tolerance>2.0e-2</Tolerance>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  auto mesh = makeWorkflowTriangleMesh();
  auto space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Triangle3, 1);
  svmp::FE::systems::FESystem system(mesh);
  const auto phi = system.addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = space, .components = 1});
  const auto psi = system.addField(svmp::FE::systems::FieldSpec{
      .name = "psi", .space = space, .components = 1});
  ASSERT_NO_THROW(system.setup({}));

  const std::vector<svmp::FE::FieldId> fields{phi, phi, psi, psi};
  const std::vector<svmp::FE::level_set::LevelSetResidualCriterionOptions> expected{
      {.declared = true, .abs_tolerance = 2.0e-12, .rel_tolerance = 1.0e-3},
      {.declared = true, .abs_tolerance = 1.0e-10, .rel_tolerance = 1.0e-5},
      {.declared = true, .abs_tolerance = 1.0e-10, .rel_tolerance = 1.0e-4},
      {.declared = false}};
  std::size_t level_set_index = 0;
  for (auto* equation : params->equation_parameters) {
    if (equation->type.value() == "fluid") {
      continue;
    }
    const auto snapshot =
        application::translators::EquationTranslator::snapshotLevelSetEquationInput(
            *equation, {}, /*sole_equation=*/false);
    const auto& criterion = snapshot->residual_criterion;
    ASSERT_LT(level_set_index, expected.size());
    EXPECT_EQ(criterion.declared, expected[level_set_index].declared) << level_set_index;
    EXPECT_EQ(criterion.abs_tolerance, expected[level_set_index].abs_tolerance) << level_set_index;
    EXPECT_EQ(criterion.rel_tolerance, expected[level_set_index].rel_tolerance) << level_set_index;
    if (criterion.declared) {
      system.declareFieldConvergenceCriterion(
          {.field = fields[level_set_index],
           .abs_tolerance = criterion.abs_tolerance,
           .rel_tolerance = criterion.rel_tolerance});
    }
    ++level_set_index;
  }
  const auto& declared = system.fieldConvergenceCriteria();
  ASSERT_EQ(declared.size(), 2u);
  EXPECT_EQ(declared[0].field, phi);
  EXPECT_EQ(declared[0].abs_tolerance, 2.0e-12);
  EXPECT_EQ(declared[0].rel_tolerance, 1.0e-5);
  EXPECT_EQ(declared[1].field, psi);
  EXPECT_EQ(declared[1].abs_tolerance, 1.0e-10);
  EXPECT_EQ(declared[1].rel_tolerance, 1.0e-4);
}

TEST(ApplicationDriverLevelSetWorkflows,
     ShadowScheduleRequirementRefusalsKeepTheSemiImplicitTexts)
{
  // A lagged copy with a schedule requirement needs a transient solve with
  // the outer fixed point and level sets advected by its source; the owner's
  // requirement starts each refusal, so the semi-implicit capillary texts
  // stay as they were.
  auto mesh = makeWorkflowTriangleMesh();
  auto scalar = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Triangle3, 1);
  auto vector = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar, 2);
  svmp::FE::systems::FESystem system(mesh);
  svmp::FE::systems::FieldBinding fields(system, "test");
  const auto U = fields.unknownSymbols(
      svmp::FE::systems::FieldSpec{.name = "Velocity", .space = vector, .components = 2},
      "velocity", "u", "v");
  EXPECT_EQ(scheduleRequiredShadow(system, svmp::FE::systems::shadowFields(system), {},
                                   /*transient_solve=*/false, /*outer_fixed_point=*/false),
            nullptr);
  (void)fields.lagged(U, svmp::FE::systems::Refresh::GeneratedState, "u_ref",
                      "Surface_tension_semi_implicit=NormalIncrement");
  const auto shadows = svmp::FE::systems::shadowFields(system);
  const auto refusal = [&](bool transient, bool outer) {
    try {
      (void)scheduleRequiredShadow(system, shadows, {}, transient, outer);
    } catch (const std::runtime_error& error) {
      return std::string(error.what());
    }
    return std::string("accepted");
  };
  EXPECT_EQ(refusal(false, false),
            "[svMultiPhysics::Application] Surface_tension_semi_implicit=NormalIncrement "
            "requires a transient solve; the term is defined by the effective time step of "
            "the time integrator");
  EXPECT_EQ(refusal(true, false),
            "[svMultiPhysics::Application] Surface_tension_semi_implicit=NormalIncrement "
            "requires the generated-state outer fixed point, which refreshes the reference "
            "velocity with the interface geometry");
  EXPECT_EQ(refusal(true, true),
            "[svMultiPhysics::Application] Surface_tension_semi_implicit=NormalIncrement "
            "found no declared unfitted free-surface velocity and level set");
}

TEST(ApplicationDriverLevelSetWorkflows,
     TransientLineSearchTrialSynchronizationFollowsResidualContract)
{
  {
    WorkflowScopedEnvVar unset("SVMP_SYNC_LINE_SEARCH_TRIALS", std::nullopt);
    EXPECT_FALSE(synchronizeTransientLineSearchTrials(
        /*residual_defining_state_changes=*/false));
    EXPECT_TRUE(synchronizeTransientLineSearchTrials(
        /*residual_defining_state_changes=*/true));
  }
  {
    WorkflowScopedEnvVar disabled("SVMP_SYNC_LINE_SEARCH_TRIALS",
                                  std::string("0"));
    EXPECT_FALSE(synchronizeTransientLineSearchTrials(
        /*residual_defining_state_changes=*/true));
  }
  {
    WorkflowScopedEnvVar enabled("SVMP_SYNC_LINE_SEARCH_TRIALS",
                                 std::string("1"));
    EXPECT_TRUE(synchronizeTransientLineSearchTrials(
        /*residual_defining_state_changes=*/false));
  }
}

TEST(ApplicationDriverLevelSetWorkflows,
     OuterFixedPointKeyDefaultsDocumentTheTransientPreset)
{
  // The documented defaults of the four outer fixed-point keys are the
  // transient preset's values; the driver applies a key only when the deck
  // states it.
  const GeneralSimulationParameters general;
  const auto preset = svmp::FE::timestepping::outerFixedPointPreset(
      svmp::FE::timestepping::GeneratedStateSolve::Transient);
  EXPECT_EQ(general.outer_fixed_point_max_passes.value(), preset.max_iterations);
  EXPECT_EQ(general.outer_fixed_point_relaxation_start_pass.value(),
            preset.dynamic_relaxation.start_iteration + 1);
  EXPECT_TRUE(preset.dynamic_relaxation.enabled);
  EXPECT_EQ(general.outer_fixed_point_constraint_cycle_exit_pass.value(),
            preset.constraint_cycle_exit_start_iteration + 1);
  // -1: the restart budget follows the pass limit.
  EXPECT_EQ(general.max_cut_topology_restarts_per_step.value(), -1);
  EXPECT_EQ(preset.max_discontinuity_restarts, preset.max_iterations);
  EXPECT_FALSE(general.outer_fixed_point_max_passes.defined());
}

TEST(ApplicationDriverLevelSetWorkflows,
     RejectedTimeStepRestorationBypassesGeneratedStateCadence)
{
  using Point =
      svmp::FE::timestepping::NewtonOptions::StateSynchronizationPoint;

  EXPECT_TRUE(restoresAcceptedTimeStepGeneratedState(
      Point::RestoredTimeStepState));
  EXPECT_TRUE(restoresAcceptedTimeStepGeneratedState(
      Point::RestoredProjectedTimeStepState));
  EXPECT_FALSE(restoresAcceptedTimeStepGeneratedState(
      Point::RestoredNonlinearState));
  EXPECT_FALSE(restoresAcceptedTimeStepGeneratedState(
      Point::RestoredOuterFixedPointState));

  EXPECT_FALSE(refreshesFrozenLevelSetExtensionAtStateSync(
      Point::RestoredTimeStepState,
      /*use_external_state_fixed_point=*/false));
  EXPECT_TRUE(refreshesFrozenLevelSetExtensionAtStateSync(
      Point::RestoredProjectedTimeStepState,
      /*use_external_state_fixed_point=*/false));
  EXPECT_TRUE(refreshesFrozenLevelSetExtensionAtStateSync(
      Point::AcceptedNonlinearState,
      /*use_external_state_fixed_point=*/true));
}

TEST(ApplicationDriverLevelSetWorkflows,
     ActiveCutGeneralizedAlphaPdeRateInitializationDefaultsOn)
{
  const GeneralSimulationParameters no_key;
  EXPECT_TRUE(pdeRateInitializationRequested(
      no_key, /*active_cut_domain_present=*/true));
}

TEST(ApplicationDriverLevelSetWorkflows,
     GeneralizedAlphaInitialRateKeySelectsConsistentOrZero)
{
  GeneralSimulationParameters zero;
  zero.generalized_alpha_initial_rate.set(std::string("Zero"));
  EXPECT_FALSE(pdeRateInitializationRequested(
      zero, /*active_cut_domain_present=*/true));
  GeneralSimulationParameters consistent;
  consistent.generalized_alpha_initial_rate.set(std::string(" consistent "));
  EXPECT_TRUE(pdeRateInitializationRequested(
      consistent, /*active_cut_domain_present=*/true));
  GeneralSimulationParameters invalid;
  invalid.generalized_alpha_initial_rate.set(std::string("Extrapolated"));
  EXPECT_THROW((void)pdeRateInitializationRequested(
                   invalid, /*active_cut_domain_present=*/true),
               std::runtime_error);
}

TEST(ApplicationDriverLevelSetWorkflows,
     SelectsBackwardEulerAndRejectsUnsupportedTransientScheme)
{
  GeneralSimulationParameters parameters;

  const auto default_selection =
      resolveTransientTimeIntegrationSelection(parameters);
  EXPECT_EQ(
      default_selection.scheme,
      svmp::FE::timestepping::SchemeKind::GeneralizedAlpha);
  EXPECT_EQ(default_selection.canonical_name, "GeneralizedAlpha");
  ASSERT_TRUE(
      default_selection.generalized_alpha_rho_inf.has_value());
  EXPECT_DOUBLE_EQ(
      *default_selection.generalized_alpha_rho_inf, 0.5);

  parameters.transient_time_integration_scheme.set_raw_value(
      "BackwardEuler");
  parameters.spectral_radius_of_infinite_time_step.set_raw_value(
      std::numeric_limits<double>::quiet_NaN());
  const auto backward_euler_selection =
      resolveTransientTimeIntegrationSelection(parameters);
  EXPECT_EQ(
      backward_euler_selection.scheme,
      svmp::FE::timestepping::SchemeKind::BackwardEuler);
  EXPECT_EQ(
      backward_euler_selection.canonical_name, "BackwardEuler");
  EXPECT_FALSE(
      backward_euler_selection.generalized_alpha_rho_inf.has_value());

  parameters.transient_time_integration_scheme.set_raw_value(
      "GeneralizedAlpha");
  EXPECT_THROW(
      (void)resolveTransientTimeIntegrationSelection(parameters),
      svmp::FE::InvalidArgumentException);

  parameters.transient_time_integration_scheme.set_raw_value(
      "backwardeuler");
  EXPECT_THROW(
      (void)resolveTransientTimeIntegrationSelection(parameters),
      std::runtime_error);
  parameters.transient_time_integration_scheme.set_raw_value("BDF2");
  EXPECT_THROW(
      (void)resolveTransientTimeIntegrationSelection(parameters),
      std::runtime_error);
}

TEST(ApplicationDriverLevelSetWorkflows,
     LinearCornerRefreshReportsRefreshedJacobianCheckGeometry)
{
  application::core::ActiveCutVolumeRequest request{};
  request.geometry_mode =
      svmp::FE::level_set::GeneratedInterfaceGeometryMode::LinearCorner;
  request.geometry_tangent_policy =
      svmp::FE::level_set::GeometryTangentPolicy::RefreshedFrozenQuadrature;

  svmp::FE::timestepping::NewtonOptions options{};
  applyJacobianCheckGeometryProvenance(
      options,
      std::vector<application::core::ActiveCutVolumeRequest>{request},
      /*refresh_generated_geometry_within_solve=*/true,
      /*has_frozen_algebraic_level_set_extension=*/true);

  EXPECT_EQ(options.jacobian_check_geometry_mode,
            svmp::FE::timestepping::JacobianCheckGeometryMode::
                RefreshedGeometry);
  EXPECT_EQ(options.jacobian_check_geometry_tangent_policy,
            "RefreshedFrozenQuadrature");
}

TEST(ApplicationDriverLevelSetWorkflows,
     FrozenExtensionWithoutCutRefreshReportsFixedJacobianCheckGeometry)
{
  application::core::ActiveCutVolumeRequest request{};
  svmp::FE::timestepping::NewtonOptions options{};
  applyJacobianCheckGeometryProvenance(
      options,
      std::vector<application::core::ActiveCutVolumeRequest>{request},
      /*refresh_generated_geometry_within_solve=*/false,
      /*has_frozen_algebraic_level_set_extension=*/true);

  EXPECT_EQ(options.jacobian_check_geometry_mode,
            svmp::FE::timestepping::JacobianCheckGeometryMode::FixedGeometry);
  EXPECT_EQ(options.jacobian_check_geometry_tangent_policy,
            "fixed-topology algebraic wet-extension solve");
}

TEST(ApplicationDriverLevelSetWorkflows,
     OuterFixedPointReportsFrozenInnerJacobianGeometry)
{
  application::core::ActiveCutVolumeRequest request{};
  request.geometry_mode =
      svmp::FE::level_set::GeneratedInterfaceGeometryMode::LinearCorner;
  request.geometry_tangent_policy =
      svmp::FE::level_set::GeometryTangentPolicy::RefreshedFrozenQuadrature;

  svmp::FE::timestepping::NewtonOptions options{};
  applyJacobianCheckGeometryProvenance(
      options,
      std::vector<application::core::ActiveCutVolumeRequest>{request},
      /*refresh_generated_geometry_within_solve=*/false,
      /*has_frozen_algebraic_level_set_extension=*/false,
      /*use_external_state_fixed_point=*/true);

  EXPECT_EQ(options.jacobian_check_geometry_mode,
            svmp::FE::timestepping::JacobianCheckGeometryMode::FixedGeometry);
  EXPECT_EQ(options.jacobian_check_geometry_tangent_policy,
            "outer-fixed-point frozen geometry (RefreshedFrozenQuadrature)");
}

TEST(ApplicationDriverLevelSetWorkflows,
     RegisteredFittedALEOperatorStageHistoryRejectsUnsupportedScheme)
{
  using svmp::FE::timestepping::requireMeshNormalStageSchemeCoverage;
  EXPECT_NO_THROW(requireMeshNormalStageSchemeCoverage(
      /*declaration_count=*/0u,
      /*scheme_supported=*/false,
      "BDF2",
      /*temporal_order=*/1));
  EXPECT_NO_THROW(requireMeshNormalStageSchemeCoverage(
      /*declaration_count=*/1u,
      /*scheme_supported=*/true,
      "BackwardEuler",
      /*temporal_order=*/1));

  try {
    requireMeshNormalStageSchemeCoverage(
        /*declaration_count=*/2u,
        /*scheme_supported=*/false,
        "BDF2",
        /*temporal_order=*/1);
    FAIL() << "Expected registered unsupported fitted-ALE measurements to "
              "fail closed";
  } catch (const std::runtime_error& error) {
    const std::string message(error.what());
    EXPECT_NE(message.find("require a supported temporal-order-one scheme"),
              std::string::npos);
    EXPECT_NE(message.find("scheme='BDF2'"), std::string::npos);
    EXPECT_NE(message.find("declaration_count=2"), std::string::npos);
  }
}

TEST(ApplicationDriverLevelSetWorkflows,
     CutTopologyChangeTraceIdentifiesNonsmoothNewtonEvent)
{
  WorkflowScopedEnvVar trace("SVMP_OOP_SOLVER_TRACE", std::string("1"));

  ActiveCutContextRefreshReport report{};
  report.refreshed = true;
  report.topology_key = 0x2222u;
  report.request_policy_key = 0x3333u;
  report.value_revision = 7u;
  report.cell_count = 2u;
  report.interface_fragments = 1u;
  report.active_volume_regions = 2u;
  report.active_cut_cells = 1u;
  report.active_quadrature_points = 4u;
  report.domain_total_quadrature_point_count = 6u;
  report.backend_volume_quadrature_point_count = 4u;
  report.backend_interface_quadrature_point_count = 2u;

  std::optional<std::uint64_t> previous_topology_key{0x1111u};

  testing::internal::CaptureStdout();
  logCutTopologyChange(
      report,
      svmp::FE::timestepping::NewtonOptions::StateSynchronizationPoint::
          LineSearchTrialResidual,
      previous_topology_key,
      "steady");
  const auto output = testing::internal::GetCapturedStdout();

  ASSERT_TRUE(previous_topology_key.has_value());
  EXPECT_EQ(*previous_topology_key, report.topology_key);
  EXPECT_NE(output.find("diagnostic=cut_topology_change_nonsmooth_event"),
            std::string::npos);
  EXPECT_NE(output.find("event_class=nonsmooth_cut_topology_change"),
            std::string::npos);
  EXPECT_NE(output.find("newton_consistency=not_expected"),
            std::string::npos);
  EXPECT_NE(output.find("jacobian_validity=piecewise_smooth_topology_only"),
            std::string::npos);
  EXPECT_NE(output.find("sync_point=line_search_trial"), std::string::npos);
  EXPECT_NE(output.find("LevelSetGeometryService: cut topology changed during a nonlinear solve "
                        "diagnostic=cut_topology_change_nonsmooth_event solve_kind=steady "
                        "event_class=nonsmooth_cut_topology_change newton_consistency=not_expected "
                        "jacobian_validity=piecewise_smooth_topology_only sync_point=line_search_trial "
                        "previous_topology_key="),
            std::string::npos);
}

TEST(ApplicationDriverLevelSetWorkflows,
     ActiveSupportRefreshEvaluatesHierarchicalLevelSet)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeWorkflowBiquadraticQuadMesh();
  const auto mesh_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  auto* mesh_phi = svmp::MeshFields::field_data_as<svmp::real_t>(
      mesh->local_mesh(), mesh_field);
  ASSERT_NE(mesh_phi, nullptr);
  std::fill(mesh_phi, mesh_phi + mesh->n_vertices(), 99.0);

  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/2,
      svmp::FE::BasisType::Hierarchical);

  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi",
      .space = scalar_space,
      .components = 1});
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> phi_vertex_values(mesh->n_vertices(), 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    phi_vertex_values[vertex] = workflowPhi(*mesh, vertex);
  }
  const auto phi_coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      std::span<const svmp::FE::Real>(phi_vertex_values.data(),
                                      phi_vertex_values.size()),
      1u,
      "ApplicationDriver active refresh hierarchical phi");

  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(*system, phi, phi_coefficients, solution);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);

  application::core::ActiveCutVolumeRequest request{};
  request.level_set_field_name = "phi";
  request.domain_id = "workflow-active-refresh";
  request.active_side = application::core::LevelSetActiveSide::Negative;

  const auto changed = syncActiveLevelSetVertexFieldsFromSolution(
      sim,
      std::vector<application::core::ActiveCutVolumeRequest>{request},
      std::span<const svmp::FE::Real>(solution.data(), solution.size()));
  EXPECT_EQ(changed, 1u);

  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    EXPECT_NEAR(mesh_phi[vertex], phi_vertex_values[vertex], 1.0e-10)
        << "vertex " << vertex;
  }
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     RefreshesMultipleGeneratedCutDomainsIntoOneContext)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeWorkflowBiquadraticQuadMesh();
  const auto phi_a_mesh_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi_a",
      svmp::FieldScalarType::Float64,
      1);
  const auto phi_b_mesh_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi_b",
      svmp::FieldScalarType::Float64,
      1);
  ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(
                mesh->local_mesh(), phi_a_mesh_field),
            nullptr);
  ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(
                mesh->local_mesh(), phi_b_mesh_field),
            nullptr);

  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/2);

  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi_a = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi_a",
      .space = scalar_space,
      .components = 1});
  const auto phi_b = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi_b",
      .space = scalar_space,
      .components = 1});
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> phi_a_vertex_values(mesh->n_vertices(), 0.0);
  std::vector<svmp::FE::Real> phi_b_vertex_values(mesh->n_vertices(), 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    phi_a_vertex_values[vertex] = workflowPhi(*mesh, vertex);
    phi_b_vertex_values[vertex] = workflowVerticalPhi(*mesh, vertex);
  }
  const auto phi_a_coefficients = projectWorkflowVertexValues(
      *system,
      phi_a,
      std::span<const svmp::FE::Real>(phi_a_vertex_values.data(),
                                      phi_a_vertex_values.size()),
      1u,
      "ApplicationDriver multiple cut-domain phi_a");
  const auto phi_b_coefficients = projectWorkflowVertexValues(
      *system,
      phi_b,
      std::span<const svmp::FE::Real>(phi_b_vertex_values.data(),
                                      phi_b_vertex_values.size()),
      1u,
      "ApplicationDriver multiple cut-domain phi_b");

  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(*system, phi_a, phi_a_coefficients, solution);
  writeWorkflowFieldSlice(*system, phi_b, phi_b_coefficients, solution);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);

  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="left_free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi_a</Level_set_field_name>
      <Generated_interface_domain_id>left_interface</Generated_interface_domain_id>
      <Interface_marker>701</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
    <Add_BC name="top_free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi_b</Level_set_field_name>
      <Generated_interface_domain_id>top_interface</Generated_interface_domain_id>
      <Interface_marker>702</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetPositive</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  const auto requests = application::core::activeCutVolumeRequests(*params);
  ASSERT_EQ(requests.size(), 2u);

  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  const auto report = refreshActiveCutIntegrationContextFromSolution(
      sim,
      *params,
      std::span<const svmp::FE::Real>(solution.data(), solution.size()),
      lifecycle,
      "application-driver-multiple-cut-domain-test");
  EXPECT_TRUE(report.refreshed);
  EXPECT_GE(report.interface_fragments, 2u);
  EXPECT_GT(report.active_volume_regions, 0u);

  const auto* context = sim.fe_system->cutIntegrationContext();
  ASSERT_NE(context, nullptr);
  EXPECT_TRUE(context->hasGeneratedInterfaceMarker(701));
  EXPECT_TRUE(context->hasGeneratedInterfaceMarker(702));
  EXPECT_TRUE(context->hasGeneratedVolumeMarker(701));
  EXPECT_TRUE(context->hasGeneratedVolumeMarker(702));
  EXPECT_FALSE(context->interfaceRulesForMarker(701).empty());
  EXPECT_FALSE(context->interfaceRulesForMarker(702).empty());
  EXPECT_FALSE(context
                   ->generatedVolumeRulesForMarkerAndSide(
                       701,
                       svmp::FE::geometry::CutIntegrationSide::Negative)
                   .empty());
  EXPECT_FALSE(context
                   ->generatedVolumeRulesForMarkerAndSide(
                       702,
                       svmp::FE::geometry::CutIntegrationSide::Positive)
                   .empty());
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     ActiveCutRefreshPreservesQuadratureResolution)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  struct Case {
    CutOptionRefreshCase input;
    int expected_interface_order;
    int expected_volume_order;
  };
  const std::array<Case, 4> cases{{
      {{"omitted_2d", 2, std::nullopt, std::nullopt, std::nullopt,
        std::nullopt, true}, 2, 2},
      {{"explicit_interface_negative_1_2d", 2, std::nullopt, -1,
        std::nullopt, std::nullopt, true}, 1, 2},
      // The interface takes the volume order in 3D as in 2D.
      {{"omitted_3d", 3, std::nullopt, std::nullopt, std::nullopt,
        std::nullopt, true}, 2, 2},
      {{"volume_6_2d", 2, std::nullopt, std::nullopt, 6,
        std::nullopt, true}, 6, 6},
  }};

  for (const auto& current_case : cases) {
    SCOPED_TRACE(current_case.input.label);
    const auto run = runCutOptionRefreshCase(current_case.input);
    EXPECT_EQ(run.exception, CutOptionRefreshException::None);
    EXPECT_TRUE(run.refresh_completed);
    EXPECT_TRUE(run.report_refreshed);
    EXPECT_TRUE(run.context_installed);
    EXPECT_EQ(run.lifecycle_revision, 1u);
    ASSERT_TRUE(run.effective_request.has_value());
    EXPECT_EQ(
        run.effective_request->interface_quadrature_order,
        current_case.expected_interface_order);
    EXPECT_EQ(
        run.effective_request->volume_quadrature_order,
        current_case.expected_volume_order);
    EXPECT_EQ(
        run.effective_request->resolvedInterfaceQuadratureOrder(),
        current_case.expected_interface_order);
    EXPECT_EQ(
        run.effective_request->resolvedVolumeQuadratureOrder(),
        current_case.expected_volume_order);
  }
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     ActiveCutRefreshPreservesOptionFailureTiming)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  struct Case {
    CutOptionRefreshCase input;
    CutOptionRefreshException expected_exception;
    svmp::FE::FEStatus expected_finite_element_status;
    const char* expected_diagnostic;
    std::uint64_t expected_lifecycle_revision;
  };
  const std::array<Case, 4> cases{{
      {{"invalid_generic_precedes_invalid_root", 2, -1, 2, 2, 0.0, false},
       CutOptionRefreshException::InvalidArgument,
       svmp::FE::FEStatus::Unknown,
       "generated level-set interface requires nonnegative quadrature_order",
       0u},
      {{"invalid_root_after_valid_generic", 2, 1, 2, 2, 0.0, false},
       CutOptionRefreshException::InvalidArgument,
       svmp::FE::FEStatus::Unknown,
       "generated level-set interface requires a positive "
       "implicit_cut_root_coordinate_tolerance",
       0u},
      {{"explicit_interface_zero", 2, std::nullopt, 0, std::nullopt,
        std::nullopt, true},
       CutOptionRefreshException::FiniteElement,
       svmp::FE::FEStatus::InvalidArgument,
       "QuadratureFactory: order must be >= 1",
       1u},
      {{"generic_above_planar_limit", 3,
        svmp::FE::interfaces::kMaximumPlanarPolygonInterfaceOrder + 1,
        std::nullopt, 2, std::nullopt, true},
       CutOptionRefreshException::InvalidArgument,
       svmp::FE::FEStatus::Unknown,
       "cut-interface quadrature order is not supported for this fragment",
       1u},
  }};

  for (const auto& current_case : cases) {
    SCOPED_TRACE(current_case.input.label);
    const auto run = runCutOptionRefreshCase(current_case.input);
    EXPECT_EQ(run.exception, current_case.expected_exception);
    EXPECT_EQ(run.diagnostic, current_case.expected_diagnostic);
    EXPECT_EQ(run.lifecycle_revision,
              current_case.expected_lifecycle_revision);
    EXPECT_FALSE(run.refresh_completed);
    EXPECT_FALSE(run.report_refreshed);
    EXPECT_FALSE(run.context_installed);
    EXPECT_FALSE(run.effective_request.has_value());
    if (current_case.expected_exception ==
        CutOptionRefreshException::FiniteElement) {
      EXPECT_EQ(run.finite_element_status,
                current_case.expected_finite_element_status);
    }
  }
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     PositiveDryEndpointBuildsCompleteAuthoritativeGeometry)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  using ActiveSide = svmp::FE::geometry::CutIntegrationSide;
  NativeManufacturedChannelHarness harness(
      ActiveSide::Positive,
      /*upper_subdivisions=*/2);
  const auto sample = harness.sample(0.0);
  EXPECT_EQ(sample.target_wet_fraction, 0.0);
  EXPECT_EQ(sample.active_measures,
            (std::array<svmp::FE::Real, 3>{{0.0, 0.0, 0.0}}));
  EXPECT_EQ(sample.active_rule_counts,
            (std::array<std::size_t, 3>{{0u, 0u, 0u}}));
  EXPECT_EQ(sample.retained_active_rule_counts,
            (std::array<std::size_t, 3>{{0u, 0u, 0u}}));
  EXPECT_EQ(sample.operator_work,
            (std::array<svmp::FE::Real, 3>{{0.0, 0.0, 0.0}}));
  EXPECT_EQ(sample.trace_certificate_count, 1u);
  EXPECT_EQ(sample.trace_patch_count, 0u);
  EXPECT_EQ(sample.trace_boundary_rule_count, 0u);
  EXPECT_NE(sample.trace_certificate_digest, 0u);
  EXPECT_TRUE(sample.trace_revision_match);
  EXPECT_TRUE(sample.trace_factorized_proof_valid);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     NativeCertifiedManufacturedChannelTracksSharpBoundaryWork)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  using ActiveSide = svmp::FE::geometry::CutIntegrationSide;
  constexpr std::array<ActiveSide, 2> active_sides{{
      ActiveSide::Negative,
      ActiveSide::Positive,
  }};
  constexpr std::array<svmp::FE::Real, 11> wet_fractions{{
      0.0,
      1.0e-8,
      1.0e-6,
      1.0e-4,
      1.0e-2,
      0.1,
      0.25,
      0.49,
      0.5,
      0.51,
      1.0,
  }};
  constexpr std::array<svmp::FE::Real, 3> parent_measures{{
      kNativeChannelWindowHeight * kNativeChannelDepth,
      kNativeChannelWindowHeight * kNativeChannelDepth,
      kNativeChannelLength * kNativeChannelWindowHeight,
  }};
  constexpr std::array<svmp::FE::Real, 3> full_work{{
      NativeManufacturedChannelHarness::expectedFullForceWork(),
      NativeManufacturedChannelHarness::expectedFullFluxWork(),
      NativeManufacturedChannelHarness::expectedFullPenaltyWork(),
  }};

  std::array<std::vector<NativeManufacturedChannelSample>, 2>
      samples_by_side;
  svmp::FE::Real maximum_measure_error = 0.0;
  svmp::FE::Real maximum_work_error = 0.0;
  svmp::FE::Real maximum_dry_work_magnitude = 0.0;
  svmp::FE::Real maximum_vertex_limit_mismatch = 0.0;
  std::size_t minimum_positive_trace_patch_count =
      std::numeric_limits<std::size_t>::max();
  std::size_t maximum_localized_root_patch_count = 0u;
  std::size_t maximum_factorized_input_dimension = 0u;
  std::size_t maximum_trace_support_overlap = 0u;
  svmp::FE::Real maximum_trace_upper_bound = 0.0;
  svmp::FE::Real maximum_trace_ratio = 0.0;

  for (std::size_t side_index = 0u;
       side_index < active_sides.size();
       ++side_index) {
    NativeManufacturedChannelHarness harness(
        active_sides[side_index],
        /*upper_subdivisions=*/2);
    auto& samples = samples_by_side[side_index];
    samples.reserve(wet_fractions.size());
    for (const auto fraction : wet_fractions) {
      SCOPED_TRACE(::testing::Message()
                   << "active_side_index=" << side_index
                   << " wet_fraction=" << fraction);
      samples.push_back(harness.sample(fraction));
      const auto& sample = samples.back();
      EXPECT_EQ(sample.target_wet_fraction, fraction);
      EXPECT_EQ(sample.trace_certificate_count, 1u);
      EXPECT_NE(sample.trace_certificate_digest, 0u);
      EXPECT_TRUE(sample.trace_revision_match);
      EXPECT_TRUE(sample.trace_factorized_proof_valid);
      EXPECT_LE(
          sample.trace_maximum_factorized_input_dimension,
          svmp::FE::math::dense_exact_dyadic_maximum_dimension);
      maximum_localized_root_patch_count = std::max(
          maximum_localized_root_patch_count,
          sample.trace_localized_root_patch_count);
      maximum_factorized_input_dimension = std::max(
          maximum_factorized_input_dimension,
          sample.trace_maximum_factorized_input_dimension);
      maximum_trace_support_overlap = std::max(
          maximum_trace_support_overlap,
          sample.trace_maximum_support_overlap);
      maximum_trace_upper_bound = std::max(
          maximum_trace_upper_bound,
          sample.trace_global_conservative_upper_bound);
      maximum_trace_ratio = std::max(
          maximum_trace_ratio,
          sample.trace_grouped_symmetric_ratio);
      EXPECT_GE(sample.trace_global_conservative_upper_bound,
                sample.trace_maximum_patch_conservative_upper_bound);
      EXPECT_EQ(sample.trace_to_penalty_ratio,
                sample.trace_grouped_symmetric_ratio);
      EXPECT_EQ(sample.trace_symmetric_energy_floor, 0.25);
      EXPECT_LE(sample.trace_grouped_symmetric_ratio,
                (1.0 - sample.trace_symmetric_energy_floor) *
                    (1.0 - sample.trace_symmetric_energy_floor));
      EXPECT_EQ(sample.physical_role_boundary_term_count, 0u);
      for (std::size_t role = 0u; role < parent_measures.size(); ++role) {
        SCOPED_TRACE(::testing::Message() << "boundary_role=" << role);
        EXPECT_GT(sample.generated_route_term_counts[role], 0u);
        EXPECT_NEAR(sample.parent_measures[role],
                    parent_measures[role],
                    5.0e-11);
        EXPECT_NEAR(sample.active_measures[role],
                    fraction * parent_measures[role],
                    5.0e-11);
        EXPECT_NEAR(sample.operator_work[role],
                    fraction * full_work[role],
                    5.0e-10);
        maximum_measure_error = std::max(
            maximum_measure_error,
            std::abs(
                sample.parent_measures[role] -
                parent_measures[role]));
        maximum_measure_error = std::max(
            maximum_measure_error,
            std::abs(
                sample.active_measures[role] -
                fraction * parent_measures[role]));
        maximum_work_error = std::max(
            maximum_work_error,
            std::abs(
                sample.operator_work[role] -
                fraction * full_work[role]));
      }

      if (fraction == 0.0) {
        EXPECT_EQ(sample.active_rule_counts,
                  (std::array<std::size_t, 3>{{0u, 0u, 0u}}));
        EXPECT_EQ(sample.trace_patch_count, 0u);
        EXPECT_EQ(sample.trace_boundary_rule_count, 0u);
        for (const auto value : sample.operator_work) {
          maximum_dry_work_magnitude = std::max(
              maximum_dry_work_magnitude, std::abs(value));
        }
      } else {
        for (std::size_t role = 0u;
             role < sample.active_rule_counts.size();
             ++role) {
          EXPECT_GT(sample.active_rule_counts[role], 0u);
          EXPECT_LE(sample.retained_active_rule_counts[role],
                    sample.active_rule_counts[role]);
        }
        EXPECT_GT(sample.retained_active_rule_counts[2], 0u);
        EXPECT_GT(sample.trace_patch_count, 0u);
        EXPECT_EQ(sample.trace_boundary_rule_count,
                  sample.retained_active_rule_counts[2]);
        minimum_positive_trace_patch_count = std::min(
            minimum_positive_trace_patch_count,
            sample.trace_patch_count);
      }
    }

    ASSERT_EQ(samples.size(), wet_fractions.size());
    constexpr std::size_t left_index = 7u;
    constexpr std::size_t crossing_index = 8u;
    constexpr std::size_t right_index = 9u;
    for (std::size_t role = 0u; role < full_work.size(); ++role) {
      const auto left_limit =
          samples[left_index].operator_work[role] +
          0.01 * full_work[role];
      const auto right_limit =
          samples[right_index].operator_work[role] -
          0.01 * full_work[role];
      const auto crossing_value =
          samples[crossing_index].operator_work[role];
      maximum_vertex_limit_mismatch = std::max(
          maximum_vertex_limit_mismatch,
          std::max(std::abs(left_limit - crossing_value),
                   std::abs(right_limit - crossing_value)));
    }
  }

  svmp::FE::Real maximum_active_side_work_difference = 0.0;
  ASSERT_EQ(samples_by_side[0].size(), samples_by_side[1].size());
  for (std::size_t sample_index = 0u;
       sample_index < samples_by_side[0].size();
       ++sample_index) {
    for (std::size_t role = 0u; role < full_work.size(); ++role) {
      maximum_active_side_work_difference = std::max(
          maximum_active_side_work_difference,
          std::abs(
              samples_by_side[0][sample_index].operator_work[role] -
              samples_by_side[1][sample_index].operator_work[role]));
    }
  }

  EXPECT_EQ(maximum_dry_work_magnitude, 0.0);
  EXPECT_LE(maximum_measure_error, 5.0e-11);
  EXPECT_LE(maximum_work_error, 5.0e-10);
  EXPECT_LE(maximum_vertex_limit_mismatch, 5.0e-10);
  EXPECT_LE(maximum_active_side_work_difference, 5.0e-10);
  EXPECT_GT(minimum_positive_trace_patch_count, 0u);
  EXPECT_GT(maximum_localized_root_patch_count, 0u);
  EXPECT_LE(
      maximum_factorized_input_dimension,
      svmp::FE::math::dense_exact_dyadic_maximum_dimension);
  const auto record_real = [](const char* name, svmp::FE::Real value) {
    std::ostringstream text;
    text << std::setprecision(
                std::numeric_limits<svmp::FE::Real>::max_digits10)
         << value;
    ::testing::Test::RecordProperty(name, text.str());
  };
  ::testing::Test::RecordProperty(
      "native_channel_active_side_count",
      static_cast<int>(active_sides.size()));
  ::testing::Test::RecordProperty(
      "native_channel_wet_fraction_count",
      static_cast<int>(wet_fractions.size()));
  ::testing::Test::RecordProperty(
      "native_channel_boundary_role_count", 3);
  ::testing::Test::RecordProperty(
      "native_channel_minimum_positive_trace_patch_count",
      static_cast<int>(minimum_positive_trace_patch_count));
  ::testing::Test::RecordProperty(
      "native_channel_maximum_localized_root_patch_count",
      static_cast<int>(maximum_localized_root_patch_count));
  ::testing::Test::RecordProperty(
      "native_channel_maximum_factorized_input_dimension",
      static_cast<int>(maximum_factorized_input_dimension));
  ::testing::Test::RecordProperty(
      "native_channel_maximum_trace_support_overlap",
      static_cast<int>(maximum_trace_support_overlap));
  record_real(
      "native_channel_maximum_trace_upper_bound",
      maximum_trace_upper_bound);
  record_real(
      "native_channel_maximum_trace_ratio",
      maximum_trace_ratio);
  record_real(
      "native_channel_maximum_measure_error",
      maximum_measure_error);
  record_real(
      "native_channel_maximum_work_error",
      maximum_work_error);
  record_real(
      "native_channel_maximum_vertex_limit_mismatch",
      maximum_vertex_limit_mismatch);
  record_real(
      "native_channel_maximum_active_side_work_difference",
      maximum_active_side_work_difference);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     DefaultSmallCutAggregationRetainsInactiveCutVolumeRules)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeWorkflowBiquadraticQuadMesh();
  const auto mesh_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(
                mesh->local_mesh(), mesh_field),
            nullptr);

  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/2);

  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi",
      .space = scalar_space,
      .components = 1});
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> phi_vertex_values(mesh->n_vertices(), 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    phi_vertex_values[vertex] = workflowPhi(*mesh, vertex);
  }
  const auto phi_coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      std::span<const svmp::FE::Real>(phi_vertex_values.data(),
                                      phi_vertex_values.size()),
      1u,
      "ApplicationDriver aggregation cut-retention phi");

  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(*system, phi, phi_coefficients, solution);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);

  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>extension_interface</Generated_interface_domain_id>
      <Interface_marker>703</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  const auto requests = application::core::activeCutVolumeRequests(*params);
  ASSERT_EQ(requests.size(), 1u);
  EXPECT_EQ(requests.front().volume_retention,
            application::core::ActiveCutVolumeRetention::ActiveAndInactive);

  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  const auto report = refreshActiveCutIntegrationContextFromSolution(
      sim,
      *params,
      std::span<const svmp::FE::Real>(solution.data(), solution.size()),
      lifecycle,
      "application-driver-aggregation-retention-test");
  EXPECT_TRUE(report.refreshed);

  const auto* context = sim.fe_system->cutIntegrationContext();
  ASSERT_NE(context, nullptr);
  EXPECT_TRUE(context->hasGeneratedInterfaceMarker(703));
  EXPECT_TRUE(context->hasGeneratedVolumeMarker(703));
  EXPECT_FALSE(context
                   ->generatedVolumeRulesForMarkerAndSide(
                       703,
                       svmp::FE::geometry::CutIntegrationSide::Negative)
                   .empty());
  EXPECT_FALSE(context
                   ->generatedVolumeRulesForMarkerAndSide(
                       703,
                       svmp::FE::geometry::CutIntegrationSide::Positive)
                   .empty());
  const auto* negative_facets = context->facetSetHandleForMarkerAndSide(
      703,
      svmp::FE::geometry::CutIntegrationSide::Negative);
  const auto* positive_facets = context->facetSetHandleForMarkerAndSide(
      703,
      svmp::FE::geometry::CutIntegrationSide::Positive);
  ASSERT_NE(negative_facets, nullptr);
  ASSERT_NE(positive_facets, nullptr);
  EXPECT_EQ(negative_facets->side,
            svmp::FE::geometry::CutIntegrationSide::Negative);
  EXPECT_EQ(positive_facets->side,
            svmp::FE::geometry::CutIntegrationSide::Positive);
  ASSERT_NE(context->facetSetHandleForMarker(703), nullptr);
  EXPECT_EQ(context->facetSetHandleForMarker(703)->side,
            svmp::FE::geometry::CutIntegrationSide::Negative);
#endif
}

namespace {

struct VelocityEvaluatorIdentityCase {
  std::shared_ptr<svmp::Mesh> mesh{};
  svmp::FE::ElementType element_type{svmp::FE::ElementType::Tetra4};
  int order{1};
  int components{3};
};

std::array<svmp::FE::Real, 3> velocityEvaluatorReferencePoint(
    svmp::FE::ElementType element_type,
    std::mt19937_64& generator)
{
  std::uniform_real_distribution<svmp::FE::Real> unit(0.0, 1.0);
  if (element_type == svmp::FE::ElementType::Quad4) {
    return {{2.0 * unit(generator) - 1.0, 2.0 * unit(generator) - 1.0,
             0.0}};
  }
  const bool tetrahedron =
      element_type == svmp::FE::ElementType::Tetra4;
  std::array<svmp::FE::Real, 4> weights{{
      unit(generator), unit(generator), unit(generator),
      tetrahedron ? unit(generator) : svmp::FE::Real{0.0}}};
  const auto total = weights[0] + weights[1] + weights[2] + weights[3];
  return {{weights[1] / total, weights[2] / total,
           tetrahedron ? weights[3] / total : svmp::FE::Real{0.0}}};
}

std::uint64_t velocityEvaluatorBits(svmp::FE::Real value)
{
  return std::bit_cast<std::uint64_t>(value);
}

} // namespace

TEST(ApplicationDriverLevelSetWorkflows,
     FreeSurfaceVelocityEvaluatorMatchesGenericSpaceEvaluationBitwise)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  // The accepted-step diagnostics evaluate the velocity through cached cell
  // coefficients, affine inverse Jacobians, and a direct product-space
  // evaluation.  Every value and gradient must equal, bit for bit, the
  // generic FunctionSpace evaluation with per-point coefficient gathering and
  // per-point geometry mappings, including when cells are revisited.
  std::vector<VelocityEvaluatorIdentityCase> cases;
  cases.push_back(VelocityEvaluatorIdentityCase{
      .mesh = makeWorkflowRadialCapillaryMesh(
                  3, false, -1, 1, 2, false, 1, 0.3, {{0.1, -0.2, 0.05}})
                  .mesh,
      .element_type = svmp::FE::ElementType::Tetra4,
      .order = 2,
      .components = 3});
  cases.push_back(VelocityEvaluatorIdentityCase{
      .mesh = makeWorkflowRadialCapillaryMesh(
                  2, false, -1, 1, 2, false, 1, 0.7, {{-0.3, 0.4, 0.0}})
                  .mesh,
      .element_type = svmp::FE::ElementType::Triangle3,
      .order = 1,
      .components = 2});
  cases.push_back(VelocityEvaluatorIdentityCase{
      .mesh = makeWorkflowBiquadraticQuadMesh(),
      .element_type = svmp::FE::ElementType::Quad4,
      .order = 2,
      .components = 2});

  std::size_t compared_points = 0u;
  for (auto& identity_case : cases) {
    auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
        identity_case.element_type, identity_case.order);
    auto velocity_space = std::make_shared<svmp::FE::spaces::ProductSpace>(
        scalar_space, identity_case.components);
    auto system =
        std::make_unique<svmp::FE::systems::FESystem>(identity_case.mesh);
    const auto velocity = system->addField(svmp::FE::systems::FieldSpec{
        .name = "Velocity",
        .space = velocity_space,
        .components = identity_case.components});
    ASSERT_NO_THROW(system->setup({}));

    std::mt19937_64 generator(
        1234u + static_cast<std::uint64_t>(identity_case.order) * 17u +
        static_cast<std::uint64_t>(identity_case.components));
    std::uniform_real_distribution<svmp::FE::Real> coefficient(-2.0, 2.0);
    std::vector<svmp::FE::Real> solution(
        static_cast<std::size_t>(system->dofHandler().getNumDofs()));
    for (auto& value : solution) {
      value = coefficient(generator);
    }

    application::core::SimulationComponents sim;
    sim.primary_mesh = identity_case.mesh;
    sim.fe_system = std::move(system);
    const std::span<const svmp::FE::Real> solution_view(
        solution.data(), solution.size());
    const auto evaluators = std::array{
        svmp::FE::interfaces::makeSnapshotVectorFieldEvaluator(
            svmp::FE::systems::snapshotFieldAccess(*sim.fe_system, velocity),
            solution_view,
            "Velocity evaluator identity"),
        svmp::FE::interfaces::makeSnapshotVectorFieldEvaluator(
            svmp::FE::systems::snapshotFieldAccess(*sim.fe_system, velocity),
            solution_view,
            "Velocity evaluator identity",
            /*allow_scalar_product_fast_path=*/false)};

    const auto& record = sim.fe_system->fieldRecord(velocity);
    const auto offset = sim.fe_system->fieldDofOffset(velocity);
    const auto& mesh_access = sim.fe_system->meshAccess();
    const auto cell_count = mesh_access.numCells();
    ASSERT_GT(cell_count, 0);
    // Visit every cell several times, interleaved, with one to four points
    // per visit, so cached cell data is both reused and invalidated.
    std::vector<svmp::FE::GlobalIndex> visits;
    for (int pass = 0; pass < 3; ++pass) {
      for (svmp::FE::GlobalIndex cell = 0; cell < cell_count; ++cell) {
        visits.push_back(cell);
        visits.push_back((cell * 5 + pass) % cell_count);
      }
    }
    std::uniform_int_distribution<int> points_per_visit(1, 4);
    const svmp::FE::geometry::CutQuadratureProvenance provenance{};
    for (const auto cell : visits) {
      const auto cell_dofs =
          sim.fe_system->fieldDofHandler(velocity).getCellDofs(cell);
      std::vector<svmp::FE::Real> coefficients;
      for (const auto dof : cell_dofs) {
        coefficients.push_back(
            solution[static_cast<std::size_t>(offset + dof)]);
      }
      const auto mapping = createCellGeometryMapping(mesh_access, cell);
      ASSERT_NE(mapping, nullptr);
      const int count = points_per_visit(generator);
      for (int point = 0; point < count; ++point) {
        const auto reference_point = velocityEvaluatorReferencePoint(
            identity_case.element_type, generator);
        const svmp::FE::spaces::FunctionSpace::Value xi{
            reference_point[0], reference_point[1], reference_point[2]};
        const auto expected_value =
            record.space->evaluate(xi, coefficients);
        const auto reference_jacobian =
            record.space->evaluate_jacobian(xi, coefficients);
        svmp::FE::math::Vector<svmp::FE::Real, 3> mapped_xi{};
        mapped_xi[0] = reference_point[0];
        mapped_xi[1] = reference_point[1];
        mapped_xi[2] = reference_point[2];
        const auto inverse_jacobian = mapping->jacobian_inverse(mapped_xi);
        svmp::FE::interfaces::SnapshotVectorGradient
            expected_gradient{};
        for (std::size_t component = 0u; component < 3u; ++component) {
          for (std::size_t physical = 0u; physical < 3u; ++physical) {
            for (std::size_t reference = 0u; reference < 3u; ++reference) {
              expected_gradient[component][physical] +=
                  reference_jacobian(component, reference) *
                  inverse_jacobian(reference, physical);
            }
          }
        }
        for (const auto& evaluator : evaluators) {
          const auto value =
              evaluator.value(cell, reference_point, provenance);
          const auto gradient = evaluator.physical_gradient(
              cell, reference_point, provenance);
          for (std::size_t component = 0u; component < 3u; ++component) {
            EXPECT_EQ(velocityEvaluatorBits(value[component]),
                      velocityEvaluatorBits(expected_value[component]))
                << "cell=" << cell << " component=" << component;
            for (std::size_t physical = 0u; physical < 3u; ++physical) {
              EXPECT_EQ(
                  velocityEvaluatorBits(gradient[component][physical]),
                  velocityEvaluatorBits(
                      expected_gradient[component][physical]))
                  << "cell=" << cell << " component=" << component
                  << " direction=" << physical;
            }
          }
        }
        ++compared_points;
      }
    }
  }
  EXPECT_GT(compared_points, 100u);
#endif
}

// A declared functional is evaluated at the accepted time of its record (and
// with its step), not at t = 0: the gravitational potential power declared as
// the integral of t over the liquid records 2 V at t = 2.
TEST(ApplicationDriverLevelSetWorkflows,
     AcceptedFunctionalFormsAreEvaluatedAtTheAcceptedTime)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int interface_marker = 707;
  constexpr svmp::FE::Real gamma = svmp::FE::Real{0.65};
  auto mesh = makeWorkflowBiquadraticQuadMesh();
  const auto mesh_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(
                mesh->local_mesh(), mesh_field),
            nullptr);
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/2);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(
          scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi",
      .space = scalar_space,
      .components = 1});
  const auto velocity =
      system->addField(svmp::FE::systems::FieldSpec{
          .name = "Velocity",
          .space = velocity_space,
          .components = 2});
  svmp::Physics::test::declareFunctionalGroup(*system,
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(
          interface_marker, phi, "functional_interface",
          "ApplicationDriverLevelSetWorkflows.FunctionalFixture")
          .velocityField(velocity)
          .side(svmp::FE::geometry::CutIntegrationSide::Negative)
          .coefficient("surface_tension", gamma)
          .select(svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceMethod::
                      DiscreteEnergyVolumeStationarity,
                  svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceQualification::
                      PrerequisiteOnly)
          .enable("active_volume_energy")
          .coefficient("density", svmp::FE::Real{2.0})
          .coefficient("gravitational_acceleration",
                       std::array<svmp::FE::Real, 3>{0.0, -1.0, 0.0})
          .coefficient("gravitational_reference_point",
                       std::array<svmp::FE::Real, 3>{0.0, 0.0, 0.0})
          .enable("active_volume_dissipation")
          .coefficient("dynamic_viscosity", svmp::FE::Real{0.5})
          .enable("external_pressure_power")
          .coefficient("external_pressure", svmp::FE::Real{2.5})
          .enable("endpoint_functional_power")
          .build());
  // The energy functionals the Navier-Stokes formulation declares for this
  // free surface (D49 step E3): the record logs their values.
  {
    namespace post = svmp::Physics::formulations::navier_stokes::post;
    post::FreeSurfaceEnergyStatement statement;
    statement.interface_marker = interface_marker;
    statement.active_side = svmp::FE::forms::CutVolumeSide::Negative;
    statement.velocity_field = velocity;
    statement.velocity_space = velocity_space.get();
    statement.dimension = 2;
    statement.surface_tension = gamma;
    statement.density = svmp::FE::Real{2.0};
    statement.gravitational_acceleration = {
        {svmp::FE::Real{0.0}, svmp::FE::Real{-1.0}, svmp::FE::Real{0.0}}};
    statement.dynamic_viscosity = svmp::FE::Real{0.5};
    statement.external_pressure = svmp::FE::Real{2.5};
    statement.endpoint_functional_power = true;
    bool time_scaled = false;
    for (auto& declaration : post::freeSurfaceEnergyFunctionals(statement)) {
      if (declaration.name == "free_surface.707.gravitational_potential_power") {
        declaration.form = svmp::FE::forms::FormExpr::time().dCutVolume(
            interface_marker, svmp::FE::forms::CutVolumeSide::Negative);
        time_scaled = true;
      }
      if (declaration.name == "free_surface.707.gravitational_energy") {
        using svmp::FE::forms::FormExpr;
        declaration.form = (FormExpr::time() + 2.0 * FormExpr::timeStep()).dCutVolume(
            interface_marker, svmp::FE::forms::CutVolumeSide::Negative);
      }
      svmp::FE::systems::declareFunctionalForm(*system, std::move(declaration));
    }
    ASSERT_TRUE(time_scaled);
    for (auto& measure : post::freeSurfaceWallMeasureFunctionals(
             interface_marker, gamma, post::freeSurfaceContactWallStatements(svmp::Physics::test::groupDeclarations(*system).front()))) {
      svmp::FE::systems::declareWallFunctionalForm(*system, std::move(measure));
    }
  }
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> phi_vertex_values(mesh->n_vertices(), 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    phi_vertex_values[vertex] = workflowPhi(*mesh, vertex);
  }
  const auto phi_coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      std::span<const svmp::FE::Real>(phi_vertex_values.data(),
                                      phi_vertex_values.size()),
      1u,
      "ApplicationDriver accepted functional phi");
  std::vector<svmp::FE::Real> velocity_vertex_values(
      mesh->n_vertices() * 2u, svmp::FE::Real{0.0});
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    velocity_vertex_values[2u * vertex] = svmp::FE::Real{2.0};
    velocity_vertex_values[2u * vertex + 1u] =
        svmp::FE::Real{-1.0};
  }
  const auto velocity_coefficients = projectWorkflowVertexValues(
      *system,
      velocity,
      velocity_vertex_values,
      2u,
      "ApplicationDriver accepted functional velocity");
  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(*system, phi, phi_coefficients, solution);
  writeWorkflowFieldSlice(
      *system, velocity, velocity_coefficients, solution);
  std::vector<svmp::FE::Real> previous_velocity_vertex_values(
      mesh->n_vertices() * 2u, svmp::FE::Real{0.0});
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    previous_velocity_vertex_values[2u * vertex] =
        svmp::FE::Real{1.0};
  }
  const auto previous_velocity_coefficients =
      projectWorkflowVertexValues(
          *system,
          velocity,
          previous_velocity_vertex_values,
          2u,
          "ApplicationDriver previous accepted functional velocity");
  auto previous_solution = solution;
  writeWorkflowFieldSlice(
      *system,
      velocity,
      previous_velocity_coefficients,
      previous_solution);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>functional_interface</Generated_interface_domain_id>
      <Interface_marker>707</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  const auto report = refreshActiveCutIntegrationContextFromSolution(
      sim,
      *params,
      std::span<const svmp::FE::Real>(solution.data(), solution.size()),
      lifecycle,
      "application-driver-accepted-functional-test");
  ASSERT_TRUE(report.refreshed);
  const auto accepted_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          solution,
          activeFESystemCommunicator(*sim.fe_system));
  ASSERT_NO_THROW(svmp::FE::level_set::recordInitialFunctionalGroups(
      *sim.fe_system,
      /*initial_step=*/0u,
      svmp::FE::Real{0.0},
      std::span<const svmp::FE::Real>(
          previous_solution.data(), previous_solution.size()),
      /*endpoint_work_baseline=*/true,
      /*extension_map_revision=*/std::nullopt,
      functionalGroupCoverageTexts));
  const auto attempt_law = recordedAttemptLaw(3u, 2.0, 0.5);
  ASSERT_NO_THROW(svmp::FE::level_set::recordAcceptedFunctionalGroups(
      *sim.fe_system,
      {.stamp = {.step = 3u, .time = svmp::FE::Real{2.0}, .dt = svmp::FE::Real{0.5}},
       .pre_maintenance_state_revision = accepted_state_revision,
       .state_revision = accepted_state_revision,
       .level = attempt_law.levelOrNull(),
       .law = attempt_law.lawOrNull()},
      {},
      std::span<const svmp::FE::Real>(solution.data(), solution.size()),
      std::span<const svmp::FE::Real>(
          previous_solution.data(), previous_solution.size()),
      functionalGroupCoverageTexts));
  const auto history =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history();
  ASSERT_EQ(history.size(), 2u);
  ASSERT_TRUE(rowHolds(history.front().values, GroupChannel::active_volume_qpoints));
  EXPECT_DOUBLE_EQ(
      rowValue<svmp::FE::Real>(history.front().values, GroupChannel::gravitational_potential_power),
      svmp::FE::Real{0.0});
  const svmp::FE::level_set::FunctionalGroupRecord record = history.back();
  EXPECT_DOUBLE_EQ(record.stamp.time, svmp::FE::Real{2.0});
  ASSERT_TRUE(rowHolds(record.values, GroupChannel::active_volume_qpoints));
  EXPECT_GT(rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume), 0.0);
  EXPECT_NEAR(rowValue<svmp::FE::Real>(record.values, GroupChannel::gravitational_potential_power),
              svmp::FE::Real{2.0} * rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume),
              1.0e-12);
  const std::array<std::vector<std::string_view>, 1> energy{{{"gravitational_energy"}}};
  const double volume = rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume);
  for (const auto& [time, dt] : {std::pair{3.0, 0.25}, std::pair{1.0, 0.5}}) {
    const auto expected = (time + 2.0 * dt) * volume;
    const auto candidate = evaluateDeclaredFreeSurfaceFunctionals(sim, interface_marker, energy, solution, time, dt);
    ASSERT_TRUE(candidate);
    ASSERT_EQ(candidate->size(), 1u);
    EXPECT_NEAR(candidate->front(), expected, 1e-12);
    const auto endpoint = svmp::FE::level_set::evaluateFunctionalGroups(*sim.fe_system, solution, time, dt);
    ASSERT_EQ(endpoint.size(), 1u);
    ASSERT_TRUE(rowHolds(endpoint.front().values, GroupChannel::active_volume_qpoints));
    EXPECT_NEAR(rowValue<svmp::FE::Real>(endpoint.front().values, GroupChannel::gravitational_energy), expected, 1e-12);
    const auto maintenance = levelSetMaintenanceInterfaceValues(sim, solution, time, dt, nullptr);
    ASSERT_EQ(maintenance.size(), 1u);
    ASSERT_TRUE(maintenance.front().values[MaintenanceChannel::gravitational_energy]);
    EXPECT_NEAR(*maintenance.front().values[MaintenanceChannel::gravitational_energy], expected, 1e-12);
  }
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     AcceptedFunctionalUsesAuthoritativeSnapshotAndRecordsGlobalState)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int interface_marker = 707;
  constexpr svmp::FE::Real gamma = svmp::FE::Real{0.65};
  auto mesh = makeWorkflowBiquadraticQuadMesh();
  const auto mesh_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(
                mesh->local_mesh(), mesh_field),
            nullptr);
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/2);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(
          scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi",
      .space = scalar_space,
      .components = 1});
  const auto velocity =
      system->addField(svmp::FE::systems::FieldSpec{
          .name = "Velocity",
          .space = velocity_space,
          .components = 2});
  svmp::Physics::test::declareFunctionalGroup(*system,
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(
          interface_marker, phi, "functional_interface",
          "ApplicationDriverLevelSetWorkflows.FunctionalFixture")
          .velocityField(velocity)
          .side(svmp::FE::geometry::CutIntegrationSide::Negative)
          .coefficient("surface_tension", gamma)
          .select(svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceMethod::
                      DiscreteEnergyVolumeStationarity,
                  svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceQualification::
                      PrerequisiteOnly)
          .enable("active_volume_energy")
          .coefficient("density", svmp::FE::Real{2.0})
          .coefficient("gravitational_acceleration",
                       std::array<svmp::FE::Real, 3>{0.0, -1.0, 0.0})
          .coefficient("gravitational_reference_point",
                       std::array<svmp::FE::Real, 3>{0.0, 0.0, 0.0})
          .enable("active_volume_dissipation")
          .coefficient("dynamic_viscosity", svmp::FE::Real{0.5})
          .enable("external_pressure_power")
          .coefficient("external_pressure", svmp::FE::Real{2.5})
          .enable("endpoint_functional_power")
          .build());
  // The energy functionals the Navier-Stokes formulation declares for this
  // free surface (D49 step E3): the record logs their values.
  {
    namespace post = svmp::Physics::formulations::navier_stokes::post;
    post::FreeSurfaceEnergyStatement statement;
    statement.interface_marker = interface_marker;
    statement.active_side = svmp::FE::forms::CutVolumeSide::Negative;
    statement.velocity_field = velocity;
    statement.velocity_space = velocity_space.get();
    statement.dimension = 2;
    statement.surface_tension = gamma;
    statement.density = svmp::FE::Real{2.0};
    statement.gravitational_acceleration = {
        {svmp::FE::Real{0.0}, svmp::FE::Real{-1.0}, svmp::FE::Real{0.0}}};
    statement.dynamic_viscosity = svmp::FE::Real{0.5};
    statement.external_pressure = svmp::FE::Real{2.5};
    statement.endpoint_functional_power = true;
    for (auto& declaration : post::freeSurfaceEnergyFunctionals(statement)) {
      svmp::FE::systems::declareFunctionalForm(*system, std::move(declaration));
    }
    for (auto& measure : post::freeSurfaceWallMeasureFunctionals(
             interface_marker, gamma, post::freeSurfaceContactWallStatements(svmp::Physics::test::groupDeclarations(*system).front()))) {
      svmp::FE::systems::declareWallFunctionalForm(*system, std::move(measure));
    }
  }
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> phi_vertex_values(mesh->n_vertices(), 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    phi_vertex_values[vertex] = workflowPhi(*mesh, vertex);
  }
  const auto phi_coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      std::span<const svmp::FE::Real>(phi_vertex_values.data(),
                                      phi_vertex_values.size()),
      1u,
      "ApplicationDriver accepted functional phi");
  std::vector<svmp::FE::Real> velocity_vertex_values(
      mesh->n_vertices() * 2u, svmp::FE::Real{0.0});
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    velocity_vertex_values[2u * vertex] = svmp::FE::Real{2.0};
    velocity_vertex_values[2u * vertex + 1u] =
        svmp::FE::Real{-1.0};
  }
  const auto velocity_coefficients = projectWorkflowVertexValues(
      *system,
      velocity,
      velocity_vertex_values,
      2u,
      "ApplicationDriver accepted functional velocity");
  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(*system, phi, phi_coefficients, solution);
  writeWorkflowFieldSlice(
      *system, velocity, velocity_coefficients, solution);
  std::vector<svmp::FE::Real> previous_velocity_vertex_values(
      mesh->n_vertices() * 2u, svmp::FE::Real{0.0});
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    previous_velocity_vertex_values[2u * vertex] =
        svmp::FE::Real{1.0};
  }
  const auto previous_velocity_coefficients =
      projectWorkflowVertexValues(
          *system,
          velocity,
          previous_velocity_vertex_values,
          2u,
          "ApplicationDriver previous accepted functional velocity");
  auto previous_solution = solution;
  writeWorkflowFieldSlice(
      *system,
      velocity,
      previous_velocity_coefficients,
      previous_solution);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>functional_interface</Generated_interface_domain_id>
      <Interface_marker>707</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  const auto report = refreshActiveCutIntegrationContextFromSolution(
      sim,
      *params,
      std::span<const svmp::FE::Real>(solution.data(), solution.size()),
      lifecycle,
      "application-driver-accepted-functional-test");
  ASSERT_TRUE(report.refreshed);
  const auto current_functionals =
      svmp::FE::level_set::functionalGroupLayouts(*sim.fe_system);
  const auto maintenance_functionals =
      levelSetMaintenanceInterfaceValues(sim, solution, 0.0, 0.0, nullptr);
  ASSERT_EQ(maintenance_functionals.size(), 1u);
  EXPECT_EQ(
      maintenance_functionals.front().snapshot_revision,
      current_functionals.front()
          .geometry_revision.snapshot_revision_key);
  EXPECT_EQ(
      maintenance_functionals.front().mesh_topology_revision,
      current_functionals.front()
          .geometry_revision.mesh_topology_revision);
  EXPECT_NE(
      maintenance_functionals.front().cut_topology_revision, 0u);
  ASSERT_TRUE(
      maintenance_functionals.front().values[MaintenanceChannel::kinetic_energy].has_value());
  ASSERT_TRUE(
      maintenance_functionals.front()
          .values[MaintenanceChannel::gravitational_energy].has_value());
  ASSERT_TRUE(
      maintenance_functionals.front()
          .values[MaintenanceChannel::gravitational_potential_power].has_value());
  ASSERT_TRUE(
      maintenance_functionals.front()
          .values[MaintenanceChannel::modeled_stored_energy].has_value());
  ASSERT_TRUE(
      maintenance_functionals.front()
          .values[MaintenanceChannel::surface_wall_potential_power].has_value());
  ASSERT_TRUE(
      maintenance_functionals.front()
          .values[MaintenanceChannel::bulk_viscous_dissipation_rate].has_value());
  ASSERT_TRUE(
      maintenance_functionals.front()
          .values[MaintenanceChannel::external_pressure_power].has_value());
  EXPECT_NEAR(
      *maintenance_functionals.front().values[MaintenanceChannel::kinetic_energy],
      svmp::FE::Real{5.0} *
          maintenance_functionals.front().values[MaintenanceChannel::active_measure].value(),
      1.0e-13);
  EXPECT_NEAR(
      *maintenance_functionals.front()
           .values[MaintenanceChannel::gravitational_potential_power],
      svmp::FE::Real{-2.0} *
          maintenance_functionals.front().values[MaintenanceChannel::active_measure].value(),
      1.0e-13);
  EXPECT_NEAR(
      *maintenance_functionals.front().values[MaintenanceChannel::modeled_stored_energy],
      *maintenance_functionals.front().values[MaintenanceChannel::kinetic_energy] +
          *maintenance_functionals.front().values[MaintenanceChannel::gravitational_energy] +
          maintenance_functionals.front().values[MaintenanceChannel::surface_energy].value() +
          maintenance_functionals.front().values[MaintenanceChannel::young_wall_energy].value(),
      1.0e-13);
  EXPECT_NEAR(
      *maintenance_functionals.front()
           .values[MaintenanceChannel::surface_wall_potential_power],
      svmp::FE::Real{0.0},
      1.0e-13);
  EXPECT_NEAR(
      *maintenance_functionals.front()
           .values[MaintenanceChannel::bulk_viscous_dissipation_rate],
      svmp::FE::Real{0.0},
      1.0e-13);
  EXPECT_TRUE(std::isfinite(
      *maintenance_functionals.front().values[MaintenanceChannel::external_pressure_power]));
  const auto accepted_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          solution,
          activeFESystemCommunicator(*sim.fe_system));
  const auto previous_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          previous_solution,
          activeFESystemCommunicator(*sim.fe_system));
  const auto previous_velocity_revision =
      collectiveFieldRevision(
          *sim.fe_system,
          velocity,
          previous_solution,
          activeFESystemCommunicator(*sim.fe_system),
          {.slice_outside_state =
               "[svMultiPhysics::Application] ApplicationDriver previous velocity revision field slice is outside the FE-ordered solution.",
           .divergence =
               svmp::FE::level_set::kMaintenanceAlgebraicRevisionDivergenceText});
  const auto endpoint_velocity_revision =
      collectiveFieldRevision(
          *sim.fe_system,
          velocity,
          solution,
          activeFESystemCommunicator(*sim.fe_system),
          {.slice_outside_state =
               "[svMultiPhysics::Application] ApplicationDriver endpoint velocity revision field slice is outside the FE-ordered solution.",
           .divergence =
               svmp::FE::level_set::kMaintenanceAlgebraicRevisionDivergenceText});
  ASSERT_NO_THROW(svmp::FE::level_set::recordInitialFunctionalGroups(
      *sim.fe_system,
      /*initial_step=*/0u,
      svmp::FE::Real{0.0},
      std::span<const svmp::FE::Real>(
          previous_solution.data(), previous_solution.size()),
      /*endpoint_work_baseline=*/true,
      /*extension_map_revision=*/std::nullopt,
      functionalGroupCoverageTexts));
  const auto baseline_history =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history();
  ASSERT_EQ(baseline_history.size(), 1u);
  const svmp::FE::level_set::FunctionalGroupRecord baseline = baseline_history.front();
  EXPECT_EQ(baseline.stamp.step, 0u);
  EXPECT_DOUBLE_EQ(baseline.stamp.time, svmp::FE::Real{0.0});
  EXPECT_DOUBLE_EQ(baseline.stamp.dt, svmp::FE::Real{0.0});
  EXPECT_EQ(
      baseline.pre_maintenance_state_revision,
      previous_state_revision);
  EXPECT_EQ(baseline.state_revision, previous_state_revision);
  EXPECT_NE(baseline.cut_topology_revision, 0u);
  ASSERT_TRUE(rowHolds(baseline.values, GroupChannel::endpoint_liquid_volume_power));
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(baseline.values, GroupChannel::endpoint_total_functional_power),
      svmp::FE::Real{0.0},
      1.0e-13);
  ASSERT_TRUE(rowHolds(baseline.values, GroupChannel::active_volume_qpoints));
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(baseline.values, GroupChannel::gravitational_potential_power),
      svmp::FE::Real{0.0},
      1.0e-13);
  ASSERT_TRUE(rowHolds(baseline.values, GroupChannel::active_volume_dissipation_qpoints));
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(baseline.values, GroupChannel::bulk_viscous_dissipation_rate),
      svmp::FE::Real{0.0},
      1.0e-13);
  ASSERT_TRUE(rowHolds(baseline.values, GroupChannel::exterior_pressure_surface_qpoints));
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(baseline.values, GroupChannel::exterior_pressure_surface_area),
      rowValue<svmp::FE::Real>(baseline.values, GroupChannel::liquid_gas_area),
      1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(baseline.values, GroupChannel::exterior_pressure_power),
      -svmp::FE::Real{2.5} *
          rowValue<svmp::FE::Real>(baseline.values, GroupChannel::exterior_pressure_outward_liquid_flux_rate),
      1.0e-13);
  ASSERT_TRUE(rowHolds(baseline.values, GroupChannel::energy_law_previous_velocity_revision));
  EXPECT_EQ(
      rowValue<std::uint64_t>(baseline.values, GroupChannel::energy_law_previous_velocity_revision),
      previous_velocity_revision);
  EXPECT_EQ(
      rowValue<std::uint64_t>(baseline.values, GroupChannel::energy_law_endpoint_velocity_revision),
      previous_velocity_revision);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(baseline.values, GroupChannel::energy_law_kinetic_before_on_sample_domain),
      rowValue<svmp::FE::Real>(baseline.values, GroupChannel::kinetic_energy),
      1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(baseline.values, GroupChannel::energy_law_kinetic_after),
      rowValue<svmp::FE::Real>(baseline.values, GroupChannel::kinetic_energy),
      1.0e-13);
  EXPECT_DOUBLE_EQ(
      rowValue<svmp::FE::Real>(baseline.values, GroupChannel::energy_law_step_integrated_inertia_work),
      svmp::FE::Real{0.0});
  EXPECT_DOUBLE_EQ(
      rowValue<svmp::FE::Real>(baseline.values, GroupChannel::energy_law_time_discretization_loss),
      svmp::FE::Real{0.0});
  EXPECT_DOUBLE_EQ(
      rowValue<svmp::FE::Real>(baseline.values, GroupChannel::energy_law_kinetic_identity_residual),
      svmp::FE::Real{0.0});
  bool backward_euler_kinetic_work_bound = false;
  const auto attempt_law = recordedAttemptLaw(3u, 0.15, 0.05);
  ASSERT_NO_THROW(svmp::FE::level_set::recordAcceptedFunctionalGroups(
      *sim.fe_system,
      {.stamp = {.step = 3u, .time = svmp::FE::Real{0.15}, .dt = svmp::FE::Real{0.05}},
       .pre_maintenance_state_revision = accepted_state_revision,
       .state_revision = accepted_state_revision,
       .level = attempt_law.levelOrNull(),
       .law = attempt_law.lawOrNull()},
      {},
      std::span<const svmp::FE::Real>(
          solution.data(), solution.size()),
      std::span<const svmp::FE::Real>(
          previous_solution.data(), previous_solution.size()),
      functionalGroupCoverageTexts,
      &backward_euler_kinetic_work_bound));
  EXPECT_TRUE(backward_euler_kinetic_work_bound);

  const auto history = svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history();
  ASSERT_EQ(history.size(), 2u);
  const svmp::FE::level_set::FunctionalGroupRecord record = history.back();
  EXPECT_EQ(record.stamp.step, 3u);
  EXPECT_EQ(
      record.pre_maintenance_state_revision,
      accepted_state_revision);
  EXPECT_EQ(record.state_revision, accepted_state_revision);
  EXPECT_NE(record.cut_topology_revision, 0u);
  EXPECT_TRUE(record.geometry_revision.complete());
  EXPECT_EQ(record.geometry_revision.interface_marker, interface_marker);
  EXPECT_EQ(record.geometry_revision.domain_id, "functional_interface");
  EXPECT_GT(rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume), 0.0);
  EXPECT_GT(rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_gas_area), 0.0);
  EXPECT_NEAR(rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_gas_surface_energy),
              gamma * rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_gas_area),
              1.0e-13);
  EXPECT_NEAR(rowValue<svmp::FE::Real>(record.values, GroupChannel::total_potential),
              rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_gas_surface_energy),
              1.0e-13);
  ASSERT_TRUE(rowHolds(record.values, GroupChannel::endpoint_liquid_volume_power));
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::endpoint_total_functional_power),
      svmp::FE::Real{0.0},
      1.0e-13);
  ASSERT_TRUE(rowHolds(record.values, GroupChannel::active_volume_qpoints));
  ASSERT_TRUE(rowHolds(record.values, GroupChannel::active_volume_dissipation_qpoints));
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::active_volume_dissipation_liquid_measure),
      rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume),
      1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::bulk_viscous_dissipation_rate),
      svmp::FE::Real{0.0},
      1.0e-13);
  ASSERT_TRUE(rowHolds(record.values, GroupChannel::exterior_pressure_surface_qpoints));
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::exterior_pressure_surface_area),
      rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_gas_area),
      1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::exterior_pressure_power),
      -svmp::FE::Real{2.5} *
          rowValue<svmp::FE::Real>(record.values, GroupChannel::exterior_pressure_outward_liquid_flux_rate),
      1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::active_volume_liquid_measure),
      rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume),
      1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::kinetic_energy),
      svmp::FE::Real{5.0} * rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume),
      1.0e-13);
  EXPECT_TRUE(
      std::isfinite(
          rowValue<svmp::FE::Real>(record.values, GroupChannel::gravitational_energy)));
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::gravitational_potential_power),
      svmp::FE::Real{-2.0} *
          rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume),
      1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::active_volume_total_energy),
      rowValue<svmp::FE::Real>(record.values, GroupChannel::kinetic_energy) +
          rowValue<svmp::FE::Real>(record.values, GroupChannel::gravitational_energy),
      1.0e-13);
  ASSERT_TRUE(rowHolds(record.values, GroupChannel::energy_law_previous_velocity_revision));
  EXPECT_EQ(
      rowValue<std::uint64_t>(record.values, GroupChannel::energy_law_previous_velocity_revision),
      previous_velocity_revision);
  EXPECT_EQ(
      rowValue<std::uint64_t>(record.values, GroupChannel::energy_law_endpoint_velocity_revision),
      endpoint_velocity_revision);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::energy_law_kinetic_before_on_sample_domain),
      rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume),
      1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::energy_law_kinetic_after),
      svmp::FE::Real{5.0} * rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume),
      1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::energy_law_kinetic_change_on_sample_domain),
      svmp::FE::Real{4.0} * rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume),
      1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::energy_law_step_integrated_inertia_work),
      svmp::FE::Real{6.0} * rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume),
      1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::energy_law_time_discretization_loss),
      svmp::FE::Real{2.0} * rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume),
      1.0e-13);
  EXPECT_NEAR(
      rowValue<svmp::FE::Real>(record.values, GroupChannel::energy_law_kinetic_identity_residual),
      svmp::FE::Real{0.0},
      1.0e-13);
  // The logged copies are the declared forms on the accepted state, bit for
  // bit; the backward-Euler work evaluates the kinetic form on the previous
  // state and on the step change, and the copies of the volume agree.
  {
    namespace systems = svmp::FE::systems;
    const systems::CollectiveCommunicator comm(
        activeFESystemCommunicator(*sim.fe_system));
    const std::string prefix =
        "free_surface." + std::to_string(interface_marker) + ".";
    const auto declared_value = [&](std::string_view quantity,
                                    std::span<const svmp::FE::Real> u) {
      const auto found =
          systems::functionalForm(*sim.fe_system, prefix, quantity);
      EXPECT_TRUE(found.has_value()) << prefix << quantity;
      if (!found.has_value()) {
        return std::numeric_limits<svmp::FE::Real>::quiet_NaN();
      }
      systems::SystemStateView view;
      view.u = u;
      const std::vector<svmp::FE::forms::FormExpr> forms{*found};
      return systems::evaluateFunctionalForms(
                 *sim.fe_system, forms, view, comm)
          .front()
          .value;
    };
    const std::span<const svmp::FE::Real> accepted(
        solution.data(), solution.size());
    std::vector<svmp::FE::Real> change(solution.size());
    for (std::size_t i = 0; i < change.size(); ++i) {
      change[i] = solution[i] - previous_solution[i];
    }
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume),
              declared_value("liquid_volume", accepted));
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_gas_area),
              declared_value("liquid_gas_area", accepted));
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_gas_surface_energy),
              declared_value("liquid_gas_surface_energy", accepted));
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values, GroupChannel::kinetic_energy),
              declared_value("kinetic_energy", accepted));
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values, GroupChannel::gravitational_energy),
              declared_value("gravitational_energy", accepted));
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values, GroupChannel::gravitational_potential_power),
              declared_value("gravitational_potential_power", accepted));
    EXPECT_EQ(
        rowValue<svmp::FE::Real>(record.values, GroupChannel::bulk_viscous_dissipation_rate),
        declared_value("bulk_viscous_dissipation_rate", accepted));
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values, GroupChannel::exterior_pressure_power),
              declared_value("external_pressure_power", accepted));
    EXPECT_EQ(
        rowValue<svmp::FE::Real>(record.values, GroupChannel::exterior_pressure_outward_liquid_flux_rate),
        declared_value("liquid_volume_flux", accepted));
    EXPECT_EQ(
        rowValue<svmp::FE::Real>(record.values, GroupChannel::endpoint_liquid_volume_power),
        declared_value("liquid_volume_rate", accepted));
    EXPECT_EQ(
        rowValue<svmp::FE::Real>(record.values, GroupChannel::endpoint_liquid_gas_area_power),
        declared_value("liquid_gas_area_rate", accepted));
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values, GroupChannel::active_volume_liquid_measure),
              rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume));
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values, GroupChannel::active_volume_dissipation_liquid_measure),
              rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_volume));
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values, GroupChannel::exterior_pressure_surface_area),
              rowValue<svmp::FE::Real>(record.values, GroupChannel::liquid_gas_area));
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values, GroupChannel::energy_law_kinetic_after),
              rowValue<svmp::FE::Real>(record.values, GroupChannel::kinetic_energy));
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values,
                                       GroupChannel::energy_law_kinetic_before_on_sample_domain),
              declared_value("kinetic_energy",
                             std::span<const svmp::FE::Real>(
                                 previous_solution.data(),
                                 previous_solution.size())));
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values, GroupChannel::energy_law_time_discretization_loss),
              declared_value("kinetic_energy",
                             std::span<const svmp::FE::Real>(
                                 change.data(), change.size())));
    EXPECT_EQ(rowValue<svmp::FE::Real>(record.values, GroupChannel::energy_law_step_integrated_inertia_work),
              rowValue<svmp::FE::Real>(record.values,
                                       GroupChannel::energy_law_kinetic_change_on_sample_domain) +
                  rowValue<svmp::FE::Real>(record.values, GroupChannel::energy_law_time_discretization_loss));
  }
  ASSERT_NO_THROW(svmp::FE::level_set::recordAcceptedFunctionalGroups(
      *sim.fe_system,
      {.stamp = {.step = 3u, .time = svmp::FE::Real{0.15}, .dt = svmp::FE::Real{0.05}},
       .pre_maintenance_state_revision = accepted_state_revision,
       .state_revision = accepted_state_revision,
       .level = attempt_law.levelOrNull(),
       .law = attempt_law.lawOrNull()},
      {},
      std::span<const svmp::FE::Real>(
          solution.data(), solution.size()),
      std::span<const svmp::FE::Real>(
          previous_solution.data(), previous_solution.size()),
      functionalGroupCoverageTexts));
  EXPECT_EQ(svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history().size(), 2u);

  // The kinetic-work pairing is energy-ledger bookkeeping: a step whose
  // previous velocity is not the recorded endpoint (as after a cut-topology
  // change that re-projects it) is recorded without the pairing, reported,
  // and the run continues.
  backward_euler_kinetic_work_bound = true;
  const auto step_four_law = recordedAttemptLaw(4u, 0.2, 0.05);
  ASSERT_NO_THROW(svmp::FE::level_set::recordAcceptedFunctionalGroups(
      *sim.fe_system,
      {.stamp = {.step = 4u, .time = svmp::FE::Real{0.2}, .dt = svmp::FE::Real{0.05}},
       .pre_maintenance_state_revision = accepted_state_revision,
       .state_revision = accepted_state_revision,
       .level = step_four_law.levelOrNull(),
       .law = step_four_law.lawOrNull()},
      {},
      std::span<const svmp::FE::Real>(
          solution.data(), solution.size()),
      std::span<const svmp::FE::Real>(
          previous_solution.data(), previous_solution.size()),
      functionalGroupCoverageTexts,
      &backward_euler_kinetic_work_bound));
  EXPECT_FALSE(backward_euler_kinetic_work_bound);
  const auto unbound_history =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history();
  ASSERT_EQ(unbound_history.size(), 3u);
  EXPECT_EQ(unbound_history.back().stamp.step, 4u);
  ASSERT_TRUE(rowHolds(unbound_history.back().values, GroupChannel::energy_law_previous_velocity_revision));
  EXPECT_EQ(
      rowValue<std::uint64_t>(unbound_history.back().values,
                              GroupChannel::energy_law_previous_velocity_revision),
      previous_velocity_revision);
  EXPECT_NE(
      rowValue<std::uint64_t>(unbound_history.back().values,
                              GroupChannel::energy_law_previous_velocity_revision),
      endpoint_velocity_revision);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     StaticCapillaryHistoryStagingSynchronizesStationaryFieldsOnly)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeWorkflowTriangleMesh();
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Triangle3,
      /*order=*/1);
  svmp::FE::systems::FESystem system(mesh);
  const auto phi = system.addField(
      svmp::FE::systems::FieldSpec{
          .name = "phi",
          .space = scalar_space,
          .components = 1});
  const auto pressure = system.addField(
      svmp::FE::systems::FieldSpec{
          .name = "Pressure",
          .space = scalar_space,
          .components = 1});
  const auto passive = system.addField(
      svmp::FE::systems::FieldSpec{
          .name = "passive",
          .space = scalar_space,
          .components = 1});
  ASSERT_NO_THROW(system.setup({}));

  std::unique_ptr<svmp::FE::backends::BackendFactory> factory;
  try {
    factory =
        svmp::FE::backends::BackendFactory::create(
            svmp::FE::backends::BackendKind::Eigen);
  } catch (const std::exception&) {
    GTEST_SKIP() << "Requires the Eigen FE backend.";
  }
  ASSERT_NE(factory, nullptr);
  auto history =
      svmp::FE::timestepping::TimeHistory::allocate(
          *factory,
          system.dofHandler().getNumDofs(),
          /*history_depth=*/2,
          /*allocate_second_order_state=*/true);

  const auto solution_size = static_cast<std::size_t>(
      system.dofHandler().getNumDofs());
  const auto phi_offset = static_cast<std::size_t>(
      system.fieldDofOffset(phi));
  const auto phi_count = static_cast<std::size_t>(
      system.fieldDofHandler(phi).getNumDofs());
  const auto pressure_offset = static_cast<std::size_t>(
      system.fieldDofOffset(pressure));
  const auto pressure_count = static_cast<std::size_t>(
      system.fieldDofHandler(pressure).getNumDofs());
  const auto passive_offset = static_cast<std::size_t>(
      system.fieldDofOffset(passive));
  const auto passive_count = static_cast<std::size_t>(
      system.fieldDofHandler(passive).getNumDofs());
  const auto make_state =
      [&](svmp::FE::Real phi_base,
          svmp::FE::Real pressure_base,
          svmp::FE::Real passive_base) {
        std::vector<svmp::FE::Real> values(
            solution_size, 0.0);
        for (std::size_t i = 0u; i < phi_count; ++i) {
          values[phi_offset + i] =
              phi_base + static_cast<svmp::FE::Real>(i);
        }
        for (std::size_t i = 0u;
             i < pressure_count;
             ++i) {
          values[pressure_offset + i] =
              pressure_base +
              static_cast<svmp::FE::Real>(i);
        }
        for (std::size_t i = 0u;
             i < passive_count;
             ++i) {
          values[passive_offset + i] =
              passive_base +
              static_cast<svmp::FE::Real>(i);
        }
        return values;
      };

  const auto current = make_state(1.0, 10.0, 100.0);
  const auto previous = make_state(4.0, 20.0, 200.0);
  const auto older = make_state(7.0, 30.0, 300.0);
  const auto certified = make_state(40.0, 50.0, 500.0);
  const auto rate = make_state(3.0, 60.0, 600.0);
  const auto acceleration = make_state(6.0, 70.0, 700.0);
  scatterFeOrderedSolution(history.u(), current);
  scatterFeOrderedSolution(history.uPrev(), previous);
  scatterFeOrderedSolution(history.uPrev2(), older);
  scatterFeOrderedSolution(history.uDot(), rate);
  scatterFeOrderedSolution(history.uDDot(), acceleration);
  const std::array<std::vector<svmp::FE::Real>, 2>
      preserved_history{previous, older};

  auto invalid_preserved_history = preserved_history;
  invalid_preserved_history.back().pop_back();
  EXPECT_THROW(
      stageStaticCapillaryHistoryForPublication(
          system,
          phi,
          pressure,
          certified,
          invalid_preserved_history,
          history),
      std::runtime_error);
  EXPECT_EQ(
      gatherFeOrderedSolution(history.u()),
      current);
  EXPECT_EQ(
      gatherFeOrderedSolution(history.uPrev()),
      previous);
  EXPECT_EQ(
      gatherFeOrderedSolution(history.uPrev2()),
      older);
  EXPECT_EQ(
      gatherFeOrderedSolution(history.uDot()),
      rate);
  EXPECT_EQ(
      gatherFeOrderedSolution(history.uDDot()),
      acceleration);

  ASSERT_NO_THROW(
      stageStaticCapillaryHistoryForPublication(
          system,
          phi,
          pressure,
          certified,
          preserved_history,
          history));

  auto expected_previous = previous;
  auto expected_older = older;
  std::copy(
      certified.begin() +
          static_cast<std::ptrdiff_t>(phi_offset),
      certified.begin() +
          static_cast<std::ptrdiff_t>(
              phi_offset + phi_count),
      expected_previous.begin() +
          static_cast<std::ptrdiff_t>(phi_offset));
  std::copy(
      certified.begin() +
          static_cast<std::ptrdiff_t>(phi_offset),
      certified.begin() +
          static_cast<std::ptrdiff_t>(
              phi_offset + phi_count),
      expected_older.begin() +
          static_cast<std::ptrdiff_t>(phi_offset));
  std::copy(
      certified.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset),
      certified.begin() +
          static_cast<std::ptrdiff_t>(
              pressure_offset + pressure_count),
      expected_previous.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset));
  std::copy(
      certified.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset),
      certified.begin() +
          static_cast<std::ptrdiff_t>(
              pressure_offset + pressure_count),
      expected_older.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset));
  auto expected_rate = rate;
  auto expected_acceleration = acceleration;
  std::fill(
      expected_rate.begin() +
          static_cast<std::ptrdiff_t>(phi_offset),
      expected_rate.begin() +
          static_cast<std::ptrdiff_t>(
              phi_offset + phi_count),
      0.0);
  std::fill(
      expected_acceleration.begin() +
          static_cast<std::ptrdiff_t>(phi_offset),
      expected_acceleration.begin() +
          static_cast<std::ptrdiff_t>(
              phi_offset + phi_count),
      0.0);
  std::fill(
      expected_rate.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset),
      expected_rate.begin() +
          static_cast<std::ptrdiff_t>(
              pressure_offset + pressure_count),
      0.0);
  std::fill(
      expected_acceleration.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset),
      expected_acceleration.begin() +
          static_cast<std::ptrdiff_t>(
              pressure_offset + pressure_count),
      0.0);

  EXPECT_EQ(
      gatherFeOrderedSolution(history.u()),
      certified);
  EXPECT_EQ(
      gatherFeOrderedSolution(history.uPrev()),
      expected_previous);
  EXPECT_EQ(
      gatherFeOrderedSolution(history.uPrev2()),
      expected_older);
  EXPECT_EQ(
      gatherFeOrderedSolution(history.uDot()),
      expected_rate);
  EXPECT_EQ(
      gatherFeOrderedSolution(history.uDDot()),
      expected_acceleration);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     StaticCapillaryInitializationRollsBackWhenPressureCertificateIsUnavailable)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int interface_marker = 708;
  auto mesh = makeWorkflowTriangleMesh();
  const auto mesh_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  ASSERT_NE(
      svmp::MeshFields::field_data_as<svmp::real_t>(
          mesh->local_mesh(), mesh_field),
      nullptr);

  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Triangle3,
      /*order=*/1);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(
          scalar_space, 2);
  auto system =
      std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "phi",
          .space = scalar_space,
          .components = 1});
  const auto passive = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "passive",
          .space = scalar_space,
          .components = 1});
  const auto velocity = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "synthetic_velocity",
          .space = velocity_space,
          .components = 2});
  application_test::declared_free_surface_functionals::declareFreeSurfaceFunctionalWithForms(
      *system,
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(
          interface_marker, phi, "static_capillary_rollback",
          "ApplicationDriverLevelSetWorkflows.StaticCapillaryRollback")
          .velocityField(velocity)
          .side(svmp::FE::geometry::CutIntegrationSide::Negative)
          .coefficient("surface_tension", svmp::FE::Real{1.0})
          .select(svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceMethod::
                      DiscreteEnergyVolumeStationarity,
                  svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceQualification::
                      PrerequisiteOnly)
          .enable("active_volume_energy")
          .coefficient("density", svmp::FE::Real{1.0})
          .coefficient("gravitational_acceleration",
                       std::array<svmp::FE::Real, 3>{0.0, 0.0, 0.0})
          .coefficient("gravitational_reference_point",
                       std::array<svmp::FE::Real, 3>{0.0, 0.0, 0.0})
          .enable("static_conservative_body_force_complete")
          .build(),
      velocity_space.get(),
      /*dimension=*/2);
  // The production residual is intentionally empty. The acceptance probe can
  // assemble it, but the physical pressure/surface diagnostic operators are
  // absent and must make the static initializer fail closed.
  system->addOperator("equations");
  ASSERT_NO_THROW(system->setup({}));

  const std::vector<svmp::FE::Real> phi_vertex_values{
      -0.25, 0.75, -0.25};
  const auto phi_coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      phi_vertex_values,
      /*components=*/1u,
      "ApplicationDriver static capillary rollback phi");
  std::vector<svmp::FE::Real> passive_coefficients(
      static_cast<std::size_t>(
          system->fieldDofHandler(passive).getNumDofs()),
      0.0);
  for (std::size_t i = 0u;
       i < passive_coefficients.size();
       ++i) {
    passive_coefficients[i] =
        10.0 + static_cast<svmp::FE::Real>(i);
  }
  std::vector<svmp::FE::Real> current(
      static_cast<std::size_t>(
          system->dofHandler().getNumDofs()),
      0.0);
  writeWorkflowFieldSlice(
      *system, phi, phi_coefficients, current);
  writeWorkflowFieldSlice(
      *system, passive, passive_coefficients, current);
  auto previous = current;
  auto older = current;
  const auto passive_offset = static_cast<std::size_t>(
      system->fieldDofOffset(passive));
  for (std::size_t i = 0u;
       i < passive_coefficients.size();
       ++i) {
    previous[passive_offset + i] += 20.0;
    older[passive_offset + i] += 40.0;
  }

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  try {
    sim.backend =
        svmp::FE::backends::BackendFactory::create(
            svmp::FE::backends::BackendKind::Eigen);
  } catch (const std::exception&) {
    GTEST_SKIP() << "Requires the Eigen FE backend.";
  }
  ASSERT_NE(sim.backend, nullptr);
  svmp::FE::backends::SolverOptions linear_options;
  linear_options.method =
      svmp::FE::backends::SolverMethod::GMRES;
  linear_options.preconditioner =
      svmp::FE::backends::PreconditionerType::Diagonal;
  sim.linear_solver =
      sim.backend->createLinearSolver(linear_options);
  ASSERT_NE(sim.linear_solver, nullptr);
  auto allocated_history =
      svmp::FE::timestepping::TimeHistory::allocate(
          *sim.backend,
          sim.fe_system->dofHandler().getNumDofs(),
          /*history_depth=*/2,
          /*allocate_second_order_state=*/true);
  sim.time_history =
      std::make_unique<
          svmp::FE::timestepping::TimeHistory>(
          std::move(allocated_history));
  sim.time_history->setTime(0.2);
  sim.time_history->setDt(0.1);
  sim.time_history->setPrevDt(0.1);
  scatterFeOrderedSolution(sim.time_history->u(), current);
  scatterFeOrderedSolution(
      sim.time_history->uPrev(), previous);
  scatterFeOrderedSolution(
      sim.time_history->uPrev2(), older);
  std::vector<svmp::FE::Real> rate(
      current.size(), svmp::FE::Real{3.0});
  std::vector<svmp::FE::Real> acceleration(
      current.size(), svmp::FE::Real{4.0});
  scatterFeOrderedSolution(
      sim.time_history->uDot(), rate);
  scatterFeOrderedSolution(
      sim.time_history->uDDot(), acceleration);

  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Enable_static_capillary_equilibrium_initialization>true</Enable_static_capillary_equilibrium_initialization>
    <Static_capillary_projected_gradient_tolerance>1.0e100</Static_capillary_projected_gradient_tolerance>
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>static_capillary_rollback</Generated_interface_domain_id>
      <Interface_marker>708</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  auto requests = legacyMaintenanceRequestsForTest(*params);
  ASSERT_EQ(requests.size(), 1u);
  const auto configured_before_initialization = *requests.front().configuration;
  EXPECT_FALSE(requests.front().runtime.measured_static_capillary_target.has_value());
  ASSERT_TRUE(
      requests.front().configuration->static_capillary_equilibrium_enabled);
  ASSERT_TRUE(requests.front().configuration->volume_cut_request.has_value());

  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle
      lifecycle;
  ActiveCutContextRefreshCache refresh_cache;
  const auto initial_report =
      refreshActiveCutIntegrationContextCached(
          sim,
          *params,
          sim.time_history->u(),
          lifecycle,
          refresh_cache,
          "application-driver-static-capillary-rollback-initial");
  ASSERT_TRUE(initial_report.refreshed);
  ASSERT_NE(initial_report.topology_key, 0u);
  const auto* initial_context =
      sim.fe_system->cutIntegrationContext();
  ASSERT_NE(initial_context, nullptr);
  const auto lifecycle_revision = lifecycle.valueRevision();
  const auto refresh_cache_before = refresh_cache;
  const auto* mesh_phi_data_before =
      static_cast<const double*>(
          mesh->field_data(mesh_field));
  ASSERT_NE(mesh_phi_data_before, nullptr);
  const auto mesh_phi_count =
      mesh->field_components(mesh_field) *
      mesh->field_entity_count(mesh_field);
  const std::vector<double> mesh_phi_before(
      mesh_phi_data_before,
      mesh_phi_data_before + mesh_phi_count);

  // Exercise the incomplete body-force preflight on the complete application
  // transaction, then restore this synthetic declaration so the original
  // diagnostic rollback case below retains its exact purpose.
  auto declarations =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).declarations();
  ASSERT_EQ(declarations.size(), 1u);
  namespace post = svmp::Physics::formulations::navier_stokes::post;
  auto& mutable_declaration = const_cast<
      svmp::FE::level_set::FunctionalGroupDeclaration&>(
      declarations.front());
  const bool saved_body_force_contract =
      (mutable_declaration.switches & post::static_conservative_body_force_switch) != 0u;
  ASSERT_TRUE(saved_body_force_contract);
  mutable_declaration.switches &= ~std::uint32_t{post::static_conservative_body_force_switch};
  const auto target_volume_before_body_force_rejection =
      effectiveStaticCapillaryEquilibriumOptions(requests.front()).target_active_measure;
  const auto functional_history_size_before_body_force_rejection =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history().size();
  std::string body_force_failure;
  try {
    (void)initializeDiscreteStaticCapillaryEquilibrium(
        sim,
        *params,
        requests,
        lifecycle,
        refresh_cache);
  } catch (const std::runtime_error& error) {
    body_force_failure = error.what();
  }
  EXPECT_NE(
      body_force_failure.find(
          "requires an active-volume energy declaration whose gravitational acceleration is the complete velocity-independent body acceleration"),
      std::string::npos)
      << body_force_failure;
  EXPECT_FALSE(
      requests.front().runtime.static_capillary_equilibrium_initialized);
  EXPECT_DOUBLE_EQ(
      effectiveStaticCapillaryEquilibriumOptions(requests.front()).target_active_measure,
      target_volume_before_body_force_rejection);
  EXPECT_EQ(
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history().size(),
      functional_history_size_before_body_force_rejection);
  EXPECT_EQ(gatherFeOrderedSolution(sim.time_history->u()), current);
  EXPECT_EQ(gatherFeOrderedSolution(sim.time_history->uPrev()), previous);
  EXPECT_EQ(gatherFeOrderedSolution(sim.time_history->uPrev2()), older);
  EXPECT_EQ(gatherFeOrderedSolution(sim.time_history->uDot()), rate);
  EXPECT_EQ(gatherFeOrderedSolution(sim.time_history->uDDot()), acceleration);
  EXPECT_EQ(sim.fe_system->cutIntegrationContext(), initial_context);
  EXPECT_EQ(lifecycle.valueRevision(), lifecycle_revision);
  EXPECT_EQ(refresh_cache.topology_key, refresh_cache_before.topology_key);
  const auto* mesh_phi_data_after_body_force_rejection =
      static_cast<const double*>(mesh->field_data(mesh_field));
  ASSERT_NE(mesh_phi_data_after_body_force_rejection, nullptr);
  EXPECT_EQ(
      std::vector<double>(
          mesh_phi_data_after_body_force_rejection,
          mesh_phi_data_after_body_force_rejection + mesh_phi_count),
      mesh_phi_before);
  if (saved_body_force_contract) {
    mutable_declaration.switches |= post::static_conservative_body_force_switch;
  }

  const auto saved_velocity_field = mutable_declaration.fields[post::FreeSurfaceFunctionalSlot::velocity_field].requirement.field;
  const auto expect_velocity_binding_rejection =
      [&](svmp::FE::FieldId candidate,
          std::string_view expected_diagnostic) {
        mutable_declaration.fields[post::FreeSurfaceFunctionalSlot::velocity_field].requirement.field = candidate;
        std::string binding_failure;
        try {
          (void)initializeDiscreteStaticCapillaryEquilibrium(
              sim,
              *params,
              requests,
              lifecycle,
              refresh_cache);
        } catch (const std::runtime_error& error) {
          binding_failure = error.what();
        }
        EXPECT_NE(
            binding_failure.find(expected_diagnostic),
            std::string::npos)
            << binding_failure;
        EXPECT_FALSE(
            requests.front().runtime.static_capillary_equilibrium_initialized);
        EXPECT_DOUBLE_EQ(
            effectiveStaticCapillaryEquilibriumOptions(requests.front())
                .target_active_measure,
            target_volume_before_body_force_rejection);
        EXPECT_EQ(
            svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history().size(),
            functional_history_size_before_body_force_rejection);
        EXPECT_EQ(gatherFeOrderedSolution(sim.time_history->u()), current);
        EXPECT_EQ(
            gatherFeOrderedSolution(sim.time_history->uPrev()), previous);
        EXPECT_EQ(
            gatherFeOrderedSolution(sim.time_history->uPrev2()), older);
        EXPECT_EQ(gatherFeOrderedSolution(sim.time_history->uDot()), rate);
        EXPECT_EQ(
            gatherFeOrderedSolution(sim.time_history->uDDot()),
            acceleration);
        EXPECT_EQ(sim.fe_system->cutIntegrationContext(), initial_context);
        EXPECT_EQ(lifecycle.valueRevision(), lifecycle_revision);
        EXPECT_EQ(
            refresh_cache.topology_key,
            refresh_cache_before.topology_key);
        const auto* mesh_phi_data_after =
            static_cast<const double*>(mesh->field_data(mesh_field));
        EXPECT_NE(mesh_phi_data_after, nullptr);
        if (mesh_phi_data_after != nullptr) {
          EXPECT_EQ(
              std::vector<double>(
                  mesh_phi_data_after,
                  mesh_phi_data_after + mesh_phi_count),
              mesh_phi_before);
        }
      };
  expect_velocity_binding_rejection(
      svmp::FE::INVALID_FIELD_ID,
      "requires a declared velocity field");
  expect_velocity_binding_rejection(
      phi,
      "registered, finalized, dimension-compatible unknown vector volume field");
  mutable_declaration.fields[post::FreeSurfaceFunctionalSlot::velocity_field].requirement.field = saved_velocity_field;

  const auto initialization_entry =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests,
          LevelSetMaintenanceScheduleStage::TransientInitialization,
          /*completed_step=*/0);
  recordMaintenanceSchedule(
      "r1_static_failed_initialization_entry", initialization_entry);
  std::string failure;
  try {
    (void)initializeDiscreteStaticCapillaryEquilibrium(
        sim,
        *params,
        requests,
        lifecycle,
        refresh_cache);
  } catch (const std::runtime_error& error) {
    failure = error.what();
  }
  EXPECT_NE(
      failure.find(
          "pressure_representability_unavailable_at_parameter_stationary_geometry"),
      std::string::npos)
      << failure;
  EXPECT_FALSE(
      requests.front().runtime.static_capillary_equilibrium_initialized);
  EXPECT_NE(
      effectiveStaticCapillaryEquilibriumOptions(requests.front()).target_active_measure,
      target_volume_before_body_force_rejection);
  EXPECT_GT(
      effectiveStaticCapillaryEquilibriumOptions(requests.front()).target_active_measure,
      0.0);
  const auto failed_return =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests,
          LevelSetMaintenanceScheduleStage::TransientInitialization,
          /*completed_step=*/0);
  EXPECT_NE(initialization_entry.words, failed_return.words);
  recordMaintenanceSchedule(
      "r1_static_failed_initialization_catch",
      failed_return,
      static_cast<double>(effectiveStaticCapillaryEquilibriumOptions(requests.front())
                              .target_active_measure),
      requests.front().runtime.static_capillary_equilibrium_initialized);
  expectMaintenanceConfigurationUnchanged(
      requests.front(), configured_before_initialization);
  ASSERT_TRUE(requests.front().runtime.measured_static_capillary_target.has_value());
  EXPECT_EQ(effectiveStaticCapillaryEquilibriumOptions(requests.front())
                .target_active_measure,
            *requests.front().runtime.measured_static_capillary_target);
  EXPECT_EQ(
      gatherFeOrderedSolution(sim.time_history->u()),
      current);
  EXPECT_EQ(
      gatherFeOrderedSolution(sim.time_history->uPrev()),
      previous);
  EXPECT_EQ(
      gatherFeOrderedSolution(sim.time_history->uPrev2()),
      older);
  EXPECT_EQ(
      gatherFeOrderedSolution(sim.time_history->uDot()),
      rate);
  EXPECT_EQ(
      gatherFeOrderedSolution(sim.time_history->uDDot()),
      acceleration);
  EXPECT_EQ(
      sim.fe_system->cutIntegrationContext(),
      initial_context);
  EXPECT_EQ(lifecycle.valueRevision(), lifecycle_revision);
  EXPECT_FALSE(
      sim.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle.transactionActive());
  ASSERT_EQ(
      refresh_cache.last_signature.has_value(),
      refresh_cache_before.last_signature.has_value());
  if (refresh_cache.last_signature.has_value()) {
    EXPECT_TRUE(
        *refresh_cache.last_signature ==
        *refresh_cache_before.last_signature);
  }
  ASSERT_EQ(
      refresh_cache.last_vector_signature.has_value(),
      refresh_cache_before.last_vector_signature.has_value());
  if (refresh_cache.last_vector_signature.has_value()) {
    EXPECT_TRUE(
        *refresh_cache.last_vector_signature ==
        *refresh_cache_before.last_vector_signature);
  }
  EXPECT_EQ(
      refresh_cache.topology_key,
      refresh_cache_before.topology_key);
  const auto* mesh_phi_data_after =
      static_cast<const double*>(
          mesh->field_data(mesh_field));
  ASSERT_NE(mesh_phi_data_after, nullptr);
  EXPECT_EQ(
      std::vector<double>(
          mesh_phi_data_after,
          mesh_phi_data_after + mesh_phi_count),
      mesh_phi_before);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     StaticCapillaryInitializationPublishesAfterExactSyntheticCertificate)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int interface_marker = 709;
  auto mesh = makeWorkflowTriangleMesh();
  const auto mesh_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);

  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Triangle3,
      /*order=*/1);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(
          scalar_space, 2);
  auto system =
      std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "phi",
          .space = scalar_space,
          .components = 1});
  const auto passive = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "passive",
          .space = scalar_space,
          .components = 1});
  const auto velocity = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "synthetic_velocity",
          .space = velocity_space,
          .components = 2});
  const auto pressure = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "synthetic_pressure",
          .space = scalar_space,
          .components = 1});

  application_test::declared_free_surface_functionals::declareFreeSurfaceFunctionalWithForms(
      *system,
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(
          interface_marker, phi, "static_capillary_publication",
          "ApplicationDriverLevelSetWorkflows.StaticCapillaryPublication")
          .velocityField(velocity)
          .side(svmp::FE::geometry::CutIntegrationSide::Negative)
          .coefficient("surface_tension", svmp::FE::Real{1.0})
          .select(svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceMethod::
                      DiscreteEnergyVolumeStationarity,
                  svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceCapillaryBalanceQualification::
                      PrerequisiteOnly)
          .enable("active_volume_energy")
          .coefficient("density", svmp::FE::Real{1.0})
          .coefficient("gravitational_acceleration",
                       std::array<svmp::FE::Real, 3>{0.0, 0.0, 0.0})
          .coefficient("gravitational_reference_point",
                       std::array<svmp::FE::Real, 3>{0.0, 0.0, 0.0})
          .enable("static_conservative_body_force_complete")
          .build(),
      velocity_space.get(),
      /*dimension=*/2);
  system->addOperator("equations");
  // This compact mass-pair fixture certifies application transaction
  // mechanics only. It is not physical static-cap qualification evidence.
  installWorkflowExactConstantPressureCertificate(
      *system, velocity, pressure);
  ASSERT_NO_THROW(system->setup({}));

  const std::vector<svmp::FE::Real> phi_vertex_values{
      -0.25, 0.75, -0.25};
  const auto phi_coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      phi_vertex_values,
      /*components=*/1u,
      "ApplicationDriver static capillary publication phi");
  std::vector<svmp::FE::Real> current(
      static_cast<std::size_t>(
          system->dofHandler().getNumDofs()),
      0.0);
  writeWorkflowFieldSlice(
      *system, phi, phi_coefficients, current);
  const auto fill_field =
      [&](svmp::FE::FieldId field,
          svmp::FE::Real base,
          std::vector<svmp::FE::Real>& values) {
        const auto offset = static_cast<std::size_t>(
            system->fieldDofOffset(field));
        const auto count = static_cast<std::size_t>(
            system->fieldDofHandler(field).getNumDofs());
        for (std::size_t i = 0u; i < count; ++i) {
          values[offset + i] =
              base + static_cast<svmp::FE::Real>(i);
        }
      };
  fill_field(passive, 10.0, current);
  fill_field(velocity, 20.0, current);

  auto previous = current;
  auto older = current;
  const auto add_to_field =
      [&](svmp::FE::FieldId field,
          svmp::FE::Real previous_increment,
          svmp::FE::Real older_increment) {
        const auto offset = static_cast<std::size_t>(
            system->fieldDofOffset(field));
        const auto count = static_cast<std::size_t>(
            system->fieldDofHandler(field).getNumDofs());
        for (std::size_t i = 0u; i < count; ++i) {
          previous[offset + i] += previous_increment;
          older[offset + i] += older_increment;
        }
      };
  add_to_field(phi, 1.0, 2.0);
  add_to_field(passive, 3.0, 4.0);
  add_to_field(velocity, 5.0, 6.0);
  add_to_field(pressure, 7.0, 8.0);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  try {
    sim.backend =
        svmp::FE::backends::BackendFactory::create(
            svmp::FE::backends::BackendKind::Eigen);
  } catch (const std::exception&) {
    GTEST_SKIP() << "Requires the Eigen FE backend.";
  }
  ASSERT_NE(sim.backend, nullptr);
  svmp::FE::backends::SolverOptions linear_options;
  linear_options.method =
      svmp::FE::backends::SolverMethod::GMRES;
  linear_options.preconditioner =
      svmp::FE::backends::PreconditionerType::Diagonal;
  sim.linear_solver =
      sim.backend->createLinearSolver(linear_options);
  ASSERT_NE(sim.linear_solver, nullptr);

  auto allocated_history =
      svmp::FE::timestepping::TimeHistory::allocate(
          *sim.backend,
          sim.fe_system->dofHandler().getNumDofs(),
          /*history_depth=*/2,
          /*allocate_second_order_state=*/true);
  sim.time_history =
      std::make_unique<
          svmp::FE::timestepping::TimeHistory>(
          std::move(allocated_history));
  sim.time_history->setTime(0.2);
  sim.time_history->setDt(0.1);
  sim.time_history->setPrevDt(0.1);
  scatterFeOrderedSolution(sim.time_history->u(), current);
  scatterFeOrderedSolution(
      sim.time_history->uPrev(), previous);
  scatterFeOrderedSolution(
      sim.time_history->uPrev2(), older);
  std::vector<svmp::FE::Real> rate(current.size(), 0.0);
  std::vector<svmp::FE::Real> acceleration(current.size(), 0.0);
  for (std::size_t i = 0u; i < current.size(); ++i) {
    rate[i] = 40.0 + static_cast<svmp::FE::Real>(i);
    acceleration[i] =
        50.0 + static_cast<svmp::FE::Real>(i);
  }
  scatterFeOrderedSolution(
      sim.time_history->uDot(), rate);
  scatterFeOrderedSolution(
      sim.time_history->uDDot(), acceleration);

  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Enable_static_capillary_equilibrium_initialization>true</Enable_static_capillary_equilibrium_initialization>
    <Static_capillary_projected_gradient_tolerance>1.0e100</Static_capillary_projected_gradient_tolerance>
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>static_capillary_publication</Generated_interface_domain_id>
      <Interface_marker>709</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  auto requests = legacyMaintenanceRequestsForTest(*params);
  ASSERT_EQ(requests.size(), 1u);
  const auto configured_before_initialization = *requests.front().configuration;
  EXPECT_FALSE(requests.front().runtime.measured_static_capillary_target.has_value());

  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle
      lifecycle;
  ActiveCutContextRefreshCache refresh_cache;
  const auto initial_report =
      refreshActiveCutIntegrationContextCached(
          sim,
          *params,
          sim.time_history->u(),
          lifecycle,
          refresh_cache,
          "application-driver-static-capillary-publication-initial");
  ASSERT_TRUE(initial_report.refreshed);
  ASSERT_NE(initial_report.topology_key, 0u);
  const auto* mesh_phi_data_before =
      static_cast<const double*>(
          mesh->field_data(mesh_field));
  ASSERT_NE(mesh_phi_data_before, nullptr);
  const auto mesh_phi_count =
      mesh->field_components(mesh_field) *
      mesh->field_entity_count(mesh_field);
  const std::vector<double> mesh_phi_before(
      mesh_phi_data_before,
      mesh_phi_data_before + mesh_phi_count);

  const auto* context_before_velocity_rejection =
      sim.fe_system->cutIntegrationContext();
  ASSERT_NE(context_before_velocity_rejection, nullptr);
  const auto lifecycle_revision_before_velocity_rejection =
      lifecycle.valueRevision();
  const auto topology_key_before_velocity_rejection =
      refresh_cache.topology_key;
  const auto target_volume_before_velocity_rejection =
      effectiveStaticCapillaryEquilibriumOptions(requests.front()).target_active_measure;
  const auto functional_history_size_before_velocity_rejection =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history().size();
  std::string velocity_failure;
  try {
    (void)initializeDiscreteStaticCapillaryEquilibrium(
        sim,
        *params,
        requests,
        lifecycle,
        refresh_cache);
  } catch (const std::runtime_error& error) {
    velocity_failure = error.what();
  }
  EXPECT_NE(
      velocity_failure.find(
          "requires an exactly zero finite current velocity field"),
      std::string::npos)
      << velocity_failure;
  EXPECT_FALSE(
      requests.front().runtime.static_capillary_equilibrium_initialized);
  EXPECT_DOUBLE_EQ(
      effectiveStaticCapillaryEquilibriumOptions(requests.front()).target_active_measure,
      target_volume_before_velocity_rejection);
  EXPECT_EQ(
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history().size(),
      functional_history_size_before_velocity_rejection);
  EXPECT_EQ(gatherFeOrderedSolution(sim.time_history->u()), current);
  EXPECT_EQ(gatherFeOrderedSolution(sim.time_history->uPrev()), previous);
  EXPECT_EQ(gatherFeOrderedSolution(sim.time_history->uPrev2()), older);
  EXPECT_EQ(gatherFeOrderedSolution(sim.time_history->uDot()), rate);
  EXPECT_EQ(gatherFeOrderedSolution(sim.time_history->uDDot()), acceleration);
  EXPECT_EQ(
      sim.fe_system->cutIntegrationContext(),
      context_before_velocity_rejection);
  EXPECT_EQ(
      lifecycle.valueRevision(),
      lifecycle_revision_before_velocity_rejection);
  EXPECT_EQ(
      refresh_cache.topology_key,
      topology_key_before_velocity_rejection);
  const auto* mesh_phi_data_after_velocity_rejection =
      static_cast<const double*>(mesh->field_data(mesh_field));
  ASSERT_NE(mesh_phi_data_after_velocity_rejection, nullptr);
  EXPECT_EQ(
      std::vector<double>(
          mesh_phi_data_after_velocity_rejection,
          mesh_phi_data_after_velocity_rejection + mesh_phi_count),
      mesh_phi_before);

  // The publication fixture now enters its successful path from an exactly
  // static current velocity state, matching the production preflight contract.
  const auto velocity_offset = static_cast<std::size_t>(
      sim.fe_system->fieldDofOffset(velocity));
  const auto velocity_count = static_cast<std::size_t>(
      sim.fe_system->fieldDofHandler(velocity).getNumDofs());
  std::fill(
      current.begin() + static_cast<std::ptrdiff_t>(velocity_offset),
      current.begin() + static_cast<std::ptrdiff_t>(
                            velocity_offset + velocity_count),
      svmp::FE::Real{0.0});
  scatterFeOrderedSolution(sim.time_history->u(), current);
  sim.time_history->updateGhosts();

  const auto expected_pressure_certificate =
      evaluateStaticCapillaryPressureCertificate(
          sim,
          current,
          effectiveStaticCapillaryEquilibriumOptions(requests.front()),
          /*initialize_compatible_pressure=*/true);
  ASSERT_TRUE(
      probeRecord(expected_pressure_certificate).initializer.passed)
      << probeRecord(expected_pressure_certificate).initializer.reason;
  const auto& expected_current =
      expected_pressure_certificate.certified_solution;
  ASSERT_EQ(expected_current.size(), current.size());
  const auto pressure_offset = static_cast<std::size_t>(
      sim.fe_system->fieldDofOffset(pressure));
  const auto pressure_count = static_cast<std::size_t>(
      sim.fe_system->fieldDofHandler(pressure).getNumDofs());
  svmp::FE::Real maximum_pressure_update = 0.0;
  for (std::size_t i = 0u; i < pressure_count; ++i) {
    maximum_pressure_update =
        std::max(maximum_pressure_update,
                 std::abs(expected_current[pressure_offset + i] -
                          current[pressure_offset + i]));
  }
  EXPECT_GT(maximum_pressure_update, svmp::FE::Real{0.0});

  const auto initialization_entry =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests,
          LevelSetMaintenanceScheduleStage::TransientInitialization,
          /*completed_step=*/0);
  recordMaintenanceSchedule(
      "r1_static_successful_initialization_entry", initialization_entry);
  bool initialized = false;
  ASSERT_NO_THROW(
      initialized =
          initializeDiscreteStaticCapillaryEquilibrium(
              sim,
              *params,
              requests,
              lifecycle,
              refresh_cache));
  ASSERT_TRUE(initialized);
  ASSERT_TRUE(
      requests.front().runtime.static_capillary_equilibrium_initialized);
  EXPECT_GT(
      effectiveStaticCapillaryEquilibriumOptions(requests.front())
          .target_active_measure,
      0.0);
  const auto successful_return =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests,
          LevelSetMaintenanceScheduleStage::TransientInitialization,
          /*completed_step=*/0);
  EXPECT_NE(initialization_entry.words, successful_return.words);
  recordMaintenanceSchedule(
      "r1_static_successful_initialization_return",
      successful_return,
      static_cast<double>(effectiveStaticCapillaryEquilibriumOptions(requests.front())
                              .target_active_measure),
      requests.front().runtime.static_capillary_equilibrium_initialized);
  expectMaintenanceConfigurationUnchanged(
      requests.front(), configured_before_initialization);
  ASSERT_TRUE(requests.front().runtime.measured_static_capillary_target.has_value());
  EXPECT_EQ(effectiveStaticCapillaryEquilibriumOptions(requests.front())
                .target_active_measure,
            *requests.front().runtime.measured_static_capillary_target);
  EXPECT_FALSE(
      sim.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle.transactionActive());
  EXPECT_NE(lifecycle.valueRevision(), 0u);
  ASSERT_NE(sim.fe_system->cutIntegrationContext(), nullptr);
  ASSERT_TRUE(refresh_cache.topology_key.has_value());
  EXPECT_NE(*refresh_cache.topology_key, 0u);

  auto expected_previous = previous;
  auto expected_older = older;
  const auto phi_offset = static_cast<std::size_t>(
      sim.fe_system->fieldDofOffset(phi));
  const auto phi_count = static_cast<std::size_t>(
      sim.fe_system->fieldDofHandler(phi).getNumDofs());
  std::copy(
      expected_current.begin() +
          static_cast<std::ptrdiff_t>(phi_offset),
      expected_current.begin() +
          static_cast<std::ptrdiff_t>(
              phi_offset + phi_count),
      expected_previous.begin() +
          static_cast<std::ptrdiff_t>(phi_offset));
  std::copy(
      expected_current.begin() +
          static_cast<std::ptrdiff_t>(phi_offset),
      expected_current.begin() +
          static_cast<std::ptrdiff_t>(
              phi_offset + phi_count),
      expected_older.begin() +
          static_cast<std::ptrdiff_t>(phi_offset));
  std::copy(
      expected_current.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset),
      expected_current.begin() +
          static_cast<std::ptrdiff_t>(
              pressure_offset + pressure_count),
      expected_previous.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset));
  std::copy(
      expected_current.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset),
      expected_current.begin() +
          static_cast<std::ptrdiff_t>(
              pressure_offset + pressure_count),
      expected_older.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset));
  auto expected_rate = rate;
  auto expected_acceleration = acceleration;
  std::fill(
      expected_rate.begin() +
          static_cast<std::ptrdiff_t>(phi_offset),
      expected_rate.begin() +
          static_cast<std::ptrdiff_t>(
              phi_offset + phi_count),
      0.0);
  std::fill(
      expected_acceleration.begin() +
          static_cast<std::ptrdiff_t>(phi_offset),
      expected_acceleration.begin() +
          static_cast<std::ptrdiff_t>(
              phi_offset + phi_count),
      0.0);
  std::fill(
      expected_rate.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset),
      expected_rate.begin() +
          static_cast<std::ptrdiff_t>(
              pressure_offset + pressure_count),
      0.0);
  std::fill(
      expected_acceleration.begin() +
          static_cast<std::ptrdiff_t>(pressure_offset),
      expected_acceleration.begin() +
          static_cast<std::ptrdiff_t>(
              pressure_offset + pressure_count),
      0.0);

  EXPECT_EQ(
      gatherFeOrderedSolution(sim.time_history->u()),
      expected_current);
  EXPECT_EQ(
      gatherFeOrderedSolution(sim.time_history->uPrev()),
      expected_previous);
  EXPECT_EQ(
      gatherFeOrderedSolution(sim.time_history->uPrev2()),
      expected_older);
  EXPECT_EQ(
      gatherFeOrderedSolution(sim.time_history->uDot()),
      expected_rate);
  EXPECT_EQ(
      gatherFeOrderedSolution(sim.time_history->uDDot()),
      expected_acceleration);
  const auto* mesh_phi_data_after =
      static_cast<const double*>(
          mesh->field_data(mesh_field));
  ASSERT_NE(mesh_phi_data_after, nullptr);
  EXPECT_EQ(
      std::vector<double>(
          mesh_phi_data_after,
          mesh_phi_data_after + mesh_phi_count),
      mesh_phi_before);

  EXPECT_FALSE(
      initializeDiscreteStaticCapillaryEquilibrium(
          sim,
          *params,
          requests,
          lifecycle,
          refresh_cache));
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     StaticCapillaryInitializationAcceptsPhysicalFlatSurfaceStressEquilibrium)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int interface_marker = 710;
  constexpr int left_wall_marker = 7101;
  constexpr int right_wall_marker = 7102;
  constexpr int lower_anchor_marker = 7103;
  constexpr int upper_anchor_marker = 7104;
  constexpr svmp::FE::Real pi =
      svmp::FE::Real{3.141592653589793238462643383279502884};
  constexpr svmp::FE::Real contact_angle = pi / svmp::FE::Real{2.0};
  WorkflowScopedEnvVar conservative_balance_diagnostic(
      "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC", std::string("1"));

  constexpr std::array<svmp::FE::Real, 3> normal_offsets{
      svmp::FE::Real{0.35},
      svmp::FE::Real{0.5},
      svmp::FE::Real{0.65},
  };
  std::size_t case_count = 0u;
  svmp::FE::Real maximum_kkt_residual = 0.0;
  svmp::FE::Real maximum_kkt_relative_distance = 0.0;
  svmp::FE::Real maximum_pressure_jump_error = 0.0;
  svmp::FE::Real maximum_volume_error = 0.0;
  svmp::FE::Real maximum_surface_energy_error = 0.0;
  svmp::FE::Real maximum_phi_update_across_cases = 0.0;

  for (int normal_axis = 0; normal_axis < 2; ++normal_axis) {
    const int tangent_axis = 1 - normal_axis;
    for (const bool positive_side : {false, true}) {
      for (const auto normal_offset : normal_offsets) {
        SCOPED_TRACE(::testing::Message()
                     << "normal_axis=" << normal_axis << " active_side="
                     << (positive_side ? "positive" : "negative")
                     << " normal_offset=" << normal_offset);
        ++case_count;

        auto mesh = makeWorkflowFlatCapillaryFanMesh(normal_axis);
        auto& local_mesh = mesh->local_mesh();
        std::array<std::size_t, 4> marker_counts{};
        constexpr svmp::FE::Real coordinate_tolerance = 1.0e-12;
        for (const auto face : local_mesh.boundary_faces()) {
          const auto vertices = local_mesh.face_vertices(face);
          ASSERT_EQ(vertices.size(), 2u);
          bool on_first_wall = true;
          bool on_second_wall = true;
          bool on_lower_anchor = true;
          bool on_upper_anchor = true;
          for (const auto vertex : vertices) {
            const auto point = local_mesh.get_vertex_coords(vertex);
            on_first_wall = on_first_wall && std::abs(point[tangent_axis]) <=
                                                 coordinate_tolerance;
            on_second_wall = on_second_wall && std::abs(point[tangent_axis] -
                                                        svmp::FE::Real{3.0}) <=
                                                   coordinate_tolerance;
            on_lower_anchor = on_lower_anchor && std::abs(point[normal_axis]) <=
                                                     coordinate_tolerance;
            on_upper_anchor =
                on_upper_anchor &&
                std::abs(point[normal_axis] - svmp::FE::Real{1.0}) <=
                    coordinate_tolerance;
          }
          if (on_first_wall) {
            mesh->set_boundary_label(face, left_wall_marker);
            ++marker_counts[0];
          } else if (on_second_wall) {
            mesh->set_boundary_label(face, right_wall_marker);
            ++marker_counts[1];
          } else if (on_lower_anchor) {
            mesh->set_boundary_label(face, lower_anchor_marker);
            ++marker_counts[2];
          } else if (on_upper_anchor) {
            mesh->set_boundary_label(face, upper_anchor_marker);
            ++marker_counts[3];
          } else {
            FAIL()
                << "Flat static-capillary fixture found an unclassified face.";
          }
        }
        EXPECT_EQ(marker_counts[0], 1u);
        EXPECT_EQ(marker_counts[1], 1u);
        EXPECT_EQ(marker_counts[2], 1u);
        EXPECT_EQ(marker_counts[3], 1u);

        const auto mesh_field =
            svmp::MeshFields::attach_field(local_mesh,
                                           svmp::EntityKind::Vertex,
                                           "phi_physical_flat_static",
                                           svmp::FieldScalarType::Float64,
                                           1);
        ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(local_mesh,
                                                                mesh_field),
                  nullptr);

        auto scalar_space = svmp::FE::spaces::SpaceFactory::create_h1(
            svmp::FE::ElementType::Triangle3,
            /*order=*/1);
        auto velocity_space = svmp::FE::spaces::SpaceFactory::create_vector_h1(
            svmp::FE::ElementType::Triangle3,
            /*order=*/1,
            /*components=*/2);
        auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
        const auto phi = system->addField(
            svmp::FE::systems::FieldSpec{.name = "phi_physical_flat_static",
                                         .space = scalar_space,
                                         .components = 1});

        channel_ns::IncompressibleNavierStokesVMSOptions options;
        options.velocity_field_name = "u_physical_flat_static";
        options.pressure_field_name = "p_physical_flat_static";
        options.density = 1.0;
        options.viscosity = 0.01;
        options.enable_convection = false;
        options.enable_vms = false;
        options.jit_policy.enable = false;
        options.velocity_dirichlet.push_back(
            channel_ns::IncompressibleNavierStokesVMSOptions::
                VelocityDirichletBC{
                    .boundary_marker = lower_anchor_marker,
                    .value = {0.0, 0.0, 0.0},
                });
        options.velocity_dirichlet.push_back(
            channel_ns::IncompressibleNavierStokesVMSOptions::
                VelocityDirichletBC{
                    .boundary_marker = upper_anchor_marker,
                    .value = {0.0, 0.0, 0.0},
                });
        options.velocity_dirichlet.push_back(
            channel_ns::IncompressibleNavierStokesVMSOptions::
                VelocityDirichletBC{
                    .boundary_marker = left_wall_marker,
                    .value = {0.0, 0.0, 0.0},
                    .active_components = {tangent_axis == 0,
                                          tangent_axis == 1,
                                          false},
                });
        options.velocity_dirichlet.push_back(
            channel_ns::IncompressibleNavierStokesVMSOptions::
                VelocityDirichletBC{
                    .boundary_marker = right_wall_marker,
                    .value = {0.0, 0.0, 0.0},
                    .active_components = {tangent_axis == 0,
                                          tangent_axis == 1,
                                          false},
                });

        using ContactLine = channel_ns::IncompressibleNavierStokesVMSOptions::
            FreeSurfaceContactLine;
        auto free_surface = channel_ns::IncompressibleNavierStokesVMSOptions::
            FreeSurfaceBoundary{
                .implementation =
                    channel_ns::FreeSurfaceImplementation::UnfittedLevelSet,
                .interface_marker = interface_marker,
                .level_set_field_name = "phi_physical_flat_static",
                .generated_interface_domain_id =
                    "physical_flat_static_capillary",
                .generated_interface_geometry =
                    channel_ns::FreeSurfaceGeneratedInterfaceGeometry::LinearCorner,
                .active_domain =
                    positive_side
                        ? channel_ns::FreeSurfaceActiveDomain::LevelSetPositive
                        : channel_ns::FreeSurfaceActiveDomain::LevelSetNegative,
                .external_pressure = 0.0,
                .surface_tension = 1.0,
                .small_cut_aggregation = false,
            };
        free_surface.contact_lines.push_back(
            ContactLine{.configuration = ContactLine::DynamicRenE{
                            .wall_boundary_marker = left_wall_marker,
                            .contact_line_marker = -1,
                            .equilibrium_contact_angle_radians = contact_angle,
                            .wall_normal = {tangent_axis == 0 ? -1.0 : 0.0,
                                            tangent_axis == 1 ? -1.0 : 0.0,
                                            0.0},
                            .mobility = 1.0,
                            .slip_length = 1.0,
                        }});
        free_surface.contact_lines.push_back(
            ContactLine{.configuration = ContactLine::DynamicRenE{
                            .wall_boundary_marker = right_wall_marker,
                            .contact_line_marker = -1,
                            .equilibrium_contact_angle_radians = contact_angle,
                            .wall_normal = {tangent_axis == 0 ? 1.0 : 0.0,
                                            tangent_axis == 1 ? 1.0 : 0.0,
                                            0.0},
                            .mobility = 1.0,
                            .slip_length = 1.0,
                        }});
        options.free_surface.push_back(std::move(free_surface));

        channel_ns::IncompressibleNavierStokesVMSModule module(
            velocity_space, scalar_space, std::move(options));
        module.registerOn(*system);
        ASSERT_NO_THROW(system->setup({}));
        const auto velocity = system->findFieldByName("u_physical_flat_static");
        const auto pressure = system->findFieldByName("p_physical_flat_static");
        ASSERT_NE(velocity, svmp::FE::INVALID_FIELD_ID);
        ASSERT_NE(pressure, svmp::FE::INVALID_FIELD_ID);

        std::vector<svmp::FE::Real> phi_vertex_values(mesh->n_vertices(), 0.0);
        for (std::size_t vertex = 0u; vertex < mesh->n_vertices(); ++vertex) {
          const auto signed_coordinate =
              workflowVertexPoint(*mesh, vertex)[normal_axis] - normal_offset;
          phi_vertex_values[vertex] =
              positive_side ? -signed_coordinate : signed_coordinate;
        }
        const auto phi_coefficients = projectWorkflowVertexValues(
            *system,
            phi,
            phi_vertex_values,
            /*components=*/1u,
            "ApplicationDriver physical flat static-capillary phi");
        std::vector<svmp::FE::Real> current(
            static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
        writeWorkflowFieldSlice(*system, phi, phi_coefficients, current);

        application::core::SimulationComponents sim;
        sim.primary_mesh = mesh;
        sim.fe_system = std::move(system);
        try {
          sim.backend = svmp::FE::backends::BackendFactory::create(
              svmp::FE::backends::BackendKind::FSILS);
        } catch (const std::exception&) {
          GTEST_SKIP() << "Requires an available FE vector backend.";
        }
        ASSERT_NE(sim.backend, nullptr);
        svmp::FE::backends::SolverOptions linear_options;
        linear_options.method = svmp::FE::backends::SolverMethod::GMRES;
        linear_options.preconditioner =
            svmp::FE::backends::PreconditionerType::Diagonal;
        sim.linear_solver = sim.backend->createLinearSolver(linear_options);
        ASSERT_NE(sim.linear_solver, nullptr);
        auto allocated_history = svmp::FE::timestepping::TimeHistory::allocate(
            *sim.backend,
            sim.fe_system->dofHandler().getNumDofs(),
            /*history_depth=*/2,
            /*allocate_second_order_state=*/true);
        sim.time_history =
            std::make_unique<svmp::FE::timestepping::TimeHistory>(
                std::move(allocated_history));
        sim.time_history->setTime(0.0);
        sim.time_history->setDt(0.1);
        sim.time_history->setPrevDt(0.1);
        scatterFeOrderedSolution(sim.time_history->u(), current);
        scatterFeOrderedSolution(sim.time_history->uPrev(), current);
        scatterFeOrderedSolution(sim.time_history->uPrev2(), current);
        sim.time_history->uDot().zero();
        sim.time_history->uDDot().zero();
        sim.time_history->updateGhosts();

        const char* active_domain_name =
            positive_side ? "LevelSetPositive" : "LevelSetNegative";
        const char* contact_wall_normals = tangent_axis == 0
                                               ? "-1.0 0.0 0.0; 1.0 0.0 0.0"
                                               : "0.0 -1.0 0.0; 0.0 1.0 0.0";
        const std::string parameter_xml = std::string(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi_physical_flat_static</Level_set_field_name>
    <Enable_static_capillary_equilibrium_initialization>true</Enable_static_capillary_equilibrium_initialization>
    <Static_capillary_volume_tolerance>1.0e-11</Static_capillary_volume_tolerance>
    <Static_capillary_projected_gradient_tolerance>2.0e-6</Static_capillary_projected_gradient_tolerance>
    <Static_capillary_constant_pressure_kkt_max_residual_norm>2.0e-10</Static_capillary_constant_pressure_kkt_max_residual_norm>
    <Static_capillary_constant_pressure_kkt_max_relative_distance>2.0e-10</Static_capillary_constant_pressure_kkt_max_relative_distance>
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="physical_flat_static_capillary">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi_physical_flat_static</Level_set_field_name>
      <Generated_interface_domain_id>physical_flat_static_capillary</Generated_interface_domain_id>
      <Interface_marker>710</Interface_marker>
      <Generated_interface_geometry>LinearCorner</Generated_interface_geometry>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>)xml") + active_domain_name +
                                          R"xml(</Active_domain>
      <Small_cut_aggregation>false</Small_cut_aggregation>
      <Surface_tension>1.0</Surface_tension>
      <Contact_line_model>DynamicContactAngle</Contact_line_model>
      <Contact_angle_degrees>90.0</Contact_angle_degrees>
      <Contact_line_wall_face>left_contact_wall; right_contact_wall</Contact_line_wall_face>
      <Contact_line_wall_normal>)xml" + contact_wall_normals +
                                          R"xml(</Contact_line_wall_normal>
      <Contact_line_mobility>1.0</Contact_line_mobility>
      <Wall_slip_model>Navier</Wall_slip_model>
      <Wall_slip_length>1.0</Wall_slip_length>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml";
        auto params = parseWorkflowParametersXml(parameter_xml.c_str());
        auto requests = legacyMaintenanceRequestsForTest(*params);
        ASSERT_EQ(requests.size(), 1u);
        ASSERT_TRUE(requests.front().configuration->static_capillary_equilibrium_enabled);

        svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
        ActiveCutContextRefreshCache refresh_cache;
        const auto initial_report = refreshActiveCutIntegrationContextCached(
            sim,
            *params,
            sim.time_history->u(),
            lifecycle,
            refresh_cache,
            "application-driver-physical-flat-static-initial");
        ASSERT_TRUE(initial_report.refreshed);
        const auto initial_functionals =
            svmp::FE::level_set::evaluateFunctionalGroups(*sim.fe_system, {}, 0.0, 0.0);
        ASSERT_EQ(initial_functionals.size(), 1u);
        const auto expected_volume = svmp::FE::Real{3.0} * normal_offset;
        EXPECT_NEAR(rowValue<svmp::FE::Real>(initial_functionals.front().values, GroupChannel::liquid_volume),
                    expected_volume,
                    1.0e-13);
        EXPECT_NEAR(rowValue<svmp::FE::Real>(initial_functionals.front().values,
                                             GroupChannel::liquid_gas_surface_energy),
                    svmp::FE::Real{3.0},
                    1.0e-13);
        EXPECT_NEAR(rowValue<svmp::FE::Real>(initial_functionals.front().values, GroupChannel::young_wall_energy),
                    svmp::FE::Real{0.0},
                    1.0e-13);

        bool initialized = false;
        ASSERT_NO_THROW(
            initialized = initializeDiscreteStaticCapillaryEquilibrium(
                sim, *params, requests, lifecycle, refresh_cache));
        ASSERT_TRUE(initialized);
        ASSERT_TRUE(requests.front().runtime.static_capillary_equilibrium_initialized);

        const auto certified_solution =
            gatherFeOrderedSolution(sim.time_history->u());
        const auto pressure_certificate =
            evaluateStaticCapillaryPressureCertificate(
                sim,
                certified_solution,
                effectiveStaticCapillaryEquilibriumOptions(requests.front()),
                /*initialize_compatible_pressure=*/false);
        ASSERT_TRUE(probeRecord(pressure_certificate).sampled);
        ASSERT_TRUE(probeRecord(pressure_certificate).constant_field_kkt.available)
            << probeRecord(pressure_certificate).constant_field_kkt.reason;
        EXPECT_LE(probeRecord(pressure_certificate).constant_field_kkt.residual_norm, 2.0e-10);
        EXPECT_LE(probeRecord(pressure_certificate).constant_field_kkt.relative_distance, 2.0e-10);
        EXPECT_NEAR(
            probeRecord(pressure_certificate).constant_field_kkt.jump, 0.0, 2.0e-10);

        const auto final_functionals =
            svmp::FE::level_set::evaluateFunctionalGroups(*sim.fe_system, {}, 0.0, 0.0);
        ASSERT_EQ(final_functionals.size(), 1u);
        const auto volume_error =
            std::abs(rowValue<svmp::FE::Real>(final_functionals.front().values, GroupChannel::liquid_volume) -
                     expected_volume);
        const auto surface_energy_error =
            std::abs(rowValue<svmp::FE::Real>(final_functionals.front().values,
                                              GroupChannel::liquid_gas_surface_energy) -
                     svmp::FE::Real{3.0});
        EXPECT_LE(volume_error, 1.0e-11);
        EXPECT_LE(surface_energy_error, 2.0e-10);
        EXPECT_NEAR(rowValue<svmp::FE::Real>(final_functionals.front().values, GroupChannel::young_wall_energy),
                    svmp::FE::Real{0.0},
                    1.0e-13);

        const auto phi_offset =
            static_cast<std::size_t>(sim.fe_system->fieldDofOffset(phi));
        const auto phi_count = static_cast<std::size_t>(
            sim.fe_system->fieldDofHandler(phi).getNumDofs());
        svmp::FE::Real maximum_phi_update = 0.0;
        for (std::size_t i = 0u; i < phi_count; ++i) {
          maximum_phi_update =
              std::max(maximum_phi_update,
                       std::abs(certified_solution[phi_offset + i] -
                                current[phi_offset + i]));
        }
        EXPECT_LE(maximum_phi_update, 2.0e-7);

        maximum_kkt_residual =
            std::max(maximum_kkt_residual,
                     static_cast<svmp::FE::Real>(
                         probeRecord(pressure_certificate).constant_field_kkt.residual_norm));
        maximum_kkt_relative_distance =
            std::max(maximum_kkt_relative_distance,
                     static_cast<svmp::FE::Real>(
                         probeRecord(pressure_certificate).constant_field_kkt.relative_distance));
        maximum_pressure_jump_error =
            std::max(maximum_pressure_jump_error,
                     static_cast<svmp::FE::Real>(std::abs(
                         probeRecord(pressure_certificate).constant_field_kkt.jump)));
        maximum_volume_error = std::max(maximum_volume_error, volume_error);
        maximum_surface_energy_error =
            std::max(maximum_surface_energy_error, surface_energy_error);
        maximum_phi_update_across_cases =
            std::max(maximum_phi_update_across_cases, maximum_phi_update);
      }
    }
  }

  EXPECT_EQ(case_count, 12u);
  RecordProperty("wp4_physical_flat_spatial_dimension", 2);
  RecordProperty("wp4_physical_flat_contact_wall_count", 2);
  RecordProperty("wp4_physical_flat_coordinate_direction_count", 2);
  RecordProperty("wp4_physical_flat_wall_orientation_count", 2);
  RecordProperty("wp4_physical_flat_active_side_count", 2);
  RecordProperty("wp4_physical_flat_cut_offset_count", 3);
  RecordProperty("wp4_physical_flat_matrix_case_count", case_count);
  RecordProperty("wp4_physical_flat_zero_gravity_case_count", case_count);
  RecordProperty("wp4_physical_flat_free_pressure_gauge_case_count",
                 case_count);
  RecordProperty("wp4_physical_flat_mpi_rank_count", 1);
  RecordProperty("wp4_physical_flat_constant_pressure_kkt_residual_norm",
                 maximum_kkt_residual);
  RecordProperty("wp4_physical_flat_constant_pressure_kkt_relative_distance",
                 maximum_kkt_relative_distance);
  RecordProperty("wp4_physical_flat_pressure_jump_absolute_error",
                 maximum_pressure_jump_error);
  RecordProperty("wp4_physical_flat_volume_error", maximum_volume_error);
  RecordProperty("wp4_physical_flat_surface_energy_error",
                 maximum_surface_energy_error);
  RecordProperty("wp4_physical_flat_maximum_phi_update",
                 maximum_phi_update_across_cases);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     StaticCapillaryInitializationBalancesHydrostaticGravityWithFixedPressureGauge)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int interface_marker = 720;
  constexpr int left_wall_marker = 7201;
  constexpr int right_wall_marker = 7202;
  constexpr int lower_anchor_marker = 7203;
  constexpr int upper_anchor_marker = 7204;
  constexpr int front_wall_marker = 7205;
  constexpr int back_wall_marker = 7206;
  constexpr svmp::FE::Real density = 1.25;
  constexpr svmp::FE::Real gravity_magnitude = 0.4;
  constexpr svmp::FE::Real pi =
      svmp::FE::Real{3.141592653589793238462643383279502884};
  constexpr svmp::FE::Real contact_angle = pi / svmp::FE::Real{2.0};
  WorkflowScopedEnvVar conservative_balance_diagnostic(
      "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC", std::string("1"));

  struct HydrostaticCase {
    int spatial_dimension = 2;
    int normal_axis = 0;
    bool positive_side = false;
    svmp::FE::Real normal_offset = 0.0;
    svmp::FE::Real gravity_direction = 0.0;
  };
  constexpr std::array<svmp::FE::Real, 3> normal_offsets{
      svmp::FE::Real{0.35},
      svmp::FE::Real{0.5},
      svmp::FE::Real{0.65},
  };
  std::vector<HydrostaticCase> hydrostatic_cases;
  hydrostatic_cases.reserve(60u);
  for (const int spatial_dimension : {2, 3}) {
    for (int normal_axis = 0;
         normal_axis < spatial_dimension;
         ++normal_axis) {
      for (const bool positive_side : {false, true}) {
        for (const auto normal_offset : normal_offsets) {
          for (const svmp::FE::Real gravity_direction :
               {svmp::FE::Real{-1.0}, svmp::FE::Real{1.0}}) {
            hydrostatic_cases.push_back(HydrostaticCase{
                spatial_dimension,
                normal_axis,
                positive_side,
                normal_offset,
                gravity_direction});
          }
        }
      }
    }
  }

  std::size_t case_count = 0u;
  svmp::FE::Real maximum_pressure_residual = 0.0;
  svmp::FE::Real maximum_pressure_relative_distance = 0.0;
  svmp::FE::Real maximum_exact_field_production_residual = 0.0;
  svmp::FE::Real maximum_production_residual = 0.0;
  svmp::FE::Real maximum_initializer_pressure_representative_distance = 0.0;
  svmp::FE::Real maximum_exact_initializer_pressure_update = 0.0;
  svmp::FE::Real maximum_gravitational_energy_error = 0.0;
  svmp::FE::Real maximum_volume_error = 0.0;
  svmp::FE::Real maximum_surface_energy_error = 0.0;
  svmp::FE::Real maximum_phi_update = 0.0;

  for (const auto& hydrostatic_case : hydrostatic_cases) {
    const auto spatial_dimension = hydrostatic_case.spatial_dimension;
    const auto normal_axis = hydrostatic_case.normal_axis;
    std::vector<int> tangent_axes;
    tangent_axes.reserve(static_cast<std::size_t>(spatial_dimension - 1));
    if (spatial_dimension == 2) {
      tangent_axes.push_back(1 - normal_axis);
    } else {
      tangent_axes.push_back((normal_axis + 1) % 3);
      tangent_axes.push_back((normal_axis + 2) % 3);
    }
    ASSERT_EQ(tangent_axes.size(),
              static_cast<std::size_t>(spatial_dimension - 1));
    const auto positive_side = hydrostatic_case.positive_side;
    const auto normal_offset = hydrostatic_case.normal_offset;
    const auto gravity_direction = hydrostatic_case.gravity_direction;
    const auto gravity = gravity_direction * gravity_magnitude;
    const auto gauge_normal_coordinate =
        positive_side ? svmp::FE::Real{1.0} : svmp::FE::Real{0.0};
    const auto external_pressure =
        density * gravity * (normal_offset - gauge_normal_coordinate);
    SCOPED_TRACE(::testing::Message()
                 << "spatial_dimension=" << spatial_dimension
                 << " normal_axis=" << normal_axis
                 << " active_side="
                 << (positive_side ? "positive" : "negative")
                 << " normal_offset=" << normal_offset
                 << " gravity=" << gravity
                 << " external_pressure=" << external_pressure);
    ++case_count;

    auto mesh = spatial_dimension == 2
                    ? makeWorkflowHydrostaticPressureMesh(normal_axis)
                    : makeWorkflowHydrostaticPressureMesh3D(normal_axis);
    auto& local_mesh = mesh->local_mesh();
    struct ContactWall {
      int marker = -1;
      int axis = 0;
      svmp::FE::Real coordinate = 0.0;
      svmp::FE::Real outward_normal = 0.0;
    };
    std::vector<ContactWall> contact_walls{
        ContactWall{left_wall_marker,
                    tangent_axes[0],
                    svmp::FE::Real{0.0},
                    svmp::FE::Real{-1.0}},
        ContactWall{right_wall_marker,
                    tangent_axes[0],
                    svmp::FE::Real{3.0},
                    svmp::FE::Real{1.0}},
    };
    if (spatial_dimension == 3) {
      contact_walls.push_back(
          ContactWall{front_wall_marker,
                      tangent_axes[1],
                      svmp::FE::Real{0.0},
                      svmp::FE::Real{-1.0}});
      contact_walls.push_back(
          ContactWall{back_wall_marker,
                      tangent_axes[1],
                      svmp::FE::Real{2.0},
                      svmp::FE::Real{1.0}});
    }
    ASSERT_EQ(contact_walls.size(),
              static_cast<std::size_t>(2 * (spatial_dimension - 1)));
    const auto expected_contact_wall_face_count =
        spatial_dimension == 2 ? 4u : 16u;
    const auto expected_anchor_face_count =
        spatial_dimension == 2 ? 4u : 8u;
    std::array<std::size_t, 6> marker_counts{};
    constexpr svmp::FE::Real coordinate_tolerance = 1.0e-12;
    for (const auto face : local_mesh.boundary_faces()) {
      const auto vertices = local_mesh.face_vertices(face);
      ASSERT_EQ(vertices.size(), static_cast<std::size_t>(spatial_dimension));
      std::vector<bool> on_contact_wall(contact_walls.size(), true);
      bool on_lower_anchor = true;
      bool on_upper_anchor = true;
      for (const auto vertex : vertices) {
        const auto point = local_mesh.get_vertex_coords(vertex);
        for (std::size_t wall = 0u;
             wall < contact_walls.size();
             ++wall) {
          on_contact_wall[wall] =
              on_contact_wall[wall] &&
              std::abs(point[contact_walls[wall].axis] -
                       contact_walls[wall].coordinate) <=
                  coordinate_tolerance;
        }
        on_lower_anchor =
            on_lower_anchor &&
            std::abs(point[normal_axis]) <= coordinate_tolerance;
        on_upper_anchor =
            on_upper_anchor &&
            std::abs(point[normal_axis] - svmp::FE::Real{1.0}) <=
                coordinate_tolerance;
      }
      bool classified = false;
      for (std::size_t wall = 0u;
           wall < contact_walls.size();
           ++wall) {
        if (on_contact_wall[wall]) {
          mesh->set_boundary_label(face, contact_walls[wall].marker);
          ++marker_counts[wall];
          classified = true;
          break;
        }
      }
      if (classified) {
        continue;
      }
      if (on_lower_anchor) {
        mesh->set_boundary_label(face, lower_anchor_marker);
        ++marker_counts[4];
      } else if (on_upper_anchor) {
        mesh->set_boundary_label(face, upper_anchor_marker);
        ++marker_counts[5];
      } else {
        FAIL() << "Hydrostatic static-capillary fixture found an unclassified face.";
      }
    }
    for (std::size_t wall = 0u;
         wall < contact_walls.size();
         ++wall) {
      EXPECT_EQ(marker_counts[wall], expected_contact_wall_face_count);
    }
    EXPECT_EQ(marker_counts[4], expected_anchor_face_count);
    EXPECT_EQ(marker_counts[5], expected_anchor_face_count);

    std::optional<svmp::FE::GlobalIndex> gauge_vertex_id;
    for (std::size_t vertex = 0u; vertex < mesh->n_vertices(); ++vertex) {
      const auto point = workflowVertexPoint(*mesh, vertex);
      if (std::abs(point[normal_axis] - gauge_normal_coordinate) <=
          coordinate_tolerance) {
        gauge_vertex_id = static_cast<svmp::FE::GlobalIndex>(vertex);
        break;
      }
    }
    ASSERT_TRUE(gauge_vertex_id.has_value());

    const auto mesh_field =
        svmp::MeshFields::attach_field(local_mesh,
                                       svmp::EntityKind::Vertex,
                                       "phi_physical_hydrostatic_fixed_gauge",
                                       svmp::FieldScalarType::Float64,
                                       1);
    auto* mesh_phi = svmp::MeshFields::field_data_as<svmp::real_t>(
        local_mesh, mesh_field);
    ASSERT_NE(mesh_phi, nullptr);
    std::vector<svmp::FE::Real> phi_vertex_values(mesh->n_vertices(), 0.0);
    for (std::size_t vertex = 0u; vertex < mesh->n_vertices(); ++vertex) {
      phi_vertex_values[vertex] =
          workflowVertexPoint(*mesh, vertex)[normal_axis] - normal_offset;
      mesh_phi[vertex] = phi_vertex_values[vertex];
    }

    const auto element_type =
        spatial_dimension == 2 ? svmp::FE::ElementType::Triangle3
                               : svmp::FE::ElementType::Tetra4;
    auto scalar_space = svmp::FE::spaces::SpaceFactory::create_h1(
        element_type, /*order=*/1);
    auto velocity_space = svmp::FE::spaces::SpaceFactory::create_vector_h1(
        element_type,
        /*order=*/1,
        /*components=*/spatial_dimension);
    auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
    const auto phi = system->addField(
        svmp::FE::systems::FieldSpec{
            .name = "phi_physical_hydrostatic_fixed_gauge",
            .space = scalar_space,
            .components = 1});

    channel_ns::IncompressibleNavierStokesVMSOptions options;
    options.velocity_field_name = "u_physical_hydrostatic_fixed_gauge";
    options.pressure_field_name = "p_physical_hydrostatic_fixed_gauge";
    options.density = density;
    options.viscosity = 0.01;
    options.body_force[normal_axis] = gravity;
    options.enable_convection = false;
    options.enable_vms = false;
    options.jit_policy.enable = false;
    options.velocity_dirichlet.push_back(
        channel_ns::IncompressibleNavierStokesVMSOptions::
            VelocityDirichletBC{
                .boundary_marker = positive_side ? upper_anchor_marker
                                                 : lower_anchor_marker,
                .value = {0.0, 0.0, 0.0},
            });
    for (const auto& wall : contact_walls) {
      std::array<bool, 3> active_components{};
      active_components[static_cast<std::size_t>(wall.axis)] = true;
      options.velocity_dirichlet.push_back(
          channel_ns::IncompressibleNavierStokesVMSOptions::
              VelocityDirichletBC{
                  .boundary_marker = wall.marker,
                  .value = {0.0, 0.0, 0.0},
                  .active_components = active_components,
              });
    }
    options.node_pressure_constraints.id_type =
        channel_ns::IncompressibleNavierStokesVMSOptions::
            NodePressureConstraintIdType::LocalVertexId;
    options.node_pressure_constraints.values.push_back(
        channel_ns::IncompressibleNavierStokesVMSOptions::
            NodePressureConstraint{
                .node_id = *gauge_vertex_id,
                .pressure = 0.0,
            });

    using ContactLine = channel_ns::IncompressibleNavierStokesVMSOptions::
        FreeSurfaceContactLine;
    auto free_surface =
        channel_ns::IncompressibleNavierStokesVMSOptions::
            FreeSurfaceBoundary{
                .implementation =
                    channel_ns::FreeSurfaceImplementation::UnfittedLevelSet,
                .interface_marker = interface_marker,
                .level_set_field_name =
                    "phi_physical_hydrostatic_fixed_gauge",
                .generated_interface_domain_id =
                    "physical_hydrostatic_fixed_gauge",
                .generated_interface_geometry =
                    channel_ns::FreeSurfaceGeneratedInterfaceGeometry::LinearCorner,
                .active_domain =
                    positive_side
                        ? channel_ns::FreeSurfaceActiveDomain::LevelSetPositive
                        : channel_ns::FreeSurfaceActiveDomain::LevelSetNegative,
                .external_pressure = external_pressure,
                .surface_tension = 1.0,
                .small_cut_aggregation = false,
            };
    for (const auto& wall : contact_walls) {
      ContactLine::DynamicRenE dynamic_contact;
      dynamic_contact.wall_boundary_marker = wall.marker;
      dynamic_contact.contact_line_marker = -1;
      dynamic_contact.equilibrium_contact_angle_radians = contact_angle;
      dynamic_contact.wall_normal[static_cast<std::size_t>(wall.axis)] =
          wall.outward_normal;
      dynamic_contact.mobility = 1.0;
      dynamic_contact.slip_length = 1.0;
      free_surface.contact_lines.push_back(
          ContactLine{.configuration = std::move(dynamic_contact)});
    }
    options.free_surface.push_back(std::move(free_surface));

    channel_ns::IncompressibleNavierStokesVMSModule module(
        velocity_space, scalar_space, std::move(options));
    module.registerOn(*system);
    const auto velocity = system->findFieldByName(
        "u_physical_hydrostatic_fixed_gauge");
    const auto pressure = system->findFieldByName(
        "p_physical_hydrostatic_fixed_gauge");
    ASSERT_NE(velocity, svmp::FE::INVALID_FIELD_ID);
    ASSERT_NE(pressure, svmp::FE::INVALID_FIELD_ID);
    ASSERT_NO_THROW(system->setup({}));

    const auto phi_coefficients = projectWorkflowVertexValues(
        *system,
        phi,
        phi_vertex_values,
        /*components=*/1u,
        "ApplicationDriver hydrostatic fixed-gauge phi");
    std::vector<svmp::FE::Real> current(
        static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
    writeWorkflowFieldSlice(*system, phi, phi_coefficients, current);

    application::core::SimulationComponents sim;
    sim.primary_mesh = mesh;
    sim.fe_system = std::move(system);
    try {
      sim.backend = svmp::FE::backends::BackendFactory::create(
          svmp::FE::backends::BackendKind::FSILS);
    } catch (const std::exception&) {
      GTEST_SKIP() << "Requires an available FE vector backend.";
    }
    ASSERT_NE(sim.backend, nullptr);
    svmp::FE::backends::SolverOptions linear_options;
    linear_options.method = svmp::FE::backends::SolverMethod::GMRES;
    linear_options.preconditioner =
        svmp::FE::backends::PreconditionerType::Diagonal;
    sim.linear_solver = sim.backend->createLinearSolver(linear_options);
    ASSERT_NE(sim.linear_solver, nullptr);
    auto allocated_history = svmp::FE::timestepping::TimeHistory::allocate(
        *sim.backend,
        sim.fe_system->dofHandler().getNumDofs(),
        /*history_depth=*/2,
        /*allocate_second_order_state=*/true);
    sim.time_history =
        std::make_unique<svmp::FE::timestepping::TimeHistory>(
            std::move(allocated_history));
    sim.time_history->setTime(0.0);
    sim.time_history->setDt(0.1);
    sim.time_history->setPrevDt(0.1);
    scatterFeOrderedSolution(sim.time_history->u(), current);
    scatterFeOrderedSolution(sim.time_history->uPrev(), current);
    scatterFeOrderedSolution(sim.time_history->uPrev2(), current);
    sim.time_history->uDot().zero();
    sim.time_history->uDDot().zero();
    sim.time_history->updateGhosts();

    std::ostringstream contact_wall_faces;
    std::ostringstream contact_wall_normals;
    for (std::size_t wall_index = 0u;
         wall_index < contact_walls.size();
         ++wall_index) {
      if (wall_index != 0u) {
        contact_wall_faces << "; ";
        contact_wall_normals << "; ";
      }
      contact_wall_faces << "contact_wall_" << contact_walls[wall_index].marker;
      std::array<svmp::FE::Real, 3> wall_normal{};
      wall_normal[static_cast<std::size_t>(contact_walls[wall_index].axis)] =
          contact_walls[wall_index].outward_normal;
      contact_wall_normals << wall_normal[0] << ' ' << wall_normal[1]
                           << ' ' << wall_normal[2];
    }

    std::ostringstream parameter_xml;
    parameter_xml << std::setprecision(17) << R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi_physical_hydrostatic_fixed_gauge</Level_set_field_name>
    <Enable_static_capillary_equilibrium_initialization>true</Enable_static_capillary_equilibrium_initialization>
    <Static_capillary_volume_tolerance>1.0e-11</Static_capillary_volume_tolerance>
    <Static_capillary_projected_gradient_tolerance>2.0e-6</Static_capillary_projected_gradient_tolerance>
    <Static_capillary_pressure_representability_max_residual_norm>2.0e-10</Static_capillary_pressure_representability_max_residual_norm>
    <Static_capillary_pressure_representability_max_relative_distance>2.0e-10</Static_capillary_pressure_representability_max_relative_distance>
    <Static_capillary_physical_equilibrium_max_residual_norm>2.0e-10</Static_capillary_physical_equilibrium_max_residual_norm>
    <Static_capillary_constant_pressure_kkt_max_residual_norm>2.0e-10</Static_capillary_constant_pressure_kkt_max_residual_norm>
    <Static_capillary_constant_pressure_kkt_max_relative_distance>2.0e-10</Static_capillary_constant_pressure_kkt_max_relative_distance>
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="physical_hydrostatic_fixed_gauge">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi_physical_hydrostatic_fixed_gauge</Level_set_field_name>
      <Generated_interface_domain_id>physical_hydrostatic_fixed_gauge</Generated_interface_domain_id>
      <Interface_marker>720</Interface_marker>
      <Generated_interface_geometry>LinearCorner</Generated_interface_geometry>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>)xml"
                  << (positive_side ? "LevelSetPositive" : "LevelSetNegative")
                  << R"xml(</Active_domain>
      <Small_cut_aggregation>false</Small_cut_aggregation>
      <External_pressure>)xml"
                  << external_pressure << R"xml(</External_pressure>
      <Surface_tension>1.0</Surface_tension>
      <Contact_line_model>DynamicContactAngle</Contact_line_model>
      <Contact_angle_degrees>90.0</Contact_angle_degrees>
      <Contact_line_wall_face>)xml"
                  << contact_wall_faces.str()
                  << R"xml(</Contact_line_wall_face>
      <Contact_line_wall_normal>)xml"
                  << contact_wall_normals.str()
                  << R"xml(</Contact_line_wall_normal>
      <Contact_line_mobility>1.0</Contact_line_mobility>
      <Wall_slip_model>Navier</Wall_slip_model>
      <Wall_slip_length>1.0</Wall_slip_length>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml";
    const auto parameter_text = parameter_xml.str();
    auto params = parseWorkflowParametersXml(parameter_text.c_str());
    auto requests = legacyMaintenanceRequestsForTest(*params);
    ASSERT_EQ(requests.size(), 1u);
    ASSERT_TRUE(requests.front().configuration->static_capillary_equilibrium_enabled);

    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
    ActiveCutContextRefreshCache refresh_cache;
    const auto initial_report = refreshActiveCutIntegrationContextCached(
        sim,
        *params,
        sim.time_history->u(),
        lifecycle,
        refresh_cache,
        "application-driver-hydrostatic-fixed-gauge-initial");
    ASSERT_TRUE(initial_report.refreshed);
    auto initial_functionals =
        svmp::FE::level_set::evaluateFunctionalGroups(*sim.fe_system, current, 0.0, 0.0);
    ASSERT_EQ(initial_functionals.size(), 1u);
    ASSERT_TRUE(rowHolds(initial_functionals.front().values, GroupChannel::active_volume_qpoints));
    const auto interface_measure = spatial_dimension == 2
                                       ? svmp::FE::Real{3.0}
                                       : svmp::FE::Real{6.0};
    const auto expected_volume =
        interface_measure *
        (positive_side ? svmp::FE::Real{1.0} - normal_offset
                       : normal_offset);
    const auto active_first_moment =
        svmp::FE::Real{0.5} * interface_measure *
        (positive_side
             ? svmp::FE::Real{1.0} - normal_offset * normal_offset
             : normal_offset * normal_offset);
    const auto expected_gravitational_energy =
        -density * gravity * active_first_moment;
    EXPECT_NEAR(rowValue<svmp::FE::Real>(initial_functionals.front().values, GroupChannel::liquid_volume),
                expected_volume,
                1.0e-13);
    EXPECT_NEAR(rowValue<svmp::FE::Real>(initial_functionals.front().values, GroupChannel::liquid_gas_surface_energy),
                interface_measure,
                1.0e-13);
    EXPECT_NEAR(rowValue<svmp::FE::Real>(initial_functionals.front().values, GroupChannel::young_wall_energy),
                svmp::FE::Real{0.0},
                1.0e-13);
    EXPECT_NEAR(
        rowValue<svmp::FE::Real>(initial_functionals.front().values, GroupChannel::gravitational_energy),
        expected_gravitational_energy,
        2.0e-13);

    std::vector<svmp::FE::Real> expected_pressure_vertex_values(
        mesh->n_vertices(), 0.0);
    for (std::size_t vertex = 0u; vertex < mesh->n_vertices(); ++vertex) {
      const auto normal_coordinate =
          workflowVertexPoint(*mesh, vertex)[normal_axis];
      expected_pressure_vertex_values[vertex] =
          density * gravity *
          (normal_coordinate - gauge_normal_coordinate);
    }
    const auto analytic_pressure_coefficients = projectWorkflowVertexValues(
        *sim.fe_system,
        pressure,
        expected_pressure_vertex_values,
        /*components=*/1u,
        "ApplicationDriver hydrostatic fixed-gauge pressure");
    auto exact_solution = current;
    writeWorkflowFieldSlice(
        *sim.fe_system,
        pressure,
        analytic_pressure_coefficients,
        exact_solution);
    sim.fe_system->updateConstraints(
        sim.time_history->time(), sim.time_history->dt());
    sim.fe_system->constraints().distribute(exact_solution);
    const auto pressure_offset = static_cast<std::size_t>(
        sim.fe_system->fieldDofOffset(pressure));
    const auto pressure_count = static_cast<std::size_t>(
        sim.fe_system->fieldDofHandler(pressure).getNumDofs());
    const std::vector<svmp::FE::Real> expected_pressure_coefficients(
        exact_solution.begin() +
            static_cast<std::ptrdiff_t>(pressure_offset),
        exact_solution.begin() +
            static_cast<std::ptrdiff_t>(pressure_offset + pressure_count));
    const auto exact_pressure_certificate =
        evaluateStaticCapillaryPressureCertificate(
            sim,
            exact_solution,
            effectiveStaticCapillaryEquilibriumOptions(requests.front()),
            /*initialize_compatible_pressure=*/false);
    const auto& exact_certificate = exact_pressure_certificate.report;
    ASSERT_TRUE(probeRecord(exact_pressure_certificate).sampled);
    EXPECT_LE(exact_certificate.residual_norm, 2.0e-12);

    const auto exact_initialized_pressure_certificate =
        evaluateStaticCapillaryPressureCertificate(
            sim,
            exact_solution,
            effectiveStaticCapillaryEquilibriumOptions(requests.front()),
            /*initialize_compatible_pressure=*/true);
    const auto& exact_initialized_report =
        exact_initialized_pressure_certificate.report;
    ASSERT_TRUE(
        probeRecord(exact_initialized_pressure_certificate).initializer.applied);
    ASSERT_TRUE(
        probeRecord(exact_initialized_pressure_certificate).initializer.passed);
    EXPECT_LE(exact_initialized_report.residual_norm, 2.0e-12);
    ASSERT_EQ(exact_initialized_pressure_certificate.certified_solution.size(),
              exact_solution.size());
    svmp::FE::Real exact_initializer_pressure_update = 0.0;
    for (std::size_t i = 0u; i < pressure_count; ++i) {
      exact_initializer_pressure_update =
          std::max(
              exact_initializer_pressure_update,
              std::abs(
                  exact_initialized_pressure_certificate.certified_solution[
                      pressure_offset + i] -
                  exact_solution[pressure_offset + i]));
    }
    EXPECT_LE(exact_initializer_pressure_update, 2.0e-12);
    maximum_exact_initializer_pressure_update =
        std::max(maximum_exact_initializer_pressure_update,
                 exact_initializer_pressure_update);

    bool initialized = false;
    ASSERT_NO_THROW(
        initialized = initializeDiscreteStaticCapillaryEquilibrium(
            sim, *params, requests, lifecycle, refresh_cache));
    ASSERT_TRUE(initialized);
    ASSERT_TRUE(requests.front().runtime.static_capillary_equilibrium_initialized);

    const auto certified_solution =
        gatherFeOrderedSolution(sim.time_history->u());
    const auto pressure_certificate =
        evaluateStaticCapillaryPressureCertificate(
            sim,
            certified_solution,
            effectiveStaticCapillaryEquilibriumOptions(requests.front()),
            /*initialize_compatible_pressure=*/false);
    const auto& certificate = pressure_certificate.report;
    ASSERT_TRUE(probeRecord(pressure_certificate).sampled);
    ASSERT_TRUE(probeRecord(pressure_certificate).range.available)
        << probeRecord(pressure_certificate).range.reason;
    EXPECT_TRUE(probeRecord(pressure_certificate).range.converged);
    EXPECT_FALSE(probeRecord(pressure_certificate).range.breakdown);
    EXPECT_LE(probeRecord(pressure_certificate).range.residual_norm, 2.0e-10);
    EXPECT_LE(probeRecord(pressure_certificate).range.relative_distance,
              2.0e-10);
    EXPECT_LE(certificate.residual_norm, 2.0e-10);
    EXPECT_FALSE(probeRecord(pressure_certificate).constant_field_kkt.constraints_preserve_constants);
    EXPECT_FALSE(probeRecord(pressure_certificate).constant_field_kkt.available);

    svmp::FE::Real initializer_pressure_representative_distance = 0.0;
    for (std::size_t i = 0u; i < expected_pressure_coefficients.size(); ++i) {
      initializer_pressure_representative_distance =
          std::max(initializer_pressure_representative_distance,
                   std::abs(certified_solution[pressure_offset + i] -
                            expected_pressure_coefficients[i]));
    }
    EXPECT_TRUE(std::isfinite(initializer_pressure_representative_distance));

    const auto phi_offset = static_cast<std::size_t>(
        sim.fe_system->fieldDofOffset(phi));
    svmp::FE::Real phi_update = 0.0;
    for (std::size_t i = 0u; i < phi_coefficients.size(); ++i) {
      phi_update =
          std::max(phi_update,
                   std::abs(certified_solution[phi_offset + i] -
                            current[phi_offset + i]));
    }
    EXPECT_LE(phi_update, 2.0e-7);

    auto final_functionals =
        svmp::FE::level_set::evaluateFunctionalGroups(*sim.fe_system, certified_solution, 0.0, 0.0);
    ASSERT_EQ(final_functionals.size(), 1u);
    ASSERT_TRUE(rowHolds(final_functionals.front().values, GroupChannel::active_volume_qpoints));
    const auto gravitational_energy_error = std::abs(
        rowValue<svmp::FE::Real>(final_functionals.front().values, GroupChannel::gravitational_energy) -
        expected_gravitational_energy);
    const auto volume_error = std::abs(
        rowValue<svmp::FE::Real>(final_functionals.front().values, GroupChannel::liquid_volume) -
        expected_volume);
    const auto surface_energy_error = std::abs(
        rowValue<svmp::FE::Real>(final_functionals.front().values, GroupChannel::liquid_gas_surface_energy) -
        interface_measure);
    EXPECT_LE(gravitational_energy_error, 2.0e-10);
    EXPECT_LE(volume_error, 1.0e-11);
    EXPECT_LE(surface_energy_error, 2.0e-10);
    EXPECT_NEAR(rowValue<svmp::FE::Real>(final_functionals.front().values, GroupChannel::young_wall_energy),
                svmp::FE::Real{0.0},
                1.0e-13);

    maximum_pressure_residual =
        std::max(maximum_pressure_residual,
                 static_cast<svmp::FE::Real>(
                     probeRecord(pressure_certificate).range.residual_norm));
    maximum_pressure_relative_distance =
        std::max(maximum_pressure_relative_distance,
                 static_cast<svmp::FE::Real>(
                     probeRecord(pressure_certificate).range.relative_distance));
    maximum_exact_field_production_residual =
        std::max(maximum_exact_field_production_residual,
                 static_cast<svmp::FE::Real>(exact_certificate.residual_norm));
    maximum_production_residual =
        std::max(maximum_production_residual,
                 static_cast<svmp::FE::Real>(certificate.residual_norm));
    maximum_initializer_pressure_representative_distance =
        std::max(maximum_initializer_pressure_representative_distance,
                 initializer_pressure_representative_distance);
    maximum_gravitational_energy_error =
        std::max(maximum_gravitational_energy_error,
                 gravitational_energy_error);
    maximum_volume_error =
        std::max(maximum_volume_error, volume_error);
    maximum_surface_energy_error =
        std::max(maximum_surface_energy_error, surface_energy_error);
    maximum_phi_update = std::max(maximum_phi_update, phi_update);
  }

  EXPECT_EQ(case_count, 60u);
  RecordProperty("wp4_hydrostatic_spatial_dimension", 3);
  RecordProperty("wp4_hydrostatic_spatial_dimension_count", 2);
  RecordProperty("wp4_hydrostatic_coordinate_direction_count", 3);
  RecordProperty("wp4_hydrostatic_dimension_coordinate_pair_count", 5);
  RecordProperty("wp4_hydrostatic_wall_orientation_count", 3);
  RecordProperty("wp4_hydrostatic_active_side_count", 2);
  RecordProperty("wp4_hydrostatic_cut_offset_count", normal_offsets.size());
  RecordProperty("wp4_hydrostatic_gravity_direction_count", 2);
  RecordProperty("wp4_hydrostatic_two_dimensional_case_count", 24);
  RecordProperty("wp4_hydrostatic_three_dimensional_case_count", 36);
  RecordProperty("wp4_hydrostatic_fixed_zero_pressure_gauge_case_count",
                 case_count);
  RecordProperty("wp4_hydrostatic_matrix_case_count", case_count);
  RecordProperty("wp4_hydrostatic_pressure_representability_residual_norm",
                 maximum_pressure_residual);
  RecordProperty("wp4_hydrostatic_pressure_relative_distance",
                 maximum_pressure_relative_distance);
  RecordProperty("wp4_hydrostatic_exact_field_production_residual_norm",
                 maximum_exact_field_production_residual);
  RecordProperty("wp4_hydrostatic_production_residual_norm",
                 maximum_production_residual);
  RecordProperty(
      "wp4_hydrostatic_initializer_pressure_representative_distance",
      maximum_initializer_pressure_representative_distance);
  RecordProperty("wp4_hydrostatic_exact_initializer_pressure_update",
                 maximum_exact_initializer_pressure_update);
  RecordProperty("wp4_hydrostatic_gravitational_energy_error",
                 maximum_gravitational_energy_error);
  RecordProperty("wp4_hydrostatic_volume_error", maximum_volume_error);
  RecordProperty("wp4_hydrostatic_surface_energy_error",
                 maximum_surface_energy_error);
  RecordProperty("wp4_hydrostatic_maximum_phi_update", maximum_phi_update);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     ConsumedContactMarkerAcceptsCurvedHighOrderFragments)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int wall_marker = 17;
  constexpr int interface_marker = 705;
  auto mesh = makeWorkflowBiquadraticQuadMesh();
  for (const auto face : mesh->local_mesh().boundary_faces())
  {
    mesh->local_mesh().set_boundary_label(face, wall_marker);
  }
  const auto mesh_field =
      svmp::MeshFields::attach_field(mesh->local_mesh(),
                                     svmp::EntityKind::Vertex,
                                     "phi",
                                     svmp::FieldScalarType::Float64,
                                     1);
  ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(mesh->local_mesh(),
                                                          mesh_field),
            nullptr);

  auto scalar_space =
      std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Quad4,
                                                  /*order=*/2);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1 });
  const auto velocity = system->addField(svmp::FE::systems::FieldSpec{
      .name = "velocity", .space = velocity_space, .components = 2 });

  application_test::declared_free_surface_functionals::declareFreeSurfaceFunctionalWithForms(
      *system,
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(
          interface_marker, phi, "degenerate_contact",
          "ApplicationDriverLevelSetWorkflows.ContactStageFixture")
          .velocityField(velocity)
          .side(svmp::FE::geometry::CutIntegrationSide::Negative)
          .coefficient("surface_tension", svmp::FE::Real{0.8})
          .wall(wall_marker, svmp::FE::Real{1.04719755119659774615421446109316763})
          .contactWall(wall_marker, svmp::FE::Real{1.04719755119659774615421446109316763},
                       svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceContactLaw::DynamicRenE,
                       svmp::FE::Real{0.5}, svmp::FE::Real{0.2},
                       svmp::FE::Real{0.4})
          .build(),
      velocity_space.get(),
      /*dimension=*/2);
  using svmp::FE::forms::FormExpr;
  const auto stage_velocity = FormExpr::discreteField(velocity, *velocity_space, "u");
  const auto wall_normal = FormExpr::boundaryNormal();
  const auto slip = stage_velocity - inner(stage_velocity, wall_normal) * wall_normal;
  // The extra term probes the stage clock and vanishes at the two recorded
  // endpoint times, where the ordinary slip-dissipation identity also holds.
  const auto clock = FormExpr::time();
  const auto clock_term = (clock - 0.10) * (clock - 0.15) * (clock + 2.0 * FormExpr::timeStep());
  svmp::FE::systems::declareWallFunctionalForm(*system, {
      .prefix = "free_surface." + std::to_string(interface_marker) + ".",
      .quantity = "wall_slip_dissipation",
      .kind = svmp::FE::systems::FunctionalKind::DissipationRate,
      .measure = svmp::FE::systems::WallMeasure::ActiveBoundarySubset,
      .integrand = 2.0 * inner(slip, slip) + clock_term,
      .owner = "stage-clock-test"});

  svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionMarkerKey key{};
  key.source = svmp::FE::interfaces::LevelSetInterfaceSource::fromField(phi);
  key.domain_id = "degenerate_contact";
  key.isovalue = 0.0;
  key.interface_marker = interface_marker;
  key.boundary_marker = wall_marker;
  const int contact_marker =
      svmp::FE::interfaces::stableGeneratedInterfaceBoundaryIntersectionMarker(
          key);
  system->registerGeneratedEmbeddedInterfaceMarker(contact_marker);
  ASSERT_TRUE(
      system->isGeneratedEmbeddedInterfaceMarkerRegistered(contact_marker));
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> phi_vertex_values(mesh->n_vertices(), 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex)
  {
    const auto point = workflowVertexPoint(*mesh, vertex);
    // The interface crosses curved parent geometry.  The generated contact
    // trace must remain available to a registered consumer without falling
    // back to a skipped fragment.
    phi_vertex_values[vertex] =
        svmp::FE::Real{ 2.0 } * (point[0] - svmp::FE::Real{ 0.45 });
  }
  const auto coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      std::span<const svmp::FE::Real>(phi_vertex_values.data(),
                                      phi_vertex_values.size()),
      1u,
      "ApplicationDriver degenerate-contact phi");
  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(*system, phi, coefficients, solution);
  const auto velocity_dofs = static_cast<std::size_t>(
      system->fieldDofHandler(velocity).getNumDofs());
  std::vector<svmp::FE::Real> velocity_coefficients(
      velocity_dofs, svmp::FE::Real{0.2});
  writeWorkflowFieldSlice(
      *system, velocity, velocity_coefficients, solution);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>degenerate_contact</Generated_interface_domain_id>
      <Interface_marker>705</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  ASSERT_NO_THROW((void)refreshActiveCutIntegrationContextFromSolution(
      sim,
      *params,
      std::span<const svmp::FE::Real>(solution.data(), solution.size()),
      lifecycle,
      "application-driver-curved-contact-test"));

  const auto* context = sim.fe_system->cutIntegrationContext();
  ASSERT_NE(context, nullptr);
  ASSERT_TRUE(context->hasLevelSetGeometrySnapshotForMarker(contact_marker));
  ASSERT_EQ(context->levelSetGeometrySnapshots().size(), 1u);
  const auto snapshot = context->levelSetGeometrySnapshots().front();
  ASSERT_NE(snapshot, nullptr);
  ASSERT_EQ(snapshot->contactDomains().size(), 1u);
  EXPECT_EQ(snapshot->contactDomains().front().marker(), contact_marker);
  const auto summary = snapshot->contactDomains().front().summary();
  EXPECT_EQ(summary.fragment_count, 2u);
  EXPECT_EQ(summary.active_fragment_count, 2u);
  EXPECT_EQ(summary.skipped_fragment_count, 0u);
  EXPECT_EQ(snapshot->ledger().orphan_contact_fragment_count, 0u);
  EXPECT_EQ(snapshot->ledger().stale_revision_count, 0u);

  auto endpoint_solution = solution;
  auto previous_solution = solution;
  const auto phi_offset =
      static_cast<std::size_t>(sim.fe_system->fieldDofOffset(phi));
  const auto phi_dof_count = static_cast<std::size_t>(
      sim.fe_system->fieldDofHandler(phi).getNumDofs());
  ASSERT_LE(phi_offset + phi_dof_count, solution.size());
  std::vector<svmp::FE::Real> endpoint_phi_values(
      mesh->n_vertices(), svmp::FE::Real{0.0});
  std::vector<svmp::FE::Real> previous_phi_values(
      mesh->n_vertices(), svmp::FE::Real{0.0});
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    const auto point = workflowVertexPoint(*mesh, vertex);
    endpoint_phi_values[vertex] =
        svmp::FE::Real{2.0} * (point[0] - svmp::FE::Real{0.60});
    previous_phi_values[vertex] =
        svmp::FE::Real{2.0} * (point[0] - svmp::FE::Real{0.30});
  }
  const auto endpoint_coefficients = projectWorkflowVertexValues(
      *sim.fe_system,
      phi,
      endpoint_phi_values,
      1u,
      "ApplicationDriver endpoint contact-stage phi");
  const auto previous_coefficients = projectWorkflowVertexValues(
      *sim.fe_system,
      phi,
      previous_phi_values,
      1u,
      "ApplicationDriver previous contact-stage phi");
  writeWorkflowFieldSlice(
      *sim.fe_system, phi, endpoint_coefficients, endpoint_solution);
  writeWorkflowFieldSlice(
      *sim.fe_system, phi, previous_coefficients, previous_solution);
  for (std::size_t i = 0; i < phi_dof_count; ++i) {
    EXPECT_NEAR(
        svmp::FE::Real{0.5} *
            (endpoint_solution[phi_offset + i] +
             previous_solution[phi_offset + i]),
        solution[phi_offset + i],
        1.0e-13);
  }
  auto factory = svmp::FE::backends::BackendFactory::create(
      svmp::FE::backends::BackendKind::FSILS);
  ASSERT_NE(factory, nullptr);
  auto time_history = svmp::FE::timestepping::TimeHistory::allocate(
      *factory,
      sim.fe_system->dofHandler().getNumDofs(),
      /*history_depth=*/2,
      /*allocate_second_order_state=*/true);
  time_history.setTime(0.10);
  time_history.setDt(0.05);
  time_history.setPrevDt(0.05);
  time_history.setStepIndex(2);
  scatterFeOrderedSolution(time_history.u(), endpoint_solution);
  scatterFeOrderedSolution(time_history.uPrev(), previous_solution);
  scatterFeOrderedSolution(time_history.uPrev2(), previous_solution);
  std::vector<svmp::FE::Real> contact_rate(endpoint_solution.size());
  std::vector<svmp::FE::Real> contact_acceleration(
      endpoint_solution.size());
  for (std::size_t i = 0u; i < endpoint_solution.size(); ++i) {
    contact_rate[i] = svmp::FE::Real{2.0} +
                      static_cast<svmp::FE::Real>(i);
    contact_acceleration[i] = svmp::FE::Real{3.0} +
                              static_cast<svmp::FE::Real>(i);
  }
  scatterFeOrderedSolution(time_history.uDot(), contact_rate);
  scatterFeOrderedSolution(time_history.uDDot(), contact_acceleration);

  // Emulate the four TimeLoop acceptance transitions without requiring a
  // second nonlinear solve fixture: finalized generalized-alpha endpoint,
  // final-candidate stage rebuild, TimeHistory::acceptStep(), then the first
  // accepted-callback provenance capture/bind.
  auto acceptance_order_history =
      svmp::FE::timestepping::TimeHistory::allocate(
          *factory,
          sim.fe_system->dofHandler().getNumDofs(),
          /*history_depth=*/2,
          /*allocate_second_order_state=*/false);
  acceptance_order_history.setTime(0.05);
  acceptance_order_history.setDt(0.05);
  acceptance_order_history.setPrevDt(0.05);
  acceptance_order_history.setStepIndex(1);
  scatterFeOrderedSolution(
      acceptance_order_history.u(), previous_solution);
  scatterFeOrderedSolution(
      acceptance_order_history.uPrev(), previous_solution);
  scatterFeOrderedSolution(
      acceptance_order_history.uPrev2(), previous_solution);
  // The solve/finalization transition publishes the authoritative endpoint
  // that on_step_candidate_ready must consume.
  scatterFeOrderedSolution(
      acceptance_order_history.u(), endpoint_solution);
  const auto finalized_endpoint_solution =
      gatherFeOrderedSolution(acceptance_order_history.u());
  const auto candidate_ready_previous_solution =
      gatherFeOrderedSolution(acceptance_order_history.uPrev());
  EXPECT_EQ(finalized_endpoint_solution, endpoint_solution);
  EXPECT_EQ(candidate_ready_previous_solution, previous_solution);

  ASSERT_NO_THROW((void)refreshActiveCutIntegrationContextFromSolution(
      sim,
      *params,
      finalized_endpoint_solution,
      lifecycle,
      "application-driver-contact-endpoint-before-stage-test"));
  ActiveCutContextRefreshCache contact_stage_refresh_cache;
  const auto active_cut_requests = activeCutVolumeRequests(*params);
  const auto previous_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          candidate_ready_previous_solution,
          activeFESystemCommunicator(*sim.fe_system));
  const auto endpoint_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          finalized_endpoint_solution,
          activeFESystemCommunicator(*sim.fe_system));
  const svmp::FE::timestepping::utils::GeneralizedAlphaFirstOrderParams
          generalized_alpha_parameters{
              .alpha_m = svmp::FE::Real{0.5},
              .alpha_f = svmp::FE::Real{0.5},
              .gamma = svmp::FE::Real{0.5},
          };
  const auto& contact_stage_mesh = sim.fe_system->meshAccess();
  std::vector<svmp::FE::Real> exact_stage_phi_vertex_values(
      mesh->n_vertices(), svmp::FE::Real{0.0});
  for (std::size_t vertex = 0u; vertex < mesh->n_vertices(); ++vertex) {
    const auto point = workflowVertexPoint(*mesh, vertex);
    exact_stage_phi_vertex_values[vertex] =
        svmp::FE::Real{2.0} * (point[0] - svmp::FE::Real{0.40});
  }
  const auto exact_stage_phi_coefficients = projectWorkflowVertexValues(
      *sim.fe_system,
      phi,
      exact_stage_phi_vertex_values,
      1u,
      "ApplicationDriver exact non-affine contact-stage phi");
  auto exact_operator_stage_solution = solution;
  writeWorkflowFieldSlice(
      *sim.fe_system,
      phi,
      exact_stage_phi_coefficients,
      exact_operator_stage_solution);
  const auto velocity_offset = static_cast<std::size_t>(
      sim.fe_system->fieldDofOffset(velocity));
  ASSERT_LT(velocity_offset + 1u, exact_operator_stage_solution.size());
  exact_operator_stage_solution[velocity_offset] = svmp::FE::Real{0.35};
  exact_operator_stage_solution[velocity_offset + 1u] =
      svmp::FE::Real{-0.0};
  const auto contact_stage_declarations =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).declarations();
  // The level a generalized-alpha integrator issues with the parameters
  // above for attempt 0 of step 2 from 0.05 to 0.10.
  const auto generalized_alpha_level =
      svmp::FE::timestepping::test::issuedParameterLevel(
          generalized_alpha_parameters,
          {.step = 2u,
           .attempt = 0u,
           .start = svmp::FE::Real{0.05},
           .end = svmp::FE::Real{0.10},
           .dt = svmp::FE::Real{0.05}},
          svmp::FE::Real{0.075}, svmp::FE::Real{0.075});
  svmp::FE::timestepping::AttemptStageSnapshot
      exact_operator_stage_observation{
          .time_level = generalized_alpha_level,
          .stamp = {
              .geometry_revision = contact_stage_mesh.geometryRevision(),
              .topology_revision = contact_stage_mesh.topologyRevision(),
              .ownership_revision = contact_stage_mesh.ownershipRevision(),
              .numbering_revision = contact_stage_mesh.numberingRevision(),
              .field_layout_revision =
                  contact_stage_mesh.fieldLayoutRevision(),
              .label_revision = contact_stage_mesh.labelRevision(),
              .active_configuration_epoch =
                  contact_stage_mesh.activeConfigurationEpoch(),
              .coordinate_configuration_key =
                  contact_stage_mesh.coordinateConfigurationKey(),
          },
          .boundary_fingerprint =
              svmp::FE::level_set::interfaceStageBoundaryFingerprint(contact_stage_mesh, contact_stage_declarations, svmp::Physics::formulations::navier_stokes::free_surface::freeSurfaceFunctionalGroupTexts().stage_capture, {}),
      };
  auto exact_operator_stage_history =
      svmp::FE::timestepping::TimeHistory::allocate(
          *factory,
          sim.fe_system->dofHandler().getNumDofs(),
          /*history_depth=*/2,
          /*allocate_second_order_state=*/false);
  scatterFeOrderedSolution(
      exact_operator_stage_history.u(), exact_operator_stage_solution);
  exact_operator_stage_observation.slices =
      svmp::FE::systems::captureFieldSlicesCollectively(
          *sim.fe_system,
          svmp::FE::level_set::interfaceStageCapturedFields(contact_stage_declarations, {}),
          exact_operator_stage_history.u(),
          activeFESystemCommunicator(*sim.fe_system),
          svmp::Physics::formulations::navier_stokes::free_surface::contactStageSliceTexts);
  std::optional<std::size_t> retained_phi_entry;
  std::optional<std::size_t> retained_velocity_entry;
  for (auto& field :
       exact_operator_stage_observation.slices.slices) {
    if (field.field == phi) {
      ASSERT_FALSE(field.values.empty());
      retained_phi_entry = static_cast<std::size_t>(field.offset);
    }
    if (field.field == velocity) {
      ASSERT_GT(field.values.size(), 1u);
      EXPECT_EQ(
          std::bit_cast<std::uint64_t>(field.values[1]),
          std::bit_cast<std::uint64_t>(svmp::FE::Real{-0.0}));
      retained_velocity_entry = static_cast<std::size_t>(field.offset);
    }
  }
  ASSERT_TRUE(retained_phi_entry.has_value());
  ASSERT_TRUE(retained_velocity_entry.has_value());
  // This is the production on_step_candidate_ready rebuild, after endpoint
  // finalization rather than from an earlier conservative-phase candidate.
  auto contact_stage_candidate =
      buildAcceptedFreeSurfaceContactStageCandidate(
          sim,
          *params,
          lifecycle,
          contact_stage_refresh_cache,
          active_cut_requests,
          generalized_alpha_level,
          svmp::FE::Real{0.05},
          previous_state_revision,
          endpoint_state_revision,
          candidate_ready_previous_solution,
          finalized_endpoint_solution,
          nullptr,
          contactCaptureContext(*sim.fe_system),
          exact_operator_stage_observation);
  auto contact_stages = ownStageBlocks(contact_stage_candidate);
  const auto& contact_stage_constraints =
      contact_stage_candidate.evidence.boundary_constraints;
  ASSERT_EQ(contact_stages.size(), 1u);
  ASSERT_FALSE(
      contact_stages.front().stage_level.integrator_parameters.empty());
  EXPECT_EQ(
      contact_stages.front().stage_level.integrator_parameters,
      generalized_alpha_level.integrator_parameters);
  EXPECT_DOUBLE_EQ(
      ownStageState(contact_stage_candidate)[*retained_velocity_entry],
      svmp::FE::Real{0.35});
  EXPECT_NE(
      ownStageState(contact_stage_candidate)[*retained_velocity_entry],
      svmp::FE::Real{0.5} *
          (candidate_ready_previous_solution[*retained_velocity_entry] +
           finalized_endpoint_solution[*retained_velocity_entry]));
  EXPECT_DOUBLE_EQ(
      ownStageState(contact_stage_candidate)[*retained_phi_entry],
      exact_operator_stage_solution[*retained_phi_entry]);
  EXPECT_NE(
      ownStageState(contact_stage_candidate)[*retained_phi_entry],
      svmp::FE::Real{0.5} *
          (candidate_ready_previous_solution[*retained_phi_entry] +
           finalized_endpoint_solution[*retained_phi_entry]));
  ASSERT_EQ(contact_stages.front().boundaries.size(), 1u);
  EXPECT_GT(rowValue<svmp::FE::Real>(contact_stages.front().values, StageTotal::contact_stage_measure), 0.0);
  const auto& stage_wall = contact_stages.front().boundaries.front().values;
  ASSERT_GT(rowValue<svmp::FE::Real>(stage_wall, StageWall::contact_wetted_wall_measure), 0.);
  EXPECT_NEAR(rowValue<svmp::FE::Real>(stage_wall, StageWall::contact_wall_slip_dissipation),
              2. * rowValue<svmp::FE::Real>(stage_wall, StageWall::contact_wall_slip_speed_squared_integral) +
                  (0.075 - 0.10) * (0.075 - 0.15) * (0.075 + 2. * 0.05) *
                  rowValue<svmp::FE::Real>(stage_wall, StageWall::contact_wetted_wall_measure), 1e-13);
  EXPECT_GT(rowValue<svmp::FE::Real>(contact_stages.front().values, StageTotal::contact_stage_line_friction_dissipation), 0.0);
  EXPECT_NEAR(
      rowValue<std::vector<svmp::FE::Real>>(contact_stages.front().boundaries.front().values, StageWall::contact_mean_position)[0],
      svmp::FE::Real{0.40},
      1.0e-12);
  for (const auto component :
       rowValue<std::vector<svmp::FE::Real>>(contact_stages.front().boundaries.front().values,
                     StageWall::contact_mean_contact_line_tangent)) {
    EXPECT_TRUE(std::isfinite(component));
  }
  EXPECT_EQ(
      contact_stages.front().stage_state_revision,
      svmp::FE::systems::acceptedStageRevision(
          previous_state_revision,
          endpoint_state_revision,
          contact_stages.front().geometry_revision.snapshot_revision_key,
          generalized_alpha_level,
          ownStageState(contact_stage_candidate)));
  auto changed_stage_solution = ownStageState(contact_stage_candidate);
  ASSERT_FALSE(changed_stage_solution.empty());
  changed_stage_solution.back() += svmp::FE::Real{0.125};
  EXPECT_NE(
      contact_stages.front().stage_state_revision,
      svmp::FE::systems::acceptedStageRevision(
          previous_state_revision,
          endpoint_state_revision,
          contact_stages.front().geometry_revision.snapshot_revision_key,
          generalized_alpha_level,
          changed_stage_solution));
  auto changed_step_level = generalized_alpha_level;
  changed_step_level.integrator_parameters.at(3).second =
      svmp::FE::Real{0.10};
  EXPECT_NE(
      contact_stages.front().stage_state_revision,
      svmp::FE::systems::acceptedStageRevision(
          previous_state_revision,
          endpoint_state_revision,
          contact_stages.front().geometry_revision.snapshot_revision_key,
          changed_step_level,
          ownStageState(contact_stage_candidate)));
  const auto raw_endpoint_revision_before_accept =
      acceptance_order_history.u().valueRevision();
  acceptance_order_history.acceptStep(0.05);
  EXPECT_EQ(acceptance_order_history.stepIndex(), 2);
  EXPECT_DOUBLE_EQ(acceptance_order_history.time(), 0.10);
  EXPECT_NE(acceptance_order_history.u().valueRevision(),
            raw_endpoint_revision_before_accept);
  const auto accepted_callback_endpoint =
      gatherFeOrderedSolution(acceptance_order_history.u());
  EXPECT_EQ(accepted_callback_endpoint, finalized_endpoint_solution);
  const auto pre_maintenance_endpoint_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          accepted_callback_endpoint,
          activeFESystemCommunicator(*sim.fe_system));
  EXPECT_EQ(contact_stages.front().endpoint_state_revision,
            pre_maintenance_endpoint_state_revision);
  // These are the first accepted-callback operations: reject content drift,
  // then bind the preserved endpoint content and recompute the composite
  // stage hash after acceptStep has changed backend mutation counters.
  ASSERT_NO_THROW(
      svmp::FE::systems::requireEndpointUnchanged(
          endpoint_state_revision,
          accepted_callback_endpoint,
          activeFESystemCommunicator(*sim.fe_system),
          svmp::FE::level_set::kMaintenanceAlgebraicRevisionDivergenceText,
          svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageTexts.endpoint_changed));
  ASSERT_NO_THROW(
      svmp::FE::systems::bindAcceptedStagesToEndpointRevision(
          std::span(contact_stages),
          pre_maintenance_endpoint_state_revision,
          ownStageState(contact_stage_candidate),
          activeFESystemCommunicator(*sim.fe_system),
          svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageTexts.binding));
  EXPECT_EQ(
      contact_stages.front().endpoint_state_revision,
      pre_maintenance_endpoint_state_revision);
  // The stage's own stage time and fraction, with the parameters issued
  // above.
  auto bound_stage_level = generalized_alpha_level;
  bound_stage_level.state_time =
      contact_stages.front().stage_level.state_time;
  bound_stage_level.stage_fraction =
      contact_stages.front().stage_level.stage_fraction;
  EXPECT_EQ(
      contact_stages.front().stage_state_revision,
      svmp::FE::systems::acceptedStageRevision(
          contact_stages.front().previous_state_revision,
          pre_maintenance_endpoint_state_revision,
          contact_stages.front()
              .geometry_revision.snapshot_revision_key,
          bound_stage_level,
          ownStageState(contact_stage_candidate)));
  ASSERT_NO_THROW(
      svmp::FE::systems::requireEndpointUnchanged(
          pre_maintenance_endpoint_state_revision,
          accepted_callback_endpoint,
          activeFESystemCommunicator(*sim.fe_system),
          svmp::FE::level_set::kMaintenanceAlgebraicRevisionDivergenceText,
          svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageTexts.endpoint_changed));
  auto stale_endpoint_solution = endpoint_solution;
  ASSERT_FALSE(stale_endpoint_solution.empty());
  stale_endpoint_solution.back() += svmp::FE::Real{0.125};
  EXPECT_THROW(
      svmp::FE::systems::requireEndpointUnchanged(
          pre_maintenance_endpoint_state_revision,
          stale_endpoint_solution,
          activeFESystemCommunicator(*sim.fe_system),
          svmp::FE::level_set::kMaintenanceAlgebraicRevisionDivergenceText,
          svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageTexts.endpoint_changed),
      std::runtime_error);
  const auto endpoint_contact_stages = svmp::Physics::test::stageBlocks(
      svmp::Physics::test::interfaceStagesAt(
          *sim.fe_system,
          svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).declarations(),
          svmp::FE::timestepping::endpointTimeLevel(svmp::FE::Real{0.10}),
          svmp::FE::Real{0.05},
          previous_state_revision,
          pre_maintenance_endpoint_state_revision,
          endpoint_solution));
  ASSERT_EQ(endpoint_contact_stages.size(), 1u);
  ASSERT_EQ(endpoint_contact_stages.front().boundaries.size(), 1u);
  for (const auto step : {0.025, 0.075}) {
    const auto stages = svmp::Physics::test::stageBlocks(svmp::Physics::test::interfaceStagesAt(
        *sim.fe_system, contact_stage_declarations,
        svmp::FE::timestepping::endpointTimeLevel(0.20), step,
        previous_state_revision, pre_maintenance_endpoint_state_revision, endpoint_solution));
    ASSERT_EQ(stages.size(), 1u);
    ASSERT_EQ(stages.front().boundaries.size(), 1u);
    const auto& wall = stages.front().boundaries.front().values;
    EXPECT_NEAR(rowValue<svmp::FE::Real>(wall, StageWall::contact_wall_slip_dissipation),
                2. * rowValue<svmp::FE::Real>(wall, StageWall::contact_wall_slip_speed_squared_integral) +
                    (0.20 - 0.10) * (0.20 - 0.15) * (0.20 + 2. * step) *
                    rowValue<svmp::FE::Real>(wall, StageWall::contact_wetted_wall_measure), 1e-13);
  }
  EXPECT_NEAR(
      rowValue<std::vector<svmp::FE::Real>>(endpoint_contact_stages.front().boundaries.front().values, StageWall::contact_mean_position)[0],
      svmp::FE::Real{0.60},
      1.0e-12);
  const auto endpoint_snapshot_revision =
      sim.fe_system->cutIntegrationContext()
          ->levelSetGeometrySnapshotRevisionForMarker(interface_marker);
  EXPECT_NE(endpoint_snapshot_revision,
            contact_stages.front()
                .geometry_revision.snapshot_revision_key);

  // The captured accepted-stage wall constraints carry the identity of
  // the accepted contact cells (decision D4).  The projection
  // reinitialization that consumed them was retired (decision D47).
  ASSERT_FALSE(contact_stage_constraints.empty());
  for (const auto& constraint : contact_stage_constraints) {
    EXPECT_EQ(constraint.interface_marker, interface_marker);
    EXPECT_EQ(constraint.boundary_marker, wall_marker);
    EXPECT_NE(constraint.parent_cell_global_id,
              svmp::FE::INVALID_GLOBAL_INDEX);
    EXPECT_EQ(constraint.geometry_revision,
              contact_stages.front()
                  .geometry_revision.snapshot_revision_key);
  }

  auto endpoint_maintenance_stage_candidate =
      buildAcceptedFreeSurfaceContactStageCandidate(
          sim,
          *params,
          lifecycle,
          contact_stage_refresh_cache,
          active_cut_requests,
          svmp::FE::timestepping::endpointTimeLevel(svmp::FE::Real{0.10}),
          svmp::FE::Real{0.05},
          previous_state_revision,
          pre_maintenance_endpoint_state_revision,
          previous_solution,
          endpoint_solution,
          nullptr,
          contactCaptureContext(*sim.fe_system),
          std::nullopt);
  const auto endpoint_maintenance_stages =
      ownStageBlocks(endpoint_maintenance_stage_candidate);
  const auto& endpoint_maintenance_constraints =
      endpoint_maintenance_stage_candidate.evidence.boundary_constraints;
  ASSERT_EQ(endpoint_maintenance_stages.size(), 1u);
  ASSERT_EQ(endpoint_maintenance_stages.front().boundaries.size(), 1u);
  EXPECT_EQ(
      ownStageState(endpoint_maintenance_stage_candidate),
      endpoint_solution);
  EXPECT_DOUBLE_EQ(
      endpoint_maintenance_stages.front().stage_level.state_time,
      svmp::FE::Real{0.10});
  EXPECT_DOUBLE_EQ(
      endpoint_maintenance_stages.front().stage_level.stage_fraction,
      svmp::FE::Real{1.0});
  EXPECT_NEAR(
      rowValue<std::vector<svmp::FE::Real>>(endpoint_maintenance_stages.front().boundaries.front().values, StageWall::contact_mean_position)[0],
      svmp::FE::Real{0.60},
      1.0e-12);

  ASSERT_FALSE(endpoint_maintenance_constraints.empty());
  for (const auto& constraint : endpoint_maintenance_constraints) {
    EXPECT_EQ(constraint.interface_marker, interface_marker);
    EXPECT_EQ(constraint.boundary_marker, wall_marker);
    EXPECT_EQ(constraint.geometry_revision,
              endpoint_maintenance_stages.front()
                  .geometry_revision.snapshot_revision_key);
  }

  // No maintenance changes the accepted endpoint.
  const auto& endpoint_after = endpoint_solution;
  const auto accepted_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          endpoint_after,
          activeFESystemCommunicator(*sim.fe_system));
  EXPECT_EQ(accepted_state_revision, pre_maintenance_endpoint_state_revision);
  ASSERT_NO_THROW(svmp::FE::level_set::recordAcceptedFunctionalGroups(
      *sim.fe_system,
      {.stamp = {.step = 2u, .time = svmp::FE::Real{0.10}, .dt = svmp::FE::Real{0.05}},
       .pre_maintenance_state_revision = pre_maintenance_endpoint_state_revision,
       .state_revision = accepted_state_revision},
      endpoint_maintenance_stage_candidate.records,
      {},
      {},
      functionalGroupCoverageTexts));
  const auto history =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history();
  ASSERT_EQ(history.size(), 1u);
  EXPECT_EQ(
      history.front().pre_maintenance_state_revision,
      pre_maintenance_endpoint_state_revision);
  EXPECT_EQ(history.front().pre_maintenance_state_revision,
            history.front().state_revision);
  EXPECT_EQ(history.front().state_revision, accepted_state_revision);
  ASSERT_FALSE(history.front().stages.empty());
  EXPECT_EQ(
      history.front().stages.back().endpoint_state_revision,
      history.front().pre_maintenance_state_revision);
  EXPECT_DOUBLE_EQ(history.front().stages.back().stage_level.state_time,
                   svmp::FE::Real{0.10});
  EXPECT_DOUBLE_EQ(
      history.front().stages.back().stage_level.stage_fraction,
      svmp::FE::Real{1.0});
  EXPECT_EQ(history.front().stages.back().geometry_revision
                .snapshot_revision_key,
            endpoint_maintenance_stages.front()
                .geometry_revision.snapshot_revision_key);
  EXPECT_TRUE(history.front().centroid_secants.empty());

  auto next_solution = endpoint_after;
  std::vector<svmp::FE::Real> next_phi_values(
      mesh->n_vertices(), svmp::FE::Real{0.0});
  for (std::size_t vertex = 0u; vertex < mesh->n_vertices(); ++vertex) {
    const auto point = workflowVertexPoint(*mesh, vertex);
    next_phi_values[vertex] =
        svmp::FE::Real{2.0} *
        (point[0] - svmp::FE::Real{0.65});
  }
  const auto next_phi_coefficients = projectWorkflowVertexValues(
      *sim.fe_system,
      phi,
      next_phi_values,
      1u,
      "ApplicationDriver next accepted contact-stage phi");
  writeWorkflowFieldSlice(
      *sim.fe_system, phi, next_phi_coefficients, next_solution);
  ASSERT_NO_THROW((void)refreshActiveCutIntegrationContextFromSolution(
      sim,
      *params,
      std::span<const svmp::FE::Real>(next_solution.data(),
                                      next_solution.size()),
      lifecycle,
      "application-driver-next-contact-endpoint-test"));
  const auto next_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          next_solution,
          activeFESystemCommunicator(*sim.fe_system));
  const auto next_contact_stage_lists =
      svmp::Physics::test::interfaceStagesAt(
          *sim.fe_system,
          svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).declarations(),
          svmp::FE::timestepping::endpointTimeLevel(svmp::FE::Real{0.15}),
          svmp::FE::Real{0.05},
          accepted_state_revision,
          next_state_revision,
          next_solution);
  const auto next_contact_stages = svmp::Physics::test::stageBlocks(next_contact_stage_lists);
  ASSERT_EQ(next_contact_stages.size(), 1u);
  ASSERT_EQ(next_contact_stages.front().boundaries.size(), 1u);
  EXPECT_NEAR(
      rowValue<std::vector<svmp::FE::Real>>(next_contact_stages.front().boundaries.front().values, StageWall::contact_mean_position)[0],
      svmp::FE::Real{0.65},
      1.0e-12);

  testing::internal::CaptureStdout();
  ASSERT_NO_THROW(svmp::FE::level_set::recordAcceptedFunctionalGroups(
      *sim.fe_system,
      {.stamp = {.step = 3u, .time = svmp::FE::Real{0.15}, .dt = svmp::FE::Real{0.05}},
       .pre_maintenance_state_revision = next_state_revision,
       .state_revision = next_state_revision},
      svmp::FE::level_set::stageOnlyRecords(
          svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).declarations(),
          next_contact_stage_lists, {}),
      {},
      {},
      functionalGroupCoverageTexts));
  const auto contact_kinematics_output =
      testing::internal::GetCapturedStdout();
  EXPECT_NE(
      contact_kinematics_output.find(
          "contact_geometric_kinematics_available=true"),
      std::string::npos);
  EXPECT_NE(
      contact_kinematics_output.find(
          "contact_projected_centroid_speed="),
      std::string::npos);
  EXPECT_NE(
      contact_kinematics_output.find(
          "contact_fluid_minus_geometric_speed="),
      std::string::npos);

  const auto kinematics_history =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history();
  ASSERT_EQ(kinematics_history.size(), 2u);
  EXPECT_TRUE(
      kinematics_history.front().centroid_secants.empty());
  ASSERT_FALSE(kinematics_history.back().stages.empty());
  ASSERT_EQ(
      kinematics_history.back().centroid_secants.size(), 1u);
  const auto kinematics =
      kinematics_history.back().centroid_secants.front();
  const auto previous_contact_wall =
      kinematics_history.front().stages.back().boundaries.front().values;
  const auto current_contact_wall =
      kinematics_history.back().stages.back().boundaries.front().values;
  EXPECT_EQ(kinematics.boundary_marker, wall_marker);
  EXPECT_EQ(kinematics.previous_accepted_step, 2u);
  EXPECT_DOUBLE_EQ(
      kinematics.previous_accepted_time,
      svmp::FE::Real{0.10});
  EXPECT_DOUBLE_EQ(
      kinematics.previous_stage_time,
      svmp::FE::Real{0.10});
  EXPECT_EQ(
      kinematics.previous_stage_state_revision,
      kinematics_history.front().stages.back().stage_state_revision);
  EXPECT_EQ(
      kinematics.previous_snapshot_revision_key,
      kinematics_history.front().stages.back().geometry_revision.snapshot_revision_key);
  EXPECT_DOUBLE_EQ(
      kinematics.stage_time_interval,
      svmp::FE::Real{0.05});
  svmp::FE::Real expected_projected_displacement = 0.0;
  svmp::FE::Real projection_norm_squared = 0.0;
  for (std::size_t component = 0u; component < 3u; ++component) {
    EXPECT_DOUBLE_EQ(
        kinematics.previous_mean_position[component],
        rowValue<std::vector<svmp::FE::Real>>(previous_contact_wall, StageWall::contact_mean_position)[component]);
    expected_projected_displacement +=
        (rowValue<std::vector<svmp::FE::Real>>(current_contact_wall, StageWall::contact_mean_position)[component] -
         rowValue<std::vector<svmp::FE::Real>>(previous_contact_wall, StageWall::contact_mean_position)[component]) *
        kinematics.projection_direction[component];
    projection_norm_squared +=
        kinematics.projection_direction[component] *
        kinematics.projection_direction[component];
  }
  EXPECT_NEAR(std::sqrt(projection_norm_squared), 1.0, 1.0e-13);
  EXPECT_NEAR(
      kinematics.projected_centroid_speed,
      expected_projected_displacement /
          kinematics.stage_time_interval,
      1.0e-12);
  ASSERT_FALSE(std::holds_alternative<std::monostate>(current_contact_wall[StageWall::contact_mean_speed]));
  EXPECT_DOUBLE_EQ(
      kinematics.mean_field_speed,
      rowValue<svmp::FE::Real>(current_contact_wall, StageWall::contact_mean_speed));
  EXPECT_NEAR(
      kinematics.field_minus_geometric_speed,
      kinematics.mean_field_speed -
          kinematics.projected_centroid_speed,
      1.0e-12);
  ASSERT_NO_THROW(svmp::FE::level_set::recordAcceptedFunctionalGroups(
      *sim.fe_system,
      {.stamp = {.step = 3u, .time = svmp::FE::Real{0.15}, .dt = svmp::FE::Real{0.05}},
       .pre_maintenance_state_revision = next_state_revision,
       .state_revision = next_state_revision},
      svmp::FE::level_set::stageOnlyRecords(
          svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).declarations(),
          next_contact_stage_lists, {}),
      {},
      {},
      functionalGroupCoverageTexts));
  EXPECT_EQ(
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history().size(), 2u);
#endif
}

// The stage solution of an accepted contact stage, bit for bit.
// - An endpoint stage (stage fraction 1) is (1 - 1) * previous + 1 * endpoint.
//   It follows the endpoint it is handed (here an edited endpoint), and a -0
//   there becomes +0 where the previous value is +0 or positive: it is not a
//   copy of the endpoint.
// - A first-order generalized-alpha stage at alpha_f (rho_inf = 0.5) is
//   (1 - alpha_f) * previous + alpha_f * endpoint for every field, with the
//   level-set and velocity slices then overwritten by the captured
//   operator-stage values, -0 included.  The passive field keeps the
//   interpolated bits; the reordered form previous + alpha_f * (endpoint -
//   previous) differs from them in entries 3, 5, 6, 7 and 8.
// - A first-order generalized-alpha stage at alpha_f = 1 (rho_inf = 0) has
//   the endpoint stage's fraction, but the captured slices still win: whether
//   a stage overlays captured values does not follow from its fraction.
TEST(ApplicationDriverLevelSetWorkflows, ContactStageSolutionKeepsItsBits)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int wall_marker = 17;
  constexpr int interface_marker = 711;
  auto mesh = makeWorkflowBiquadraticQuadMesh();
  for (const auto face : mesh->local_mesh().boundary_faces()) {
    mesh->local_mesh().set_boundary_label(face, wall_marker);
  }
  ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(
                mesh->local_mesh(),
                svmp::MeshFields::attach_field(mesh->local_mesh(),
                                               svmp::EntityKind::Vertex,
                                               "phi",
                                               svmp::FieldScalarType::Float64,
                                               1)),
            nullptr);
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4, /*order=*/2);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  const auto velocity = system->addField(svmp::FE::systems::FieldSpec{
      .name = "velocity", .space = velocity_space, .components = 2});
  const auto passive = system->addField(svmp::FE::systems::FieldSpec{
      .name = "passive", .space = scalar_space, .components = 1});

  application_test::declared_free_surface_functionals::declareFreeSurfaceFunctionalWithForms(
      *system,
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(
          interface_marker, phi, "contact_stage_bits",
          "ApplicationDriverLevelSetWorkflows.ContactStageBits")
          .velocityField(velocity)
          .side(svmp::FE::geometry::CutIntegrationSide::Negative)
          .coefficient("surface_tension", svmp::FE::Real{0.8})
          .wall(wall_marker, svmp::FE::Real{1.04719755119659774615421446109316763})
          .contactWall(wall_marker, svmp::FE::Real{1.04719755119659774615421446109316763},
                       svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceContactLaw::DynamicRenE,
                       svmp::FE::Real{0.5}, svmp::FE::Real{0.2},
                       svmp::FE::Real{0.4})
          .build(),
      velocity_space.get(),
      /*dimension=*/2);
  svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionMarkerKey key{};
  key.source = svmp::FE::interfaces::LevelSetInterfaceSource::fromField(phi);
  key.domain_id = "contact_stage_bits";
  key.isovalue = 0.0;
  key.interface_marker = interface_marker;
  key.boundary_marker = wall_marker;
  system->registerGeneratedEmbeddedInterfaceMarker(
      svmp::FE::interfaces::stableGeneratedInterfaceBoundaryIntersectionMarker(
          key));
  ASSERT_NO_THROW(system->setup({}));

  const auto size = static_cast<std::size_t>(
      system->dofHandler().getNumDofs());
  const auto phi_coefficients = [&](svmp::FE::Real crossing) {
    std::vector<svmp::FE::Real> values(mesh->n_vertices(), 0.0);
    for (std::size_t vertex = 0u; vertex < mesh->n_vertices(); ++vertex) {
      values[vertex] = svmp::FE::Real{2.0} *
                       (workflowVertexPoint(*mesh, vertex)[0] - crossing);
    }
    return projectWorkflowVertexValues(
        *system, phi, values, 1u, "ApplicationDriver contact-stage bits phi");
  };
  const auto make_state = [&](svmp::FE::Real crossing,
                              const std::vector<svmp::FE::Real>& velocity_values,
                              const std::vector<svmp::FE::Real>& passive_values) {
    std::vector<svmp::FE::Real> state(size, 0.0);
    writeWorkflowFieldSlice(*system, phi, phi_coefficients(crossing), state);
    writeWorkflowFieldSlice(*system, velocity, velocity_values, state);
    writeWorkflowFieldSlice(*system, passive, passive_values, state);
    return state;
  };
  const auto velocity_count = static_cast<std::size_t>(
      system->fieldDofHandler(velocity).getNumDofs());
  const auto passive_count = static_cast<std::size_t>(
      system->fieldDofHandler(passive).getNumDofs());
  ASSERT_EQ(passive_count, 9u);
  const std::vector<svmp::FE::Real> previous_passive{
      0.75, -0.75, -0.75, -0.0, 0.0, 1.5, 2.25, -3.5, 10.0};
  const std::vector<svmp::FE::Real> endpoint_passive{
      -0.0, -0.0, 0.0, -0.0, -0.0, 0.3, 0.1, 7.0, -1.0 / 3.0};
  const std::vector<svmp::FE::Real> uniform_velocity(
      velocity_count, svmp::FE::Real{0.2});
  auto endpoint_velocity = uniform_velocity;
  endpoint_velocity[0] = -0.0;
  endpoint_velocity[1] = -0.0;
  const auto previous_solution =
      make_state(0.30, uniform_velocity, previous_passive);
  const auto edited_endpoint =
      make_state(0.60, endpoint_velocity, endpoint_passive);
  // The operator-stage state a first-order generalized-alpha attempt
  // converged to: other level-set and velocity values, -0 included.
  auto captured_velocity = uniform_velocity;
  captured_velocity[0] = 0.35;
  captured_velocity[1] = -0.0;
  const auto operator_stage_solution = make_state(
      0.40, captured_velocity, std::vector<svmp::FE::Real>(passive_count, 9.0));
  const auto passive_offset = static_cast<std::size_t>(
      system->fieldDofOffset(passive));
  const auto velocity_offset = static_cast<std::size_t>(
      system->fieldDofOffset(velocity));

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>contact_stage_bits</Generated_interface_domain_id>
      <Interface_marker>711</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  ASSERT_NO_THROW((void)refreshActiveCutIntegrationContextFromSolution(
      sim,
      *params,
      edited_endpoint,
      lifecycle,
      "application-driver-contact-stage-bits-endpoint"));
  ActiveCutContextRefreshCache refresh_cache;
  const auto active_cut_requests = activeCutVolumeRequests(*params);
  const auto comm = activeFESystemCommunicator(*sim.fe_system);
  const auto previous_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(previous_solution, comm);
  const auto endpoint_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(edited_endpoint, comm);
  const auto bits = [](svmp::FE::Real value) {
    return std::bit_cast<std::uint64_t>(value);
  };

  // Endpoint stage.
  const auto endpoint_stage = buildAcceptedFreeSurfaceContactStageCandidate(
      sim,
      *params,
      lifecycle,
      refresh_cache,
      active_cut_requests,
      svmp::FE::timestepping::endpointTimeLevel(svmp::FE::Real{0.10}),
      svmp::FE::Real{0.05},
      previous_state_revision,
      endpoint_state_revision,
      previous_solution,
      edited_endpoint,
      nullptr,
      contactCaptureContext(*sim.fe_system),
      std::nullopt);
  ASSERT_EQ(ownStageBlocks(endpoint_stage).size(), 1u);
  ASSERT_EQ(ownStageState(endpoint_stage).size(), size);
  for (std::size_t i = 0u; i < size; ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(bits(ownStageState(endpoint_stage)[i]),
              bits((svmp::FE::Real{1.0} - svmp::FE::Real{1.0}) *
                       previous_solution[i] +
                   svmp::FE::Real{1.0} * edited_endpoint[i]));
  }
  const std::vector<std::uint64_t> endpoint_passive_bits{
      0x0000000000000000u, 0x8000000000000000u, 0x0000000000000000u,
      0x8000000000000000u, 0x0000000000000000u, 0x3fd3333333333333u,
      0x3fb999999999999au, 0x401c000000000000u, 0xbfd5555555555555u};
  for (std::size_t i = 0u; i < passive_count; ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(bits(ownStageState(endpoint_stage)[passive_offset + i]),
              endpoint_passive_bits[i]);
  }
  EXPECT_EQ(bits(ownStageState(endpoint_stage)[velocity_offset]), 0u);
  EXPECT_EQ(bits(ownStageState(endpoint_stage)[velocity_offset + 1u]), 0u);

  // First-order generalized-alpha stage of the step from 0.05 to 0.10.
  const svmp::FE::timestepping::utils::GeneralizedAlphaFirstOrderParams
      provenance{
          .alpha_m = std::bit_cast<svmp::FE::Real>(0x3feaaaaaaaaaaaabu),
          .alpha_f = std::bit_cast<svmp::FE::Real>(0x3fe5555555555555u),
          .gamma = std::bit_cast<svmp::FE::Real>(0x3fe5555555555557u),
      };
  auto factory = svmp::FE::backends::BackendFactory::create(
      svmp::FE::backends::BackendKind::FSILS);
  ASSERT_NE(factory, nullptr);
  auto operator_stage_history = svmp::FE::timestepping::TimeHistory::allocate(
      *factory,
      sim.fe_system->dofHandler().getNumDofs(),
      /*history_depth=*/2,
      /*allocate_second_order_state=*/false);
  scatterFeOrderedSolution(operator_stage_history.u(), operator_stage_solution);
  const auto declarations =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(
          *sim.fe_system)).declarations();
  const auto& live_mesh = sim.fe_system->meshAccess();
  // The generalized-alpha levels below are issued for attempt 0 of step 2
  // from 0.05 to 0.10, with the state and rate times given.
  const svmp::FE::timestepping::test::IssuedAttempt stage_attempt{
      .step = 2u,
      .attempt = 0u,
      .start = svmp::FE::Real{0.05},
      .end = svmp::FE::Real{0.10},
      .dt = svmp::FE::Real{0.05},
  };
  svmp::FE::timestepping::AttemptStageSnapshot observation{
      .time_level = svmp::FE::timestepping::test::issuedParameterLevel(
          {.alpha_m = provenance.alpha_m,
           .alpha_f = provenance.alpha_f,
           .gamma = provenance.gamma},
          stage_attempt,
          svmp::FE::Real{0.05} + provenance.alpha_f * svmp::FE::Real{0.05},
          svmp::FE::Real{0.05} + provenance.alpha_m * svmp::FE::Real{0.05}),
      .stamp = {
          .geometry_revision = live_mesh.geometryRevision(),
          .topology_revision = live_mesh.topologyRevision(),
          .ownership_revision = live_mesh.ownershipRevision(),
          .numbering_revision = live_mesh.numberingRevision(),
          .field_layout_revision = live_mesh.fieldLayoutRevision(),
          .label_revision = live_mesh.labelRevision(),
          .active_configuration_epoch = live_mesh.activeConfigurationEpoch(),
          .coordinate_configuration_key = live_mesh.coordinateConfigurationKey(),
      },
      .boundary_fingerprint =
          svmp::FE::level_set::interfaceStageBoundaryFingerprint(live_mesh, declarations, svmp::Physics::formulations::navier_stokes::free_surface::freeSurfaceFunctionalGroupTexts().stage_capture, {}),
  };
  observation.slices = svmp::FE::systems::captureFieldSlicesCollectively(
      *sim.fe_system,
      svmp::FE::level_set::interfaceStageCapturedFields(declarations, {}),
      operator_stage_history.u(), comm,
      svmp::Physics::formulations::navier_stokes::free_surface::contactStageSliceTexts);
  const auto generalized_alpha_stage = buildAcceptedFreeSurfaceContactStageCandidate(
      sim,
      *params,
      lifecycle,
      refresh_cache,
      active_cut_requests,
      observation.time_level,
      svmp::FE::Real{0.05},
      previous_state_revision,
      endpoint_state_revision,
      previous_solution,
      edited_endpoint,
      nullptr,
      contactCaptureContext(*sim.fe_system),
      observation);
  ASSERT_EQ(ownStageBlocks(generalized_alpha_stage).size(), 1u);
  ASSERT_EQ(ownStageState(generalized_alpha_stage).size(), size);
  const auto theta = provenance.alpha_f;
  for (std::size_t i = 0u; i < size; ++i) {
    SCOPED_TRACE(i);
    const bool captured =
        i < passive_offset || i >= passive_offset + passive_count;
    EXPECT_EQ(bits(ownStageState(generalized_alpha_stage)[i]),
              captured ? bits(operator_stage_solution[i])
                       : bits((svmp::FE::Real{1.0} - theta) *
                                  previous_solution[i] +
                              theta * edited_endpoint[i]));
  }
  const std::vector<std::uint64_t> stage_passive_bits{
      0x3fd0000000000000u, 0xbfd0000000000000u, 0xbfd0000000000000u,
      0x8000000000000000u, 0x0000000000000000u, 0x3fe6666666666666u,
      0x3fea222222222223u, 0x400bfffffffffffeu, 0x4008e38e38e38e3au};
  for (std::size_t i = 0u; i < passive_count; ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(bits(ownStageState(generalized_alpha_stage)[passive_offset + i]),
              stage_passive_bits[i]);
  }
  EXPECT_EQ(bits(ownStageState(generalized_alpha_stage)[velocity_offset]),
            bits(svmp::FE::Real{0.35}));
  EXPECT_EQ(bits(ownStageState(generalized_alpha_stage)[velocity_offset + 1u]),
            0x8000000000000000u);

  // First-order generalized-alpha stage at alpha_f = 1 (rho_inf = 0) of the
  // same step, with the step end as its state time, as the time loop issues
  // it.  The stage fraction is 1, as for the endpoint stage above, but the
  // captured level-set and velocity slices still replace the interpolation,
  // -0 included; the passive field keeps (1 - 1) * previous + 1 * endpoint.
  const svmp::FE::timestepping::utils::GeneralizedAlphaFirstOrderParams
      unit_provenance{
          .alpha_m = svmp::FE::Real{1.5},
          .alpha_f = svmp::FE::Real{1.0},
          .gamma = svmp::FE::Real{1.0},
      };
  auto unit_observation = observation;
  unit_observation.time_level = svmp::FE::timestepping::test::issuedParameterLevel(
      {.alpha_m = unit_provenance.alpha_m,
       .alpha_f = unit_provenance.alpha_f,
       .gamma = unit_provenance.gamma},
      stage_attempt, svmp::FE::Real{0.10},
      svmp::FE::Real{0.05} + unit_provenance.alpha_m * svmp::FE::Real{0.05});
  const auto unit_stage = buildAcceptedFreeSurfaceContactStageCandidate(
      sim,
      *params,
      lifecycle,
      refresh_cache,
      active_cut_requests,
      unit_observation.time_level,
      svmp::FE::Real{0.05},
      previous_state_revision,
      endpoint_state_revision,
      previous_solution,
      edited_endpoint,
      nullptr,
      contactCaptureContext(*sim.fe_system),
      unit_observation);
  ASSERT_EQ(ownStageBlocks(unit_stage).size(), 1u);
  ASSERT_EQ(ownStageState(unit_stage).size(), size);
  EXPECT_EQ(bits(ownStageBlocks(unit_stage).front().stage_level.state_time),
            0x3fb999999999999au);
  EXPECT_EQ(bits(ownStageBlocks(unit_stage).front().stage_level.stage_fraction),
            0x3ff0000000000000u);
  ASSERT_FALSE(
      ownStageBlocks(unit_stage).front().stage_level.integrator_parameters.empty());
  EXPECT_EQ(ownStageBlocks(unit_stage).front().stage_level.integrator_parameters,
            unit_observation.time_level.integrator_parameters);
  // Every captured entry is the operator-stage bits.  They differ from the
  // stage-fraction-1 interpolation in every level-set entry (crossing 0.40
  // against 0.60) and in the first two velocity entries.
  std::size_t captured_entries_unlike_interpolation = 0u;
  for (std::size_t i = 0u; i < size; ++i) {
    SCOPED_TRACE(i);
    const bool captured =
        i < passive_offset || i >= passive_offset + passive_count;
    const auto interpolated =
        bits((svmp::FE::Real{1.0} - svmp::FE::Real{1.0}) *
                 previous_solution[i] +
             svmp::FE::Real{1.0} * edited_endpoint[i]);
    if (captured) {
      EXPECT_EQ(bits(ownStageState(unit_stage)[i]),
                bits(operator_stage_solution[i]));
      captured_entries_unlike_interpolation +=
          bits(operator_stage_solution[i]) != interpolated ? 1u : 0u;
    } else {
      EXPECT_EQ(bits(ownStageState(unit_stage)[i]), interpolated);
    }
  }
  EXPECT_EQ(captured_entries_unlike_interpolation,
            size - velocity_count - passive_count + 2u);
  for (std::size_t i = 0u; i < passive_count; ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(bits(ownStageState(unit_stage)[passive_offset + i]),
              endpoint_passive_bits[i]);
  }
  // The captured 0.35 over the endpoint's -0, and the captured -0 where the
  // interpolation gives +0 (the endpoint stage above: endpoint -0 over 0.2).
  EXPECT_EQ(bits(ownStageState(unit_stage)[velocity_offset]),
            bits(svmp::FE::Real{0.35}));
  EXPECT_EQ(bits(ownStageState(unit_stage)[velocity_offset + 1u]),
            0x8000000000000000u);
#endif
}

// The contact stage of a run whose row observes its attempts at their end
// (an endpoint stage, and every converged attempt handed to the
// candidate-stage hook): the contact-stage participant captures the endpoint
// level the row issued at the converged state, and the contact stage
// resolves to that captured level.
// - Built on an endpoint edited after the solve (here the level set moved, as
//   a conservative-phase candidate moves it), the stage is evaluated at the
//   converged state: its stage state holds the converged level-set and
//   velocity entries bit for bit, and its stage blocks and boundary
//   constraints are those of the converged state.  The stage built without
//   the capture follows the edited endpoint; the gap between the two contact
//   positions is recorded.
// - Built on the unedited endpoint, the capture changes no byte of the stage
//   blocks, the stage state, its revision or the boundary constraints.
TEST(ApplicationDriverLevelSetWorkflows,
     ContactStageOfAnObservedEndpointTakesTheConvergedStateOfAnEditedEndpoint)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace ts = svmp::FE::timestepping;
  using Real = svmp::FE::Real;
  constexpr int wall_marker = 17;
  constexpr int interface_marker = 713;
  auto mesh = makeWorkflowBiquadraticQuadMesh();
  for (const auto face : mesh->local_mesh().boundary_faces()) {
    mesh->local_mesh().set_boundary_label(face, wall_marker);
  }
  ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(
                mesh->local_mesh(),
                svmp::MeshFields::attach_field(mesh->local_mesh(),
                                               svmp::EntityKind::Vertex,
                                               "phi",
                                               svmp::FieldScalarType::Float64,
                                               1)),
            nullptr);
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4, /*order=*/2);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  const auto velocity = system->addField(svmp::FE::systems::FieldSpec{
      .name = "velocity", .space = velocity_space, .components = 2});
  application_test::declared_free_surface_functionals::declareFreeSurfaceFunctionalWithForms(
      *system,
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(
          interface_marker, phi, "converged_contact_stage",
          "ApplicationDriverLevelSetWorkflows.ConvergedContactStage")
          .velocityField(velocity)
          .side(svmp::FE::geometry::CutIntegrationSide::Negative)
          .coefficient("surface_tension", Real{0.8})
          .wall(wall_marker, Real{1.04719755119659774615421446109316763})
          .contactWall(wall_marker, Real{1.04719755119659774615421446109316763},
                       svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceContactLaw::DynamicRenE,
                       Real{0.5}, Real{0.2}, Real{0.4})
          .build(),
      velocity_space.get(),
      /*dimension=*/2);
  svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionMarkerKey key{};
  key.source = svmp::FE::interfaces::LevelSetInterfaceSource::fromField(phi);
  key.domain_id = "converged_contact_stage";
  key.isovalue = 0.0;
  key.interface_marker = interface_marker;
  key.boundary_marker = wall_marker;
  system->registerGeneratedEmbeddedInterfaceMarker(
      svmp::FE::interfaces::stableGeneratedInterfaceBoundaryIntersectionMarker(
          key));
  // A system of temporal order one, the order the row below is issued for.
  ts::test::addFirstOrderOperator(*system, phi, scalar_space);
  ASSERT_NO_THROW(system->setup({}));
  ASSERT_EQ(system->temporalOrder(), 1);

  const auto size = static_cast<std::size_t>(
      system->dofHandler().getNumDofs());
  const auto velocity_count = static_cast<std::size_t>(
      system->fieldDofHandler(velocity).getNumDofs());
  const auto make_state = [&](Real crossing, Real speed) {
    std::vector<Real> vertex_values(mesh->n_vertices(), 0.0);
    for (std::size_t vertex = 0u; vertex < mesh->n_vertices(); ++vertex) {
      vertex_values[vertex] =
          Real{2.0} * (workflowVertexPoint(*mesh, vertex)[0] - crossing);
    }
    std::vector<Real> state(size, 0.0);
    writeWorkflowFieldSlice(
        *system, phi,
        projectWorkflowVertexValues(*system, phi, vertex_values, 1u,
                                    "ApplicationDriver converged contact-stage phi"),
        state);
    std::vector<Real> velocity_values(velocity_count, speed);
    velocity_values[0] = Real{0.35};
    writeWorkflowFieldSlice(*system, velocity, velocity_values, state);
    return state;
  };
  // The accepted start of the step, the state the attempt converged to, and
  // the endpoint after a post-solve edit that moved the level set.
  const auto previous_solution = make_state(0.30, 0.2);
  const auto converged_solution = make_state(0.40, 0.25);
  const auto edited_endpoint = make_state(0.60, 0.25);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>converged_contact_stage</Generated_interface_domain_id>
      <Interface_marker>713</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  ActiveCutContextRefreshCache refresh_cache;
  const auto active_cut_requests = activeCutVolumeRequests(*params);
  const auto comm = activeFESystemCommunicator(*sim.fe_system);
  const auto previous_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(previous_solution, comm);
  const auto converged_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(converged_solution, comm);
  const auto edited_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(edited_endpoint, comm);
  const auto bits = [](Real value) { return std::bit_cast<std::uint64_t>(value); };
  // The bits of a row of record values, with each value's kind.
  const auto row_words = [&](const std::vector<svmp::FE::RecordValue>& row) {
    std::vector<std::uint64_t> words;
    for (const auto& value : row) {
      words.push_back(value.index());
      std::visit(
          [&](const auto& entry) {
            using Entry = std::decay_t<decltype(entry)>;
            if constexpr (std::is_same_v<Entry, Real>) {
              words.push_back(bits(entry));
            } else if constexpr (std::is_same_v<Entry, std::vector<Real>>) {
              for (const auto x : entry) words.push_back(bits(x));
            } else if constexpr (std::is_same_v<Entry, std::vector<std::pair<std::string, Real>>>) {
              for (const auto& [name, x] : entry) {
                words.push_back(std::hash<std::string>{}(name));
                words.push_back(bits(x));
              }
            } else if constexpr (std::is_same_v<Entry, std::string>) {
              words.push_back(std::hash<std::string>{}(entry));
            } else if constexpr (!std::is_same_v<Entry, std::monostate>) {
              words.push_back(static_cast<std::uint64_t>(entry));
            }
          },
          value);
    }
    return words;
  };
  const auto block_words = [&](const ConservativePhaseContactStageCandidate& candidate) {
    std::vector<std::uint64_t> words;
    for (const auto& block : ownStageBlocks(candidate)) {
      const auto values = row_words(block.values);
      words.insert(words.end(), values.begin(), values.end());
      for (const auto& boundary : block.boundaries) {
        words.push_back(static_cast<std::uint64_t>(boundary.marker));
        const auto boundary_values = row_words(boundary.values);
        words.insert(words.end(), boundary_values.begin(), boundary_values.end());
      }
      for (const auto& mass : block.declared_functional_masses) {
        words.push_back(std::hash<std::string>{}(mass.name));
        words.push_back(bits(mass.absolute_mass));
      }
    }
    return words;
  };
  const auto constraint_cells = [](const ConservativePhaseContactStageCandidate& candidate) {
    std::vector<std::array<std::int64_t, 3>> cells;
    for (const auto& constraint : candidate.evidence.boundary_constraints) {
      cells.push_back({constraint.interface_marker, constraint.boundary_marker,
                       static_cast<std::int64_t>(constraint.parent_cell_global_id)});
    }
    return cells;
  };

  // The run's integrator and its attempt: step 2 from 0.05 to 0.10, attempt 0.
  const auto run_row = ts::test::issuedRow(ts::SchemeKind::BackwardEuler);
  const auto capture_context =
      contactCaptureContext(*sim.fe_system, ts::SchemeKind::BackwardEuler);
  ts::AttemptStageParticipant contact(capture_context);
  ASSERT_TRUE(contact.armed());
  ASSERT_EQ(contact.hooks(), ts::StepHook::CandidateStage);
  auto factory = svmp::FE::backends::BackendFactory::create(
      svmp::FE::backends::BackendKind::FSILS);
  ASSERT_NE(factory, nullptr);
  auto history = ts::TimeHistory::allocate(
      *factory, sim.fe_system->dofHandler().getNumDofs(),
      /*history_depth=*/2, /*allocate_second_order_state=*/true);
  history.setStepIndex(1);
  history.setTime(0.05);
  history.setAttemptInterval(0.05, 0.10);
  scatterFeOrderedSolution(history.u(), converged_solution);
  contact.beginAttempt(history);
  ASSERT_EQ(contact.attemptIndex(), 0);
  // The time loop's observation of the converged attempt: the endpoint level
  // the run's row issues for the attempt, with the live mesh's stage stamp.
  const auto observation = ts::test::issuedObservation(
      ts::test::issuedEndpointLevel(
          ts::SchemeKind::BackwardEuler,
          {.step = 2u, .attempt = 0u, .start = 0.05, .end = 0.10, .dt = 0.05}),
      {}, &history.u(), &history.uDot(),
      svmp::FE::systems::record_support::captureOperatorStageGeometry(
          sim.fe_system->meshAccess()));
  contact.onCandidateStage(observation);
  ASSERT_TRUE(contact.pendingCapture().has_value());
  ASSERT_EQ(contact.pendingCapture()->slices.slices.size(), 2u);
  const auto stage_level = contact.agreedAttemptTimeLevel(
      history, contact.attemptIndex(), "converged_contact_stage_test");
  EXPECT_EQ(stage_level, observation.time_level);
  EXPECT_EQ(bits(stage_level.state_time), bits(Real{0.10}));
  EXPECT_EQ(bits(stage_level.stage_fraction), bits(Real{1.0}));
  EXPECT_TRUE(stage_level.integrator_parameters.empty());
  const auto endpoint_level = ts::endpointTimeLevel(
      run_row.capabilities, run_row.record_name, 1, history, 0);

  const auto build = [&](const svmp::FE::systems::OperatorStageMeasurementMetadata& level,
                         std::span<const Real> endpoint,
                         std::uint64_t endpoint_state_revision,
                         const std::optional<ts::AttemptStageSnapshot>& capture) {
    return buildAcceptedFreeSurfaceContactStageCandidate(
        sim, *params, lifecycle, refresh_cache, active_cut_requests, level,
        Real{0.05}, previous_state_revision, endpoint_state_revision,
        previous_solution, endpoint, nullptr, capture_context, capture);
  };
  ASSERT_NO_THROW((void)refreshActiveCutIntegrationContextFromSolution(
      sim, *params, converged_solution, lifecycle,
      "application-driver-converged-contact-stage-endpoint"));
  const auto unedited_before = build(endpoint_level, converged_solution,
                                     converged_state_revision, std::nullopt);
  const auto unedited = build(stage_level, converged_solution,
                              converged_state_revision, contact.pendingCapture());
  ASSERT_NO_THROW((void)refreshActiveCutIntegrationContextFromSolution(
      sim, *params, edited_endpoint, lifecycle,
      "application-driver-converged-contact-stage-edited-endpoint"));
  const auto edited_before = build(endpoint_level, edited_endpoint,
                                   edited_state_revision, std::nullopt);
  const auto edited = build(stage_level, edited_endpoint,
                            edited_state_revision, contact.pendingCapture());
  for (const auto* candidate : {&unedited_before, &unedited, &edited_before, &edited}) {
    ASSERT_EQ(ownStageBlocks(*candidate).size(), 1u);
    ASSERT_EQ(ownStageState(*candidate).size(), size);
    ASSERT_FALSE(ownStageBlocks(*candidate).front().boundaries.empty());
  }

  // Without an edit the capture changes no byte.
  EXPECT_EQ(block_words(unedited), block_words(unedited_before));
  for (std::size_t i = 0u; i < size; ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(bits(ownStageState(unedited)[i]), bits(converged_solution[i]));
    EXPECT_EQ(bits(ownStageState(unedited_before)[i]), bits(converged_solution[i]));
  }
  EXPECT_EQ(ownStageBlocks(unedited).front().stage_state_revision,
            ownStageBlocks(unedited_before).front().stage_state_revision);
  EXPECT_EQ(constraint_cells(unedited), constraint_cells(unedited_before));
  EXPECT_FALSE(constraint_cells(unedited).empty());

  // With the edit the stage is still the converged state's; without the
  // capture it was the edited endpoint's.
  for (std::size_t i = 0u; i < size; ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(bits(ownStageState(edited)[i]), bits(converged_solution[i]));
    EXPECT_EQ(bits(ownStageState(edited_before)[i]), bits(edited_endpoint[i]));
  }
  EXPECT_EQ(block_words(edited), block_words(unedited));
  EXPECT_NE(block_words(edited_before), block_words(unedited));
  EXPECT_EQ(constraint_cells(edited), constraint_cells(unedited));
  EXPECT_EQ(ownStageBlocks(edited).front().endpoint_state_revision, edited_state_revision);

  // The contact position on the first contact wall row: the converged
  // state's (x = 0.40) against the edited endpoint's (x = 0.60).
  const auto contact_position = [](const ConservativePhaseContactStageCandidate& candidate) {
    return rowValue<std::vector<Real>>(
        ownStageBlocks(candidate).front().boundaries.front().values,
        StageWall::contact_mean_position);
  };
  const auto converged_position = contact_position(edited);
  const auto edited_position = contact_position(edited_before);
  ASSERT_GE(converged_position.size(), 2u);
  ASSERT_EQ(edited_position.size(), converged_position.size());
  const Real gap = edited_position[0] - converged_position[0];
  EXPECT_NEAR(converged_position[0], 0.40, 1.0e-12);
  EXPECT_NEAR(edited_position[0], 0.60, 1.0e-12);
  EXPECT_NEAR(gap, 0.20, 1.0e-12);
  RecordProperty("od13_contact_position_converged_x", converged_position[0]);
  RecordProperty("od13_contact_position_edited_x", edited_position[0]);
  RecordProperty("od13_contact_position_gap", gap);
  contact.clearPendingCapture();
  contact.requireCaptureConsumed();
#endif
}

// The contact stage of the first step of a run whose integrator evaluates that
// step's residual at two states, each with its weight: the start state and the
// end state, the level's own stage.  The integrator's source hands the
// contact-stage participant the level's two evaluation samples, and the stage
// is evaluated
// at each, the start sample first and the own stage last, each on its own
// geometry installed through the stage's transaction: one stage-only record
// per declaration with one block per sample, each with its sample's level and
// index.  The own stage's values, the stage state and the boundary
// constraints (captured on the geometry installed last) are bit for bit those
// of the stage built at the endpoint level alone, and its geometry revision is
// that stage's but for the later install's value and snapshot revisions; the
// start block holds the start state's contact position.  The record prints the own stage's line with its sample
// weight and one sample child line with its contact-wall child lines.  The
// next step's level carries no samples and has one block.
TEST(ApplicationDriverLevelSetWorkflows,
     ContactStageOfAStepEvaluatedAtTwoStatesHasABlockPerEvaluationSample)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace ts = svmp::FE::timestepping;
  using Real = svmp::FE::Real;
  constexpr int wall_marker = 17;
  constexpr int interface_marker = 714;
  auto mesh = makeWorkflowBiquadraticQuadMesh();
  for (const auto face : mesh->local_mesh().boundary_faces()) {
    mesh->local_mesh().set_boundary_label(face, wall_marker);
  }
  ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(
                mesh->local_mesh(),
                svmp::MeshFields::attach_field(mesh->local_mesh(),
                                               svmp::EntityKind::Vertex,
                                               "phi",
                                               svmp::FieldScalarType::Float64,
                                               1)),
            nullptr);
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4, /*order=*/2);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  const auto velocity = system->addField(svmp::FE::systems::FieldSpec{
      .name = "velocity", .space = velocity_space, .components = 2});
  application_test::declared_free_surface_functionals::declareFreeSurfaceFunctionalWithForms(
      *system,
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(
          interface_marker, phi, "sampled_contact_stage",
          "ApplicationDriverLevelSetWorkflows.SampledContactStage")
          .velocityField(velocity)
          .side(svmp::FE::geometry::CutIntegrationSide::Negative)
          .coefficient("surface_tension", Real{0.8})
          .wall(wall_marker, Real{1.04719755119659774615421446109316763})
          .contactWall(wall_marker, Real{1.04719755119659774615421446109316763},
                       svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceContactLaw::DynamicRenE,
                       Real{0.5}, Real{0.2}, Real{0.4})
          .build(),
      velocity_space.get(),
      /*dimension=*/2);
  svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionMarkerKey key{};
  key.source = svmp::FE::interfaces::LevelSetInterfaceSource::fromField(phi);
  key.domain_id = "sampled_contact_stage";
  key.isovalue = 0.0;
  key.interface_marker = interface_marker;
  key.boundary_marker = wall_marker;
  system->registerGeneratedEmbeddedInterfaceMarker(
      svmp::FE::interfaces::stableGeneratedInterfaceBoundaryIntersectionMarker(
          key));
  // A system of temporal order one, the order the row below is issued for.
  ts::test::addFirstOrderOperator(*system, phi, scalar_space);
  ASSERT_NO_THROW(system->setup({}));
  ASSERT_EQ(system->temporalOrder(), 1);

  const auto size = static_cast<std::size_t>(
      system->dofHandler().getNumDofs());
  const auto velocity_count = static_cast<std::size_t>(
      system->fieldDofHandler(velocity).getNumDofs());
  const auto make_state = [&](Real crossing, Real speed) {
    std::vector<Real> vertex_values(mesh->n_vertices(), 0.0);
    for (std::size_t vertex = 0u; vertex < mesh->n_vertices(); ++vertex) {
      vertex_values[vertex] =
          Real{2.0} * (workflowVertexPoint(*mesh, vertex)[0] - crossing);
    }
    std::vector<Real> state(size, 0.0);
    writeWorkflowFieldSlice(
        *system, phi,
        projectWorkflowVertexValues(*system, phi, vertex_values, 1u,
                                    "ApplicationDriver sampled contact-stage phi"),
        state);
    std::vector<Real> velocity_values(velocity_count, speed);
    velocity_values[0] = Real{0.35};
    writeWorkflowFieldSlice(*system, velocity, velocity_values, state);
    return state;
  };
  // The accepted start of the step and its endpoint.
  const auto previous_solution = make_state(0.30, 0.2);
  const auto endpoint_solution = make_state(0.40, 0.25);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>sampled_contact_stage</Generated_interface_domain_id>
      <Interface_marker>714</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  ActiveCutContextRefreshCache refresh_cache;
  const auto active_cut_requests = activeCutVolumeRequests(*params);
  const auto comm = activeFESystemCommunicator(*sim.fe_system);
  const auto previous_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(previous_solution, comm);
  const auto endpoint_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(endpoint_solution, comm);
  const auto bits = [](Real value) { return std::bit_cast<std::uint64_t>(value); };
  const auto state_bits = [&](std::span<const Real> state) {
    std::vector<std::uint64_t> words;
    for (const auto x : state) words.push_back(bits(x));
    return words;
  };

  // The run's row certifies an endpoint stage and no observation, and its
  // integration source issues two evaluation samples at step index 0.
  const auto run_row = ts::test::issuedRow(ts::SchemeKind::BDF2);
  const auto capture_context =
      contactCaptureContext(*sim.fe_system, ts::SchemeKind::BDF2);
  ASSERT_EQ(capture_context.run.transient_scheme.integration_source,
            run_row.integration_source);
  const ts::AttemptStageParticipant contact(capture_context);
  ASSERT_FALSE(contact.armed());
  ts::TimeHistory history;
  history.setStepIndex(0);
  history.setTime(0.0);
  history.setAttemptInterval(0.05, 0.05);
  const auto stage_level = contact.agreedAttemptTimeLevel(
      history, 0, "sampled_contact_stage_test");
  ASSERT_EQ(stage_level.evaluation_samples.size(), 2u);
  auto endpoint_level = stage_level;
  endpoint_level.evaluation_samples.clear();
  EXPECT_EQ(endpoint_level, ts::endpointTimeLevel(run_row.capabilities,
                                                  run_row.record_name, 1,
                                                  history, 0));
  EXPECT_EQ(bits(stage_level.evaluation_samples[0].state_time), bits(Real{0.0}));
  EXPECT_EQ(bits(stage_level.evaluation_samples[0].weight), bits(Real{0.5}));
  EXPECT_EQ(bits(stage_level.evaluation_samples[1].state_time), bits(Real{0.05}));
  EXPECT_EQ(bits(stage_level.evaluation_samples[1].weight), bits(Real{0.5}));

  const auto build = [&](const svmp::FE::systems::OperatorStageMeasurementMetadata& level) {
    return buildAcceptedFreeSurfaceContactStageCandidate(
        sim, *params, lifecycle, refresh_cache, active_cut_requests, level,
        Real{0.05}, previous_state_revision, endpoint_state_revision,
        previous_solution, endpoint_solution, nullptr, capture_context,
        std::nullopt);
  };
  ASSERT_NO_THROW((void)refreshActiveCutIntegrationContextFromSolution(
      sim, *params, endpoint_solution, lifecycle,
      "application-driver-sampled-contact-stage-endpoint"));
  const auto alone = build(endpoint_level);
  const auto sampled = build(stage_level);
  ASSERT_EQ(alone.records.size(), 1u);
  ASSERT_EQ(sampled.records.size(), 1u);
  ASSERT_EQ(alone.records[0].stages.size(), 1u);
  const auto& blocks = sampled.records[0].stages;
  ASSERT_EQ(blocks.size(), 2u);
  EXPECT_EQ(blocks[0].sample_index, std::optional<std::uint32_t>{0u});
  EXPECT_EQ(blocks[1].sample_index, std::optional<std::uint32_t>{1u});
  EXPECT_EQ(blocks[0].stage_level,
            svmp::FE::systems::operatorStageSampleLevel(stage_level, 0u));
  EXPECT_EQ(blocks[1].stage_level, stage_level);
  EXPECT_EQ(svmp::FE::level_set::ownStage(sampled.records[0]), &blocks.back());
  ASSERT_EQ(sampled.evidence.stage_states.size(), 2u);
  EXPECT_EQ(sampled.evidence.stage_states[0].sample_index, std::optional<std::uint32_t>{0u});
  std::vector<Real> start_state(size);
  ts::operatorStageStateAtStage(blocks[0].stage_level, previous_solution,
                                endpoint_solution, start_state);
  EXPECT_EQ(state_bits(sampled.evidence.stage_states[0].state), state_bits(start_state));
  EXPECT_EQ(state_bits(ownStageState(sampled)), state_bits(ownStageState(alone)));

  // The own stage's block holds the values of the block of the endpoint
  // level alone, bit for bit.  Its geometry is the endpoint state's, installed
  // after the start sample's, so only the value revision of that install, the
  // snapshot revision and the stage revision that digests it are the later
  // install's.
  const auto& own = blocks[1];
  const auto& single = alone.records[0].stages[0];
  EXPECT_EQ(own.previous_state_revision, single.previous_state_revision);
  EXPECT_EQ(own.endpoint_state_revision, single.endpoint_state_revision);
  auto own_geometry = own.geometry_revision;
  own_geometry.source_value_revision = single.geometry_revision.source_value_revision;
  own_geometry.snapshot_revision_key = single.geometry_revision.snapshot_revision_key;
  EXPECT_TRUE(own_geometry.sameSourceState(single.geometry_revision));
  EXPECT_EQ(own.stage_state_revision,
            svmp::FE::systems::acceptedStageRevision(
                previous_state_revision, endpoint_state_revision,
                own.geometry_revision.snapshot_revision_key, own.stage_level,
                ownStageState(sampled)));
  EXPECT_EQ(single.stage_state_revision,
            svmp::FE::systems::acceptedStageRevision(
                previous_state_revision, endpoint_state_revision,
                single.geometry_revision.snapshot_revision_key, single.stage_level,
                ownStageState(alone)));
  EXPECT_EQ(own.values, single.values);
  ASSERT_EQ(own.boundaries.size(), single.boundaries.size());
  for (std::size_t i = 0u; i < own.boundaries.size(); ++i) {
    EXPECT_EQ(own.boundaries[i].marker, single.boundaries[i].marker);
    EXPECT_EQ(own.boundaries[i].values, single.boundaries[i].values);
  }
  EXPECT_EQ(own.declared_functional_masses, single.declared_functional_masses);
  EXPECT_NE(blocks[0].geometry_revision.snapshot_revision_key,
            own.geometry_revision.snapshot_revision_key)
      << "each sample is evaluated on its own geometry";
  const auto constraint_cells = [](const ConservativePhaseContactStageCandidate& candidate) {
    std::vector<std::array<std::int64_t, 3>> cells;
    for (const auto& constraint : candidate.evidence.boundary_constraints) {
      cells.push_back({constraint.interface_marker, constraint.boundary_marker,
                       static_cast<std::int64_t>(constraint.parent_cell_global_id)});
    }
    return cells;
  };
  EXPECT_FALSE(constraint_cells(alone).empty());
  EXPECT_EQ(constraint_cells(sampled), constraint_cells(alone));
  const auto contact_position = [](const svmp::FE::level_set::AcceptedInterfaceStage& block) {
    return rowValue<std::vector<Real>>(block.boundaries.front().values,
                                       StageWall::contact_mean_position);
  };
  ASSERT_FALSE(blocks[0].boundaries.empty());
  ASSERT_FALSE(own.boundaries.empty());
  EXPECT_NEAR(contact_position(blocks[0])[0], 0.30, 1.0e-12);
  EXPECT_NEAR(contact_position(own)[0], 0.40, 1.0e-12);

  // The record of the step: the own stage's line with its sample weight, then
  // the walls, the own stage's contact walls, and one child line for the start
  // sample followed by its contact walls.
  const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
    ASSERT_NO_THROW((void)svmp::FE::level_set::recordAcceptedFunctionalGroups(
        *sim.fe_system,
        {.stamp = {.step = 1u, .time = 0.05, .dt = 0.05},
         .pre_maintenance_state_revision = endpoint_state_revision,
         .state_revision = endpoint_state_revision},
        sampled.records,
        std::span<const Real>(endpoint_solution.data(), endpoint_solution.size()), {},
        functionalGroupCoverageTexts));
  });
  const auto line_of = [&](std::string_view diagnostic) {
    std::vector<std::string> found;
    for (const auto& line : lines) {
      if (line.find("diagnostic=" + std::string(diagnostic) + " ") != std::string::npos) {
        found.push_back(line);
      }
    }
    return found;
  };
  const auto parent = line_of("free_surface_discrete_functional_history");
  const auto sample_lines = line_of("free_surface_contact_stage_sample_history");
  const auto sample_walls = line_of("free_surface_contact_stage_sample_wall_history");
  const auto own_walls = line_of("free_surface_contact_stage_wall_history");
  ASSERT_EQ(parent.size(), 1u);
  ASSERT_EQ(sample_lines.size(), 1u);
  ASSERT_EQ(own_walls.size(), 1u);
  ASSERT_EQ(sample_walls.size(), 1u);
  EXPECT_NE(parent[0].find(" contact_stage_time=0.05 contact_stage_alpha_f=1 contact_stage_sample_weight=0.5 "
                           "contact_stage_previous_state_revision="),
            std::string::npos)
      << parent[0];
  EXPECT_NE(sample_lines[0].find("FunctionalRecords: accepted free-surface functionals "
                                 "diagnostic=free_surface_contact_stage_sample_history accepted_step=1 "
                                 "interface_marker=714 sample_index=0 contact_stage_time=0 "
                                 "contact_stage_alpha_f=0 contact_stage_sample_weight=0.5 "
                                 "contact_stage_previous_state_revision=" +
                                 std::to_string(previous_state_revision) + " "),
            std::string::npos)
      << sample_lines[0];
  EXPECT_NE(sample_lines[0].find(" contact_stage_generalized_alpha=none"), std::string::npos);
  EXPECT_NE(sample_walls[0].find("diagnostic=free_surface_contact_stage_sample_wall_history accepted_step=1 "
                                 "interface_marker=714 sample_index=0 contact_wall_marker=17 "
                                 "contact_law=DynamicRenE "),
            std::string::npos)
      << sample_walls[0];
  EXPECT_NE(sample_walls[0].find(" contact_geometric_kinematics_available=false "), std::string::npos);
  // The order of the lines: the record, the own stage's contact wall, the
  // sample, then the sample's contact wall.
  const auto position = [&](const std::string& line) {
    return std::find(lines.begin(), lines.end(), line) - lines.begin();
  };
  EXPECT_LT(position(parent[0]), position(own_walls[0]));
  EXPECT_LT(position(own_walls[0]), position(sample_lines[0]));
  EXPECT_LT(position(sample_lines[0]), position(sample_walls[0]));
  const auto recorded =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history();
  ASSERT_EQ(recorded.size(), 1u);
  EXPECT_EQ(recorded.front().stages.size(), 2u);

  // The next step's level carries no samples, and its stage has one block.
  history.setStepIndex(1);
  history.setTime(0.05);
  history.setAttemptInterval(0.05, 0.10);
  const auto next_level = contact.agreedAttemptTimeLevel(
      history, 0, "sampled_contact_stage_test");
  EXPECT_TRUE(next_level.evaluation_samples.empty());
  EXPECT_EQ(next_level, ts::endpointTimeLevel(run_row.capabilities,
                                              run_row.record_name, 1, history, 0));
  const auto next = buildAcceptedFreeSurfaceContactStageCandidate(
      sim, *params, lifecycle, refresh_cache, active_cut_requests, next_level,
      Real{0.05}, endpoint_state_revision, endpoint_state_revision,
      endpoint_solution, endpoint_solution, nullptr, capture_context,
      std::nullopt);
  ASSERT_EQ(next.records.size(), 1u);
  ASSERT_EQ(next.records[0].stages.size(), 1u);
  EXPECT_FALSE(next.records[0].stages[0].sample_index.has_value());
  ASSERT_EQ(next.evidence.stage_states.size(), 1u);
  EXPECT_FALSE(next.evidence.stage_states[0].sample_index.has_value());
#endif
}

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
namespace {

/// The accepted-functional recorder on one interface of the biquadratic
/// quadrilateral (the fixture of
/// AcceptedFunctionalUsesAuthoritativeSnapshotAndRecordsGlobalState with
/// the active-volume energy as its only optional channel): the accepted
/// state has velocity (2, -1), the previous state (1, 0), and the cut
/// context is refreshed at the accepted state.  A derived golden may edit
/// the interface's declaration and declare more before setup.
struct RecorderGoldenFixture {
  using Declaration = svmp::FE::level_set::FunctionalGroupDeclaration;
  /// Declarations made before setup, given the system, the velocity field
  /// and its space.
  using BeforeSetup = std::function<void(
      svmp::FE::systems::FESystem&, svmp::FE::FieldId,
      const svmp::FE::spaces::FunctionSpace&)>;

  std::shared_ptr<svmp::Mesh> mesh{makeWorkflowBiquadraticQuadMesh()};
  application::core::SimulationComponents sim;
  std::unique_ptr<Parameters> params;
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  std::vector<svmp::FE::Real> solution;
  std::vector<svmp::FE::Real> previous_solution;
  std::uint64_t state_revision{0};

  explicit RecorderGoldenFixture(
      const std::function<void(Declaration&)>& edit_declaration = {},
      const BeforeSetup& before_setup = {})
  {
    constexpr int interface_marker = 707;
    (void)svmp::MeshFields::attach_field(
        mesh->local_mesh(), svmp::EntityKind::Vertex, "phi",
        svmp::FieldScalarType::Float64, 1);
    auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
        svmp::FE::ElementType::Quad4, /*order=*/2);
    auto velocity_space =
        std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
    auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
    const auto phi = system->addField(svmp::FE::systems::FieldSpec{
        .name = "phi", .space = scalar_space, .components = 1});
    const auto velocity = system->addField(svmp::FE::systems::FieldSpec{
        .name = "Velocity", .space = velocity_space, .components = 2});
    Declaration declaration =
        svmp::Physics::test::FunctionalGroupDeclarationBuilder(
            interface_marker, phi, "functional_interface",
            "ApplicationDriverLevelSetWorkflows.RecorderGolden")
            .velocityField(velocity)
            .side(svmp::FE::geometry::CutIntegrationSide::Negative)
            .coefficient("surface_tension", svmp::FE::Real{0.65})
            .enable("active_volume_energy")
            .coefficient("density", svmp::FE::Real{2.0})
            .coefficient("gravitational_acceleration",
                         std::array<svmp::FE::Real, 3>{0.0, -1.0, 0.0})
            .coefficient("gravitational_reference_point",
                         std::array<svmp::FE::Real, 3>{0.0, 0.0, 0.0})
            .build();
    if (edit_declaration) {
      edit_declaration(declaration);
    }
    application_test::declared_free_surface_functionals::
        declareFreeSurfaceFunctionalWithForms(*system, std::move(declaration),
                                              velocity_space.get(),
                                              /*dimension=*/2);
    if (before_setup) {
      before_setup(*system, velocity, *velocity_space);
    }
    system->setup({});
    std::vector<svmp::FE::Real> phi_values(mesh->n_vertices(), 0.0);
    std::vector<svmp::FE::Real> velocity_values(mesh->n_vertices() * 2u, 0.0);
    std::vector<svmp::FE::Real> previous_velocity_values(
        mesh->n_vertices() * 2u, 0.0);
    for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
      phi_values[vertex] = workflowPhi(*mesh, vertex);
      velocity_values[2u * vertex] = 2.0;
      velocity_values[2u * vertex + 1u] = -1.0;
      previous_velocity_values[2u * vertex] = 1.0;
    }
    solution.assign(
        static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
    writeWorkflowFieldSlice(
        *system, phi,
        projectWorkflowVertexValues(*system, phi, phi_values, 1u,
                                    "recorder golden phi"),
        solution);
    previous_solution = solution;
    writeWorkflowFieldSlice(
        *system, velocity,
        projectWorkflowVertexValues(*system, velocity, velocity_values, 2u,
                                    "recorder golden velocity"),
        solution);
    writeWorkflowFieldSlice(
        *system, velocity,
        projectWorkflowVertexValues(*system, velocity,
                                    previous_velocity_values, 2u,
                                    "recorder golden previous velocity"),
        previous_solution);
    sim.primary_mesh = mesh;
    sim.fe_system = std::move(system);
    params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>functional_interface</Generated_interface_domain_id>
      <Interface_marker>707</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
    (void)refreshActiveCutIntegrationContextFromSolution(
        sim, *params,
        std::span<const svmp::FE::Real>(solution.data(), solution.size()),
        lifecycle, "recorder-golden");
    state_revision = collectiveLevelSetMaintenanceAlgebraicRevision(
        solution, activeFESystemCommunicator(*sim.fe_system));
  }
};

} // namespace
#endif

// Byte goldens of map entries R2.113 (energy-law kinetic work binding,
// printed by the root) and R2.12 (declared functional absolute masses), with
// the R2.6 history lines they interleave with, whole lines as the recorder
// prints them (F0.4).  The recorder prints the binding record first, then the
// history (R2.6), then the absolute masses (R2.12).
// - A zero-duration baseline whose velocity endpoints differ: the binding
//   record prints, then the history refuses the step (a discarded attempt):
//   no R2.6 or R2.12 line follows.
// - Step 1 has no previously accepted endpoint, step 2 a previous velocity
//   that is not the recorded endpoint: both print the binding record.
// - Step 3 binds: no binding record.  Its replay prints the absolute masses
//   again, but no history line and no binding record.
// - Step 4 has no kinetic work (no backward-Euler keys); step 5's previous
//   endpoint therefore has none, and the binding record says so.
// The interface has no wall, so R2.12 has no child line.  The console line
// after the records keeps the precision set before them.
TEST(ApplicationDriverLevelSetWorkflows,
     AcceptedFunctionalRecorderRecordsKeepTheirBytes)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  RecorderGoldenFixture fixture;
  const std::span<const svmp::FE::Real> accepted(fixture.solution.data(),
                                                 fixture.solution.size());
  const std::span<const svmp::FE::Real> previous(
      fixture.previous_solution.data(), fixture.previous_solution.size());
  const auto record = [&](std::uint64_t step, svmp::FE::Real time,
                          svmp::FE::Real dt,
                          std::span<const svmp::FE::Real> kinetic_previous) {
    const auto attempt_law = recordedAttemptLaw(step, time, dt);
    (void)svmp::FE::level_set::recordAcceptedFunctionalGroups(
        *fixture.sim.fe_system,
        {.stamp = {.step = step, .time = time, .dt = dt},
         .pre_maintenance_state_revision = fixture.state_revision,
         .state_revision = fixture.state_revision,
         .level = attempt_law.levelOrNull(),
         .law = attempt_law.lawOrNull()},
        {}, accepted, kinetic_previous, functionalGroupCoverageTexts);
  };
  const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
    EXPECT_ANY_THROW(record(0u, 0.0, 0.0, previous));
    ASSERT_NO_THROW(record(1u, 0.05, 0.05, previous));
    ASSERT_NO_THROW(record(2u, 0.1, 0.05, previous));
    ASSERT_NO_THROW(record(3u, 0.15, 0.05, accepted));
    ASSERT_NO_THROW(record(3u, 0.15, 0.05, accepted));
    ASSERT_NO_THROW(record(4u, 0.2, 0.05, {}));
    ASSERT_NO_THROW(record(5u, 0.25, 0.05, accepted));
  });
  EXPECT_EQ(svmp::FE::level_set::functionalGroupHistory(std::as_const(*fixture.sim.fe_system)).history()
                    .size(),
            5u);
  const std::vector<std::string> expected{
      "[INFO] AcceptedFunctionalRecorder: energy-law kinetic work binding "
          "diagnostic=energy_law_kinetic_work_binding status=unavailable accepted_step=0 "
          "reason=zero_duration_baseline_with_distinct_velocity_endpoints action=record_unbound_and_continue",
      "[INFO] AcceptedFunctionalRecorder: energy-law kinetic work binding "
          "diagnostic=energy_law_kinetic_work_binding status=unavailable accepted_step=1 "
          "reason=no_previously_accepted_endpoint action=record_unbound_and_continue",
      "[INFO] FunctionalRecords: accepted free-surface functionals "
          "diagnostic=free_surface_discrete_functional_history accepted_step=1 accepted_time=0.05 dt=0.05 "
          "pre_maintenance_endpoint_state_revision=9137140031915180080 state_revision=9137140031915180080 "
          "extension_map_revision_available=false extension_map_revision=0 interface_marker=707 "
          "level_set_field=0 velocity_field=1 capillary_balance_method=unselected "
          "capillary_balance_qualification=unselected geometry_source_id='field:0' "
          "geometry_domain_id='functional_interface' geometry_isovalue=0 source_layout_revision=2 "
          "source_value_revision=1 mesh_geometry_revision=2 mesh_topology_revision=4 ownership_revision=0 "
          "numbering_revision=4 quadrature_policy_key=2272921290413692836 "
          "snapshot_revision=15071409561667923068 cut_topology_revision=4585104538675855035 "
          "geometry_pruning_occurred=false liquid_side=Negative surface_tension=0.65 volume_multiplier=0 "
          "liquid_volume=0.25 liquid_gas_area=1 wetted_wall_area=0 contact_measure=0 "
          "liquid_gas_surface_energy=0.65 young_wall_energy=0 volume_constraint_potential=0 "
          "total_potential=0.65 wall_count=0 owner='ApplicationDriverLevelSetWorkflows.RecorderGolden' "
          "active_volume_qpoints=6 active_volume_liquid_measure=0.25 kinetic_energy=1.25 "
          "gravitational_energy=0.25 gravitational_potential_power=-0.5 active_volume_total_energy=1.5 "
          "energy_law_previous_velocity_revision=1346415707148826007 "
          "energy_law_endpoint_velocity_revision=5546723351392402615 "
          "energy_law_kinetic_before_on_sample_domain=0.25 energy_law_kinetic_after=1.25 "
          "energy_law_kinetic_change_on_sample_domain=1 energy_law_step_integrated_inertia_work=1.5 "
          "energy_law_time_discretization_loss=0.5 energy_law_kinetic_identity_residual=-2.7755575615628914e-16 "
          "energy_law_kinetic_after_on_sample_domain=1.25 energy_law_energy_after=1.2500000000000002 "
          "energy_law_energy_before=0.25000000000000006 energy_law_remainder=0.5000000000000001 "
          "energy_law_pairing_sum_square=1.625 energy_law_pairing_difference_square=0.125 "
          "energy_law_identity_left=1.875 energy_law_kinetic_transport_input=0.25 energy_law_sample_qpoints=6",
      "[INFO] AcceptedFunctionalRecorder: declared functional absolute masses "
          "diagnostic=functional_absolute_mass accepted_step=1 interface_marker=707 liquid_volume=0.25 "
          "liquid_gas_area=1 liquid_gas_surface_energy=0.65 kinetic_energy=1.25 gravitational_energy=0.25 "
          "gravitational_potential_power=0.5 kinetic_energy_before_on_sample_domain=0.25 "
          "time_discretization_loss=0.5000000000000001",
      "[INFO] AcceptedFunctionalRecorder: energy-law kinetic work binding "
          "diagnostic=energy_law_kinetic_work_binding status=unavailable accepted_step=2 "
          "reason=previous_velocity_differs_from_recorded_endpoint action=record_unbound_and_continue",
      "[INFO] FunctionalRecords: accepted free-surface functionals "
          "diagnostic=free_surface_discrete_functional_history accepted_step=2 accepted_time=0.1 dt=0.05 "
          "pre_maintenance_endpoint_state_revision=9137140031915180080 state_revision=9137140031915180080 "
          "extension_map_revision_available=false extension_map_revision=0 interface_marker=707 "
          "level_set_field=0 velocity_field=1 capillary_balance_method=unselected "
          "capillary_balance_qualification=unselected geometry_source_id='field:0' "
          "geometry_domain_id='functional_interface' geometry_isovalue=0 source_layout_revision=2 "
          "source_value_revision=1 mesh_geometry_revision=2 mesh_topology_revision=4 ownership_revision=0 "
          "numbering_revision=4 quadrature_policy_key=2272921290413692836 "
          "snapshot_revision=15071409561667923068 cut_topology_revision=4585104538675855035 "
          "geometry_pruning_occurred=false liquid_side=Negative surface_tension=0.65 volume_multiplier=0 "
          "liquid_volume=0.25 liquid_gas_area=1 wetted_wall_area=0 contact_measure=0 "
          "liquid_gas_surface_energy=0.65 young_wall_energy=0 volume_constraint_potential=0 "
          "total_potential=0.65 wall_count=0 owner='ApplicationDriverLevelSetWorkflows.RecorderGolden' "
          "active_volume_qpoints=6 active_volume_liquid_measure=0.25 kinetic_energy=1.25 "
          "gravitational_energy=0.25 gravitational_potential_power=-0.5 active_volume_total_energy=1.5 "
          "energy_law_previous_velocity_revision=1346415707148826007 "
          "energy_law_endpoint_velocity_revision=5546723351392402615 "
          "energy_law_kinetic_before_on_sample_domain=0.25 energy_law_kinetic_after=1.25 "
          "energy_law_kinetic_change_on_sample_domain=1 energy_law_step_integrated_inertia_work=1.5 "
          "energy_law_time_discretization_loss=0.5 energy_law_kinetic_identity_residual=-2.7755575615628914e-16 "
          "energy_law_kinetic_after_on_sample_domain=1.25 energy_law_energy_after=1.2500000000000002 "
          "energy_law_energy_before=0.25000000000000006 energy_law_remainder=0.5000000000000001 "
          "energy_law_pairing_sum_square=1.625 energy_law_pairing_difference_square=0.125 "
          "energy_law_identity_left=1.875 energy_law_kinetic_transport_input=0.25 energy_law_sample_qpoints=6",
      "[INFO] AcceptedFunctionalRecorder: declared functional absolute masses "
          "diagnostic=functional_absolute_mass accepted_step=2 interface_marker=707 liquid_volume=0.25 "
          "liquid_gas_area=1 liquid_gas_surface_energy=0.65 kinetic_energy=1.25 gravitational_energy=0.25 "
          "gravitational_potential_power=0.5 kinetic_energy_before_on_sample_domain=0.25 "
          "time_discretization_loss=0.5000000000000001",
      "[INFO] FunctionalRecords: accepted free-surface functionals "
          "diagnostic=free_surface_discrete_functional_history accepted_step=3 accepted_time=0.15 dt=0.05 "
          "pre_maintenance_endpoint_state_revision=9137140031915180080 state_revision=9137140031915180080 "
          "extension_map_revision_available=false extension_map_revision=0 interface_marker=707 "
          "level_set_field=0 velocity_field=1 capillary_balance_method=unselected "
          "capillary_balance_qualification=unselected geometry_source_id='field:0' "
          "geometry_domain_id='functional_interface' geometry_isovalue=0 source_layout_revision=2 "
          "source_value_revision=1 mesh_geometry_revision=2 mesh_topology_revision=4 ownership_revision=0 "
          "numbering_revision=4 quadrature_policy_key=2272921290413692836 "
          "snapshot_revision=15071409561667923068 cut_topology_revision=4585104538675855035 "
          "geometry_pruning_occurred=false liquid_side=Negative surface_tension=0.65 volume_multiplier=0 "
          "liquid_volume=0.25 liquid_gas_area=1 wetted_wall_area=0 contact_measure=0 "
          "liquid_gas_surface_energy=0.65 young_wall_energy=0 volume_constraint_potential=0 "
          "total_potential=0.65 wall_count=0 owner='ApplicationDriverLevelSetWorkflows.RecorderGolden' "
          "active_volume_qpoints=6 active_volume_liquid_measure=0.25 kinetic_energy=1.25 "
          "gravitational_energy=0.25 gravitational_potential_power=-0.5 active_volume_total_energy=1.5 "
          "energy_law_previous_velocity_revision=5546723351392402615 "
          "energy_law_endpoint_velocity_revision=5546723351392402615 "
          "energy_law_kinetic_before_on_sample_domain=1.25 energy_law_kinetic_after=1.25 "
          "energy_law_kinetic_change_on_sample_domain=0 energy_law_step_integrated_inertia_work=0 "
          "energy_law_time_discretization_loss=0 energy_law_kinetic_identity_residual=0 "
          "energy_law_kinetic_after_on_sample_domain=1.25 energy_law_energy_after=1.2500000000000002 "
          "energy_law_energy_before=1.2500000000000002 energy_law_remainder=0 energy_law_pairing_sum_square=0.625 "
          "energy_law_pairing_difference_square=0.625 energy_law_identity_left=1.8750000000000002 "
          "energy_law_kinetic_transport_input=1.25 energy_law_sample_qpoints=6",
      "[INFO] AcceptedFunctionalRecorder: declared functional absolute masses "
          "diagnostic=functional_absolute_mass accepted_step=3 interface_marker=707 liquid_volume=0.25 "
          "liquid_gas_area=1 liquid_gas_surface_energy=0.65 kinetic_energy=1.25 gravitational_energy=0.25 "
          "gravitational_potential_power=0.5 kinetic_energy_before_on_sample_domain=1.25 "
          "time_discretization_loss=0",
      "[INFO] AcceptedFunctionalRecorder: declared functional absolute masses "
          "diagnostic=functional_absolute_mass accepted_step=3 interface_marker=707 liquid_volume=0.25 "
          "liquid_gas_area=1 liquid_gas_surface_energy=0.65 kinetic_energy=1.25 gravitational_energy=0.25 "
          "gravitational_potential_power=0.5 kinetic_energy_before_on_sample_domain=1.25 "
          "time_discretization_loss=0",
      "[INFO] FunctionalRecords: accepted free-surface functionals "
          "diagnostic=free_surface_discrete_functional_history accepted_step=4 accepted_time=0.2 dt=0.05 "
          "pre_maintenance_endpoint_state_revision=9137140031915180080 state_revision=9137140031915180080 "
          "extension_map_revision_available=false extension_map_revision=0 interface_marker=707 "
          "level_set_field=0 velocity_field=1 capillary_balance_method=unselected "
          "capillary_balance_qualification=unselected geometry_source_id='field:0' "
          "geometry_domain_id='functional_interface' geometry_isovalue=0 source_layout_revision=2 "
          "source_value_revision=1 mesh_geometry_revision=2 mesh_topology_revision=4 ownership_revision=0 "
          "numbering_revision=4 quadrature_policy_key=2272921290413692836 "
          "snapshot_revision=15071409561667923068 cut_topology_revision=4585104538675855035 "
          "geometry_pruning_occurred=false liquid_side=Negative surface_tension=0.65 volume_multiplier=0 "
          "liquid_volume=0.25 liquid_gas_area=1 wetted_wall_area=0 contact_measure=0 "
          "liquid_gas_surface_energy=0.65 young_wall_energy=0 volume_constraint_potential=0 "
          "total_potential=0.65 wall_count=0 owner='ApplicationDriverLevelSetWorkflows.RecorderGolden' "
          "active_volume_qpoints=6 active_volume_liquid_measure=0.25 kinetic_energy=1.25 "
          "gravitational_energy=0.25 gravitational_potential_power=-0.5 active_volume_total_energy=1.5",
      "[INFO] AcceptedFunctionalRecorder: declared functional absolute masses "
          "diagnostic=functional_absolute_mass accepted_step=4 interface_marker=707 liquid_volume=0.25 "
          "liquid_gas_area=1 liquid_gas_surface_energy=0.65 kinetic_energy=1.25 gravitational_energy=0.25 "
          "gravitational_potential_power=0.5",
      "[INFO] AcceptedFunctionalRecorder: energy-law kinetic work binding "
          "diagnostic=energy_law_kinetic_work_binding status=unavailable accepted_step=5 "
          "reason=previous_endpoint_without_kinetic_work action=record_unbound_and_continue",
      "[INFO] FunctionalRecords: accepted free-surface functionals "
          "diagnostic=free_surface_discrete_functional_history accepted_step=5 accepted_time=0.25 dt=0.05 "
          "pre_maintenance_endpoint_state_revision=9137140031915180080 state_revision=9137140031915180080 "
          "extension_map_revision_available=false extension_map_revision=0 interface_marker=707 "
          "level_set_field=0 velocity_field=1 capillary_balance_method=unselected "
          "capillary_balance_qualification=unselected geometry_source_id='field:0' "
          "geometry_domain_id='functional_interface' geometry_isovalue=0 source_layout_revision=2 "
          "source_value_revision=1 mesh_geometry_revision=2 mesh_topology_revision=4 ownership_revision=0 "
          "numbering_revision=4 quadrature_policy_key=2272921290413692836 "
          "snapshot_revision=15071409561667923068 cut_topology_revision=4585104538675855035 "
          "geometry_pruning_occurred=false liquid_side=Negative surface_tension=0.65 volume_multiplier=0 "
          "liquid_volume=0.25 liquid_gas_area=1 wetted_wall_area=0 contact_measure=0 "
          "liquid_gas_surface_energy=0.65 young_wall_energy=0 volume_constraint_potential=0 "
          "total_potential=0.65 wall_count=0 owner='ApplicationDriverLevelSetWorkflows.RecorderGolden' "
          "active_volume_qpoints=6 active_volume_liquid_measure=0.25 kinetic_energy=1.25 "
          "gravitational_energy=0.25 gravitational_potential_power=-0.5 active_volume_total_energy=1.5 "
          "energy_law_previous_velocity_revision=5546723351392402615 "
          "energy_law_endpoint_velocity_revision=5546723351392402615 "
          "energy_law_kinetic_before_on_sample_domain=1.25 energy_law_kinetic_after=1.25 "
          "energy_law_kinetic_change_on_sample_domain=0 energy_law_step_integrated_inertia_work=0 "
          "energy_law_time_discretization_loss=0 energy_law_kinetic_identity_residual=0 "
          "energy_law_kinetic_after_on_sample_domain=1.25 energy_law_energy_after=1.2500000000000002 "
          "energy_law_energy_before=1.2500000000000002 energy_law_remainder=0 energy_law_pairing_sum_square=0.625 "
          "energy_law_pairing_difference_square=0.625 energy_law_identity_left=1.8750000000000002 "
          "energy_law_kinetic_transport_input=1.25 energy_law_sample_qpoints=6",
      "[INFO] AcceptedFunctionalRecorder: declared functional absolute masses "
          "diagnostic=functional_absolute_mass accepted_step=5 interface_marker=707 liquid_volume=0.25 "
          "liquid_gas_area=1 liquid_gas_surface_energy=0.65 kinetic_energy=1.25 gravitational_energy=0.25 "
          "gravitational_potential_power=0.5 kinetic_energy_before_on_sample_domain=1.25 "
          "time_discretization_loss=0",
      svmp::FE::test::kConsoleLineAfterPrecisionChange,
  };
  EXPECT_EQ(lines, expected);
#endif
}

// Byte golden of map entry R2.113 for a latest accepted group that is not
// aligned with the declarations (F2.5).  After one accepted step the test
// changes the owner of the recorded declaration in the system's functional
// record store, which no production call does.  The next step's kinetic work
// then cannot bind to the latest group: the root prints the binding record
// with that reason, then the recorder refuses the latest group, before any
// history or absolute-mass record prints, and the history keeps its one
// group.  The console line after the record keeps the precision set before
// it.
TEST(ApplicationDriverLevelSetWorkflows,
     AcceptedFunctionalRecorderPrintsTheMisalignedGroupBindingRecord)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  RecorderGoldenFixture fixture;
  const std::span<const svmp::FE::Real> accepted(fixture.solution.data(),
                                                 fixture.solution.size());
  const auto record = [&](std::uint64_t step, svmp::FE::Real time) {
    const auto attempt_law = recordedAttemptLaw(step, time, 0.05);
    (void)svmp::FE::level_set::recordAcceptedFunctionalGroups(
        *fixture.sim.fe_system,
        {.stamp = {.step = step, .time = time, .dt = svmp::FE::Real{0.05}},
         .pre_maintenance_state_revision = fixture.state_revision,
         .state_revision = fixture.state_revision,
         .level = attempt_law.levelOrNull(),
         .law = attempt_law.lawOrNull()},
        {}, accepted, accepted, functionalGroupCoverageTexts);
  };
  ASSERT_NO_THROW(record(1u, 0.05));
  auto& history = fixture.sim.fe_system->attachment<svmp::FE::level_set::FunctionalGroupStore>()
                      .groups.history;
  ASSERT_EQ(history.size(), 1u);
  history.back().declaration.owner =
      "ApplicationDriverLevelSetWorkflows.RecorderGolden.Changed";
  std::string refusal;
  const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
    try {
      record(2u, 0.1);
      ADD_FAILURE() << "the misaligned latest group was accepted";
    } catch (const std::runtime_error& error) {
      refusal = error.what();
    }
  });
  EXPECT_EQ(refusal,
            "[svMultiPhysics::Application] Latest accepted free-surface history is "
            "not one complete declaration-aligned provenance group on every rank.");
  EXPECT_EQ(history.size(), 1u);
  const std::vector<std::string> expected{
      "[INFO] AcceptedFunctionalRecorder: energy-law kinetic work binding "
          "diagnostic=energy_law_kinetic_work_binding status=unavailable accepted_step=2 "
          "reason=latest_accepted_group_not_declaration_aligned action=record_unbound_and_continue",
      svmp::FE::test::kConsoleLineAfterPrecisionChange,
  };
  EXPECT_EQ(lines, expected);
#endif
}

// Byte golden of map entry R2.12 with walls (F0.4): an interface with one
// Young wall that is also a Ren-E contact wall, recorded with its endpoint
// contact stage.  The interface quantities print on the record line, the
// wall's on one child line (functional_absolute_mass_wall) that also carries
// the wall functional the contact stage evaluated.  The R2.6 history line
// before it has its wall and contact-stage child lines.
TEST(ApplicationDriverLevelSetWorkflows,
     AbsoluteMassRecordPrintsOneChildLinePerWall)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int wall_marker = 17;
  constexpr int interface_marker = 705;
  auto mesh = makeWorkflowBiquadraticQuadMesh();
  for (const auto face : mesh->local_mesh().boundary_faces()) {
    mesh->local_mesh().set_boundary_label(face, wall_marker);
  }
  (void)svmp::MeshFields::attach_field(
      mesh->local_mesh(), svmp::EntityKind::Vertex, "phi",
      svmp::FieldScalarType::Float64, 1);
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4, /*order=*/2);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  const auto velocity = system->addField(svmp::FE::systems::FieldSpec{
      .name = "velocity", .space = velocity_space, .components = 2});
  constexpr svmp::FE::Real angle = 1.04719755119659774615421446109316763;
  application_test::declared_free_surface_functionals::declareFreeSurfaceFunctionalWithForms(
      *system,
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(
          interface_marker, phi, "golden_contact",
          "ApplicationDriverLevelSetWorkflows.MassGolden")
          .velocityField(velocity)
          .side(svmp::FE::geometry::CutIntegrationSide::Negative)
          .coefficient("surface_tension", svmp::FE::Real{0.8})
          .wall(wall_marker, angle)
          .contactWall(wall_marker, angle,
                       svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceContactLaw::DynamicRenE,
                       svmp::FE::Real{0.5}, svmp::FE::Real{0.2},
                       svmp::FE::Real{0.4})
          .build(),
      velocity_space.get(),
      /*dimension=*/2);
  using svmp::FE::forms::FormExpr;
  const auto stage_velocity =
      FormExpr::discreteField(velocity, *velocity_space, "u");
  const auto wall_normal = FormExpr::boundaryNormal();
  const auto slip =
      stage_velocity - inner(stage_velocity, wall_normal) * wall_normal;
  svmp::FE::systems::declareWallFunctionalForm(
      *system,
      {.prefix = "free_surface." + std::to_string(interface_marker) + ".",
       .quantity = "wall_slip_dissipation",
       .kind = svmp::FE::systems::FunctionalKind::DissipationRate,
       .measure = svmp::FE::systems::WallMeasure::ActiveBoundarySubset,
       .integrand = 2.0 * inner(slip, slip),
       .owner = "mass-golden"});
  svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionMarkerKey key{};
  key.source = svmp::FE::interfaces::LevelSetInterfaceSource::fromField(phi);
  key.domain_id = "golden_contact";
  key.isovalue = 0.0;
  key.interface_marker = interface_marker;
  key.boundary_marker = wall_marker;
  system->registerGeneratedEmbeddedInterfaceMarker(
      svmp::FE::interfaces::stableGeneratedInterfaceBoundaryIntersectionMarker(
          key));
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> phi_values(mesh->n_vertices(), 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    phi_values[vertex] =
        2.0 * (workflowVertexPoint(*mesh, vertex)[0] - 0.6);
  }
  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(
      *system, phi,
      projectWorkflowVertexValues(*system, phi, phi_values, 1u,
                                  "mass golden phi"),
      solution);
  writeWorkflowFieldSlice(
      *system, velocity,
      std::vector<svmp::FE::Real>(
          static_cast<std::size_t>(
              system->fieldDofHandler(velocity).getNumDofs()),
          0.2),
      solution);
  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>golden_contact</Generated_interface_domain_id>
      <Interface_marker>705</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  ASSERT_NO_THROW((void)refreshActiveCutIntegrationContextFromSolution(
      sim, *params,
      std::span<const svmp::FE::Real>(solution.data(), solution.size()),
      lifecycle, "mass-golden"));
  const auto revision = collectiveLevelSetMaintenanceAlgebraicRevision(
      solution, activeFESystemCommunicator(*sim.fe_system));
  const auto stage_lists = svmp::Physics::test::interfaceStagesAt(
      *sim.fe_system,
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).declarations(),
      svmp::FE::timestepping::endpointTimeLevel(0.10), 0.05, revision,
      revision, solution);
  const auto stages = svmp::Physics::test::stageBlocks(stage_lists);
  ASSERT_EQ(stages.size(), 1u);
  ASSERT_FALSE(stages.front().declared_functional_masses.empty());
  const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
    ASSERT_NO_THROW((void)svmp::FE::level_set::recordAcceptedFunctionalGroups(
        *sim.fe_system,
        {.stamp = {.step = 2u, .time = 0.10, .dt = 0.05},
         .pre_maintenance_state_revision = revision,
         .state_revision = revision},
        svmp::FE::level_set::stageOnlyRecords(
            svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).declarations(), stage_lists,
            {}),
        std::span<const svmp::FE::Real>(solution.data(), solution.size()), {}, functionalGroupCoverageTexts));
  });
  const std::vector<std::string> expected{
      "[INFO] FunctionalRecords: accepted free-surface functionals "
          "diagnostic=free_surface_discrete_functional_history accepted_step=2 accepted_time=0.1 dt=0.05 "
          "pre_maintenance_endpoint_state_revision=10040642133661320134 state_revision=10040642133661320134 "
          "extension_map_revision_available=false extension_map_revision=0 interface_marker=705 "
          "level_set_field=0 velocity_field=1 capillary_balance_method=unselected "
          "capillary_balance_qualification=unselected geometry_source_id='field:0' "
          "geometry_domain_id='golden_contact' geometry_isovalue=0 source_layout_revision=2 "
          "source_value_revision=1 mesh_geometry_revision=2 mesh_topology_revision=4 ownership_revision=0 "
          "numbering_revision=4 quadrature_policy_key=2272921290413692836 "
          "snapshot_revision=17309284726146578467 cut_topology_revision=15627286547855957825 "
          "geometry_pruning_occurred=false liquid_side=Negative surface_tension=0.8 volume_multiplier=0 "
          "liquid_volume=0.6 liquid_gas_area=0.9999999999999998 wetted_wall_area=2.2 contact_measure=2 "
          "liquid_gas_surface_energy=0.7999999999999998 young_wall_energy=-0.8799999999999998 "
          "volume_constraint_potential=0 total_potential=-0.07999999999999996 wall_count=1 "
          "owner='ApplicationDriverLevelSetWorkflows.MassGolden' contact_stage_time=0.1 "
          "contact_stage_alpha_f=1 contact_stage_previous_state_revision=10040642133661320134 "
          "contact_stage_endpoint_state_revision=10040642133661320134 "
          "contact_stage_state_revision=4767077275581834926 "
          "contact_stage_snapshot_revision=17309284726146578467 contact_stage_source_value_revision=1 "
          "contact_stage_measure=2 contact_stage_wetted_wall_measure=2.2 "
          "contact_stage_line_friction_dissipation=0.16000000000000003 "
          "contact_stage_wall_slip_dissipation=0.17600000000000005 "
          "contact_stage_total_dissipation=0.3360000000000001 contact_stage_generalized_alpha=none",
      "[INFO] FunctionalRecords: accepted free-surface functionals diagnostic=free_surface_wall_history "
          "accepted_step=2 interface_marker=705 wall_marker=17 "
          "wall_equilibrium_contact_angle_radians=1.0471975511965979 wall_wetted_area=2.2 "
          "wall_contact_measure=2 wall_young_energy=-0.8799999999999998",
      "[INFO] FunctionalRecords: accepted free-surface functionals "
          "diagnostic=free_surface_contact_stage_wall_history accepted_step=2 interface_marker=705 "
          "contact_wall_marker=17 contact_law=DynamicRenE contact_equilibrium_angle_radians=1.0471975511965979 "
          "contact_mobility=0.5 contact_slip_length=0.2 contact_dynamic_viscosity=0.4 contact_qpoints=2 "
          "contact_advancing_qpoints=2 contact_receding_qpoints=0 contact_stationary_qpoints=0 "
          "contact_measure=2 contact_motion=Advancing contact_line_friction_dissipation=0.16000000000000003 "
          "contact_speed_squared_integral=0.08000000000000002 contact_wetted_wall_qpoints=6 "
          "contact_wetted_wall_measure=2.2 contact_wall_slip_speed_integral=0.44 "
          "contact_wall_slip_speed_squared_integral=0.08800000000000001 "
          "contact_wall_slip_dissipation=0.17600000000000005 contact_geometric_kinematics_available=false "
          "contact_mean_dynamic_angle_radians=1.5707963267948966 contact_mean_dynamic_cosine=0 "
          "contact_mean_speed=0.2 contact_mean_constitutive_residual=1.1102230246251565e-16 "
          "contact_mean_absolute_constitutive_residual=1.1102230246251565e-16 "
          "contact_mean_wall_slip_speed=0.19999999999999998 contact_mean_position_0=0.6 "
          "contact_mean_wall_normal_0=0 contact_mean_footprint_direction_0=1 "
          "contact_mean_contact_line_tangent_0=0 contact_mean_wall_tangential_velocity_0=0.10909090909090909 "
          "contact_mean_position_1=0.5 contact_mean_wall_normal_1=0 contact_mean_footprint_direction_1=0 "
          "contact_mean_contact_line_tangent_1=0 contact_mean_wall_tangential_velocity_1=0.09090909090909091 "
          "contact_mean_position_2=0 contact_mean_wall_normal_2=0 contact_mean_footprint_direction_2=0 "
          "contact_mean_contact_line_tangent_2=0 contact_mean_wall_tangential_velocity_2=0",
      "[INFO] AcceptedFunctionalRecorder: declared functional absolute masses "
          "diagnostic=functional_absolute_mass accepted_step=2 interface_marker=705 liquid_volume=0.6 "
          "liquid_gas_area=0.9999999999999998 liquid_gas_surface_energy=0.7999999999999998 kinetic_energy=0 "
          "gravitational_energy=0 gravitational_potential_power=0",
      "[INFO] AcceptedFunctionalRecorder: declared functional absolute masses "
          "diagnostic=functional_absolute_mass_wall accepted_step=2 interface_marker=705 wall_marker=17 "
          "wetted_area=2.2 young_energy=0.8799999999999998 contact_measure=2 "
          "wall_slip_dissipation=0.17600000000000005",
      svmp::FE::test::kConsoleLineAfterPrecisionChange,
  };
  EXPECT_EQ(lines, expected);
#endif
}

// Decision D4: an accepted wall-contact constraint is the identity of the
// accepted contact cell, with no angle or physical frame.  It fails closed
// on incomplete or stale provenance. A cell may meet two marked walls.
TEST(ApplicationDriverLevelSetWorkflows,
     AcceptedSnapshotWallConstraintIsAnIdentityAndFailsClosed)
{
  constexpr int interface_marker = 1706;
  constexpr int wall_marker = 129;
  constexpr std::uint64_t revision = 41u;
  constexpr svmp::FE::GlobalIndex parent = 17;

  svmp::FE::interfaces::LevelSetGeometryRuleRecord record;
  record.role =
      svmp::FE::interfaces::LevelSetGeometryRuleRole::Contact;
  record.retention =
      svmp::FE::interfaces::LevelSetGeometryRetention::Retained;
  record.physical_boundary_marker = wall_marker;
  record.locally_owned = true;
  record.reference_rule.geometric_dimension = 0;
  record.reference_rule.provenance.parent_entity_global_id = parent;
  record.reference_rule.provenance.level_set_snapshot_revision_key =
      revision;
  record.reference_rule.points.resize(1u);
  record.physical_rule.geometric_dimension = 0;
  record.physical_rule.level_set_snapshot_revision_key = revision;
  record.physical_rule.physical_measure = 1.0;

  const auto constraint =
      makeAcceptedSnapshotContactConstraint(record, interface_marker, revision);
  EXPECT_EQ(constraint.interface_marker, interface_marker);
  EXPECT_EQ(constraint.boundary_marker, wall_marker);
  EXPECT_EQ(constraint.parent_cell_global_id, parent);
  EXPECT_EQ(constraint.geometry_revision, revision);

  const std::vector duplicates{constraint, constraint};
  const auto canonical = canonicalizeAcceptedContactConstraints(
      duplicates,
      feCollectiveCommunicator(svmp::MeshComm::world()),
      "Application wall-constraint test");
  ASSERT_EQ(canonical.size(), 1u);
  auto second_wall = constraint;
  second_wall.boundary_marker += 1;
  const auto two_walls = canonicalizeAcceptedContactConstraints(
      std::vector{second_wall, constraint, second_wall},
      feCollectiveCommunicator(svmp::MeshComm::world()),
      "Application two-wall contact test");
  ASSERT_EQ(two_walls.size(), 2u);
  EXPECT_EQ(two_walls[0].boundary_marker, wall_marker);
  EXPECT_EQ(two_walls[1].boundary_marker, second_wall.boundary_marker);
  auto conflict = constraint;
  conflict.geometry_revision += 1;
  EXPECT_THROW(
      (void)canonicalizeAcceptedContactConstraints(
          std::vector{constraint, conflict},
          feCollectiveCommunicator(svmp::MeshComm::world()),
          "Application wall-constraint conflict test"),
      std::runtime_error);

  auto stale = record;
  stale.physical_rule.level_set_snapshot_revision_key = revision + 1u;
  EXPECT_THROW(
      (void)makeAcceptedSnapshotContactConstraint(
          stale, interface_marker, revision),
      std::runtime_error);
  auto without_parent = record;
  without_parent.reference_rule.provenance.parent_entity_global_id =
      svmp::FE::INVALID_GLOBAL_INDEX;
  EXPECT_THROW(
      (void)makeAcceptedSnapshotContactConstraint(
          without_parent, interface_marker, revision),
      std::runtime_error);
  EXPECT_THROW(
      (void)makeAcceptedSnapshotContactConstraint(
          record, interface_marker, /*snapshot_revision=*/0u),
      std::runtime_error);
}


TEST(ApplicationDriverLevelSetWorkflows,
     PrescribedWallSnapshotDrivesEndpointReinitialization)
{
  // The frozen WP-2 and WP-5 matrices record this name.  Decision D47
  // retired the projection reinitialization that consumed the context; the
  // test checks the wall-aware context that the endpoint snapshot supplies.
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int wall_marker = 29;
  constexpr int interface_marker = 706;
  auto mesh = makeWorkflowQuadPatch2x2Mesh();
  for (const auto face : mesh->local_mesh().boundary_faces()) {
    mesh->local_mesh().set_boundary_label(face, wall_marker);
  }
  const auto mesh_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(
                mesh->local_mesh(), mesh_field),
            nullptr);

  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/1);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi",
      .space = scalar_space,
      .components = 1});
  application_test::declared_free_surface_functionals::declareFreeSurfaceFunctionalWithForms(
      *system,
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(
          interface_marker, phi, "prescribed_wall_maintenance",
          "ApplicationDriverLevelSetWorkflows.PrescribedWallFixture")
          .velocityField(svmp::FE::INVALID_FIELD_ID)
          .side(svmp::FE::geometry::CutIntegrationSide::Negative)
          .coefficient("surface_tension", svmp::FE::Real{1.0})
          .wall(wall_marker,
                svmp::FE::Real{1.57079632679489661923132169163975144})
          .build(),
      nullptr,
      /*dimension=*/2);
  svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionMarkerKey key{};
  key.source =
      svmp::FE::interfaces::LevelSetInterfaceSource::fromField(phi);
  key.domain_id = "prescribed_wall_maintenance";
  key.isovalue = 0.0;
  key.interface_marker = interface_marker;
  key.boundary_marker = wall_marker;
  system->registerGeneratedEmbeddedInterfaceMarker(
      svmp::FE::interfaces::
          stableGeneratedInterfaceBoundaryIntersectionMarker(key));
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> vertex_values(mesh->n_vertices(), 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    vertex_values[vertex] =
        svmp::FE::Real{2.0} *
        (workflowVertexPoint(*mesh, vertex)[0] - svmp::FE::Real{0.8});
  }
  const auto coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      vertex_values,
      /*components=*/1u,
      "ApplicationDriver prescribed-wall maintenance phi");
  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(*system, phi, coefficients, solution);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>prescribed_wall_maintenance</Generated_interface_domain_id>
      <Interface_marker>706</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  ASSERT_NO_THROW((void)refreshActiveCutIntegrationContextFromSolution(
      sim,
      *params,
      std::span<const svmp::FE::Real>(solution.data(), solution.size()),
      lifecycle,
      "application-driver-prescribed-wall-maintenance-test"));

  auto factory = svmp::FE::backends::BackendFactory::create(
      svmp::FE::backends::BackendKind::FSILS);
  ASSERT_NE(factory, nullptr);
  auto history = svmp::FE::timestepping::TimeHistory::allocate(
      *factory, sim.fe_system->dofHandler().getNumDofs());
  history.setTime(0.1);
  history.setDt(0.05);
  history.setPrevDt(0.05);
  history.setStepIndex(1);
  scatterFeOrderedSolution(history.u(), solution);
  scatterFeOrderedSolution(history.uPrev(), solution);
  scatterFeOrderedSolution(history.uPrev2(), solution);

  const auto context = resolveLevelSetWallAwareMaintenanceContext(
      sim,
      history,
      phi,
      svmp::FE::Real{0.1},
      {},
      {});
  // Decision D4: a prescribed wall contributes the accepted identity of its
  // contact cells, read from the endpoint snapshot; no angle or frame.
  const auto snapshot_revision =
      sim.fe_system->cutIntegrationContext()
          ->levelSetGeometrySnapshotRevisionForMarker(interface_marker);
  ASSERT_EQ(context.local_constraints.size(), 2u);
  for (const auto& constraint : context.local_constraints) {
    EXPECT_EQ(constraint.interface_marker, interface_marker);
    EXPECT_EQ(constraint.boundary_marker, wall_marker);
    EXPECT_NE(constraint.parent_cell_global_id,
              svmp::FE::INVALID_GLOBAL_INDEX);
    EXPECT_EQ(constraint.geometry_revision, snapshot_revision);
  }
  EXPECT_LT(context.local_constraints.front().parent_cell_global_id,
            context.local_constraints.back().parent_cell_global_id);
  mesh->event_bus().notify(svmp::MeshEvent::GeometryChanged);
  EXPECT_THROW(
      (void)resolveLevelSetWallAwareMaintenanceContext(
          sim,
          history,
          phi,
          svmp::FE::Real{0.1},
          {},
          {}),
      std::runtime_error);
#endif
}

// The wall-aware maintenance context's check of each interface's accepted
// dynamic contact stage against the step it was accepted on ([0.05, 0.10],
// dt = 0.05), pinned on the stage's time level before the stage holds that
// level (F1.7).  A stage is accepted when its stage time and stage fraction
// are complete, its stage time is end - (1 - theta) dt within 256 machine
// epsilons of scale, a stage without integrator parameters is the endpoint,
// and its parameters belong to the integrator's family and agree with theta
// and the step; the context then needs the field's geometry snapshot, which
// this system does not have, so an accepted stage reaches that text.  The two
// interfaces of the maintained field must use one stage: the same stage time,
// stage fraction and parameters, whatever the attempt.
TEST(ApplicationDriverLevelSetWorkflows,
     WallAwareMaintenanceChecksEachAcceptedDynamicStageAgainstTheStep)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace ts = svmp::FE::timestepping;
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  using Level = svmp::FE::systems::OperatorStageMeasurementMetadata;
  constexpr int wall_marker = 29;
  constexpr std::array<int, 2> interface_markers{731, 732};
  auto mesh = makeWorkflowQuadPatch2x2Mesh();
  for (const auto face : mesh->local_mesh().boundary_faces()) {
    mesh->local_mesh().set_boundary_label(face, wall_marker);
  }
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4, /*order=*/1);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  const auto velocity = system->addField(svmp::FE::systems::FieldSpec{
      .name = "velocity", .space = velocity_space, .components = 2});
  constexpr svmp::FE::Real angle = 1.04719755119659774615421446109316763;
  for (const int marker : interface_markers) {
    const std::string domain = "wall_aware_stage_" + std::to_string(marker);
    application_test::declared_free_surface_functionals::
        declareFreeSurfaceFunctionalWithForms(
            *system,
            svmp::Physics::test::FunctionalGroupDeclarationBuilder(
                marker, phi, domain,
                "ApplicationDriverLevelSetWorkflows.WallAwareStage")
                .velocityField(velocity)
                .side(svmp::FE::geometry::CutIntegrationSide::Negative)
                .coefficient("surface_tension", svmp::FE::Real{0.8})
                .wall(wall_marker, angle)
                .contactWall(wall_marker, angle,
                             fs::FreeSurfaceContactLaw::DynamicRenE,
                             svmp::FE::Real{0.5}, svmp::FE::Real{0.2},
                             svmp::FE::Real{0.4})
                .build(),
            velocity_space.get(),
            /*dimension=*/2);
    svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionMarkerKey key{};
    key.source = svmp::FE::interfaces::LevelSetInterfaceSource::fromField(phi);
    key.domain_id = domain;
    key.isovalue = 0.0;
    key.interface_marker = marker;
    key.boundary_marker = wall_marker;
    system->registerGeneratedEmbeddedInterfaceMarker(
        svmp::FE::interfaces::
            stableGeneratedInterfaceBoundaryIntersectionMarker(key));
  }
  ASSERT_NO_THROW(system->setup({}));

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  auto factory = svmp::FE::backends::BackendFactory::create(
      svmp::FE::backends::BackendKind::FSILS);
  ASSERT_NE(factory, nullptr);
  auto history = svmp::FE::timestepping::TimeHistory::allocate(
      *factory, sim.fe_system->dofHandler().getNumDofs());
  history.setTime(0.05);
  history.setDt(0.05);
  history.setPrevDt(0.05);
  history.setStepIndex(1);
  constexpr svmp::FE::Real endpoint_time = 0.10;
  const ts::test::IssuedAttempt attempt{
      .step = 2u, .attempt = 0u, .start = 0.05, .end = 0.10, .dt = 0.05};
  const auto rho_half = ts::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
  const auto rho_zero = ts::utils::generalizedAlphaFirstOrderFromRhoInf(0.0);
  const auto parameter_level =
      ts::test::issuedParameterLevel(rho_half, attempt);
  const auto endpoint_level = ts::test::issuedEndpointLevel(
      ts::SchemeKind::BackwardEuler, attempt);

  // The accepted stage of @p marker at @p level: complete revisions and one
  // dynamic wall without owned contact.
  const auto stage_at = [&](int marker, const Level& level) {
    svmp::FE::systems::AcceptedStageProvenance provenance;
    provenance.stage_level = level;
    provenance.previous_state_revision = 11u;
    provenance.endpoint_state_revision = 12u;
    provenance.stage_state_revision = 13u;
    provenance.geometry_revision.source_id = "field:" + std::to_string(phi);
    provenance.geometry_revision.domain_id =
        "wall_aware_stage_" + std::to_string(marker);
    provenance.geometry_revision.interface_marker = marker;
    provenance.geometry_revision.source_value_revision = 5u;
    provenance.geometry_revision.snapshot_revision_key =
        static_cast<std::uint64_t>(marker);
    svmp::Physics::test::InterfaceStageBuilder stage(std::move(provenance));
    (void)stage.boundary(wall_marker);
    return stage.build();
  };
  // The text the context raises for the stages at @p first and @p second.
  const auto outcome = [&](const Level& first, const Level& second) {
    const std::vector<svmp::FE::level_set::AcceptedInterfaceStage> stages{
        stage_at(interface_markers[0], first),
        stage_at(interface_markers[1], second)};
    try {
      (void)resolveLevelSetWallAwareMaintenanceContext(
          sim, history, phi, endpoint_time,
          svmp::Physics::test::stageCarrierRecords(stages), {});
    } catch (const std::exception& e) {
      return std::string(e.what());
    }
    return std::string("accepted without a snapshot");
  };
  const auto both = [&](const Level& level) { return outcome(level, level); };
  const auto edited = [](Level level, const auto& edit) {
    edit(level);
    return level;
  };
  const auto reject_first = [&](const Level& level) {
    return outcome(level, parameter_level);
  };
  const std::string accepted =
      "[svMultiPhysics::Application] Wall-aware level-set maintenance "
      "requires an authoritative geometry snapshot on every rank.";
  const auto rejected = [](int marker) {
    return "[svMultiPhysics::Application] Wall-aware level-set maintenance "
           "rejected incomplete, stale, or time-inconsistent accepted dynamic "
           "contact provenance for interface marker " +
           std::to_string(marker) + ".";
  };
  const std::string multiple =
      "[svMultiPhysics::Application] One maintained level-set field cannot "
      "use multiple accepted dynamic contact stages.";
  const svmp::FE::Real nan = std::numeric_limits<svmp::FE::Real>::quiet_NaN();

  EXPECT_EQ(both(parameter_level), accepted);
  EXPECT_EQ(both(endpoint_level), accepted);
  EXPECT_EQ(both(ts::test::issuedParameterLevel(rho_zero, attempt)), accepted);

  // A rejected stage is reported for its interface.
  for (const svmp::FE::Real theta :
       {svmp::FE::Real{0.0}, svmp::FE::Real{1.5}, nan}) {
    SCOPED_TRACE(theta);
    EXPECT_EQ(reject_first(edited(parameter_level,
                                  [&](Level& l) { l.stage_fraction = theta; })),
              rejected(interface_markers[0]));
  }
  EXPECT_EQ(reject_first(edited(parameter_level,
                                [&](Level& l) { l.state_time = nan; })),
            rejected(interface_markers[0]));
  // The stage time: 200 machine epsilons of scale are inside the factor 256,
  // 300 are not.
  EXPECT_EQ(both(edited(parameter_level,
                        [](Level& l) {
                          l.state_time =
                              ts::test::movedByEpsilons(l.state_time, 200.0);
                        })),
            accepted);
  EXPECT_EQ(reject_first(edited(parameter_level,
                                [](Level& l) {
                                  l.state_time = ts::test::movedByEpsilons(
                                      l.state_time, 300.0);
                                })),
            rejected(interface_markers[0]));
  EXPECT_EQ(outcome(endpoint_level,
                    edited(endpoint_level,
                           [](Level& l) { l.state_time += 1.0e-3; })),
            rejected(interface_markers[1]));
  // A non-endpoint stage without parameters, parameters outside the family,
  // a stage fraction other than the alpha_f entry, a dt entry other than the
  // step.
  EXPECT_EQ(reject_first(edited(parameter_level,
                                [](Level& l) {
                                  l.integrator_parameters.clear();
                                })),
            rejected(interface_markers[0]));
  EXPECT_EQ(reject_first(edited(parameter_level,
                                [](Level& l) {
                                  l.integrator_parameters.at(0).second += 0.01;
                                })),
            rejected(interface_markers[0]));
  EXPECT_EQ(reject_first(edited(parameter_level,
                                [&](Level& l) {
                                  l.stage_fraction += 6.0e-13;
                                  l.state_time =
                                      endpoint_time -
                                      (1.0 - l.stage_fraction) * 0.05;
                                })),
            rejected(interface_markers[0]));
  EXPECT_EQ(reject_first(edited(parameter_level,
                                [](Level& l) {
                                  l.integrator_parameters.at(3).second +=
                                      1.0e-10;
                                })),
            rejected(interface_markers[0]));

  // One stage per maintained field: another stage fraction, other parameters
  // at the same stage fraction (a nonuniform step), or parameters against
  // none at the endpoint is refused; another attempt of the same level is
  // not.
  EXPECT_EQ(outcome(parameter_level,
                    ts::test::issuedParameterLevel(
                        ts::utils::generalizedAlphaFirstOrderFromRhoInf(1.0),
                        attempt)),
            multiple);
  EXPECT_EQ(outcome(parameter_level,
                    ts::test::issuedParameterLevel(
                        ts::utils::generalizedAlphaFirstOrderForStep(
                            0.5, 0.1, 0.05),
                        attempt)),
            multiple);
  EXPECT_EQ(outcome(ts::test::issuedParameterLevel(rho_zero, attempt),
                    endpoint_level),
            multiple);
  EXPECT_EQ(outcome(parameter_level,
                    edited(parameter_level,
                           [](Level& l) { l.prospective_attempt = 3u; })),
            accepted);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     ActiveOnlyRetentionRejectsInactiveCutVolumeConsumerWithoutRules)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeWorkflowBiquadraticQuadMesh();
  const auto mesh_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(
                mesh->local_mesh(), mesh_field),
            nullptr);

  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/2);

  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi",
      .space = scalar_space,
      .components = 1});
  system->addCutVolumeKernel(
      "equations",
      704,
      svmp::FE::geometry::CutIntegrationSide::Positive,
      phi,
      std::make_shared<WorkflowNoOpCellKernel>());
  ASSERT_NO_THROW(system->setup({}));
  EXPECT_EQ(system->cutVolumeKernelCount(
                704, svmp::FE::geometry::CutIntegrationSide::Positive),
            1u);

  std::vector<svmp::FE::Real> phi_vertex_values(mesh->n_vertices(), 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    phi_vertex_values[vertex] = workflowPhi(*mesh, vertex);
  }
  const auto phi_coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      std::span<const svmp::FE::Real>(phi_vertex_values.data(),
                                      phi_vertex_values.size()),
      1u,
      "ApplicationDriver active-only cut-retention audit phi");

  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(*system, phi, phi_coefficients, solution);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);

  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>active_only_interface</Generated_interface_domain_id>
      <Interface_marker>704</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
      <Small_cut_aggregation>false</Small_cut_aggregation>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  const auto requests = application::core::activeCutVolumeRequests(*params);
  ASSERT_EQ(requests.size(), 1u);
  EXPECT_EQ(requests.front().volume_retention,
            application::core::ActiveCutVolumeRetention::ActiveOnly);

  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  try {
    (void)refreshActiveCutIntegrationContextFromSolution(
        sim,
        *params,
        std::span<const svmp::FE::Real>(solution.data(), solution.size()),
        lifecycle,
        "application-driver-active-only-cut-retention-audit-test");
    FAIL() << "Expected inactive-side cut-volume consumer diagnostic";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("Generated cut-volume consumer has no retained "
                           "quadrature rules"),
              std::string::npos);
    EXPECT_NE(message.find("marker=704"), std::string::npos);
    EXPECT_NE(message.find("logical_side=inactive"), std::string::npos);
    EXPECT_NE(message.find("cut_volume_side=Positive"), std::string::npos);
    EXPECT_NE(message.find("retained_volume_sides=active_only"),
              std::string::npos);
  }
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     VelocityExtensionMatchesGeneratedInterfaceTraceAndHoldsOuterDryWallsAgainstInflow)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeWorkflowThreeQuadStripTriangleMesh();
  constexpr svmp::label_t kWallLabel = 4343;
  constexpr int kInterfaceMarker = 706;
  mesh->register_label("wall", kWallLabel);
  for (const auto face : mesh->local_mesh().boundary_faces()) {
    mesh->set_boundary_label(face, kWallLabel);
  }
  const auto mesh_phi_field = svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  ASSERT_NE(svmp::MeshFields::field_data_as<svmp::real_t>(
                mesh->local_mesh(), mesh_phi_field),
            nullptr);
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Triangle3,
      /*order=*/1);
  auto vector_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);

  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi",
      .space = scalar_space,
      .components = 1});
  const auto source_velocity = system->addField(svmp::FE::systems::FieldSpec{
      .name = "Velocity",
      .space = vector_space,
      .components = 2});
  const auto target_velocity = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "LevelSetAdvectionVelocity",
          .space = vector_space,
          .components = 2,
          .source_kind = svmp::FE::systems::FieldSourceKind::PrescribedData});
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> phi_vertex_values(mesh->n_vertices(), 0.0);
  std::vector<svmp::FE::Real> source_vertex_values(mesh->n_vertices() * 2u, 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    phi_vertex_values[vertex] = workflowPhi(*mesh, vertex);
    const auto velocity = workflowVelocity(*mesh, vertex);
    source_vertex_values[2u * vertex] = velocity[0];
    source_vertex_values[2u * vertex + 1u] = velocity[1];
  }

  const auto phi_coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      std::span<const svmp::FE::Real>(phi_vertex_values.data(),
                                      phi_vertex_values.size()),
      1u,
      "ApplicationDriver nearest-interface extension phi");
  const auto source_coefficients = projectWorkflowVertexValues(
      *system,
      source_velocity,
      std::span<const svmp::FE::Real>(source_vertex_values.data(),
                                      source_vertex_values.size()),
      2u,
      "ApplicationDriver nearest-interface extension source velocity");

  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(*system, phi, phi_coefficients, solution);
  writeWorkflowFieldSlice(*system,
                          source_velocity,
                          source_coefficients,
                          solution);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);

  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>trace_support_interface</Generated_interface_domain_id>
      <Interface_marker>706</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  const auto cut_report = refreshActiveCutIntegrationContextFromSolution(
      sim,
      *params,
      std::span<const svmp::FE::Real>(solution.data(), solution.size()),
      lifecycle,
      "application-driver-p1-trace-support-test");
  ASSERT_TRUE(cut_report.refreshed);
  ASSERT_GT(cut_report.interface_fragments, 0u);

  svmp::FE::systems::SystemStateView state{};
  state.u = std::span<const svmp::FE::Real>(solution.data(), solution.size());

  LevelSetAdvectionVelocityRequest request{};
  request.level_set_field_name = "phi";
  request.source_velocity_field_name = "Velocity";
  request.target_velocity_field_name = "LevelSetAdvectionVelocity";
  request.extension_method = "pde_harmonic";
  request.wall_face_names = {"wall"};
  request.wall_constraints = {{.face_name = "wall"}};
  request.active_side = application::core::LevelSetActiveSide::Negative;
  request.isovalue = 0.0;
  request.requested_interface_marker = kInterfaceMarker;
  request.active_cut_request_index = 0u;

  EXPECT_TRUE(updateLevelSetAdvectionVelocitiesFromState(
      sim,
      state,
      std::vector<LevelSetAdvectionVelocityRequest>{request}));

  const auto active_vertex = std::size_t{0};
  ASSERT_LE(phi_vertex_values[active_vertex], 0.0);
  const auto active_point = workflowVertexPoint(*mesh, active_vertex);
  const auto active_value = sim.fe_system->evaluateFieldAtPoint(
      target_velocity,
      svmp::FE::systems::SystemStateView{},
      active_point);
  ASSERT_TRUE(active_value.has_value());
  const auto active_expected = workflowVelocity(*mesh, active_vertex);
  EXPECT_NEAR((*active_value)[0], active_expected[0], 1.0e-10);
  EXPECT_NEAR((*active_value)[1], active_expected[1], 1.0e-10);

  // Vertices 1 and 5 are dry by nodal sign but support the retained cut
  // cells.  They must be exact physical-velocity constraints, even though
  // both lie on the labelled wall.  Zeroing either one would change the P1
  // trace on the free surface inside cells 0 and 1.
  for (const auto dry_trace_vertex : {std::size_t{1}, std::size_t{5}}) {
    ASSERT_GT(phi_vertex_values[dry_trace_vertex], 0.0);
    const auto point = workflowVertexPoint(*mesh, dry_trace_vertex);
    const auto value = sim.fe_system->evaluateFieldAtPoint(
        target_velocity,
        svmp::FE::systems::SystemStateView{},
        point);
    ASSERT_TRUE(value.has_value());
    const auto expected = workflowVelocity(*mesh, dry_trace_vertex);
    EXPECT_NEAR((*value)[0], expected[0], 1.0e-12)
        << "dry trace-support vertex " << dry_trace_vertex;
    EXPECT_NEAR((*value)[1], expected[1], 1.0e-12)
        << "dry trace-support vertex " << dry_trace_vertex;
  }

  const auto* context = sim.fe_system->cutIntegrationContext();
  ASSERT_NE(context, nullptr);
  std::size_t checked_interface_points = 0u;
  for (const auto* rule :
       context->interfaceRulesForMarker(kInterfaceMarker)) {
    ASSERT_NE(rule, nullptr);
    ASSERT_GE(rule->provenance.parent_entity, 0);
    const auto mapping = createCellGeometryMapping(
        sim.fe_system->meshAccess(), rule->provenance.parent_entity);
    ASSERT_NE(mapping, nullptr);
    for (const auto& qp : rule->points) {
      std::array<svmp::FE::Real, 3> point{
          qp.point[0], qp.point[1], qp.point[2]};
      if (rule->frame ==
          svmp::FE::geometry::CutGeometryFrame::Reference) {
        const auto physical =
            physicalCellPointAtReference(*mapping, qp.point);
        ASSERT_TRUE(physical.has_value());
        point = *physical;
      }
      const auto source_value = sim.fe_system->evaluateFieldAtPoint(
          source_velocity, state, point);
      const auto extension_value = sim.fe_system->evaluateFieldAtPoint(
          target_velocity,
          svmp::FE::systems::SystemStateView{},
          point);
      ASSERT_TRUE(source_value.has_value());
      ASSERT_TRUE(extension_value.has_value());
      EXPECT_NEAR((*extension_value)[0], (*source_value)[0], 1.0e-12)
          << "generated interface quadrature point "
          << checked_interface_points;
      EXPECT_NEAR((*extension_value)[1], (*source_value)[1], 1.0e-12)
          << "generated interface quadrature point "
          << checked_interface_points;
      ++checked_interface_points;
    }
  }
  EXPECT_GT(checked_interface_points, 0u);

  // Outside the cut-cell trace support, the (no-slip) wall holds the dry
  // vertices only against inflow: no extension velocity enters through the
  // floor (y = 0), the lid (y = 1) or the end wall (x = 3), and the dry outer
  // corner 3 keeps the outflow through the end wall instead of being zeroed
  // (free-surface audit A27).
  const auto extension_at = [&](std::size_t vertex) {
    EXPECT_GT(phi_vertex_values[vertex], 0.0);
    const auto value = sim.fe_system->evaluateFieldAtPoint(
        target_velocity,
        svmp::FE::systems::SystemStateView{},
        workflowVertexPoint(*mesh, vertex));
    EXPECT_TRUE(value.has_value());
    return value.value_or(std::array<svmp::FE::Real, 3>{});
  };
  for (const auto floor_vertex : {std::size_t{2}, std::size_t{3}}) {
    EXPECT_LE(extension_at(floor_vertex)[1], 1.0e-12) << "dry floor vertex " << floor_vertex;
  }
  for (const auto lid_vertex : {std::size_t{6}, std::size_t{7}}) {
    EXPECT_GE(extension_at(lid_vertex)[1], -1.0e-12) << "dry lid vertex " << lid_vertex;
  }
  for (const auto end_vertex : {std::size_t{3}, std::size_t{7}}) {
    EXPECT_GE(extension_at(end_vertex)[0], -1.0e-12) << "dry end-wall vertex " << end_vertex;
  }
  EXPECT_GT(extension_at(3)[0], 1.0);
#endif
}

// The extension needs nodal fields: a modal (hierarchical) P2 basis on the
// biquadratic cell has no coefficient that is a vertex value.
TEST(ApplicationDriverLevelSetWorkflows,
     VelocityExtensionRejectsNonNodalFields)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeWorkflowBiquadraticQuadMesh();
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/2,
      svmp::FE::BasisType::Hierarchical);
  auto vector_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  system->addField(svmp::FE::systems::FieldSpec{
      .name = "Velocity", .space = vector_space, .components = 2});
  system->addField(svmp::FE::systems::FieldSpec{
      .name = "LevelSetAdvectionVelocity",
      .space = vector_space,
      .components = 2,
      .source_kind = svmp::FE::systems::FieldSourceKind::PrescribedData});
  ASSERT_NO_THROW(system->setup({}));

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  LevelSetAdvectionVelocityRequest request{};
  request.level_set_field_name = "phi";
  request.source_velocity_field_name = "Velocity";
  request.target_velocity_field_name = "LevelSetAdvectionVelocity";
  request.extension_method = "pde_harmonic";

  EXPECT_THROW(
      {
        try {
          (void)updateLevelSetAdvectionVelocitiesFromState(
              sim,
              svmp::FE::systems::SystemStateView{},
              std::vector<LevelSetAdvectionVelocityRequest>{request});
        } catch (const std::runtime_error& error) {
          EXPECT_NE(std::string(error.what()).find(
                        "fixed-order nodal Lagrange"),
                    std::string::npos);
          throw;
        }
      },
      std::runtime_error);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     VelocityExtensionRejectsMismatchedP1Layouts)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeWorkflowThreeQuadStripMesh();
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/1);
  auto source_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto target_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 3);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  system->addField(svmp::FE::systems::FieldSpec{
      .name = "Velocity", .space = source_space, .components = 2});
  system->addField(svmp::FE::systems::FieldSpec{
      .name = "LevelSetAdvectionVelocity",
      .space = target_space,
      .components = 3,
      .source_kind = svmp::FE::systems::FieldSourceKind::PrescribedData});
  ASSERT_NO_THROW(system->setup({}));

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  LevelSetAdvectionVelocityRequest request{};
  request.level_set_field_name = "phi";
  request.source_velocity_field_name = "Velocity";
  request.target_velocity_field_name = "LevelSetAdvectionVelocity";
  request.extension_method = "pde_harmonic";

  EXPECT_THROW(
      {
        try {
          (void)updateLevelSetAdvectionVelocitiesFromState(
              sim,
              svmp::FE::systems::SystemStateView{},
              std::vector<LevelSetAdvectionVelocityRequest>{request});
        } catch (const std::runtime_error& error) {
          EXPECT_NE(std::string(error.what()).find(
                        "identical component layouts"),
                    std::string::npos);
          throw;
        }
      },
      std::runtime_error);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     AlgebraicExtensionInvalidatesStaleMapWhenInterfaceDisappears)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  auto mesh = makeWorkflowThreeQuadStripMesh();
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/1);
  auto vector_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto physical_velocity = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "Velocity", .space = vector_space, .components = 2});
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  system->addOperator("level_set");

  svmp::FE::level_set::LevelSetTransportOptions transport{};
  transport.operator_tag = "level_set";
  transport.level_set.field_name = "phi";
  transport.level_set.auto_register_field = false;
  transport.advection.field_name = "LevelSetAdvectionVelocity";
  transport.advection.source =
      svmp::FE::level_set::LevelSetAdvectionSource::CoupledField;
  transport.advection.auto_register_field = true;
  transport.advection.space = vector_space;
  transport.advection.algebraic_extension_source_field_name = "Velocity";
  transport.supg.enabled = false;
  (void)svmp::FE::level_set::installLevelSetTransport(
      *system, scalar_space, transport);

  const auto extension_velocity =
      system->findFieldByName("LevelSetAdvectionVelocity");
  ASSERT_NE(extension_velocity, svmp::FE::INVALID_FIELD_ID);
  const auto extension_kernel =
      svmp::FE::level_set::findLevelSetVelocityExtensionConstraintKernel(
          *system, "level_set", extension_velocity);
  ASSERT_TRUE(extension_kernel);
  std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow>
      stale_rows;
  for (svmp::FE::GlobalIndex vertex = 0;
       vertex < static_cast<svmp::FE::GlobalIndex>(mesh->n_vertices());
       ++vertex) {
    for (int component = 0; component < 2; ++component) {
      stale_rows.push_back(
          svmp::FE::level_set::VelocityExtensionConstraintRow{
              .vertex = vertex,
              .component = component,
              .dependencies = {
                  svmp::FE::level_set::VelocityExtensionDependency{
                      .field = svmp::FE::level_set::
                          VelocityExtensionDependencyField::SourceVelocity,
                      .vertex = vertex,
                      .component = component,
                      .coefficient = 1.0}}});
    }
  }
  extension_kernel->setFrozenRows(std::move(stale_rows), 1u);
  ASSERT_TRUE(extension_kernel->hasFrozenMap());
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> phi_values(mesh->n_vertices(), -1.0);
  std::vector<svmp::FE::Real> velocity_values(mesh->n_vertices() * 2u, 0.0);
  const auto phi_coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      phi_values,
      1u,
      "ApplicationDriver disappeared-interface phi");
  const auto velocity_coefficients = projectWorkflowVertexValues(
      *system,
      physical_velocity,
      velocity_values,
      2u,
      "ApplicationDriver disappeared-interface velocity");
  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(*system, phi, phi_coefficients, solution);
  writeWorkflowFieldSlice(
      *system, physical_velocity, velocity_coefficients, solution);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  svmp::FE::systems::SystemStateView state{};
  state.u = solution;
  LevelSetAdvectionVelocityRequest request{};
  request.level_set_field_name = "phi";
  request.source_velocity_field_name = "Velocity";
  request.target_velocity_field_name = "LevelSetAdvectionVelocity";
  request.operator_tag = "level_set";
  request.extension_method = "pde_harmonic";
  request.enforce_wall_impermeability = false;

  EXPECT_THROW(
      {
        try {
          (void)updateLevelSetAdvectionVelocitiesFromState(
              sim,
              state,
              std::vector<LevelSetAdvectionVelocityRequest>{request});
        } catch (const std::runtime_error& error) {
          EXPECT_NE(std::string(error.what()).find(
                        "no resolved interface geometry samples"),
                    std::string::npos);
          throw;
        }
      },
      std::runtime_error);
  EXPECT_FALSE(extension_kernel->hasFrozenMap())
      << "A failed rebuild must not leave the previous interface map valid.";
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     AuthoritativeEmptyCutContextDoesNotFallBackToNodalCrossings)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr std::string_view kDomainId = "empty_authoritative_context";
  auto mesh = makeWorkflowThreeQuadStripMesh();
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/1);
  auto vector_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  const auto physical_velocity = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "Velocity", .space = vector_space, .components = 2});
  system->addField(svmp::FE::systems::FieldSpec{
      .name = "LevelSetAdvectionVelocity",
      .space = vector_space,
      .components = 2,
      .source_kind = svmp::FE::systems::FieldSourceKind::PrescribedData});
  ASSERT_NO_THROW(system->setup({}));

  svmp::FE::interfaces::GeneratedInterfaceMarkerKey marker_key{};
  marker_key.source =
      svmp::FE::interfaces::LevelSetInterfaceSource::fromField(phi);
  marker_key.domain_id = std::string(kDomainId);
  marker_key.isovalue = 0.0;
  marker_key.requested_marker = -1;
  const int interface_marker =
      svmp::FE::interfaces::stableGeneratedInterfaceMarker(marker_key);

  std::vector<svmp::FE::Real> phi_values(mesh->n_vertices(), 0.0);
  std::vector<svmp::FE::Real> velocity_values(mesh->n_vertices() * 2u, 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    phi_values[vertex] = workflowPhi(*mesh, vertex);
    const auto velocity = workflowVelocity(*mesh, vertex);
    velocity_values[2u * vertex] = velocity[0];
    velocity_values[2u * vertex + 1u] = velocity[1];
  }
  const auto phi_coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      phi_values,
      1u,
      "ApplicationDriver empty-authoritative-context phi");
  const auto velocity_coefficients = projectWorkflowVertexValues(
      *system,
      physical_velocity,
      velocity_values,
      2u,
      "ApplicationDriver empty-authoritative-context velocity");
  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(*system, phi, phi_coefficients, solution);
  writeWorkflowFieldSlice(
      *system, physical_velocity, velocity_coefficients, solution);

  auto empty_context =
      std::make_shared<svmp::FE::assembly::CutIntegrationContext>();
  empty_context->setExpectedGeneratedSourceValueRevision(
      interface_marker, 1u);
  ASSERT_TRUE(empty_context->hasExpectedGeneratedSourceValueRevision(
      interface_marker));
  ASSERT_FALSE(empty_context->hasGeneratedInterfaceMarker(interface_marker));
  ASSERT_FALSE(empty_context->hasGeneratedVolumeMarker(interface_marker));
  system->registerGeneratedEmbeddedInterfaceMarker(interface_marker);
  system->setCutIntegrationContext(empty_context);

  LevelSetAdvectionVelocityRequest request{};
  request.level_set_field_name = "phi";
  request.source_velocity_field_name = "Velocity";
  request.target_velocity_field_name = "LevelSetAdvectionVelocity";
  request.domain_id = std::string(kDomainId);
  request.extension_method = "pde_harmonic";
  request.enforce_wall_impermeability = false;
  ASSERT_FALSE(request.active_cut_request_index.has_value());
  EXPECT_EQ(configuredInterfaceVelocityMarker(*system, request), std::nullopt)
      << "Integer-only marker registration must not authorize an unkeyed "
         "nodal request.";
  EXPECT_FALSE(hasAuthoritativeInterfaceVelocityContext(*system, request));
  request.active_cut_request_index = 0u;
  ASSERT_EQ(configuredInterfaceVelocityMarker(*system, request),
            std::optional<int>{interface_marker});
  ASSERT_TRUE(hasAuthoritativeInterfaceVelocityContext(*system, request));
  EXPECT_TRUE(interfaceVelocitySampleCandidateCells(*system, request).empty());
  EXPECT_FALSE(nodalVelocityExtensionInterfaceCells(
                   *mesh, phi_values, request.isovalue)
                   .empty())
      << "The fixture must contain a nodal crossing that the authoritative "
         "empty context suppresses.";

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  svmp::FE::systems::SystemStateView state{};
  state.u = solution;
  EXPECT_THROW(
      {
        try {
          (void)updateLevelSetAdvectionVelocitiesFromState(
              sim,
              state,
              std::vector<LevelSetAdvectionVelocityRequest>{request});
        } catch (const std::runtime_error& error) {
          EXPECT_NE(std::string(error.what()).find(
                        "no resolved interface geometry samples"),
                    std::string::npos);
          throw;
        }
      },
      std::runtime_error);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     AlgebraicExtensionRefreshReprojectsStateAndChangesRevision)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  // The least-squares normal extension of a field that is constant along the
  // level-set normal reproduces it exactly, so every extension value equals
  // the source velocity.
  auto mesh = makeWorkflowThreeQuadStripTriangleMesh();
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Triangle3,
      /*order=*/1);
  auto vector_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto source_velocity = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "Velocity", .space = vector_space, .components = 2});
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  system->addOperator("level_set");

  svmp::FE::level_set::LevelSetTransportOptions transport{};
  transport.operator_tag = "level_set";
  transport.level_set.field_name = "phi";
  transport.level_set.auto_register_field = false;
  transport.advection.field_name = "LevelSetAdvectionVelocity";
  transport.advection.source =
      svmp::FE::level_set::LevelSetAdvectionSource::CoupledField;
  transport.advection.auto_register_field = true;
  transport.advection.space = vector_space;
  transport.advection.algebraic_extension_source_field_name = "Velocity";
  transport.supg.enabled = false;
  (void)svmp::FE::level_set::installLevelSetTransport(
      *system, scalar_space, transport);
  const auto extension_velocity =
      system->findFieldByName("LevelSetAdvectionVelocity");
  ASSERT_NE(extension_velocity, svmp::FE::INVALID_FIELD_ID);
  const auto extension_kernel =
      svmp::FE::level_set::findLevelSetVelocityExtensionConstraintKernel(
          *system, "level_set", extension_velocity);
  ASSERT_TRUE(extension_kernel);
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> phi_values(mesh->n_vertices(), 0.0);
  std::vector<svmp::FE::Real> source_values(mesh->n_vertices() * 2u, 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    const auto point = workflowVertexPoint(*mesh, vertex);
    phi_values[vertex] = point[0] - 0.25;
    source_values[2u * vertex] = 2.0 + 3.0 * point[1];
    source_values[2u * vertex + 1u] = -1.0 + 0.5 * point[1];
  }
  const auto phi_coefficients = projectWorkflowVertexValues(
      *system, phi, phi_values, 1u, "algebraic extension refresh phi");
  const auto source_coefficients = projectWorkflowVertexValues(
      *system,
      source_velocity,
      source_values,
      2u,
      "algebraic extension refresh source");
  std::vector<svmp::FE::Real> initial(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 777.0);
  writeWorkflowFieldSlice(*system, phi, phi_coefficients, initial);
  writeWorkflowFieldSlice(
      *system, source_velocity, source_coefficients, initial);

  std::unique_ptr<svmp::FE::backends::BackendFactory> factory;
  try {
    factory = svmp::FE::backends::BackendFactory::create(
        svmp::FE::backends::BackendKind::FSILS);
  } catch (const std::exception&) {
    GTEST_SKIP() << "Requires an available FE vector backend.";
  }
  auto state_vector = factory->createVector(
      system->dofHandler().getNumDofs());
  ASSERT_TRUE(state_vector);
  scatterFeOrderedSolution(*state_vector, initial);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  svmp::FE::systems::SystemStateView state{};
  state.u_vector = state_vector.get();
  LevelSetAdvectionVelocityRequest request{};
  request.level_set_field_name = "phi";
  request.source_velocity_field_name = "Velocity";
  request.target_velocity_field_name = "LevelSetAdvectionVelocity";
  request.operator_tag = "level_set";
  request.extension_method = "pde_normal";
  request.enforce_wall_impermeability = false;

  ASSERT_TRUE(updateLevelSetAdvectionVelocitiesFromState(
      sim, state, {request}));
  ASSERT_TRUE(extension_kernel->hasFrozenMap());
  const auto first_revision = extension_kernel->frozenMapRevision();
  EXPECT_NE(first_revision, 0u);
  const auto first_solution = gatherFeOrderedSolution(*state_vector);
  const auto extension_offset =
      sim.fe_system->fieldDofOffset(extension_velocity);
  const auto* extension_entity_map =
      sim.fe_system->fieldDofHandler(extension_velocity).getEntityDofMap();
  ASSERT_NE(extension_entity_map, nullptr);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    const auto dofs = extension_entity_map->getVertexDofs(
        static_cast<svmp::FE::GlobalIndex>(vertex));
    ASSERT_EQ(dofs.size(), 2u);
    for (std::size_t component = 0; component < 2u; ++component) {
      EXPECT_NEAR(first_solution[static_cast<std::size_t>(
                      extension_offset + dofs[component])],
                  source_values[2u * vertex + component],
                  1.0e-12);
    }
  }

  phi_values.back() += 1.0e-5;
  const auto changed_phi_coefficients = projectWorkflowVertexValues(
      *sim.fe_system,
      phi,
      phi_values,
      1u,
      "algebraic extension changed phi");
  auto changed_solution = first_solution;
  writeWorkflowFieldSlice(
      *sim.fe_system, phi, changed_phi_coefficients, changed_solution);
  for (const auto local_dof :
       sim.fe_system->fieldDofHandler(extension_velocity)
           .getPartition()
           .locallyOwned()) {
    changed_solution[static_cast<std::size_t>(extension_offset + local_dof)] =
        -999.0;
  }
  scatterFeOrderedSolution(*state_vector, changed_solution);
  ASSERT_TRUE(updateLevelSetAdvectionVelocitiesFromState(
      sim, state, {request}));
  EXPECT_NE(extension_kernel->frozenMapRevision(), first_revision);
  const auto refreshed_solution = gatherFeOrderedSolution(*state_vector);
  for (const auto local_dof :
       sim.fe_system->fieldDofHandler(extension_velocity)
           .getPartition()
           .locallyOwned()) {
    EXPECT_NE(refreshed_solution[static_cast<std::size_t>(
                  extension_offset + local_dof)],
              -999.0);
  }
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     AlgebraicExtensionOnQuad9CellsReprojectsEveryP2Dof)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  // P2 fields on a strip of three Quad9 cells: the monolithic extension
  // installs rows for the corner, mid-edge and centre vertices, and the
  // least-squares normal extension of a field constant along the normal
  // reprojects every P2 DOF of the extension to the source value.
  auto mesh = makeWorkflowBiquadraticQuadStripMesh();
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Quad4,
      /*order=*/2);
  auto vector_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto source_velocity = system->addField(
      svmp::FE::systems::FieldSpec{
          .name = "Velocity", .space = vector_space, .components = 2});
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  system->addOperator("level_set");

  svmp::FE::level_set::LevelSetTransportOptions transport{};
  transport.operator_tag = "level_set";
  transport.level_set.field_name = "phi";
  transport.level_set.auto_register_field = false;
  transport.advection.field_name = "LevelSetAdvectionVelocity";
  transport.advection.source =
      svmp::FE::level_set::LevelSetAdvectionSource::CoupledField;
  transport.advection.auto_register_field = true;
  transport.advection.space = vector_space;
  transport.advection.algebraic_extension_source_field_name = "Velocity";
  transport.supg.enabled = false;
  (void)svmp::FE::level_set::installLevelSetTransport(
      *system, scalar_space, transport);
  const auto extension_velocity =
      system->findFieldByName("LevelSetAdvectionVelocity");
  ASSERT_NE(extension_velocity, svmp::FE::INVALID_FIELD_ID);
  const auto extension_kernel =
      svmp::FE::level_set::findLevelSetVelocityExtensionConstraintKernel(
          *system, "level_set", extension_velocity);
  ASSERT_TRUE(extension_kernel);
  // Setup registers the kernel's couplings of the mid-edge and centre
  // vertices.
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> phi_values(mesh->n_vertices(), 0.0);
  std::vector<svmp::FE::Real> source_values(mesh->n_vertices() * 2u, 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    const auto point = workflowVertexPoint(*mesh, vertex);
    phi_values[vertex] = point[0] - 0.8;
    source_values[2u * vertex] = 2.0 + 3.0 * point[1] - point[1] * point[1];
    source_values[2u * vertex + 1u] = -1.0 + 0.5 * point[1];
  }
  std::vector<svmp::FE::Real> initial(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 777.0);
  writeWorkflowFieldSlice(
      *system, phi,
      projectWorkflowVertexValues(*system, phi, phi_values, 1u,
                                  "Quad9 algebraic extension phi"),
      initial);
  writeWorkflowFieldSlice(
      *system, source_velocity,
      projectWorkflowVertexValues(*system, source_velocity, source_values, 2u,
                                  "Quad9 algebraic extension source"),
      initial);

  std::unique_ptr<svmp::FE::backends::BackendFactory> factory;
  try {
    factory = svmp::FE::backends::BackendFactory::create(
        svmp::FE::backends::BackendKind::FSILS);
  } catch (const std::exception&) {
    GTEST_SKIP() << "Requires an available FE vector backend.";
  }
  auto state_vector = factory->createVector(
      system->dofHandler().getNumDofs());
  ASSERT_TRUE(state_vector);
  scatterFeOrderedSolution(*state_vector, initial);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  svmp::FE::systems::SystemStateView state{};
  state.u_vector = state_vector.get();
  LevelSetAdvectionVelocityRequest request{};
  request.level_set_field_name = "phi";
  request.source_velocity_field_name = "Velocity";
  request.target_velocity_field_name = "LevelSetAdvectionVelocity";
  request.operator_tag = "level_set";
  request.extension_method = "pde_normal";
  request.enforce_wall_impermeability = false;

  ASSERT_TRUE(updateLevelSetAdvectionVelocitiesFromState(
      sim, state, {request}));
  ASSERT_TRUE(extension_kernel->hasFrozenMap());
  EXPECT_EQ(extension_kernel->frozenRows().size(), 2u * mesh->n_vertices());

  const auto solution = gatherFeOrderedSolution(*state_vector);
  const auto extension_offset =
      sim.fe_system->fieldDofOffset(extension_velocity);
  const auto vertex_dofs =
      sim.fe_system->fieldDofsAtMeshVertices(extension_velocity);
  ASSERT_EQ(vertex_dofs.size(), 2u * mesh->n_vertices());
  ASSERT_EQ(static_cast<std::size_t>(
                sim.fe_system->fieldDofHandler(extension_velocity)
                    .getNumDofs()),
            2u * mesh->n_vertices());
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    for (std::size_t component = 0; component < 2u; ++component) {
      const auto dof = vertex_dofs[2u * vertex + component];
      ASSERT_GE(dof, 0);
      EXPECT_NEAR(solution[static_cast<std::size_t>(extension_offset + dof)],
                  source_values[2u * vertex + component], 1.0e-12)
          << "vertex " << vertex << " component " << component;
    }
  }

  // The frozen rows hold at the reprojected state.
  const auto n = sim.fe_system->dofHandler().getNumDofs();
  svmp::FE::assembly::DenseVectorView residual(n);
  residual.zero();
  svmp::FE::systems::AssemblyRequest assembly_request;
  assembly_request.op = "level_set";
  assembly_request.want_vector = true;
  assembly_request.suppress_constraint_inhomogeneity = true;
  (void)extension_kernel->assemble(
      *sim.fe_system, assembly_request, state, nullptr, &residual);
  double max_residual = 0.0;
  for (svmp::FE::GlobalIndex row = 0; row < n; ++row) {
    max_residual =
        std::max(max_residual, std::abs(residual.getVectorEntry(row)));
  }
  EXPECT_LT(max_residual, 1.0e-12);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     ReducedD38MapFailureUsesBoundedRefreshNeutralFallback)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  // The retired graph map fell back to bounded rows on the reduced D38
  // stencil (free_surface_review_completion_20260717).  The PDE extension
  // has no fallback row: its harmonic weights on the thin dry triangle turn
  // O(0.04) data into O(10^3), and the fixed wet-to-dry amplification guard
  // refuses the map and leaves no stale frozen map installed.  On a regular
  // stencil a same-state refresh is neutral: the same frozen revision, the
  // same state, and extension values within the componentwise bounds of the
  // known values.
  std::unique_ptr<svmp::FE::backends::BackendFactory> factory;
  try {
    factory = svmp::FE::backends::BackendFactory::create(
        svmp::FE::backends::BackendKind::FSILS);
  } catch (const std::exception&) {
    GTEST_SKIP() << "Requires an available FE vector backend.";
  }

  struct MonolithicExtensionFixture {
    application::core::SimulationComponents sim;
    svmp::FE::FieldId phi{svmp::FE::INVALID_FIELD_ID};
    svmp::FE::FieldId source{svmp::FE::INVALID_FIELD_ID};
    svmp::FE::FieldId extension{svmp::FE::INVALID_FIELD_ID};
    std::shared_ptr<svmp::FE::level_set::LevelSetVelocityExtensionConstraintKernel>
        kernel{};
    std::unique_ptr<svmp::FE::backends::GenericVector> state_vector{};
  };
  const auto make_fixture =
      [&](const std::shared_ptr<svmp::Mesh>& mesh,
          const std::vector<svmp::FE::Real>& phi_values,
          const std::vector<svmp::FE::Real>& source_values) {
        auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
            svmp::FE::ElementType::Triangle3,
            /*order=*/1);
        auto vector_space =
            std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
        auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
        MonolithicExtensionFixture fixture;
        fixture.source = system->addField(svmp::FE::systems::FieldSpec{
            .name = "Velocity", .space = vector_space, .components = 2});
        fixture.phi = system->addField(svmp::FE::systems::FieldSpec{
            .name = "phi", .space = scalar_space, .components = 1});
        system->addOperator("level_set");
        svmp::FE::level_set::LevelSetTransportOptions transport{};
        transport.operator_tag = "level_set";
        transport.level_set.field_name = "phi";
        transport.level_set.auto_register_field = false;
        transport.advection.field_name = "LevelSetAdvectionVelocity";
        transport.advection.source =
            svmp::FE::level_set::LevelSetAdvectionSource::CoupledField;
        transport.advection.auto_register_field = true;
        transport.advection.space = vector_space;
        transport.advection.algebraic_extension_source_field_name = "Velocity";
        transport.supg.enabled = false;
        (void)svmp::FE::level_set::installLevelSetTransport(
            *system, scalar_space, transport);
        fixture.extension =
            system->findFieldByName("LevelSetAdvectionVelocity");
        fixture.kernel =
            svmp::FE::level_set::findLevelSetVelocityExtensionConstraintKernel(
                *system, "level_set", fixture.extension);
        system->setup({});

        std::vector<svmp::FE::Real> initial(
            static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
        writeWorkflowFieldSlice(
            *system,
            fixture.phi,
            projectWorkflowVertexValues(
                *system, fixture.phi, phi_values, 1u, "reduced D38 phi"),
            initial);
        writeWorkflowFieldSlice(
            *system,
            fixture.source,
            projectWorkflowVertexValues(*system,
                                        fixture.source,
                                        source_values,
                                        2u,
                                        "reduced D38 source"),
            initial);
        fixture.state_vector =
            factory->createVector(system->dofHandler().getNumDofs());
        scatterFeOrderedSolution(*fixture.state_vector, initial);
        fixture.sim.primary_mesh = mesh;
        fixture.sim.fe_system = std::move(system);
        return fixture;
      };
  LevelSetAdvectionVelocityRequest request{};
  request.level_set_field_name = "phi";
  request.source_velocity_field_name = "Velocity";
  request.target_velocity_field_name = "LevelSetAdvectionVelocity";
  request.operator_tag = "level_set";
  request.extension_method = "pde_harmonic";
  request.enforce_wall_impermeability = false;

  // ---- reduced D38 stencil: the guard refuses the map
  constexpr double kEps = 1.0e-5;
  constexpr double kPhysicalVelocityScale = 0.04;
  const auto d38_mesh = makeWorkflowReducedD38ExtensionMesh(kEps);
  std::vector<svmp::FE::Real> d38_phi(d38_mesh->n_vertices(), 0.0);
  std::vector<svmp::FE::Real> d38_source(d38_mesh->n_vertices() * 2u, 0.0);
  for (std::size_t vertex = 0; vertex < d38_mesh->n_vertices(); ++vertex) {
    d38_phi[vertex] = workflowVertexPoint(*d38_mesh, vertex)[0] + 0.5;
  }
  d38_source[0u] = kPhysicalVelocityScale;
  d38_source[2u] = kPhysicalVelocityScale;
  d38_source[4u] = -kPhysicalVelocityScale;
  // The harmonic value at the dry vertex: ((1 + eps) u_1 - u_2) / eps.
  const double unguarded_dry_velocity =
      ((1.0 + kEps) * kPhysicalVelocityScale + kPhysicalVelocityScale) / kEps;
  const double unguarded_amplification =
      unguarded_dry_velocity / kPhysicalVelocityScale;
  ASSERT_GT(unguarded_amplification,
            svmp::FE::level_set::kVelocityExtensionMaxActiveToInactiveAmplification);
  auto d38 = make_fixture(d38_mesh, d38_phi, d38_source);
  ASSERT_TRUE(d38.kernel);
  std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow> stale_rows;
  for (svmp::FE::GlobalIndex vertex = 0;
       vertex < static_cast<svmp::FE::GlobalIndex>(d38_mesh->n_vertices());
       ++vertex) {
    for (int component = 0; component < 2; ++component) {
      stale_rows.push_back(
          svmp::FE::level_set::VelocityExtensionConstraintRow{
              .vertex = vertex,
              .component = component,
              .dependencies = {
                  svmp::FE::level_set::VelocityExtensionDependency{
                      .field = svmp::FE::level_set::
                          VelocityExtensionDependencyField::SourceVelocity,
                      .vertex = vertex,
                      .component = component,
                      .coefficient = 1.0}}});
    }
  }
  d38.kernel->setFrozenRows(std::move(stale_rows), 1u);
  ASSERT_TRUE(d38.kernel->hasFrozenMap());
  svmp::FE::systems::SystemStateView d38_state{};
  d38_state.u_vector = d38.state_vector.get();
  EXPECT_THROW(
      {
        try {
          (void)updateLevelSetAdvectionVelocitiesFromState(
              d38.sim, d38_state, {request});
        } catch (const std::runtime_error& error) {
          // The PDE extension's own wet-to-dry guard (max extended speed
          // over max known speed) refuses the map before the driver's.
          EXPECT_NE(std::string(error.what()).find("fixed active-to-inactive guard"),
                    std::string::npos)
              << error.what();
          throw;
        }
      },
      std::runtime_error);
  EXPECT_FALSE(d38.kernel->hasFrozenMap())
      << "A refused map must not leave the previous frozen map valid.";

  // ---- regular stencil: a same-state refresh is neutral and bounded
  const auto mesh = makeWorkflowThreeQuadStripTriangleMesh();
  std::vector<svmp::FE::Real> phi_values(mesh->n_vertices(), 0.0);
  std::vector<svmp::FE::Real> source_values(mesh->n_vertices() * 2u, 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    phi_values[vertex] = workflowPhi(*mesh, vertex);
    const auto velocity = workflowVelocity(*mesh, vertex);
    source_values[2u * vertex] = velocity[0];
    source_values[2u * vertex + 1u] = velocity[1];
  }
  auto regular = make_fixture(mesh, phi_values, source_values);
  ASSERT_TRUE(regular.kernel);
  svmp::FE::systems::SystemStateView state{};
  state.u_vector = regular.state_vector.get();
  ASSERT_TRUE(updateLevelSetAdvectionVelocitiesFromState(
      regular.sim, state, {request}));
  ASSERT_TRUE(regular.kernel->hasFrozenMap());
  const auto first_revision = regular.kernel->frozenMapRevision();
  const auto first_solution = gatherFeOrderedSolution(*regular.state_vector);
  ASSERT_TRUE(updateLevelSetAdvectionVelocitiesFromState(
      regular.sim, state, {request}));
  EXPECT_EQ(regular.kernel->frozenMapRevision(), first_revision);
  const auto refreshed_solution =
      gatherFeOrderedSolution(*regular.state_vector);
  ASSERT_EQ(refreshed_solution.size(), first_solution.size());
  double same_state_linf_change = 0.0;
  for (std::size_t dof = 0; dof < first_solution.size(); ++dof) {
    same_state_linf_change =
        std::max(same_state_linf_change,
                 std::abs(refreshed_solution[dof] - first_solution[dof]));
  }
  EXPECT_EQ(same_state_linf_change, 0.0);

  // Vertices 0, 1, 4 and 5 support the cut cells and keep the source; the
  // harmonic extension of the others stays within their bounds.
  const auto extension_offset =
      regular.sim.fe_system->fieldDofOffset(regular.extension);
  const auto* extension_entity_map =
      regular.sim.fe_system->fieldDofHandler(regular.extension)
          .getEntityDofMap();
  ASSERT_NE(extension_entity_map, nullptr);
  constexpr std::array<std::size_t, 4> kKnownVertices{0u, 1u, 4u, 5u};
  for (std::size_t component = 0; component < 2u; ++component) {
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();
    for (const auto vertex : kKnownVertices) {
      minimum = std::min(minimum, source_values[2u * vertex + component]);
      maximum = std::max(maximum, source_values[2u * vertex + component]);
    }
    for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
      const auto dofs = extension_entity_map->getVertexDofs(
          static_cast<svmp::FE::GlobalIndex>(vertex));
      ASSERT_EQ(dofs.size(), 2u);
      const double value = first_solution[static_cast<std::size_t>(
          extension_offset + dofs[component])];
      if (std::find(kKnownVertices.begin(), kKnownVertices.end(), vertex) !=
          kKnownVertices.end()) {
        EXPECT_NEAR(value, source_values[2u * vertex + component], 1.0e-12)
            << "known vertex " << vertex;
        continue;
      }
      EXPECT_GE(value, minimum - 1.0e-12) << "dry vertex " << vertex;
      EXPECT_LE(value, maximum + 1.0e-12) << "dry vertex " << vertex;
    }
  }

  RecordProperty("d38_archived_extension_norm", "135.759");
  RecordProperty("d38_archived_physical_velocity_norm", "0.0403971");
  RecordProperty("reduced_unguarded_amplification",
                 std::to_string(unguarded_amplification));
  RecordProperty("same_state_refresh_linf_change",
                 std::to_string(same_state_linf_change));
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     VelocityExtensionOrientationMakesEitherRetainedSideNegative)
{
  const std::array<double, 3> level_set{{-0.25, 0.5, 1.25}};
  const auto negative = orientedLevelSetForVelocityExtension(
      level_set, 0.5, LevelSetActiveSide::Negative);
  const auto positive = orientedLevelSetForVelocityExtension(
      level_set, 0.5, LevelSetActiveSide::Positive);
  EXPECT_EQ(negative, (std::vector<double>{-0.75, 0.0, 0.75}));
  EXPECT_EQ(positive, (std::vector<double>{0.75, -0.0, -0.75}));

  const std::array<double, 1> nonfinite{{
      std::numeric_limits<double>::quiet_NaN()}};
  EXPECT_THROW(
      (void)orientedLevelSetForVelocityExtension(
          nonfinite, 0.0, LevelSetActiveSide::Negative),
      std::invalid_argument);
}

// The walls of the extension are the strong velocity Dirichlet conditions of
// the fluid: homogeneous ones, and those with a prescribed velocity (nonzero,
// time-dependent or from a file), whose value the extension takes from the
// source velocity.  Natural and weak conditions are not walls.
TEST(ApplicationDriverLevelSetWorkflows,
     WetExtensionRequestInfersStrongDirichletWalls)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Velocity_source>prescribed_data</Velocity_source>
    <Velocity_field_name>LevelSetAdvectionVelocity</Velocity_field_name>
    <Source_velocity_field_name>Velocity</Source_velocity_field_name>
    <Advection_velocity_extension_method>pde_harmonic</Advection_velocity_extension_method>
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="wall">
      <Type>Dir</Type>
      <Value>0.0</Value>
    </Add_BC>
    <Add_BC name="normal_wall">
      <Type>Dir</Type>
      <Value>0.0</Value>
      <Effective_direction>0 1</Effective_direction>
    </Add_BC>
    <Add_BC name="moving_lid">
      <Type>Dir</Type>
      <Value>1.0</Value>
    </Add_BC>
    <Add_BC name="pulsing_wall">
      <Type>Dir</Type>
      <Time_dependence>Unsteady</Time_dependence>
      <Temporal_values_file_path>wall.flw</Temporal_values_file_path>
      <Effective_direction>1 0</Effective_direction>
    </Add_BC>
    <Add_BC name="weak_wall">
      <Type>Dir</Type>
      <Value>0.0</Value>
      <Weakly_applied>true</Weakly_applied>
    </Add_BC>
    <Add_BC name="outlet">
      <Type>Neu</Type>
      <Value>0.0</Value>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  const auto requests = levelSetAdvectionVelocityRequests(*params);
  ASSERT_EQ(requests.size(), 1u);
  EXPECT_EQ(requests.front().extension_method, "pde_harmonic");
  EXPECT_EQ(requests.front().wall_face_names,
            (std::vector<std::string>{"wall", "normal_wall", "moving_lid",
                                      "pulsing_wall"}));
  const auto& walls = requests.front().wall_constraints;
  ASSERT_EQ(walls.size(), 4u);
  EXPECT_EQ(walls[0].face_name, "wall");
  EXPECT_TRUE(walls[0].effective_direction.empty());
  EXPECT_FALSE(walls[0].prescribed_velocity);
  EXPECT_EQ(walls[1].face_name, "normal_wall");
  EXPECT_EQ(walls[1].effective_direction, (std::vector<int>{0, 1}));
  EXPECT_FALSE(walls[1].prescribed_velocity);
  EXPECT_EQ(walls[2].face_name, "moving_lid");
  EXPECT_TRUE(walls[2].prescribed_velocity);
  EXPECT_EQ(walls[3].face_name, "pulsing_wall");
  EXPECT_EQ(walls[3].effective_direction, (std::vector<int>{1, 0}));
  EXPECT_TRUE(walls[3].prescribed_velocity);

  // A listed wall face must name a strong velocity Dirichlet condition.
  auto weak = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Velocity_source>prescribed_data</Velocity_source>
    <Velocity_field_name>LevelSetAdvectionVelocity</Velocity_field_name>
    <Advection_velocity_extension_method>pde_harmonic</Advection_velocity_extension_method>
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="moving_lid">
      <Type>Dir</Type>
      <Value>1.0</Value>
    </Add_BC>
    <Add_BC name="weak_wall">
      <Type>Dir</Type>
      <Value>0.0</Value>
      <Weakly_applied>true</Weakly_applied>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  // The wall-face list is a C++ option of the equation keys (decision 18A).
  auto weak_keys = level_set_configuration::resolveLevelSetEquationKeys(
      level_set_configuration::levelSetEquationInput(
          *weak->equation_parameters.front()));
  weak_keys.value.wet_extension_wall_faces = "moving_lid;weak_wall";
  try {
    (void)levelSetAdvectionVelocityRequest(
        *weak, activeCutVolumeRequests(*weak), weak_keys);
    ADD_FAILURE() << "weakly applied wall face accepted";
  } catch (const std::runtime_error& error) {
    EXPECT_EQ(std::string(error.what()),
              "[svMultiPhysics::Application] Wet-extension wall face "
              "'weak_wall' is weakly applied, not a strong constraint.");
  }
}

TEST(ApplicationDriverLevelSetWorkflows,
     PdeExtensionIsSelectedOnlyByAnExplicitMethodValue)
{
  const auto xml = [](const std::string& method, const std::string& extra) {
    return R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Velocity_source>prescribed_data</Velocity_source>
    <Velocity_field_name>LevelSetAdvectionVelocity</Velocity_field_name>
    <Advection_velocity_extension_method>)xml" +
           method + "</Advection_velocity_extension_method>" + extra + R"xml(
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="wall_left">
      <Type>Dir</Type>
      <Value>0.0</Value>
      <Effective_direction>1 0</Effective_direction>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml";
  };

  for (const std::string method : {"pde_harmonic", "pde_normal"}) {
    auto params = parseWorkflowParametersXml(xml(method, "").c_str());
    const auto requests = levelSetAdvectionVelocityRequests(*params);
    ASSERT_EQ(requests.size(), 1u);
    EXPECT_EQ(requests.front().extension_method, method);
    EXPECT_EQ(requests.front().source_velocity_field_name, "Velocity");
    ASSERT_EQ(requests.front().wall_constraints.size(), 1u);
    EXPECT_EQ(requests.front().wall_constraints[0].effective_direction,
              (std::vector<int>{1, 0}));
  }

  // The algebraic wet extension was retired (decisions D47 and D55): its
  // methods fail as values of the schema, with or without a source field.
  const auto expect_retired = [&](const std::string& method,
                                  const std::string& extra) {
    SCOPED_TRACE(method + extra);
    auto retired = parseWorkflowParametersXml(xml(method, extra).c_str());
    try {
      (void)levelSetAdvectionVelocityRequests(*retired);
      ADD_FAILURE() << "retired wet-extension setting accepted";
    } catch (const std::runtime_error& error) {
      EXPECT_EQ(std::string(error.what()),
                "[Level-set equation] Advection_velocity_extension_method: "
                "expected one of pde_harmonic | pde_normal, got '" +
                    method + "'");
    }
  };
  for (const std::string method :
       {"wall_compatible_normal", "nearest_interface_point",
        "nearest_active_vertex"}) {
    expect_retired(
        method,
        "<Source_velocity_field_name>Velocity</Source_velocity_field_name>");
    expect_retired(method, "");
  }

  // An unknown method name fails and lists the supported methods.
  auto unknown = parseWorkflowParametersXml(
      xml("harmonic",
          "<Source_velocity_field_name>Velocity</Source_velocity_field_name>")
          .c_str());
  try {
    (void)levelSetAdvectionVelocityRequests(*unknown);
    ADD_FAILURE() << "unknown extension method accepted";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("pde_harmonic"),
              std::string::npos);
  }

  // A source field without a method selects no extension.  A fluid
  // equation owns the velocity it names, which needs a method; in a
  // level-set-only deck the prescribed velocity is advected directly.
  const auto source_only = [](const std::string& fluid) {
    return parseWorkflowParametersXml((R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Velocity_source>prescribed_data</Velocity_source>
    <Velocity_field_name>LevelSetAdvectionVelocity</Velocity_field_name>
    <Source_velocity_field_name>Velocity</Source_velocity_field_name>
  </Add_equation>)xml" + fluid + R"xml(
</svMultiPhysicsFile>
)xml").c_str());
  };
  try {
    (void)levelSetAdvectionVelocityRequests(*source_only(R"xml(
  <Add_equation type="fluid">
  </Add_equation>)xml"));
    ADD_FAILURE() << "source field without a method accepted";
  } catch (const std::runtime_error& error) {
    EXPECT_EQ(std::string(error.what()),
              "[Level-set equation] Source_velocity_field_name: requires "
              "Advection_velocity_extension_method");
  }
  EXPECT_TRUE(levelSetAdvectionVelocityRequests(*source_only("")).empty());

  // Without a method value, no PDE request is created silently.
  auto none = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Velocity_source>prescribed_data</Velocity_source>
    <Velocity_field_name>LevelSetAdvectionVelocity</Velocity_field_name>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  EXPECT_TRUE(levelSetAdvectionVelocityRequests(*none).empty());
}

// A listed wall with a nonzero strong Dirichlet value is a wall with a
// prescribed velocity (decision 6A), which the extension takes from the source
// velocity, not a refusal.
TEST(ApplicationDriverLevelSetWorkflows,
     WetExtensionExplicitWallTakesNonzeroDirichletDataAsPrescribed)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Velocity_source>prescribed_data</Velocity_source>
    <Velocity_field_name>LevelSetAdvectionVelocity</Velocity_field_name>
    <Source_velocity_field_name>Velocity</Source_velocity_field_name>
    <Advection_velocity_extension_method>pde_harmonic</Advection_velocity_extension_method>
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="moving_lid">
      <Type>Dir</Type>
      <Value>1.0</Value>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  // The wall-face list is a C++ option of the equation keys (decision 18A).
  auto resolved = level_set_configuration::resolveLevelSetEquationKeys(
      level_set_configuration::levelSetEquationInput(
          *params->equation_parameters.front()));
  resolved.value.wet_extension_wall_faces = "moving_lid";

  const auto request = levelSetAdvectionVelocityRequest(
      *params, activeCutVolumeRequests(*params), resolved);
  ASSERT_TRUE(request.has_value());
  const auto& walls = request->wall_constraints;
  ASSERT_EQ(walls.size(), 1u);
  EXPECT_EQ(walls[0].face_name, "moving_lid");
  EXPECT_TRUE(walls[0].prescribed_velocity);
}

TEST(ApplicationDriverLevelSetWorkflows,
     WetExtensionWallMasksComeOnlyFromOwningFluidEquation)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Velocity_source>prescribed_data</Velocity_source>
    <Velocity_field_name>LevelSetAdvectionVelocity</Velocity_field_name>
    <Source_velocity_field_name>Velocity</Source_velocity_field_name>
    <Advection_velocity_extension_method>pde_harmonic</Advection_velocity_extension_method>
  </Add_equation>
  <Add_equation type="heatS">
    <Add_BC name="wall">
      <Type>Dir</Type>
      <Value>0.0</Value>
      <Effective_direction>1 0</Effective_direction>
    </Add_BC>
    <Add_BC name="scalar_only">
      <Type>Dir</Type>
      <Value>0.0</Value>
    </Add_BC>
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="wall">
      <Type>Dir</Type>
      <Value>0.0</Value>
      <Effective_direction>0 1</Effective_direction>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  const auto requests = levelSetAdvectionVelocityRequests(*params);
  ASSERT_EQ(requests.size(), 1u);
  EXPECT_EQ(requests.front().wall_face_names,
            (std::vector<std::string>{"wall"}));
  ASSERT_EQ(requests.front().wall_constraints.size(), 1u);
  EXPECT_EQ(requests.front().wall_constraints.front().effective_direction,
            (std::vector<int>{0, 1}));
}

TEST(ApplicationDriverLevelSetWorkflows,
     WetExtensionWallDiscoveryFailsWithoutOwningFluidEquation)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Velocity_source>prescribed_data</Velocity_source>
    <Velocity_field_name>LevelSetAdvectionVelocity</Velocity_field_name>
    <Source_velocity_field_name>Velocity</Source_velocity_field_name>
    <Advection_velocity_extension_method>pde_harmonic</Advection_velocity_extension_method>
  </Add_equation>
  <Add_equation type="heatS">
    <Add_BC name="wall">
      <Type>Dir</Type>
      <Value>0.0</Value>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  EXPECT_THROW(
      {
        try {
          (void)levelSetAdvectionVelocityRequests(*params);
        } catch (const std::runtime_error& error) {
          EXPECT_NE(std::string(error.what()).find("exactly one fluid"),
                    std::string::npos);
          throw;
        }
      },
      std::runtime_error);
}

application::core::InterfaceChannelValues
makeMaintenanceFunctionalValue(
    double total_potential,
    std::uint64_t snapshot_revision,
    std::uint64_t mesh_topology_revision = 19u,
    std::uint64_t cut_topology_revision = 23u,
    int interface_marker = 407)
{
  application::core::InterfaceChannelValues built{.interface_marker = interface_marker, .snapshot_revision = snapshot_revision, .mesh_topology_revision = mesh_topology_revision, .cut_topology_revision = cut_topology_revision, .values = MaintenanceRow(MaintenanceChannel::count)};
  built.values[MaintenanceChannel::active_measure] = 1.25;
  built.values[MaintenanceChannel::liquid_gas_area] = 2.5;
  built.values[MaintenanceChannel::wetted_wall_area] = 0.75;
  built.values[MaintenanceChannel::contact_measure] = 0.5;
  built.values[MaintenanceChannel::surface_energy] = 3.0;
  built.values[MaintenanceChannel::young_wall_energy] = -0.25;
  built.values[MaintenanceChannel::volume_constraint_potential] = total_potential - 2.75;
  built.values[MaintenanceChannel::total_potential] = total_potential;
  return built;
}

application::core::InterfaceChannelValues
makeModeledMaintenanceFunctionalValue(
    double total_potential,
    std::uint64_t snapshot_revision,
    double kinetic_energy,
    double gravitational_energy,
    double gravitational_potential_power)
{
  auto value = makeMaintenanceFunctionalValue(
      total_potential, snapshot_revision);
  value.values[MaintenanceChannel::kinetic_energy] = kinetic_energy;
  value.values[MaintenanceChannel::gravitational_energy] = gravitational_energy;
  value.values[MaintenanceChannel::gravitational_potential_power] =
      gravitational_potential_power;
  value.values[MaintenanceChannel::modeled_stored_energy] =
      kinetic_energy + gravitational_energy +
      value.values[MaintenanceChannel::surface_energy].value() + value.values[MaintenanceChannel::young_wall_energy].value();
  return value;
}

application::core::MaintenanceLedgerTransaction
makeMaintenanceWorkTransaction(std::uint64_t transaction_id)
{
  return application::core::MaintenanceLedgerTransaction{
      .transaction_id = transaction_id,
      .step = 8u,
      .attempt = 2u,
      .time = 0.4,
      .dt = 0.05,
      .declared_stage =
          application::core::LevelSetMaintenanceScheduleStage::
              AcceptedEndpointPostStep,
      .extension_map_revision = 313u,
  };
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceWorkLedgerPublishesReinitializationOnlyAtCommit)
{
  application::core::MaintenanceSubstageLedger ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  ledger.beginTransaction(makeMaintenanceWorkTransaction(101u));
  ledger.stageRow(
      application::core::MaintenanceSubstage::
          Reinitialization,
      1001u,
      1002u,
      {makeMaintenanceFunctionalValue(2.0, 501u)},
      {makeMaintenanceFunctionalValue(2.125, 502u)});

  ASSERT_EQ(ledger.trialRows().size(), 1u);
  EXPECT_TRUE(ledger.acceptedRows().empty());
  EXPECT_EQ(
      ledger.trialRows().front().status,
      application::core::EnergyBalanceAttemptStatus::Trial);
  EXPECT_DOUBLE_EQ(
      ledger.trialRows().front().accepted_numerical_work, 0.0);

  ledger.commitTransaction();
  ASSERT_EQ(ledger.acceptedRows().size(), 1u);
  const auto& row = ledger.acceptedRows().front();
  EXPECT_EQ(
      row.status,
      application::core::EnergyBalanceAttemptStatus::Accepted);
  EXPECT_EQ(
      row.substage,
      application::core::MaintenanceSubstage::
          Reinitialization);
  EXPECT_EQ(row.step, 8u);
  EXPECT_EQ(row.attempt, 2u);
  EXPECT_DOUBLE_EQ(row.time, 0.4);
  EXPECT_DOUBLE_EQ(row.dt, 0.05);
  ASSERT_TRUE(row.extension_map_revision_before.has_value());
  ASSERT_TRUE(row.extension_map_revision_after.has_value());
  EXPECT_EQ(*row.extension_map_revision_before, 313u);
  EXPECT_EQ(*row.extension_map_revision_after, 313u);
  EXPECT_DOUBLE_EQ(row.numerical_work, 0.125);
  EXPECT_DOUBLE_EQ(row.accepted_numerical_work, 0.125);
  ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);
  EXPECT_EQ(
      ledger.acceptedAttempts().front().status,
      application::core::EnergyBalanceAttemptStatus::Accepted);
  EXPECT_EQ(ledger.acceptedAttempts().front().row_count, 1u);
  EXPECT_DOUBLE_EQ(
      ledger.acceptedAttempts().front().accepted_numerical_work,
      0.125);
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceWorkLedgerKeepsReinitializationAndCorrectionAdditive)
{
  application::core::MaintenanceSubstageLedger ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  ledger.beginTransaction(makeMaintenanceWorkTransaction(102u));
  ledger.stageRow(
      application::core::MaintenanceSubstage::
          Reinitialization,
      2001u,
      2002u,
      {makeMaintenanceFunctionalValue(3.0, 601u)},
      {makeMaintenanceFunctionalValue(3.25, 602u)});
  ledger.stageRow(
      application::core::MaintenanceSubstage::
          GlobalCorrection,
      2002u,
      2003u,
      {makeMaintenanceFunctionalValue(3.25, 602u)},
      {makeMaintenanceFunctionalValue(3.10, 603u)});
  ledger.commitTransaction();

  ASSERT_EQ(ledger.acceptedRows().size(), 2u);
  EXPECT_EQ(
      ledger.acceptedRows()[0].substage,
      application::core::MaintenanceSubstage::
          Reinitialization);
  EXPECT_EQ(
      ledger.acceptedRows()[1].substage,
      application::core::MaintenanceSubstage::
          GlobalCorrection);
  EXPECT_EQ(
      ledger.acceptedRows()[0].algebraic_state_revision_after,
      ledger.acceptedRows()[1].algebraic_state_revision_before);
  EXPECT_EQ(
      ledger.acceptedRows()[0].after,
      ledger.acceptedRows()[1].before);
  const auto accepted_sum =
      ledger.acceptedRows()[0].accepted_numerical_work +
      ledger.acceptedRows()[1].accepted_numerical_work;
  EXPECT_NEAR(accepted_sum, 0.10, 1.0e-15);
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceWorkLedgerSeparatesModeledStoredEnergyFromConstraintPotential)
{
  application::core::MaintenanceSubstageLedger ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  ledger.beginTransaction(makeMaintenanceWorkTransaction(109u));
  ledger.stageRow(
      application::core::MaintenanceSubstage::
          Reinitialization,
      2501u,
      2502u,
      {makeModeledMaintenanceFunctionalValue(
          /*total_potential=*/4.0,
          /*snapshot_revision=*/651u,
          /*kinetic_energy=*/1.0,
          /*gravitational_energy=*/2.0,
          /*gravitational_potential_power=*/-0.5)},
      {makeModeledMaintenanceFunctionalValue(
          /*total_potential=*/4.0,
          /*snapshot_revision=*/652u,
          /*kinetic_energy=*/1.5,
          /*gravitational_energy=*/1.8,
          /*gravitational_potential_power=*/-0.4)});

  ASSERT_EQ(ledger.trialRows().size(), 1u);
  EXPECT_DOUBLE_EQ(ledger.trialRows().front().numerical_work, 0.0);
  ASSERT_TRUE(
      ledger.trialRows()
          .front()
          .modeled_energy_numerical_work.has_value());
  EXPECT_NEAR(
      *ledger.trialRows()
           .front()
           .modeled_energy_numerical_work,
      0.3,
      1.0e-15);
  ledger.commitTransaction();

  ASSERT_EQ(ledger.acceptedRows().size(), 1u);
  ASSERT_TRUE(
      ledger.acceptedRows()
          .front()
          .accepted_modeled_energy_numerical_work.has_value());
  EXPECT_NEAR(
      *ledger.acceptedRows()
           .front()
           .accepted_modeled_energy_numerical_work,
      0.3,
      1.0e-15);
  ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);
  ASSERT_TRUE(
      ledger.acceptedAttempts()
          .front()
          .accepted_modeled_energy_numerical_work.has_value());
  EXPECT_NEAR(
      *ledger.acceptedAttempts()
           .front()
           .accepted_modeled_energy_numerical_work,
      0.3,
      1.0e-15);
  const auto& reinitialization_breakdown =
      ledger.acceptedAttempts()
          .front()
          .modeled_energy_breakdown;
  EXPECT_EQ(
      reinitialization_breakdown.reinitialization.row_count, 1u);
  ASSERT_TRUE(
      reinitialization_breakdown.reinitialization
          .modeled_energy_change.has_value());
  ASSERT_TRUE(
      reinitialization_breakdown.reinitialization
          .accepted_modeled_energy_change.has_value());
  EXPECT_NEAR(
      *reinitialization_breakdown.reinitialization
           .modeled_energy_change,
      0.3,
      1.0e-15);
  EXPECT_NEAR(
      *reinitialization_breakdown.reinitialization
           .accepted_modeled_energy_change,
      0.3,
      1.0e-15);
  EXPECT_EQ(
      reinitialization_breakdown.numerical_maintenance_total
          .row_count,
      1u);
  ASSERT_TRUE(
      reinitialization_breakdown.numerical_maintenance_total
          .accepted_modeled_energy_change.has_value());
  EXPECT_NEAR(
      *reinitialization_breakdown.numerical_maintenance_total
           .accepted_modeled_energy_change,
      0.3,
      1.0e-15);
  EXPECT_EQ(reinitialization_breakdown.transport.row_count, 0u);
  EXPECT_FALSE(
      reinitialization_breakdown.transport
          .modeled_energy_change.has_value());

  application::core::MaintenanceSubstageLedger staged_ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  auto staged_transaction = makeMaintenanceWorkTransaction(112u);
  staged_transaction.declared_stage =
      application::core::LevelSetMaintenanceScheduleStage::
          ProspectiveAcceptedEndpoint;
  staged_ledger.beginTransaction(staged_transaction);
  const auto before_transport =
      makeModeledMaintenanceFunctionalValue(
          /*total_potential=*/4.0,
          /*snapshot_revision=*/661u,
          /*kinetic_energy=*/1.0,
          /*gravitational_energy=*/2.0,
          /*gravitational_potential_power=*/-0.5);
  const auto after_transport =
      makeModeledMaintenanceFunctionalValue(
          /*total_potential=*/4.0,
          /*snapshot_revision=*/662u,
          /*kinetic_energy=*/1.4,
          /*gravitational_energy=*/1.8,
          /*gravitational_potential_power=*/-0.4);
  const auto after_limiting =
      makeModeledMaintenanceFunctionalValue(
          /*total_potential=*/4.0,
          /*snapshot_revision=*/663u,
          /*kinetic_energy=*/1.2,
          /*gravitational_energy=*/1.7,
          /*gravitational_potential_power=*/-0.35);
  staged_ledger.stageRow(
      application::core::MaintenanceSubstage::Transport,
      2551u,
      2552u,
      {before_transport},
      {after_transport});
  staged_ledger.stageRow(
      application::core::MaintenanceSubstage::Limiting,
      2552u,
      2553u,
      {after_transport},
      {after_limiting});
  staged_ledger.commitTransaction();

  ASSERT_EQ(staged_ledger.acceptedAttempts().size(), 1u);
  const auto& staged_attempt =
      staged_ledger.acceptedAttempts().front();
  ASSERT_TRUE(
      staged_attempt.modeled_energy_numerical_work.has_value());
  EXPECT_NEAR(
      *staged_attempt.modeled_energy_numerical_work,
      -0.1,
      1.0e-15);
  const auto& staged_breakdown =
      staged_attempt.modeled_energy_breakdown;
  EXPECT_EQ(staged_breakdown.transport.row_count, 1u);
  ASSERT_TRUE(
      staged_breakdown.transport.modeled_energy_change.has_value());
  EXPECT_NEAR(
      *staged_breakdown.transport.modeled_energy_change,
      0.2,
      1.0e-15);
  EXPECT_EQ(staged_breakdown.limiting.row_count, 1u);
  ASSERT_TRUE(
      staged_breakdown.limiting
          .accepted_modeled_energy_change.has_value());
  EXPECT_NEAR(
      *staged_breakdown.limiting
           .accepted_modeled_energy_change,
      -0.3,
      1.0e-15);
  EXPECT_EQ(
      staged_breakdown.numerical_maintenance_total.row_count,
      1u);
  ASSERT_TRUE(
      staged_breakdown.numerical_maintenance_total
          .accepted_modeled_energy_change.has_value());
  EXPECT_NEAR(
      *staged_breakdown.numerical_maintenance_total
           .accepted_modeled_energy_change,
      -0.3,
      1.0e-15);

  const auto after_global_correction =
      makeModeledMaintenanceFunctionalValue(
          /*total_potential=*/4.0,
          /*snapshot_revision=*/664u,
          /*kinetic_energy=*/1.25,
          /*gravitational_energy=*/1.75,
          /*gravitational_potential_power=*/-0.3);
  staged_ledger.beginTransaction(
      makeMaintenanceWorkTransaction(113u));
  staged_ledger.stageRow(
      application::core::MaintenanceSubstage::
          GlobalCorrection,
      2553u,
      2554u,
      {after_limiting},
      {after_global_correction});
  staged_ledger.commitTransaction();

  const auto step_account =
      svmp::FE::level_set::accumulateMaintenanceStepAccount(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(),
              staged_ledger.acceptedAttempts(),
              staged_ledger.acceptedRows());
  ASSERT_TRUE(step_account.has_value());
  EXPECT_EQ(step_account->step, 8u);
  EXPECT_EQ(step_account->attempt, 2u);
  EXPECT_DOUBLE_EQ(step_account->time, 0.4);
  EXPECT_DOUBLE_EQ(step_account->dt, 0.05);
  EXPECT_EQ(step_account->transaction_count, 2u);
  EXPECT_EQ(step_account->row_count, 3u);
  ASSERT_TRUE(step_account->maintenance_start.has_value());
  ASSERT_TRUE(step_account->post_transport.has_value());
  ASSERT_TRUE(step_account->maintenance_end.has_value());
  EXPECT_EQ(
      step_account->maintenance_start
          ->algebraic_state_revision,
      2551u);
  EXPECT_EQ(
      step_account->post_transport
          ->algebraic_state_revision,
      2552u);
  EXPECT_EQ(
      step_account->maintenance_end
          ->algebraic_state_revision,
      2554u);
  ASSERT_TRUE(
      step_account->maintenance_start->values[MaintenanceEndpointChannel::modeled_stored_energy]
          .has_value());
  ASSERT_TRUE(
      step_account->post_transport->values[MaintenanceEndpointChannel::modeled_stored_energy]
          .has_value());
  ASSERT_TRUE(
      step_account->post_transport
          ->values[MaintenanceEndpointChannel::gravitational_potential_power].has_value());
  EXPECT_DOUBLE_EQ(
      *step_account->post_transport
           ->values[MaintenanceEndpointChannel::gravitational_potential_power],
      -0.4);
  EXPECT_FALSE(
      step_account->post_transport
          ->values[MaintenanceEndpointChannel::surface_wall_potential_power].has_value());
  ASSERT_TRUE(
      step_account->maintenance_end->values[MaintenanceEndpointChannel::modeled_stored_energy]
          .has_value());
  EXPECT_NEAR(
      *step_account->post_transport->values[MaintenanceEndpointChannel::modeled_stored_energy] -
          *step_account->maintenance_start
               ->values[MaintenanceEndpointChannel::modeled_stored_energy],
      0.2,
      1.0e-15);
  EXPECT_NEAR(
      *step_account->maintenance_end->values[MaintenanceEndpointChannel::modeled_stored_energy] -
          *step_account->post_transport->values[MaintenanceEndpointChannel::modeled_stored_energy],
      -0.2,
      1.0e-15);
  ASSERT_TRUE(
      step_account->physical_transport_endpoint_residual
          .has_value());
  ASSERT_TRUE(
      step_account->numerical_maintenance_endpoint_residual
          .has_value());
  EXPECT_NEAR(
      *step_account->physical_transport_endpoint_residual,
      0.0,
      1.0e-15);
  EXPECT_NEAR(
      *step_account->numerical_maintenance_endpoint_residual,
      0.0,
      1.0e-15);
  const std::array<std::pair<std::string, std::optional<svmp::FE::Real>>, 2> preceding{{
      {"preceding_gravitational_energy", 1.9}, {"preceding_surface_wall_energy", 2.5}}};
  const auto physical_channels =
      application::core::maintenanceStepEndpointChannels(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(), *step_account, preceding);
  ASSERT_TRUE(
      physical_channels.real("surface_wall_energy_change").has_value());
  EXPECT_NEAR(
      *physical_channels.real("surface_wall_energy_change"),
      0.25,
      1.0e-15);
  EXPECT_FALSE(
      physical_channels.real("surface_transport_coupling_work")
          .has_value());
  ASSERT_TRUE(
      physical_channels.real("gravitational_energy_change").has_value());
  ASSERT_TRUE(
      physical_channels.real("gravitational_transport_coupling_work")
          .has_value());
  EXPECT_NEAR(
      *physical_channels.real("gravitational_energy_change"),
      -0.1,
      1.0e-15);
  EXPECT_NEAR(
      *physical_channels.real("gravitational_transport_coupling_work"),
      -0.08,
      1.0e-15);
  EXPECT_FALSE(
      physical_channels.real("bulk_viscous_dissipation_rate")
          .has_value());
  EXPECT_FALSE(
      physical_channels.real("external_pressure_work").has_value());
  ASSERT_TRUE(
      step_account->modeled_energy_breakdown.transport
          .accepted_modeled_energy_change.has_value());
  EXPECT_NEAR(
      *step_account->modeled_energy_breakdown.transport
           .accepted_modeled_energy_change,
      0.2,
      1.0e-15);
  ASSERT_TRUE(
      step_account->modeled_energy_breakdown.global_correction
          .accepted_modeled_energy_change.has_value());
  EXPECT_NEAR(
      *step_account->modeled_energy_breakdown.global_correction
           .accepted_modeled_energy_change,
      0.1,
      1.0e-15);
  ASSERT_TRUE(
      step_account->modeled_energy_breakdown
          .numerical_maintenance_total
          .accepted_modeled_energy_change.has_value());
  EXPECT_NEAR(
      *step_account->modeled_energy_breakdown
           .numerical_maintenance_total
           .accepted_modeled_energy_change,
      -0.2,
      1.0e-15);

  const std::vector<
      application::core::MaintenanceLedgerAttempt>
      no_attempts;
  const std::vector<
      application::core::MaintenanceSubstageRow>
      no_rows;
  EXPECT_FALSE(
      svmp::FE::level_set::accumulateMaintenanceStepAccount(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(),
              no_attempts, no_rows)
              .has_value());
  auto malformed_attempts = staged_ledger.acceptedAttempts();
  malformed_attempts.back().status =
      application::core::EnergyBalanceAttemptStatus::Rejected;
  EXPECT_THROW(
      svmp::FE::level_set::accumulateMaintenanceStepAccount(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(),
              malformed_attempts, staged_ledger.acceptedRows()),
      std::invalid_argument);
  auto discontinuous_rows = staged_ledger.acceptedRows();
  discontinuous_rows.back().algebraic_state_revision_before =
      9999u;
  EXPECT_THROW(
      svmp::FE::level_set::accumulateMaintenanceStepAccount(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(),
              staged_ledger.acceptedAttempts(),
              discontinuous_rows),
      std::invalid_argument);
  auto empty_functional_rows = staged_ledger.acceptedRows();
  empty_functional_rows.front().before.clear();
  empty_functional_rows.front().after.clear();
  EXPECT_THROW(
      svmp::FE::level_set::accumulateMaintenanceStepAccount(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(),
              staged_ledger.acceptedAttempts(),
              empty_functional_rows),
      std::invalid_argument);
  auto nontelescoping_rows = staged_ledger.acceptedRows();
  ASSERT_TRUE(
      nontelescoping_rows.back()
          .after.front()
          .values[MaintenanceChannel::kinetic_energy].has_value());
  ASSERT_TRUE(
      nontelescoping_rows.back()
          .after.front()
          .values[MaintenanceChannel::modeled_stored_energy].has_value());
  *nontelescoping_rows.back()
       .after.front()
       .values[MaintenanceChannel::kinetic_energy] += 0.25;
  *nontelescoping_rows.back()
       .after.front()
       .values[MaintenanceChannel::modeled_stored_energy] += 0.25;
  EXPECT_THROW(
      svmp::FE::level_set::accumulateMaintenanceStepAccount(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(),
              staged_ledger.acceptedAttempts(),
              nontelescoping_rows),
      std::invalid_argument);
}

TEST(ApplicationDriverLevelSetWorkflows,
     ResidualWorkChannelsUseSignedOperatorStagePairingsAndFailClosed)
{
  using Applicability =
      svmp::FE::systems::EnergyChannelApplicability;
  std::vector<svmp::FE::systems::ResidualWorkPairing>
      pairings{
          {.declaration =
               {.channel = "pressure_continuity",
                .source = {.applicability = Applicability::Produced,
                           .owner = "flow.pressure_continuity"},
                .operator_tag = "pressure_operator"},
           .residual_state_pairing = -3.0},
          {.declaration =
               {.channel = "convection",
                .source = {.applicability = Applicability::Produced,
                           .owner = "flow.convection"},
                .operator_tag = "convection_operator"},
           .residual_state_pairing = 2.0},
          {.declaration =
               {.channel = "vms_pspg",
                .source = {.applicability = Applicability::Produced,
                           .owner = "flow.vms_pspg"},
                .operator_tag = "stabilization_operator"},
           .residual_state_pairing = 4.0},
          {.declaration =
               {.channel = "nonconservative_body_force",
                .source = {.applicability = Applicability::NotApplicable,
                           .owner = "flow.nonconservative_body_force"},
                .operator_tag = {}},
           .residual_state_pairing = 0.0},
          {.declaration =
               {.channel = "weak_boundary",
                .source = {.applicability = Applicability::Produced,
                           .owner = "flow.weak_boundary"},
                .operator_tag = "weak_boundary_operator"},
           .residual_state_pairing = 1.0},
          {.declaration =
               {.channel = "cut_stabilization",
                .source = {.applicability = Applicability::NotApplicable,
                           .owner = "flow.cut_stabilization"},
                .operator_tag = {}},
           .residual_state_pairing = 0.0},
          {.declaration =
               {.channel = "ghost_penalty",
                .source = {.applicability = Applicability::Produced,
                           .owner = "flow.ghost_penalty"},
                .operator_tag = "ghost_penalty_operator"},
           .residual_state_pairing = -2.0},
      };
  // The step works of the residual-work record's channels, in its order
  // (the row the energy participant stages).
  const auto& record =
      svmp::Physics::formulations::navier_stokes::post::freeSurfaceResidualWorkRecord();
  std::vector<std::string> names;
  for (const auto& channel : record.channels) {
    names.push_back(channel.name);
  }
  const auto evaluate = [&](const auto& rows, double dt) {
    return svmp::FE::systems::evaluateResidualStepWork(rows, names, dt, record.subject);
  };
  using Channel =
      svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceResidualWorkChannel;
  const auto at = [](Channel channel) { return static_cast<std::size_t>(channel); };
  const auto channels = evaluate(pairings, 0.25);
  ASSERT_EQ(channels.size(), 7u);
  EXPECT_DOUBLE_EQ(channels[at(Channel::Convection)], -0.5);
  EXPECT_DOUBLE_EQ(channels[at(Channel::PressureContinuity)], 0.75);
  EXPECT_DOUBLE_EQ(channels[at(Channel::NonconservativeBodyForce)], 0.0);
  EXPECT_DOUBLE_EQ(channels[at(Channel::WeakBoundary)], -0.25);
  EXPECT_DOUBLE_EQ(channels[at(Channel::VmsPspg)], -1.0);
  EXPECT_DOUBLE_EQ(channels[at(Channel::CutStabilization)], 0.0);
  EXPECT_DOUBLE_EQ(channels[at(Channel::GhostPenalty)], 0.5);

  auto malformed = pairings;
  malformed[3].residual_state_pairing = 1.0;
  EXPECT_THROW(evaluate(malformed, 0.25), std::invalid_argument);
  malformed = pairings;
  malformed.back().declaration.source.owner.clear();
  EXPECT_THROW(evaluate(malformed, 0.25), std::invalid_argument);
  malformed = pairings;
  malformed.back().declaration.channel = "convection";
  EXPECT_THROW(evaluate(malformed, 0.25), std::invalid_argument);
  malformed = pairings;
  malformed.front().residual_state_pairing =
      std::numeric_limits<double>::infinity();
  EXPECT_THROW(evaluate(malformed, 0.25), std::invalid_argument);
  EXPECT_THROW(evaluate(pairings, 0.0), std::invalid_argument);
}

using CompleteEnergyChannel =
    svmp::Physics::formulations::navier_stokes::post::FreeSurfaceEnergyEndpointRecordChannel;
using CompleteKineticWorkChannel =
    svmp::Physics::formulations::navier_stokes::post::FreeSurfaceKineticWorkRecordChannel;

/// One accepted group's balance endpoint with the rows of its energy-endpoint
/// and kinetic-work records, as FE::level_set::acceptedGroupBalanceEndpoint
/// gives them.
struct CompleteEnergyEndpoint : svmp::FE::systems::EnergyBalanceEndpoint {
  std::vector<std::optional<double>> energy =
      std::vector<std::optional<double>>(CompleteEnergyChannel::count);
  std::vector<std::optional<double>> kinetic_work =
      std::vector<std::optional<double>>(CompleteKineticWorkChannel::count);
};

CompleteEnergyEndpoint
makeCompleteEnergyEndpoint(bool endpoint)
{
  const std::uint64_t state_revision = endpoint ? 502u : 501u;
  CompleteEnergyEndpoint group;
  group.energy[CompleteEnergyChannel::kinetic_energy] = endpoint ? 2.5 : 2.0;
  group.energy[CompleteEnergyChannel::gravitational_energy] = endpoint ? 3.4 : 3.0;
  group.energy[CompleteEnergyChannel::gravitational_potential_power] = 1.2;
  group.energy[CompleteEnergyChannel::liquid_gas_surface_energy] = endpoint ? 4.6 : 4.0;
  group.energy[CompleteEnergyChannel::solid_liquid_wall_energy] = endpoint ? 0.6 : 0.5;
  group.energy[CompleteEnergyChannel::surface_wall_potential_power] = 0.8;
  group.energy[CompleteEnergyChannel::bulk_viscous_dissipation_rate] = 0.4;
  group.energy[CompleteEnergyChannel::external_pressure_power] = 0.6;
  group.energy[CompleteEnergyChannel::navier_slip_dissipation_rate] = 0.0;
  group.energy[CompleteEnergyChannel::line_friction_dissipation_rate] = 0.0;
  group.kinetic_work[CompleteKineticWorkChannel::kinetic_energy_transport_input] =
      endpoint ? 2.2 : 2.0;
  group.kinetic_work[CompleteKineticWorkChannel::time_discretization_loss] =
      endpoint ? 0.03 : 0.0;
  static_cast<svmp::FE::systems::EnergyBalanceEndpoint&>(group) = {
      .accepted_step = endpoint ? 5u : 4u,
      .accepted_time = endpoint ? 1.25 : 1.0,
      .dt = 0.25,
      .pre_maintenance_endpoint_state_revision = state_revision,
      .state_revision = state_revision,
      .snapshot_set_revision = endpoint ? 602u : 601u,
      .mesh_topology_set_revision = 701u,
      .cut_topology_set_revision = 801u,
      .extension_map_revision = std::nullopt,
      .pruning_occurred = false,
  };
  return group;
}

std::vector<svmp::FE::systems::ResidualWorkDeclaration>
makeCompleteEnergyResidualDeclarations()
{
  using Applicability = svmp::FE::systems::EnergyChannelApplicability;
  using Channel =
      svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceResidualWorkChannel;
  const auto name = [](Channel channel) {
    return std::string(
        svmp::Physics::formulations::navier_stokes::free_surface::residualWorkChannelNames[static_cast<std::size_t>(channel)]);
  };
  return {
      {.channel = name(Channel::Convection),
       .source = {.applicability = Applicability::Produced,
                  .owner = "energy.convection"},
       .operator_tag = "energy_convection"},
      {.channel = name(Channel::PressureContinuity),
       .source = {.applicability = Applicability::Produced,
                  .owner = "energy.pressure_continuity"},
       .operator_tag = "energy_pressure_continuity"},
      {.channel = name(Channel::NonconservativeBodyForce),
       .source = {.applicability = Applicability::Produced,
                  .owner = "energy.body_force"},
       .operator_tag = "energy_body_force"},
      {.channel = name(Channel::WeakBoundary),
       .source = {.applicability = Applicability::Produced,
                  .owner = "energy.weak_boundary"},
       .operator_tag = "energy_weak_boundary"},
      {.channel = name(Channel::VmsPspg),
       .source = {.applicability = Applicability::Produced,
                  .owner = "energy.vms_pspg"},
       .operator_tag = "energy_vms_pspg"},
      {.channel = name(Channel::CutStabilization),
       .source = {.applicability = Applicability::Produced,
                  .owner = "energy.cut_stabilization"},
       .operator_tag = "energy_cut_stabilization"},
      {.channel = name(Channel::GhostPenalty),
       .source = {.applicability = Applicability::Produced,
                  .owner = "energy.ghost_penalty"},
       .operator_tag = "energy_ghost_penalty"},
  };
}

/// The row of the residual-work record (post::freeSurfaceResidualWorkRecord()), in its channels' order.
std::vector<std::optional<double>>
makeCompleteEnergyResidualWork()
{
  using Channel =
      svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceResidualWorkChannel;
  std::vector<std::optional<double>> row(7u);
  row[static_cast<std::size_t>(Channel::Convection)] = 0.11;
  row[static_cast<std::size_t>(Channel::PressureContinuity)] = -0.12;
  row[static_cast<std::size_t>(Channel::NonconservativeBodyForce)] = 0.13;
  row[static_cast<std::size_t>(Channel::WeakBoundary)] = -0.14;
  row[static_cast<std::size_t>(Channel::VmsPspg)] = 0.15;
  row[static_cast<std::size_t>(Channel::CutStabilization)] = -0.16;
  row[static_cast<std::size_t>(Channel::GhostPenalty)] = 0.17;
  return row;
}

std::optional<svmp::FE::systems::ExternalWorkCoverage>
makeClosedCompleteEnergyBoundary()
{
  using Applicability = svmp::FE::systems::EnergyChannelApplicability;
  return svmp::FE::systems::ExternalWorkCoverage{
      .channels = {{"imposed_traction", Applicability::NotApplicable},
                   {"open_boundary_flux", Applicability::NotApplicable}},
      .facts = {{"homogeneous_velocity_data", true},
                {"pressure_dirichlet_absent", true}},
      .owner = "energy.closed_boundary",
  };
}

/// The backward-Euler time level of the step from @p before to @p after, as
/// the residual-work stage keeps it.
svmp::FE::systems::OperatorStageMeasurementMetadata
makeCompleteEnergyStageLevel(
    const svmp::FE::systems::EnergyBalanceEndpoint& before,
    const svmp::FE::systems::EnergyBalanceEndpoint& after)
{
  return svmp::FE::timestepping::test::issuedEndpointLevel(
      svmp::FE::timestepping::SchemeKind::BackwardEuler,
      {.step = after.accepted_step,
       .attempt = 0u,
       .start = before.accepted_time,
       .end = after.accepted_time,
       .dt = after.dt});
}

/// The complete energy candidate of the step from @p before to @p after, as
/// the energy participant builds it: the formulation's requirements, the
/// reads of both endpoints' energy rows, the kinetic work of @p after and
/// @p residual_work, the attempt's facts, and the two run facts.
std::optional<svmp::FE::systems::EnergyBalanceCandidate>
buildCompleteEnergyCandidate(
    svmp::FE::systems::EnergyBalanceCandidateBuilder& build,
    std::uint64_t transaction_id,
    std::uint64_t attempt,
    bool preceding_history_complete,
    const CompleteEnergyEndpoint& before,
    const CompleteEnergyEndpoint& after,
    std::uint64_t residual_work_state_revision,
    const svmp::FE::systems::OperatorStageMeasurementMetadata& residual_work_level,
    const std::vector<std::optional<double>>& residual_work,
    std::span<const svmp::FE::systems::ResidualWorkDeclaration> residual_declarations,
    const std::optional<svmp::FE::systems::ExternalWorkCoverage>& boundary_energy,
    bool numerical_maintenance_absent,
    bool aggregation_present,
    bool aggregation_neutral,
    bool aggregation_rootless,
    bool stage_evaluated_group = false)
{
  namespace post = svmp::Physics::formulations::navier_stokes::post;
  using State = svmp::FE::systems::EnergyBalanceRecordState;
  const std::array<std::vector<std::optional<double>>, 1> before_rows{before.energy};
  const std::array<std::vector<std::optional<double>>, 1> after_rows{after.energy};
  const std::array<std::vector<std::optional<double>>, 1> work_rows{after.kinetic_work};
  const std::array<std::vector<std::optional<double>>, 1> residual_rows{residual_work};
  const std::array<svmp::FE::systems::EndpointRecordRead, 5> reads{{
      {State::Before, &post::freeSurfaceEnergyEndpointRecord(), before_rows},
      {State::PhysicalEndpoint, &post::freeSurfaceEnergyEndpointRecord(), after_rows},
      {State::After, &post::freeSurfaceEnergyEndpointRecord(), after_rows},
      {State::PhysicalEndpoint, &post::freeSurfaceKineticWorkRecord(), work_rows},
      {State::PhysicalEndpoint, &post::freeSurfaceResidualWorkRecord(), residual_rows},
  }};
  svmp::FE::RecordValues source_facts;
  source_facts.set(svmp::FE::level_set::kStageEvaluatedGroupFact, stage_evaluated_group)
      .set(svmp::FE::level_set::kAggregationPresentFact, aggregation_present);
  // The samples the participant states: those of backward Euler's law of the level's step at the level.
  const auto law = svmp::FE::timestepping::issuedEnergyLaw(
                       svmp::FE::timestepping::test::schemeOptions(svmp::FE::timestepping::SchemeKind::BackwardEuler),
                       1, residual_work_level.dt, residual_work_level.dt)
                       .law;
  return build.endpointBalance(
      post::freeSurfaceEnergyBalanceRequirements(),
      {.transaction_id = transaction_id,
       .attempt = attempt,
       .preceding_history_complete = preceding_history_complete,
       .residual_work_state_revision = residual_work_state_revision,
       .residual_work_level = residual_work_level,
       .evaluation_samples =
           law.has_value() ? svmp::FE::timestepping::energyLawEvaluationSamples(*law, residual_work_level)
                           : std::vector<svmp::FE::systems::OperatorStageSample>{},
       .numerical_maintenance_absent = numerical_maintenance_absent,
       .aggregation_neutral = aggregation_neutral,
       .aggregation_rootless = aggregation_rootless},
      before, after, reads, post::freeSurfaceResidualWorkRecord(), residual_declarations,
      boundary_energy, source_facts);
}

/// The complete candidate as the deleted free-surface energy balance built
/// it (FreeSurfaceEnergyBalance.cpp, buildFixedTopologyOnePhaseEnergyCandidate
/// at 2b255c864), written out on the same inputs: the oracle of the FE
/// endpoint balance over the formulation's data.
std::optional<svmp::FE::systems::EnergyBalanceCandidate>
inlineCompleteEnergyCandidate(
    svmp::FE::systems::EnergyBalanceCandidateBuilder& build,
    std::uint64_t transaction_id,
    std::uint64_t attempt,
    bool preceding_history_complete,
    const CompleteEnergyEndpoint& before,
    const CompleteEnergyEndpoint& after,
    std::uint64_t residual_work_state_revision,
    const svmp::FE::systems::OperatorStageMeasurementMetadata& residual_work_level,
    const std::vector<std::optional<double>>& residual_work,
    std::span<const svmp::FE::systems::ResidualWorkDeclaration> residual_declarations,
    const std::optional<svmp::FE::systems::ExternalWorkCoverage>& boundary_energy,
    bool numerical_maintenance_absent,
    bool aggregation_present,
    bool aggregation_neutral,
    bool aggregation_rootless,
    bool contact_dissipation_applicable)
{
  namespace post = svmp::Physics::formulations::navier_stokes::post;
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  using svmp::FE::systems::EnergyChannelApplicability;
  using svmp::FE::systems::EnergyChannelSource;
  using E = CompleteEnergyChannel;
  using Channel = fs::FreeSurfaceResidualWorkChannel;
  const auto work = [&](Channel channel) { return residual_work[static_cast<std::size_t>(channel)]; };
  const double expected_time_before = after.accepted_time - after.dt;
  const double time_scale = std::max({1.0, std::abs(expected_time_before), std::abs(before.accepted_time),
                                      std::abs(after.accepted_time), std::abs(after.dt)});
  build.require(transaction_id != 0u, "transaction_id")
      .require(attempt != 0u, "attempt_index")
      .require(preceding_history_complete, "preceding_complete_energy_history")
      .require(after.accepted_step == before.accepted_step + 1u, "consecutive_accepted_steps")
      .require(std::isfinite(after.dt) && after.dt > 0.0, "positive_step_duration")
      .require(std::abs(before.accepted_time - expected_time_before) <=
                   64.0 * std::numeric_limits<double>::epsilon() * time_scale,
               "consecutive_endpoint_times")
      .require(before.state_revision != 0u && after.state_revision != 0u, "nonzero_algebraic_revisions")
      .require(residual_work_state_revision != 0u, "accepted_operator_residual_work_stage")
      .require(after.pre_maintenance_endpoint_state_revision == after.state_revision &&
                   residual_work_state_revision == after.state_revision,
               "common_unmodified_operator_and_stored_energy_endpoint")
      .require(before.mesh_topology_set_revision == after.mesh_topology_set_revision &&
                   before.cut_topology_set_revision == after.cut_topology_set_revision,
               "fixed_mesh_and_cut_topology")
      .require(!before.extension_map_revision.has_value() && !after.extension_map_revision.has_value(),
               "extension_work_classification")
      .require(!before.pruning_occurred && !after.pruning_occurred, "pruning_work_classification")
      .require(numerical_maintenance_absent, "zero_numerical_maintenance_substage_coverage")
      .require(!aggregation_rootless, "rootless_aggregation_event_classification")
      .require(!aggregation_present || aggregation_neutral, "accepted_aggregation_projection_neutrality")
      .require(after.energy[E::surface_wall_potential_power].has_value(), "surface_wall_endpoint_power")
      .require(after.energy[E::bulk_viscous_dissipation_rate].has_value(), "bulk_viscous_endpoint_dissipation")
      .require(after.energy[E::external_pressure_power].has_value(), "prescribed_exterior_pressure_power")
      .require(after.kinetic_work[0].has_value() && after.kinetic_work[1].has_value(),
               "energy_law_kinetic_identity")
      .require(after.energy[E::navier_slip_dissipation_rate].has_value(), "navier_slip_dissipation_classification")
      .require(after.energy[E::line_friction_dissipation_rate].has_value(),
               "line_friction_dissipation_classification")
      .require(boundary_energy.has_value(), "external_boundary_energy_owner");
  if (boundary_energy.has_value()) {
    build.require(boundary_energy->applicability("imposed_traction") == EnergyChannelApplicability::NotApplicable,
                  "imposed_traction_work_producer")
        .require(boundary_energy->applicability("open_boundary_flux") == EnergyChannelApplicability::NotApplicable,
                 "open_boundary_energy_flux_producer")
        .require(boundary_energy->fact("homogeneous_velocity_data"), "prescribed_boundary_motion_work")
        .require(boundary_energy->fact("pressure_dirichlet_absent"), "pressure_dirichlet_boundary_flux");
  }
  build.require(residual_declarations.size() == 7u, "seven_residual_work_declarations");
  const auto present = [](const std::optional<double>& value) { return value.has_value() && std::isfinite(*value); };
  const std::array<Channel, 7> channels{Channel::Convection, Channel::PressureContinuity,
                                        Channel::NonconservativeBodyForce, Channel::WeakBoundary,
                                        Channel::VmsPspg, Channel::CutStabilization, Channel::GhostPenalty};
  for (const auto channel : channels) {
    build.require(present(work(channel)),
                  std::string(fs::residualWorkChannelNames[static_cast<std::size_t>(channel)]) + "_work");
  }
  const auto find_residual = [&](Channel channel) {
    return std::find_if(residual_declarations.begin(), residual_declarations.end(), [&](const auto& declaration) {
      return declaration.channel == fs::residualWorkChannelNames[static_cast<std::size_t>(channel)];
    });
  };
  for (const auto channel : channels) {
    build.require(find_residual(channel) != residual_declarations.end(),
                  "residual_owner_" + std::string(fs::residualWorkChannelNames[static_cast<std::size_t>(channel)]));
  }
  if (!build.complete()) {
    return std::nullopt;
  }
  using State = svmp::FE::systems::EnergyBalanceRecordState;
  const std::array<std::vector<std::optional<double>>, 1> before_rows{before.energy};
  const std::array<std::vector<std::optional<double>>, 1> after_rows{after.energy};
  const std::array<std::vector<std::optional<double>>, 1> kinetic_work_rows{after.kinetic_work};
  const std::array<std::vector<std::optional<double>>, 1> residual_work_rows{residual_work};
  build.read(State::Before, post::freeSurfaceEnergyEndpointRecord(), before_rows)
      .read(State::PhysicalEndpoint, post::freeSurfaceEnergyEndpointRecord(), after_rows)
      .read(State::After, post::freeSurfaceEnergyEndpointRecord(), after_rows)
      .read(State::PhysicalEndpoint, post::freeSurfaceKineticWorkRecord(), kinetic_work_rows)
      .read(State::PhysicalEndpoint, post::freeSurfaceResidualWorkRecord(), residual_work_rows);
  const auto source = [](EnergyChannelApplicability applicability, std::string owner) {
    return EnergyChannelSource{.applicability = applicability, .owner = std::move(owner)};
  };
  const auto produced = [&](std::string owner) { return source(EnergyChannelApplicability::Produced, owner); };
  const auto inapplicable = [&](std::string owner) {
    return source(EnergyChannelApplicability::NotApplicable, owner);
  };
  const auto residual_source = [&](Channel channel) {
    const auto declaration = find_residual(channel);
    return source(declaration->source.applicability == EnergyChannelApplicability::Produced
                      ? EnergyChannelApplicability::Produced
                      : EnergyChannelApplicability::NotApplicable,
                  declaration->source.owner);
  };
  using enum svmp::FE::systems::EnergyChannelKind;
  build.set(Stored, "kinetic", produced("FreeSurfaceGeometrySnapshot.active_volume_energy"))
      .set(Stored, "gravitational", produced("FreeSurfaceGeometrySnapshot.active_volume_energy"))
      .set(Stored, "liquid_gas_surface", produced("FreeSurfaceGeometrySnapshot.discrete_functional"))
      .set(Stored, "solid_liquid_wall", produced("FreeSurfaceGeometrySnapshot.discrete_functional"))
      .set(Stored, "gas_or_compressibility", inapplicable("OnePhaseLiquidPrescribedExteriorPressure.gas_energy"),
           0.0)
      .set(DissipationRate, "bulk_viscous", produced("FreeSurfaceGeometrySnapshot.active_volume_dissipation"))
      .set(DissipationRate, "navier_slip",
           contact_dissipation_applicable ? produced("FreeSurfaceGeometrySnapshot.contact_stage_navier_slip")
                                          : inapplicable("FreeSurfaceGeometrySnapshot.contact_stage_navier_slip"))
      .set(DissipationRate, "line_friction",
           contact_dissipation_applicable
               ? produced("FreeSurfaceGeometrySnapshot.contact_stage_line_friction")
               : inapplicable("FreeSurfaceGeometrySnapshot.contact_stage_line_friction"))
      .set(ExternalWork, "pressure", produced("FreeSurfaceGeometrySnapshot.external_pressure_power"))
      .set(ExternalWork, "body_force", residual_source(Channel::NonconservativeBodyForce))
      .set(ExternalWork, "imposed_traction", inapplicable(boundary_energy->owner + ".imposed_traction"), 0.0)
      .set(ExternalWork, "open_boundary_flux", inapplicable(boundary_energy->owner + ".open_boundary_flux"), 0.0)
      .set(NumericalWork, "time_discretization", produced("FreeSurfaceGeometrySnapshot.energy_law_kinetic_work"))
      .set(NumericalWork, "kinetic_domain_transport",
           produced("FreeSurfaceGeometrySnapshot.energy_law_kinetic_work"))
      .set(NumericalWork, "gravitational_transport_coupling",
           produced("FreeSurfaceGeometrySnapshot.active_volume_energy"))
      .set(NumericalWork, "convection", residual_source(Channel::Convection))
      .set(NumericalWork, "pressure_continuity", residual_source(Channel::PressureContinuity))
      .set(NumericalWork, "surface_transport_coupling",
           produced("FreeSurfaceGeometrySnapshot.endpoint_functional_power"))
      .set(NumericalWork, "weak_boundary", residual_source(Channel::WeakBoundary))
      .set(NumericalWork, "vms_pspg", residual_source(Channel::VmsPspg))
      .set(NumericalWork, "cut_stabilization", residual_source(Channel::CutStabilization))
      .set(NumericalWork, "ghost_penalty", residual_source(Channel::GhostPenalty))
      .set(NumericalWork, "aggregation",
           aggregation_present ? produced("SmallCutAggregationConstraint.accepted_projection_neutrality")
                               : inapplicable("SmallCutAggregationConstraint.accepted_projection"),
           0.0)
      .set(NumericalWork, "extension", inapplicable("LevelSetVelocityExtensionMap.direct_energy_work"), 0.0)
      .set(NumericalWork, "pruning", inapplicable("FreeSurfaceGeometrySnapshot.pruning"), 0.0)
      .set(NumericalWork, "limiting", inapplicable("LevelSetMaintenanceWorkLedger.limiting"), 0.0)
      .set(NumericalWork, "redistancing", inapplicable("LevelSetMaintenanceWorkLedger.redistancing"), 0.0)
      .set(NumericalWork, "local_reconciliation", inapplicable("LevelSetMaintenanceWorkLedger.local_reconciliation"),
           0.0)
      .set(NumericalWork, "global_correction", inapplicable("LevelSetMaintenanceWorkLedger.global_correction"), 0.0);
  return build.candidate(svmp::FE::systems::EnergyBalanceAttemptMetadata{
      .transaction_id = transaction_id,
      .step = after.accepted_step,
      .attempt = attempt,
      .time_before = before.accepted_time,
      .time_after = after.accepted_time,
      .dt = after.dt,
      .stage_capabilities = residual_work_level.capabilities,
      .physical_evaluation_time = after.accepted_time,
      .physical_evaluation_stage_fraction = residual_work_level.stage_fraction,
      .algebraic_state_revision_before = before.state_revision,
      .physical_endpoint_algebraic_state_revision = after.state_revision,
      .algebraic_state_revision_after = after.state_revision,
      .snapshot_set_revision_before = before.snapshot_set_revision,
      .physical_endpoint_snapshot_set_revision = after.snapshot_set_revision,
      .snapshot_set_revision_after = after.snapshot_set_revision,
      .mesh_topology_set_revision_before = before.mesh_topology_set_revision,
      .physical_endpoint_mesh_topology_set_revision = after.mesh_topology_set_revision,
      .mesh_topology_set_revision_after = after.mesh_topology_set_revision,
      .cut_topology_set_revision_before = before.cut_topology_set_revision,
      .physical_endpoint_cut_topology_set_revision = after.cut_topology_set_revision,
      .cut_topology_set_revision_after = after.cut_topology_set_revision,
      .extension_map_revision_before = std::nullopt,
      .physical_endpoint_extension_map_revision = std::nullopt,
      .extension_map_revision_after = std::nullopt,
  });
}

/// The words of a candidate, every real by its bits: the metadata, each
/// kind's values, sources and the inputs.
std::vector<std::string> completeEnergyCandidateWords(const svmp::FE::systems::EnergyBalanceCandidate& candidate)
{
  std::vector<std::string> words;
  const auto real = [&](double value) { words.push_back(std::to_string(std::bit_cast<std::uint64_t>(value))); };
  const auto& m = candidate.metadata;
  for (const auto word : {m.transaction_id, m.step, m.attempt, m.algebraic_state_revision_before,
                          m.physical_endpoint_algebraic_state_revision, m.algebraic_state_revision_after,
                          m.snapshot_set_revision_before, m.physical_endpoint_snapshot_set_revision,
                          m.snapshot_set_revision_after, m.mesh_topology_set_revision_before,
                          m.physical_endpoint_mesh_topology_set_revision, m.mesh_topology_set_revision_after,
                          m.cut_topology_set_revision_before, m.physical_endpoint_cut_topology_set_revision,
                          m.cut_topology_set_revision_after}) {
    words.push_back(std::to_string(word));
  }
  for (const double value : {m.time_before, m.time_after, m.dt, m.physical_evaluation_time,
                             m.physical_evaluation_stage_fraction}) {
    real(value);
  }
  words.push_back(m.stage_capabilities == svmp::FE::systems::OperatorStageCapabilities{} ? "no capabilities"
                                                                                          : "capabilities");
  words.push_back(m.extension_map_revision_before.has_value() || m.physical_endpoint_extension_map_revision ||
                          m.extension_map_revision_after
                      ? "extension"
                      : "no extension");
  const auto& v = candidate.values;
  for (const auto* values : {&v.stored_before, &v.stored_physical_endpoint, &v.stored_after, &v.dissipation_rate,
                             &v.external_work, &v.numerical_work}) {
    for (const double value : *values) {
      real(value);
    }
  }
  for (const auto& kind : candidate.sources) {
    for (const auto& source : kind) {
      words.push_back(std::string(svmp::FE::systems::energyChannelApplicabilityName(source.applicability)) + " " +
                      source.owner);
    }
  }
  for (const auto& input : candidate.inputs) {
    words.push_back(input.name);
    real(input.value);
  }
  return words;
}

// The FE endpoint balance over the formulation's data builds the candidate,
// the missing requirements and std::nullopt that the deleted Physics balance
// built (written out above), on the complete inputs, each fact both ways, each
// residual applicability and each requirement broken.
TEST(ApplicationDriverLevelSetWorkflows,
     CompleteEnergyCandidateIsTheInlineBalanceOnEveryInput)
{
  struct Inputs {
    std::uint64_t transaction_id{71u};
    std::uint64_t attempt{1u};
    bool preceding{true};
    CompleteEnergyEndpoint before{makeCompleteEnergyEndpoint(false)};
    CompleteEnergyEndpoint after{makeCompleteEnergyEndpoint(true)};
    std::uint64_t state_revision{502u};
    std::vector<std::optional<double>> residual_work{makeCompleteEnergyResidualWork()};
    std::vector<svmp::FE::systems::ResidualWorkDeclaration> declarations{makeCompleteEnergyResidualDeclarations()};
    std::optional<svmp::FE::systems::ExternalWorkCoverage> boundary{makeClosedCompleteEnergyBoundary()};
    bool maintenance_absent{true};
    bool aggregation_present{false};
    bool aggregation_neutral{true};
    bool aggregation_rootless{false};
    bool stage_evaluated_group{false};
  };
  using E = CompleteEnergyChannel;
  using Applicability = svmp::FE::systems::EnergyChannelApplicability;
  std::vector<std::pair<std::string, std::function<void(Inputs&)>>> cases{
      {"complete", [](Inputs&) {}},
      {"aggregation present and neutral", [](Inputs& in) { in.aggregation_present = true; }},
      {"aggregation present, not neutral",
       [](Inputs& in) {
         in.aggregation_present = true;
         in.aggregation_neutral = false;
       }},
      {"aggregation absent, not neutral", [](Inputs& in) { in.aggregation_neutral = false; }},
      {"stage group", [](Inputs& in) { in.stage_evaluated_group = true; }},
      {"unspecified residual", [](Inputs& in) {
         in.declarations[2].source.applicability = Applicability::Unspecified;
       }},
      {"inapplicable residual", [](Inputs& in) {
         in.declarations[5].source.applicability = Applicability::NotApplicable;
       }},
      {"transaction", [](Inputs& in) { in.transaction_id = 0u; }},
      {"attempt", [](Inputs& in) { in.attempt = 0u; }},
      {"preceding", [](Inputs& in) { in.preceding = false; }},
      {"steps", [](Inputs& in) { in.after.accepted_step = 7u; }},
      {"duration", [](Inputs& in) { in.after.dt = std::numeric_limits<double>::quiet_NaN(); }},
      {"times", [](Inputs& in) { in.before.accepted_time = 1.0 + 1e-9; }},
      {"revisions", [](Inputs& in) { in.before.state_revision = 0u; }},
      {"stage", [](Inputs& in) { in.state_revision = 0u; }},
      {"common", [](Inputs& in) { in.state_revision = 503u; }},
      {"topology", [](Inputs& in) { in.after.cut_topology_set_revision = 802u; }},
      {"extension", [](Inputs& in) { in.before.extension_map_revision = 3u; }},
      {"pruning", [](Inputs& in) { in.before.pruning_occurred = true; }},
      {"maintenance", [](Inputs& in) { in.maintenance_absent = false; }},
      {"rootless", [](Inputs& in) { in.aggregation_rootless = true; }},
      {"surface power", [](Inputs& in) { in.after.energy[E::surface_wall_potential_power].reset(); }},
      {"dissipation", [](Inputs& in) { in.after.energy[E::bulk_viscous_dissipation_rate].reset(); }},
      {"exterior", [](Inputs& in) { in.after.energy[E::external_pressure_power].reset(); }},
      {"kinetic work", [](Inputs& in) { in.after.kinetic_work = std::vector<std::optional<double>>(2u); }},
      {"slip", [](Inputs& in) { in.after.energy[E::navier_slip_dissipation_rate].reset(); }},
      {"friction", [](Inputs& in) { in.after.energy[E::line_friction_dissipation_rate].reset(); }},
      {"coverage", [](Inputs& in) { in.boundary.reset(); }},
      {"coverage channels and facts", [](Inputs& in) {
         in.boundary->channels.clear();
         in.boundary->facts.clear();
       }},
      {"declaration count", [](Inputs& in) { in.declarations.pop_back(); }},
      {"residual value", [](Inputs& in) {
         in.residual_work[3] = std::numeric_limits<double>::infinity();
         in.residual_work[4].reset();
       }},
  };
  const auto& catalogue = application::core::freeSurfaceEnergyBalanceCatalogue();
  const auto level = makeCompleteEnergyStageLevel(makeCompleteEnergyEndpoint(false), makeCompleteEnergyEndpoint(true));
  for (const auto& [name, change] : cases) {
    Inputs in;
    change(in);
    svmp::FE::systems::EnergyBalanceCandidateBuilder fe(catalogue);
    svmp::FE::systems::EnergyBalanceCandidateBuilder inline_build(catalogue);
    const auto built = buildCompleteEnergyCandidate(
        fe, in.transaction_id, in.attempt, in.preceding, in.before, in.after, in.state_revision, level,
        in.residual_work, in.declarations, in.boundary, in.maintenance_absent, in.aggregation_present,
        in.aggregation_neutral, in.aggregation_rootless, in.stage_evaluated_group);
    const auto expected = inlineCompleteEnergyCandidate(
        inline_build, in.transaction_id, in.attempt, in.preceding, in.before, in.after, in.state_revision, level,
        in.residual_work, in.declarations, in.boundary, in.maintenance_absent, in.aggregation_present,
        in.aggregation_neutral, in.aggregation_rootless, in.stage_evaluated_group);
    EXPECT_EQ(fe.missingRequirements(), inline_build.missingRequirements()) << name;
    ASSERT_EQ(built.has_value(), expected.has_value()) << name;
    if (built.has_value()) {
      EXPECT_EQ(completeEnergyCandidateWords(*built), completeEnergyCandidateWords(*expected)) << name;
    }
  }
}

TEST(ApplicationDriverLevelSetWorkflows,
     CompleteEnergyCandidateMapsEveryAcceptedChannelAndCommits)
{
  const auto before = makeCompleteEnergyEndpoint(false);
  const auto after = makeCompleteEnergyEndpoint(true);
  const auto residual_declarations =
      makeCompleteEnergyResidualDeclarations();
  const auto residual_work = makeCompleteEnergyResidualWork();
  const auto boundary = makeClosedCompleteEnergyBoundary();
  svmp::FE::systems::EnergyBalanceCandidateBuilder build(
      application::core::freeSurfaceEnergyBalanceCatalogue());
  const auto result =
      buildCompleteEnergyCandidate(
          build,
          71u,
          1u,
          true,
          before,
          after,
          after.state_revision,
          makeCompleteEnergyStageLevel(before, after),
          residual_work,
          residual_declarations,
          boundary,
          true,
          false,
          true,
          false);

  EXPECT_TRUE(build.missingRequirements().empty());
  ASSERT_TRUE(result.has_value());
  const auto& candidate = *result;
  using svmp::FE::systems::EnergyChannelKind;
  const auto& catalogue =
      application::core::freeSurfaceEnergyBalanceCatalogue();
  const auto value = [&](const svmp::FE::systems::EnergyBalanceValues& values,
                         EnergyChannelKind kind,
                         std::string_view name) {
    return values.values(kind)[catalogue.position(kind, name)];
  };
  const auto source =
      [&](EnergyChannelKind kind,
          std::string_view name) -> const svmp::FE::systems::EnergyChannelSource& {
    return candidate.sources[svmp::FE::systems::energyChannelKindIndex(kind)]
                            [catalogue.position(kind, name)];
  };
  constexpr auto numerical = EnergyChannelKind::NumericalWork;
  constexpr auto external = EnergyChannelKind::ExternalWork;
  const auto& staged = candidate.values;
  EXPECT_DOUBLE_EQ(value(staged, numerical, "time_discretization"), -0.03);
  EXPECT_DOUBLE_EQ(value(staged, numerical, "convection"), 0.11);
  EXPECT_DOUBLE_EQ(value(staged, numerical, "pressure_continuity"), -0.12);
  EXPECT_DOUBLE_EQ(value(staged, numerical, "weak_boundary"), -0.14);
  EXPECT_DOUBLE_EQ(value(staged, numerical, "vms_pspg"), 0.15);
  EXPECT_DOUBLE_EQ(value(staged, numerical, "cut_stabilization"), -0.16);
  EXPECT_DOUBLE_EQ(value(staged, numerical, "ghost_penalty"), 0.17);
  EXPECT_DOUBLE_EQ(value(staged, external, "body_force"), 0.13);
  EXPECT_DOUBLE_EQ(value(staged, external, "imposed_traction"), 0.0);
  EXPECT_DOUBLE_EQ(value(staged, external, "open_boundary_flux"), 0.0);
  // The declared identities are evaluated by the ledger.
  for (const auto name : {"kinetic_domain_transport",
                          "gravitational_transport_coupling",
                          "surface_transport_coupling"}) {
    EXPECT_TRUE(std::isnan(value(staged, numerical, name))) << name;
  }
  EXPECT_TRUE(std::isnan(value(staged, external, "pressure")));
  EXPECT_EQ(
      source(external, "imposed_traction").applicability,
      svmp::FE::systems::EnergyChannelApplicability::NotApplicable);
  EXPECT_EQ(source(numerical, "convection").owner, "energy.convection");

  svmp::FE::systems::EnergyBalanceLedger ledger(catalogue);
  ledger.beginAttempt(candidate.metadata);
  ledger.stageBalance(candidate.values, candidate.sources, candidate.inputs);
  ledger.commitAttempt();
  ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);
  EXPECT_TRUE(ledger.rejectedAttempts().empty());
  const auto& accepted = ledger.acceptedAttempts().front();
  EXPECT_EQ(
      accepted.status,
      svmp::FE::systems::EnergyBalanceAttemptStatus::Accepted);
  EXPECT_EQ(accepted.metadata.transaction_id, 71u);
  const auto& recorded = accepted.values;
  EXPECT_DOUBLE_EQ(value(recorded, numerical, "time_discretization"), -0.03);
  EXPECT_NEAR(value(recorded, numerical, "kinetic_domain_transport"), 0.2, 1e-15);
  EXPECT_NEAR(
      value(recorded, numerical, "gravitational_transport_coupling"),
      0.1,
      1e-15);
  EXPECT_NEAR(
      value(recorded, numerical, "surface_transport_coupling"),
      0.5,
      1e-15);
  EXPECT_DOUBLE_EQ(value(recorded, external, "pressure"), 0.15);
  EXPECT_TRUE(std::isfinite(accepted.accepted_balance_residual));
}

// Every channel of the complete candidate takes its value from its own field
// of its record: each field of the accepted groups, the kinetic work and the
// residual work holds a value of its own, and each staged value, input and
// source is compared by its bits (the identity channels stay NaN; the rates,
// powers and works of the group before are not read).
TEST(ApplicationDriverLevelSetWorkflows,
     CompleteEnergyCandidateReadsEveryChannelFromItsOwnField)
{
  auto before = makeCompleteEnergyEndpoint(false);
  auto after = makeCompleteEnergyEndpoint(true);
  before.energy[CompleteEnergyChannel::gravitational_potential_power] = 91.0;
  before.energy[CompleteEnergyChannel::surface_wall_potential_power] = 92.0;
  before.energy[CompleteEnergyChannel::bulk_viscous_dissipation_rate] = 93.0;
  before.energy[CompleteEnergyChannel::external_pressure_power] = 94.0;
  before.energy[CompleteEnergyChannel::navier_slip_dissipation_rate] = 95.0;
  before.energy[CompleteEnergyChannel::line_friction_dissipation_rate] = 96.0;
  before.kinetic_work[CompleteKineticWorkChannel::time_discretization_loss] = 97.0;
  after.energy[CompleteEnergyChannel::navier_slip_dissipation_rate] = 0.07;
  after.energy[CompleteEnergyChannel::line_friction_dissipation_rate] = 0.09;
  const bool contact_dissipation_applicable = true;
  svmp::FE::systems::EnergyBalanceCandidateBuilder build(
      application::core::freeSurfaceEnergyBalanceCatalogue());
  const auto candidate =
      buildCompleteEnergyCandidate(
          build, 71u, 1u, true, before, after, after.state_revision,
          makeCompleteEnergyStageLevel(before, after),
          makeCompleteEnergyResidualWork(),
          makeCompleteEnergyResidualDeclarations(),
          makeClosedCompleteEnergyBoundary(), true, true, true, false,
          contact_dissipation_applicable);
  ASSERT_TRUE(candidate.has_value());
  const auto bits = [](const std::vector<double>& values) {
    std::vector<std::uint64_t> words;
    for (const double value : values) {
      words.push_back(std::bit_cast<std::uint64_t>(value));
    }
    return words;
  };
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto& values = candidate->values;
  EXPECT_EQ(bits(values.stored_before), bits({2.0, 3.0, 4.0, 0.5, 0.0}));
  EXPECT_EQ(bits(values.stored_physical_endpoint),
            bits({2.5, 3.4, 4.6, 0.6, 0.0}));
  EXPECT_EQ(bits(values.stored_after), bits({2.5, 3.4, 4.6, 0.6, 0.0}));
  EXPECT_EQ(bits(values.dissipation_rate), bits({0.4, 0.07, 0.09}));
  EXPECT_EQ(bits(values.external_work), bits({nan, 0.13, 0.0, 0.0}));
  EXPECT_EQ(bits(values.numerical_work),
            bits({-0.03, nan, nan, 0.11, -0.12, nan, -0.14, 0.15, -0.16,
                  0.17, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}));
  std::vector<std::pair<std::string, std::uint64_t>> inputs;
  for (const auto& input : candidate->inputs) {
    inputs.emplace_back(input.name, std::bit_cast<std::uint64_t>(input.value));
  }
  EXPECT_EQ(inputs,
            (std::vector<std::pair<std::string, std::uint64_t>>{
                {"external_pressure_power", std::bit_cast<std::uint64_t>(0.6)},
                {"kinetic_energy_transport_input",
                 std::bit_cast<std::uint64_t>(2.2)},
                {"gravitational_potential_power",
                 std::bit_cast<std::uint64_t>(1.2)},
                {"surface_wall_potential_power",
                 std::bit_cast<std::uint64_t>(0.8)}}));
  using Applicability = svmp::FE::systems::EnergyChannelApplicability;
  std::vector<std::string> sources;
  for (const auto& kind : candidate->sources) {
    for (const auto& source : kind) {
      sources.push_back(
          std::string(source.applicability == Applicability::Produced
                          ? "produced "
                          : "not_applicable ") +
          source.owner);
    }
  }
  EXPECT_EQ(sources,
            (std::vector<std::string>{
                "produced FreeSurfaceGeometrySnapshot.active_volume_energy",
                "produced FreeSurfaceGeometrySnapshot.active_volume_energy",
                "produced FreeSurfaceGeometrySnapshot.discrete_functional",
                "produced FreeSurfaceGeometrySnapshot.discrete_functional",
                "not_applicable OnePhaseLiquidPrescribedExteriorPressure.gas_energy",
                "produced FreeSurfaceGeometrySnapshot.active_volume_dissipation",
                "produced FreeSurfaceGeometrySnapshot.contact_stage_navier_slip",
                "produced FreeSurfaceGeometrySnapshot.contact_stage_line_friction",
                "produced FreeSurfaceGeometrySnapshot.external_pressure_power",
                "produced energy.body_force",
                "not_applicable energy.closed_boundary.imposed_traction",
                "not_applicable energy.closed_boundary.open_boundary_flux",
                "produced FreeSurfaceGeometrySnapshot.energy_law_kinetic_work",
                "produced FreeSurfaceGeometrySnapshot.energy_law_kinetic_work",
                "produced FreeSurfaceGeometrySnapshot.active_volume_energy",
                "produced energy.convection",
                "produced energy.pressure_continuity",
                "produced FreeSurfaceGeometrySnapshot.endpoint_functional_power",
                "produced energy.weak_boundary",
                "produced energy.vms_pspg",
                "produced energy.cut_stabilization",
                "produced energy.ghost_penalty",
                "produced SmallCutAggregationConstraint.accepted_projection_neutrality",
                "not_applicable LevelSetVelocityExtensionMap.direct_energy_work",
                "not_applicable FreeSurfaceGeometrySnapshot.pruning",
                "not_applicable LevelSetMaintenanceWorkLedger.limiting",
                "not_applicable LevelSetMaintenanceWorkLedger.redistancing",
                "not_applicable LevelSetMaintenanceWorkLedger.local_reconciliation",
                "not_applicable LevelSetMaintenanceWorkLedger.global_correction"}));
}

TEST(ApplicationDriverLevelSetWorkflows,
     UnstagedEnergyRejectionPrecedesACompleteAcceptedRetry)
{
  using EnergyReason =
      svmp::FE::systems::EnergyBalanceRejectionReason;
  using StepReason = svmp::FE::timestepping::StepRejectReason;
  const auto before = makeCompleteEnergyEndpoint(false);
  const auto after = makeCompleteEnergyEndpoint(true);
  // Attempt 1 of the ledger is attempt 0 of the time loop.
  auto rejected_metadata =
      svmp::FE::systems::unstagedAttemptMetadata(
          application::core::freeSurfaceEnergyBalanceCatalogue(),
          71u,
          1u,
          svmp::FE::timestepping::test::issuedEndpointLevel(
              svmp::FE::timestepping::SchemeKind::BackwardEuler,
              {.step = 5u,
               .attempt = 0u,
               .start = before.accepted_time,
               .end = before.accepted_time + after.dt,
               .dt = after.dt}),
          before);

  EXPECT_EQ(rejected_metadata.step, 5u);
  EXPECT_EQ(rejected_metadata.attempt, 1u);
  EXPECT_EQ(
      rejected_metadata.algebraic_state_revision_before,
      before.state_revision);
  EXPECT_EQ(
      rejected_metadata.snapshot_set_revision_before,
      before.snapshot_set_revision);
  EXPECT_EQ(
      rejected_metadata.mesh_topology_set_revision_before,
      before.mesh_topology_set_revision);
  EXPECT_EQ(
      rejected_metadata.cut_topology_set_revision_before,
      before.cut_topology_set_revision);
  EXPECT_TRUE(std::isnan(
      rejected_metadata.physical_evaluation_time));
  EXPECT_EQ(
      rejected_metadata
          .physical_endpoint_algebraic_state_revision,
      0u);
  EXPECT_EQ(
      svmp::FE::timestepping::energyBalanceRejectionReason(
          StepReason::NonlinearSolveFailed),
      EnergyReason::NonlinearSolveFailure);
  EXPECT_EQ(
      svmp::FE::timestepping::energyBalanceRejectionReason(
          StepReason::ErrorTooLarge),
      EnergyReason::StepControllerRejection);
  EXPECT_EQ(
      svmp::FE::timestepping::energyBalanceRejectionReason(
          StepReason::CutTopologyChanged),
      EnergyReason::PreacceptRejection);

  svmp::FE::systems::EnergyBalanceLedger ledger(
      application::core::freeSurfaceEnergyBalanceCatalogue());
  ledger.beginAttempt(std::move(rejected_metadata));
  ledger.rejectUnstagedAttempt(
      EnergyReason::NonlinearSolveFailure);
  ASSERT_EQ(ledger.rejectedAttempts().size(), 1u);
  const auto& rejected = ledger.rejectedAttempts().front();
  EXPECT_FALSE(rejected.balance_staged);
  EXPECT_TRUE(std::isnan(rejected.stored_energy_before));
  EXPECT_TRUE(std::isnan(rejected.trial_balance_residual));
  EXPECT_DOUBLE_EQ(rejected.accepted_stored_energy_change, 0.0);
  EXPECT_DOUBLE_EQ(
      rejected.accepted_physical_stored_energy_change,
      0.0);
  EXPECT_DOUBLE_EQ(
      rejected.accepted_maintenance_stored_energy_change,
      0.0);
  EXPECT_DOUBLE_EQ(
      rejected.accepted_integrated_physical_dissipation,
      0.0);
  EXPECT_DOUBLE_EQ(rejected.accepted_external_work, 0.0);
  EXPECT_DOUBLE_EQ(rejected.accepted_numerical_work, 0.0);
  EXPECT_DOUBLE_EQ(rejected.accepted_balance_residual, 0.0);

  svmp::FE::systems::EnergyBalanceCandidateBuilder build(
      application::core::freeSurfaceEnergyBalanceCatalogue());
  const auto result =
      buildCompleteEnergyCandidate(
          build,
          72u,
          2u,
          true,
          before,
          after,
          after.state_revision,
          makeCompleteEnergyStageLevel(before, after),
          makeCompleteEnergyResidualWork(),
          makeCompleteEnergyResidualDeclarations(),
          makeClosedCompleteEnergyBoundary(),
          true,
          false,
          true,
          false);
  EXPECT_TRUE(build.missingRequirements().empty());
  ASSERT_TRUE(result.has_value());
  const auto& candidate = *result;
  ledger.beginAttempt(candidate.metadata);
  ledger.stageBalance(candidate.values, candidate.sources, candidate.inputs);
  ledger.commitAttempt();

  ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);
  const auto& accepted = ledger.acceptedAttempts().front();
  EXPECT_EQ(accepted.metadata.transaction_id, 72u);
  EXPECT_EQ(accepted.metadata.step, 5u);
  EXPECT_EQ(accepted.metadata.attempt, 2u);
  EXPECT_TRUE(std::isfinite(accepted.accepted_balance_residual));
}

// The complete-energy ledger rows take the issued time level.  The staged
// row of an accepted step carries the capability row and the stage fraction
// of the residual-work stage's level, and keeps the times of the accepted
// groups; with the endpoint level of an observed integrator that issues no
// energy law the candidate is built, states no evaluation samples, and the
// ledger refuses to stage it.  The
// unstaged row of a rejected attempt carries the step, the interval and the
// capability row of the attempt's level, its end bit for bit (here not
// start + dt in floating point).
TEST(ApplicationDriverLevelSetWorkflows,
     CompleteEnergyRowsTakeTheIssuedTimeLevel)
{
  namespace ts = svmp::FE::timestepping;
  using ts::test::bits;
  const auto before = makeCompleteEnergyEndpoint(false);
  const auto after = makeCompleteEnergyEndpoint(true);
  const auto build = [&](const svmp::FE::systems::OperatorStageMeasurementMetadata& level) {
    svmp::FE::systems::EnergyBalanceCandidateBuilder builder(
        application::core::freeSurfaceEnergyBalanceCatalogue());
    return buildCompleteEnergyCandidate(
        builder, 71u, 1u, true, before, after, after.state_revision, level,
        makeCompleteEnergyResidualWork(),
        makeCompleteEnergyResidualDeclarations(),
        makeClosedCompleteEnergyBoundary(), true, false, true, false);
  };
  const auto level = makeCompleteEnergyStageLevel(before, after);
  const auto staged = build(level);
  ASSERT_TRUE(staged.has_value());
  const auto& row = staged->metadata;
  EXPECT_EQ(row.stage_capabilities, level.capabilities);
  EXPECT_EQ(bits(row.physical_evaluation_stage_fraction),
            bits(level.stage_fraction));
  EXPECT_EQ(bits(row.time_before), bits(before.accepted_time));
  EXPECT_EQ(bits(row.time_after), bits(after.accepted_time));
  EXPECT_EQ(bits(row.dt), bits(after.dt));
  EXPECT_EQ(bits(row.physical_evaluation_time), bits(after.accepted_time));
  {
    svmp::FE::systems::EnergyBalanceLedger ledger(
        application::core::freeSurfaceEnergyBalanceCatalogue());
    ledger.beginAttempt(row);
    EXPECT_NO_THROW(ledger.stageBalance(staged->values,
                                        staged->sources,
                                        staged->inputs));
  }

  const auto observed_only = ts::test::issuedEndpointLevel(
      ts::SchemeKind::DG0,
      {.step = after.accepted_step, .attempt = 0u,
       .start = before.accepted_time, .end = after.accepted_time,
       .dt = after.dt});
  auto refused = build(observed_only);
  ASSERT_TRUE(refused.has_value());
  EXPECT_EQ(refused->metadata.stage_capabilities,
            observed_only.capabilities);
  // That integrator issues no law, so its participant states no samples.
  ASSERT_FALSE(ts::issuedEnergyLaw(ts::test::schemeOptions(ts::SchemeKind::DG0), 1,
                                   after.dt, after.dt)
                   .law.has_value());
  refused->metadata.evaluation_samples.clear();
  {
    svmp::FE::systems::EnergyBalanceLedger ledger(
        application::core::freeSurfaceEnergyBalanceCatalogue());
    ledger.beginAttempt(refused->metadata);
    EXPECT_THROW(ledger.stageBalance(refused->values,
                                     refused->sources,
                                     refused->inputs),
                 std::invalid_argument);
  }

  auto start = before;
  start.accepted_time = 0.05;
  const double dt = 0.125;
  const double end = std::nextafter(start.accepted_time + dt, 1.0);
  ASSERT_NE(end, start.accepted_time + dt);
  ASSERT_EQ(end - start.accepted_time, dt);
  const auto attempt_level = ts::test::issuedEndpointLevel(
      ts::SchemeKind::BackwardEuler,
      {.step = 5u, .attempt = 1u, .start = start.accepted_time, .end = end,
       .dt = dt});
  const auto unstaged = svmp::FE::systems::unstagedAttemptMetadata(
      application::core::freeSurfaceEnergyBalanceCatalogue(), 72u, 2u,
      attempt_level, start);
  EXPECT_EQ(unstaged.step, 5u);
  EXPECT_EQ(unstaged.attempt, 2u);
  EXPECT_EQ(bits(unstaged.time_before), bits(start.accepted_time));
  EXPECT_EQ(bits(unstaged.time_after), bits(end));
  EXPECT_EQ(bits(unstaged.dt), bits(dt));
  EXPECT_EQ(unstaged.stage_capabilities, attempt_level.capabilities);
  EXPECT_TRUE(std::isnan(unstaged.physical_evaluation_time));
  EXPECT_TRUE(std::isnan(unstaged.physical_evaluation_stage_fraction));
}

TEST(ApplicationDriverLevelSetWorkflows,
     CompleteEnergyCandidateFailsClosedForUnresolvedEvents)
{
  const auto before = makeCompleteEnergyEndpoint(false);
  auto after = makeCompleteEnergyEndpoint(true);
  after.mesh_topology_set_revision = 702u;
  after.extension_map_revision = 1101u;
  after.pruning_occurred = true;
  auto residual_declarations =
      makeCompleteEnergyResidualDeclarations();
  residual_declarations.pop_back();
  auto residual_work = makeCompleteEnergyResidualWork();
  residual_work[static_cast<std::size_t>(
                    svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceResidualWorkChannel::
                        GhostPenalty)]
      .reset();
  auto boundary = makeClosedCompleteEnergyBoundary();
  ASSERT_TRUE(boundary.has_value());
  boundary->channels = {
      {"imposed_traction",
       svmp::FE::systems::EnergyChannelApplicability::Unspecified},
      {"open_boundary_flux",
       svmp::FE::systems::EnergyChannelApplicability::Unspecified}};
  boundary->facts = {{"homogeneous_velocity_data", false},
                     {"pressure_dirichlet_absent", false}};

  svmp::FE::systems::EnergyBalanceCandidateBuilder build(
      application::core::freeSurfaceEnergyBalanceCatalogue());
  const auto result =
      buildCompleteEnergyCandidate(
          build,
          72u,
          2u,
          false,
          before,
          after,
          after.state_revision,
          makeCompleteEnergyStageLevel(before, after),
          residual_work,
          residual_declarations,
          boundary,
          false,
          true,
          false,
          true);
  EXPECT_FALSE(result.has_value());
  const auto missing_requirements = build.missingRequirements();
  const auto has_requirement = [&](std::string_view requirement) {
    return std::find(
               missing_requirements.begin(),
               missing_requirements.end(),
               requirement) != missing_requirements.end();
  };
  for (const std::string_view requirement : {
           "preceding_complete_energy_history",
           "fixed_mesh_and_cut_topology",
           "extension_work_classification",
           "pruning_work_classification",
           "zero_numerical_maintenance_substage_coverage",
           "rootless_aggregation_event_classification",
           "accepted_aggregation_projection_neutrality",
           "imposed_traction_work_producer",
           "open_boundary_energy_flux_producer",
           "prescribed_boundary_motion_work",
           "pressure_dirichlet_boundary_flux",
           "seven_residual_work_declarations",
           "ghost_penalty_work",
           "residual_owner_ghost_penalty",
       }) {
    EXPECT_TRUE(has_requirement(requirement)) << requirement;
  }
}

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
namespace {

namespace energy_golden {

namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
namespace ts = svmp::FE::timestepping;
using svmp::FE::Real;
using svmp::FE::geometry::CutIntegrationSide;

/// The energy participant: FE's step participant of the energy-balance ledger,
/// built with the free-surface formulation's sources, as the driver builds it.
using EnergyParticipant = svmp::FE::level_set::EnergyBalanceStepParticipant;
[[nodiscard]] const svmp::FE::level_set::EnergyBalanceStepSources& energySources()
{
  return svmp::Physics::formulations::navier_stokes::post::freeSurfaceEnergyStepSources();
}

/// The operator of the one produced residual-work channel.
constexpr const char* kWorkOperator = "energy_golden_work";

/// Declares the residual-work channels and the exterior-boundary energy of
/// the energy goldens (before setup): the file's complete-energy
/// declarations (makeCompleteEnergyResidualDeclarations,
/// makeClosedCompleteEnergyBoundary), of which only the convection channel
/// is produced, by the mass form of dt(velocity), which also makes the
/// system of temporal order one; the other six channels are inapplicable.
/// The exterior boundary does no work.
void declareWorkAndBoundaryEnergy(
    svmp::FE::systems::FESystem& system,
    svmp::FE::FieldId velocity,
    const svmp::FE::spaces::FunctionSpace& velocity_space)
{
  namespace forms = svmp::FE::forms;
  svmp::FE::systems::FormInstallOptions options;
  options.compiler_options.jit.enable = false;
  (void)svmp::FE::systems::installFormulation(
      system, kWorkOperator, {velocity},
      forms::inner(forms::dt(forms::StateField(velocity, velocity_space, "u")),
                   forms::TestField(velocity, velocity_space, "v"))
          .dx(),
      options);
  auto records = svmp::FE::level_set::functionalGroupHistory(system);
  for (auto declaration : makeCompleteEnergyResidualDeclarations()) {
    if (declaration.channel ==
        fs::residualWorkChannelNames[static_cast<std::size_t>(
            fs::FreeSurfaceResidualWorkChannel::Convection)]) {
      declaration.operator_tag = kWorkOperator;
    } else {
      declaration.source.applicability =
          svmp::FE::systems::EnergyChannelApplicability::NotApplicable;
      declaration.operator_tag.clear();
    }
    records.declareResidualWork(declaration, fs::residualWorkChannelNames, fs::freeSurfaceResidualWorkTexts());
  }
  records.declareExternalWorkCoverage(*makeClosedCompleteEnergyBoundary(), fs::freeSurfaceExternalBoundaryEnergyTexts());
}

/// What a time loop adds to a set-up FE system for its step participants:
/// the backend and a two-slot solution history.  The context carries the row
/// the run's integrator answers for the system's temporal order and its
/// integration source, as the driver fills them.
class ParticipantRun {
public:
  [[nodiscard]] ts::StepContext context(ts::SchemeKind scheme,
                                        std::string_view scheme_name)
  {
    const auto run_row =
        ts::test::issuedRow(scheme, sim_->fe_system->temporalOrder());
    return ts::StepContext{
        .sim = *sim_,
        .transient_scheme = {.canonical_name = scheme_name,
                             .stage_capabilities = run_row.capabilities,
                             .stage_record_name = run_row.record_name,
                             .integration_source = run_row.integration_source},
        .active_comm = activeFESystemCommunicator(*sim_->fe_system),
        .current_extension_map_revision =
            [] { return std::optional<std::uint64_t>{}; },
    };
  }

  [[nodiscard]] ts::TimeHistory& history() { return *sim_->time_history; }

protected:
  /// Adds the backend and the history to @p sim, whose mesh and set-up FE
  /// system are in place.
  void start(application::core::SimulationComponents& sim)
  {
    sim_ = &sim;
    sim.backend = svmp::FE::backends::BackendFactory::create(
        svmp::FE::backends::BackendKind::Eigen);
    sim.time_history = std::make_unique<ts::TimeHistory>(
        ts::TimeHistory::allocate(*sim.backend,
                                  sim.fe_system->dofHandler().getNumDofs(),
                                  /*history_depth=*/2,
                                  /*allocate_second_order_state=*/true));
  }

  /// The solution history before step 1: @p previous in every slot, a zero
  /// rate, step 0 at time 0, dt 0.05.
  void primeHistory(const std::vector<Real>& previous)
  {
    auto& h = history();
    scatterFeOrderedSolution(h.u(), previous);
    scatterFeOrderedSolution(h.uPrev(), previous);
    scatterFeOrderedSolution(h.uPrev2(), previous);
    h.uDot().zero();
    h.setStepIndex(0);
    h.setDt(0.05);
    h.setPrevDt(0.05);
    h.primeDtHistory(0.05);
    h.setTime(0.0);
  }

private:
  application::core::SimulationComponents* sim_{nullptr};
};

/// The components of a run that builds its own system: a base listed before
/// ParticipantRun, so the system outlives the history ParticipantRun adds.
struct RunComponents {
  application::core::SimulationComponents sim;
};

/// The attempt [time(), time() + dt()] of @p history as step @p step_index,
/// attempt @p attempt_index.
ts::test::IssuedAttempt historyAttempt(const ts::TimeHistory& history,
                                       int step_index,
                                       int attempt_index)
{
  return {.step = static_cast<std::uint64_t>(step_index),
          .attempt = static_cast<std::uint64_t>(attempt_index),
          .start = history.time(),
          .end = history.time() + history.dt(),
          .dt = history.dt()};
}

/// The candidate-stage observation of a converged backward-Euler attempt
/// on the live solution of @p history, as the time loop issues it (also
/// the conservative-phase fixture's candidate stage): the backward-Euler
/// level of historyAttempt with the stage stamp of the system's mesh.
ts::CandidateStageObservation backwardEulerObservation(
    const svmp::FE::systems::FESystem& system,
    const ts::TimeHistory& history,
    int step_index,
    int attempt_index)
{
  return ts::test::issuedObservation(
      ts::test::issuedEndpointLevel(
          ts::SchemeKind::BackwardEuler,
          historyAttempt(history, step_index, attempt_index)),
      {}, &history.u(), &history.uDot(),
      svmp::FE::systems::record_support::captureOperatorStageGeometry(
          system.meshAccess()));
}

/// The lines @p emit prints after the console stream is set to its default
/// precision, then the console line that shows the precision it left.
template <class Emit>
std::vector<std::string> linesFromDefaultPrecision(Emit&& emit)
{
  // An assembly reports the process memory in builds with assembly timing:
  // a host measurement, not a record of the participant.
  return svmp::FE::test::withoutDiagnostics(
      svmp::FE::test::capturedLogLinesAfterPrecisionChange(
          std::forward<Emit>(emit), svmp::FE::test::kDefaultConsolePrecision),
      {"process_memory"});
}

/// The channels a complete energy record reads beyond the recorder golden's
/// active-volume energy: the active-volume dissipation, the exterior-pressure
/// power and the endpoint functional power.
void declareCompleteEnergyChannels(
    RecorderGoldenFixture::Declaration& declaration)
{
  declaration =
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(std::move(declaration))
          .enable("active_volume_dissipation")
          .coefficient("dynamic_viscosity", Real{0.5})
          .enable("external_pressure_power")
          .coefficient("external_pressure", Real{2.5})
          .enable("endpoint_functional_power")
          .select(fs::FreeSurfaceCapillaryBalanceMethod::DiscreteEnergyVolumeStationarity,
                  fs::FreeSurfaceCapillaryBalanceQualification::PrerequisiteOnly)
          .build();
  declaration.owner = "ApplicationDriverLevelSetWorkflows.EnergyGolden";
}

/// The recorder golden (RecorderGoldenFixture) with every channel a complete
/// energy record reads and the residual-work and boundary declarations
/// above, in a run whose history holds the previous state (velocity (1, 0))
/// before step 1; the accepted state is its solution (velocity (2, -1)).
struct CompleteEnergyGoldenRun : RecorderGoldenFixture, ParticipantRun {
  CompleteEnergyGoldenRun()
      : RecorderGoldenFixture(declareCompleteEnergyChannels,
                              declareWorkAndBoundaryEnergy)
  {
    start(sim);
    primeHistory(previous_solution);
  }

  /// One accepted maintenance transaction of step 1 (attempt 2): a transport
  /// row that leaves the accepted state unchanged, with the values the
  /// maintenance producer evaluates there.
  [[nodiscard]] application::core::MaintenanceSubstageLedger
  acceptedStepMaintenance()
  {
    const std::span<const Real> state(solution.data(), solution.size());
    const auto values =
        levelSetMaintenanceInterfaceValues(sim, state, 0.05, 0.05, nullptr);
    application::core::MaintenanceSubstageLedger maintenance(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
    maintenance.beginTransaction(
        application::core::MaintenanceLedgerTransaction{
            .transaction_id = 1u,
            .step = 1u,
            .attempt = 2u,
            .time = 0.05,
            .dt = 0.05,
            .declared_stage = application::core::LevelSetMaintenanceScheduleStage::
                ProspectiveAcceptedEndpoint,
        });
    maintenance.stageRow(
        application::core::MaintenanceSubstage::Transport,
        state_revision, state_revision, values, values);
    maintenance.commitTransaction();
    return maintenance;
  }
};

/// The residual-work declarations above without a declared functional: the
/// participant stages and publishes residual work, and has no functional or
/// complete energy record to print.  The velocity is (1, 0) before the step
/// and (2, -1) after it.
struct ResidualWorkGoldenRun : RunComponents, ParticipantRun {
  std::vector<Real> previous;
  std::vector<Real> accepted;

  ResidualWorkGoldenRun()
  {
    auto mesh = makeWorkflowBiquadraticQuadMesh();
    auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
        svmp::FE::ElementType::Quad4, /*order=*/2);
    auto velocity_space =
        std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
    auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
    const auto velocity = system->addField(svmp::FE::systems::FieldSpec{
        .name = "Velocity", .space = velocity_space, .components = 2});
    declareWorkAndBoundaryEnergy(*system, velocity, *velocity_space);
    system->setup({});
    std::vector<Real> velocity_values(mesh->n_vertices() * 2u, 0.0);
    std::vector<Real> previous_velocity_values(mesh->n_vertices() * 2u, 0.0);
    for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
      velocity_values[2u * vertex] = 2.0;
      velocity_values[2u * vertex + 1u] = -1.0;
      previous_velocity_values[2u * vertex] = 1.0;
    }
    accepted.assign(
        static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
    previous = accepted;
    writeWorkflowFieldSlice(
        *system, velocity,
        projectWorkflowVertexValues(*system, velocity, velocity_values, 2u,
                                    "residual work golden velocity"),
        accepted);
    writeWorkflowFieldSlice(
        *system, velocity,
        projectWorkflowVertexValues(*system, velocity,
                                    previous_velocity_values, 2u,
                                    "residual work golden previous velocity"),
        previous);
    sim.primary_mesh = mesh;
    sim.fe_system = std::move(system);
    start(sim);
    primeHistory(previous);
  }
};

/// Surface energy 2^53 and Young-wall energy -(2^53 - 1): each interface's
/// surface + wall is exactly 1, while their sums over interfaces round.
constexpr Real kCancellingArea = 0x1p53;
constexpr Real kCancellingWallArea = 0x1p53 - 1.0;
/// cos(1e-9) is 1 in double precision, so the Young-wall energy of a wall
/// of area A at tension 1 is exactly -A.
constexpr Real kNearlyWettingAngle = 1.0e-9;

/// Three declared interfaces of one level set (declarations and accepted
/// groups of the functional records only, without forms), whose accepted
/// group at step 7 cancels: interfaces 701 (the owner of the active-volume
/// energies) and 703 have surface energy 2^53 and a wall of Young-wall
/// energy -(2^53 - 1); interface 705 has surface energy 1.5 and no wall.
/// Per interface, surface + wall is 1, 1 and 1.5 (sum 3.5); per channel, the
/// surface energies sum to 2^54 and the wall energies to -(2^54 - 2) (sum 2).
struct CancellingGroupRun : RunComponents, ParticipantRun {
  svmp::FE::FieldId phi{svmp::FE::INVALID_FIELD_ID};
  svmp::FE::FieldId velocity{svmp::FE::INVALID_FIELD_ID};

  CancellingGroupRun()
  {
    auto mesh = makeWorkflowBiquadraticQuadMesh();
    auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
        svmp::FE::ElementType::Quad4, /*order=*/1);
    auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
    phi = system->addField(svmp::FE::systems::FieldSpec{
        .name = "phi", .space = scalar_space, .components = 1});
    velocity = system->addField(svmp::FE::systems::FieldSpec{
        .name = "Velocity",
        .space = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2),
        .components = 2});
    for (const int marker : {701, 703, 705}) {
      svmp::Physics::test::declareFunctionalGroup(*system, declaration(marker));
    }
    system->setup({});
    sim.primary_mesh = mesh;
    sim.fe_system = std::move(system);
    start(sim);
  }

  [[nodiscard]] svmp::FE::level_set::FunctionalGroupDeclaration declaration(
      int marker) const
  {
    svmp::Physics::test::FunctionalGroupDeclarationBuilder builder(
        marker, phi, "cancelling_" + std::to_string(marker),
        "ApplicationDriverLevelSetWorkflows.CancellingGroup");
    builder.velocityField(marker == 701 ? velocity : svmp::FE::INVALID_FIELD_ID)
        .side(CutIntegrationSide::Negative)
        .coefficient("surface_tension", Real{1.0});
    if (marker != 705) {
      builder.wall(11, kNearlyWettingAngle);
    }
    if (marker == 701) {
      builder.enable("active_volume_energy")
          .coefficient("density", Real{2.0})
          .coefficient("gravitational_acceleration", std::array<Real, 3>{0.0, -1.0, 0.0})
          .coefficient("gravitational_reference_point", std::array<Real, 3>{0.0, 0.0, 0.0});
    }
    return builder.build();
  }

  /// The accepted record of interface @p marker in the group.
  [[nodiscard]] svmp::FE::level_set::FunctionalGroupRecord state(
      int marker) const
  {
    const std::uint64_t snapshot = 800u + static_cast<std::uint64_t>(marker);
    svmp::Physics::test::FunctionalGroupRecordBuilder result(
        declaration(marker),
        svmp::FE::interfaces::LevelSetGeometryRevision{
            .source_id = "field:" + std::to_string(phi),
            .domain_id = "cancelling_" + std::to_string(marker),
            .interface_marker = marker,
            .isovalue = 0.0,
            .source_layout_revision = 3u,
            .source_value_revision = 4u,
            .mesh_geometry_revision = 5u,
            .mesh_topology_revision = 6u,
            .ownership_revision = 7u,
            .numbering_revision = 8u,
            .quadrature_policy_key = 9u,
            .snapshot_revision_key = snapshot,
        },
        /*cut_topology_revision=*/900u + static_cast<std::uint64_t>(marker));
    Real liquid_gas_area = Real{1.5};
    Real young_wall_energy = 0.0;
    result.set("liquid_volume", Real{0.25});
    if (marker != 705) {
      result.boundary(11)
          .set("wall_wetted_area", kCancellingWallArea)
          .set("wall_contact_measure", Real{0.5})
          .set("wall_young_energy", -kCancellingWallArea);
      liquid_gas_area = kCancellingArea;
      young_wall_energy = -kCancellingWallArea;
      result.set("wetted_wall_area", kCancellingWallArea)
          .set("contact_measure", Real{0.5})
          .set("young_wall_energy", young_wall_energy);
    }
    result.set("liquid_gas_area", liquid_gas_area)
        .set("liquid_gas_surface_energy", liquid_gas_area)
        .set("total_potential", liquid_gas_area + young_wall_energy);
    if (marker == 701) {
      result.group("active_volume_energy")
          .set("active_volume_qpoints", 4u)
          .set("active_volume_liquid_measure", Real{0.25})
          .set("kinetic_energy", Real{0.5})
          .set("gravitational_energy", Real{-0.125})
          .set("gravitational_potential_power", Real{0.25})
          .set("active_volume_total_energy", Real{0.5} + Real{-0.125});
    }
    return result.build();
  }
};

} // namespace energy_golden

} // namespace
#endif

// Byte goldens of the energy participant's records through one
// backward-Euler step with a retry (F0.5): map entries R2.133 (residual work
// stage: staged, discarded, accepted), R2.132 (the complete energy record,
// rejected for attempt 1 and accepted for attempt 2) with R2.131 (its channel
// sources), R2.135 and R2.139 (the accepted-step maintenance account and its
// physical endpoint channels), R2.145 and R2.146 (the maintenance endpoint
// against the accepted endpoint), with the functional records the recorder
// prints between them (R2.6, R2.12).  The participant's methods are called
// in the driver's order on the recorder golden's interface, with one
// produced residual-work channel; the maintenance transaction is a transport
// row that leaves the accepted state unchanged.  Each call starts from the
// console stream's default precision, and the console line after it shows
// the precision the call leaves: 17 digits after each call that prints a
// record of the participant (staged, discarded, rejected, published), the
// default after the baseline and the maintenance account.
TEST(ApplicationDriverLevelSetWorkflows,
     EnergyParticipantRecordsOfAStepWithARetryKeepTheirBytes)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  using energy_golden::linesFromDefaultPrecision;
  energy_golden::CompleteEnergyGoldenRun run;
  auto& h = run.history();
  energy_golden::EnergyParticipant energy(
      run.context(ts::SchemeKind::BackwardEuler, "backward_euler"), energy_golden::energySources());
  ASSERT_TRUE(energy.complete_balance_available);
  const auto observation = [&](int attempt_index) {
    return energy_golden::backwardEulerObservation(*run.sim.fe_system, h, 1,
                                                   attempt_index);
  };

  const auto baseline =
      linesFromDefaultPrecision([&] { energy.recordInitialBaseline(h); });
  // Attempt 1 of step 1 is staged, discarded and rejected; attempt 2 is
  // staged and accepted.
  energy.requireNoResidualWorkStageAtStepStart();
  energy.beginAttempt(h);
  scatterFeOrderedSolution(h.u(), run.solution);
  const auto staged = linesFromDefaultPrecision(
      [&] { energy.onCandidateStage(observation(0)); });
  const auto discarded =
      linesFromDefaultPrecision([&] { energy.discardCandidate(); });
  const auto rejected = linesFromDefaultPrecision([&] {
    energy.recordRejectedAttempt(
        h, ts::StepRejectReason::NonlinearSolveFailed);
  });
  EXPECT_EQ(energy.ledger.rejectedAttempts().size(), 1u);
  energy.requireNoResidualWorkStageAtStepStart();
  energy.beginAttempt(h);
  const auto restaged = linesFromDefaultPrecision(
      [&] { energy.onCandidateStage(observation(1)); });
  energy.requireStagedResidualWorkForAcceptance(h, 2u);
  energy.requireStagedResidualWorkAtCommitReady(h, 2u);
  h.acceptStep(h.dt());
  ASSERT_EQ(h.stepIndex(), 1);
  energy.requireAcceptedResidualWorkStage(h);
  energy.bindAcceptedEndpoint(h);
  const auto maintenance = run.acceptedStepMaintenance();
  const auto account = linesFromDefaultPrecision([&] {
    energy.recordAcceptedStepMaintenanceAccount(h, maintenance, 0u, 0u, 2u);
  });
  const auto published =
      linesFromDefaultPrecision([&] { energy.publishAcceptedEnergy(h); });
  EXPECT_EQ(energy.ledger.acceptedAttempts().size(), 1u);

  const std::vector<std::string> expected_baseline{
      "[INFO] FunctionalRecords: accepted free-surface functionals "
          "diagnostic=free_surface_discrete_functional_history accepted_step=0 accepted_time=0 dt=0 "
          "pre_maintenance_endpoint_state_revision=2893168374572038224 state_revision=2893168374572038224 "
          "extension_map_revision_available=false extension_map_revision=0 interface_marker=707 "
          "level_set_field=0 velocity_field=1 capillary_balance_method=discrete_energy_volume_stationarity "
          "capillary_balance_qualification=prerequisite_only geometry_source_id='field:0' "
          "geometry_domain_id='functional_interface' geometry_isovalue=0 source_layout_revision=2 "
          "source_value_revision=1 mesh_geometry_revision=2 mesh_topology_revision=4 ownership_revision=0 "
          "numbering_revision=4 quadrature_policy_key=2272921290413692836 "
          "snapshot_revision=15071409561667923068 cut_topology_revision=4585104538675855035 "
          "geometry_pruning_occurred=false liquid_side=Negative surface_tension=0.65 volume_multiplier=0 "
          "liquid_volume=0.25 liquid_gas_area=1 wetted_wall_area=0 contact_measure=0 "
          "liquid_gas_surface_energy=0.65 young_wall_energy=0 volume_constraint_potential=0 "
          "total_potential=0.65 wall_count=0 owner='ApplicationDriverLevelSetWorkflows.EnergyGolden' "
          "endpoint_liquid_volume_power=1 endpoint_liquid_gas_area_power=0 endpoint_wetted_wall_area_power=0 "
          "endpoint_liquid_gas_surface_energy_power=0 endpoint_young_wall_energy_power=0 "
          "endpoint_volume_constraint_power=0 endpoint_total_functional_power=0 active_volume_qpoints=6 "
          "active_volume_liquid_measure=0.25 kinetic_energy=0.25 gravitational_energy=0.25 "
          "gravitational_potential_power=0 active_volume_total_energy=0.5 active_volume_dissipation_qpoints=6 "
          "active_volume_dissipation_liquid_measure=0.25 bulk_viscous_dissipation_rate=4.6607504654171113e-32 "
          "exterior_pressure_surface_qpoints=2 exterior_pressure_surface_area=1 "
          "exterior_pressure_outward_liquid_flux_rate=1 exterior_pressure=2.5 exterior_pressure_power=-2.5 "
          "energy_law_previous_velocity_revision=1346415707148826007 "
          "energy_law_endpoint_velocity_revision=1346415707148826007 "
          "energy_law_kinetic_before_on_sample_domain=0.25 energy_law_kinetic_after=0.25 "
          "energy_law_kinetic_change_on_sample_domain=0 energy_law_step_integrated_inertia_work=0 "
          "energy_law_time_discretization_loss=0 energy_law_kinetic_identity_residual=0",
      "[INFO] AcceptedFunctionalRecorder: declared functional absolute masses "
          "diagnostic=functional_absolute_mass accepted_step=0 interface_marker=707 liquid_volume=0.25 "
          "liquid_gas_area=1 liquid_gas_surface_energy=0.65 kinetic_energy=0.25 gravitational_energy=0.25 "
          "gravitational_potential_power=0 bulk_viscous_dissipation_rate=4.6607504654171113e-32 "
          "external_pressure_power=2.5 liquid_volume_flux=1 liquid_gas_area_rate=0 liquid_volume_rate=1 "
          "kinetic_energy_before_on_sample_domain=0.25 time_discretization_loss=0",
      svmp::FE::test::kConsoleLineAtDefaultPrecision,
  };
  const std::vector<std::string> expected_staged{
      "[INFO] LevelSetEnergyParticipant: residual work stage diagnostic=free_surface_residual_work_stage "
          "status=staged step=1 attempt_index=0 time=0.05 dt=0.05 algebraic_state_revision=9137140031915180080 "
          "convection_work=-2.999999999999999 pressure_continuity_work=0 nonconservative_body_force_work=0 "
          "weak_boundary_work=0 vms_pspg_work=0 cut_stabilization_work=0 ghost_penalty_work=0 "
          "accepted_state_contribution=staged_not_published",
      svmp::FE::test::kConsoleLineAfterPrecisionChange,
  };
  const std::vector<std::string> expected_discarded{
      "[INFO] LevelSetEnergyParticipant: residual work stage diagnostic=free_surface_residual_work_stage "
          "status=discarded step=1 attempt_index=0 accepted_state_convection_work=0 "
          "accepted_state_pressure_continuity_work=0 accepted_state_nonconservative_body_force_work=0 "
          "accepted_state_weak_boundary_work=0 accepted_state_vms_pspg_work=0 "
          "accepted_state_cut_stabilization_work=0 accepted_state_ghost_penalty_work=0",
      svmp::FE::test::kConsoleLineAfterPrecisionChange,
  };
  const std::vector<std::string> expected_rejected{
      "[INFO] LevelSetEnergyParticipant: complete energy record "
          "diagnostic=free_surface_complete_energy_record status=rejected transaction_id=1 step=1 attempt=1 "
          "time_before=0 time_after=0.05 dt=0.05 temporal_scheme=backward_euler "
          "time_loop_rejection_reason=NonlinearSolveFailed ledger_rejection_reason=nonlinear_solve_failure "
          "algebraic_state_revision_before=2893168374572038224 "
          "snapshot_set_revision_before=11989716653797592680 "
          "mesh_topology_set_revision_before=13726351510862537522 "
          "cut_topology_set_revision_before=17640211728268170462 extension_map_revision_before_available=false "
          "extension_map_revision_before=0 physical_endpoint_metadata_available=false "
          "topology_event_endpoint_metadata_available=false topology_change_mapped_to_preaccept=false "
          "balance_staged=false trial_balance_values_available=false accepted_stored_energy_change=0 "
          "accepted_physical_stored_energy_change=0 accepted_maintenance_stored_energy_change=0 "
          "accepted_integrated_physical_dissipation=0 accepted_external_work=0 accepted_numerical_work=0 "
          "accepted_balance_residual=0 accepted_history_contiguous=true complete_energy_attempt_connected=true",
      svmp::FE::test::kConsoleLineAfterPrecisionChange,
  };
  const std::vector<std::string> expected_restaged{
      "[INFO] LevelSetEnergyParticipant: residual work stage diagnostic=free_surface_residual_work_stage "
          "status=staged step=1 attempt_index=1 time=0.05 dt=0.05 algebraic_state_revision=9137140031915180080 "
          "convection_work=-2.999999999999999 pressure_continuity_work=0 nonconservative_body_force_work=0 "
          "weak_boundary_work=0 vms_pspg_work=0 cut_stabilization_work=0 ghost_penalty_work=0 "
          "accepted_state_contribution=staged_not_published",
      svmp::FE::test::kConsoleLineAfterPrecisionChange,
  };
  const std::vector<std::string> expected_account{
      "[INFO] LevelSetMaintenanceWorkLedger: accepted-step energy account "
          "diagnostic=level_set_maintenance_accepted_step_energy step=1 attempt=2 time=0.05 dt=0.05 "
          "transaction_count=1 row_count=1 physical_transport_excluded_from_numerical_maintenance=true "
          "transport_row_count=1 transport_modeled_energy_available=true "
          "accepted_transport_modeled_energy_change=0 limiting_row_count=0 "
          "limiting_modeled_energy_available=false accepted_limiting_modeled_energy_change=0 "
          "reinitialization_row_count=0 reinitialization_modeled_energy_available=false "
          "accepted_reinitialization_modeled_energy_change=0 geometry_reconciliation_row_count=0 "
          "geometry_reconciliation_modeled_energy_available=false "
          "accepted_geometry_reconciliation_modeled_energy_change=0 global_correction_row_count=0 "
          "global_correction_modeled_energy_available=false accepted_global_correction_modeled_energy_change=0 "
          "numerical_maintenance_total_row_count=0 numerical_maintenance_total_modeled_energy_available=false "
          "accepted_numerical_maintenance_total_modeled_energy_change=0 maintenance_start_available=true "
          "maintenance_start_algebraic_state_revision=9137140031915180080 "
          "maintenance_start_snapshot_set_revision=11989716653797592680 "
          "maintenance_start_mesh_topology_set_revision=13726351510862537522 "
          "maintenance_start_cut_topology_set_revision=17640211728268170462 "
          "maintenance_start_extension_map_revision=0 maintenance_start_modeled_energy_available=true "
          "maintenance_start_gravitational_potential_power_available=true "
          "maintenance_start_surface_wall_potential_power_available=true "
          "maintenance_start_bulk_viscous_dissipation_available=true "
          "maintenance_start_external_pressure_power_available=true maintenance_start_kinetic_energy=1.25 "
          "maintenance_start_gravitational_energy=0.25 maintenance_start_gravitational_potential_power=-0.5 "
          "maintenance_start_liquid_gas_surface_energy=0.65 maintenance_start_solid_liquid_wall_energy=0 "
          "maintenance_start_surface_wall_potential_power=0 "
          "maintenance_start_volume_constraint_potential_power=0 "
          "maintenance_start_bulk_viscous_dissipation_rate=2.3547703453374605e-31 "
          "maintenance_start_external_pressure_power=-5 maintenance_start_modeled_stored_energy=2.15 "
          "post_transport_available=true post_transport_algebraic_state_revision=9137140031915180080 "
          "post_transport_snapshot_set_revision=11989716653797592680 "
          "post_transport_mesh_topology_set_revision=13726351510862537522 "
          "post_transport_cut_topology_set_revision=17640211728268170462 "
          "post_transport_extension_map_revision=0 post_transport_modeled_energy_available=true "
          "post_transport_gravitational_potential_power_available=true "
          "post_transport_surface_wall_potential_power_available=true "
          "post_transport_bulk_viscous_dissipation_available=true "
          "post_transport_external_pressure_power_available=true post_transport_kinetic_energy=1.25 "
          "post_transport_gravitational_energy=0.25 post_transport_gravitational_potential_power=-0.5 "
          "post_transport_liquid_gas_surface_energy=0.65 post_transport_solid_liquid_wall_energy=0 "
          "post_transport_surface_wall_potential_power=0 post_transport_volume_constraint_potential_power=0 "
          "post_transport_bulk_viscous_dissipation_rate=2.3547703453374605e-31 "
          "post_transport_external_pressure_power=-5 post_transport_modeled_stored_energy=2.15 "
          "maintenance_end_available=true maintenance_end_algebraic_state_revision=9137140031915180080 "
          "maintenance_end_snapshot_set_revision=11989716653797592680 "
          "maintenance_end_mesh_topology_set_revision=13726351510862537522 "
          "maintenance_end_cut_topology_set_revision=17640211728268170462 "
          "maintenance_end_extension_map_revision=0 maintenance_end_modeled_energy_available=true "
          "maintenance_end_gravitational_potential_power_available=true "
          "maintenance_end_surface_wall_potential_power_available=true "
          "maintenance_end_bulk_viscous_dissipation_available=true "
          "maintenance_end_external_pressure_power_available=true maintenance_end_kinetic_energy=1.25 "
          "maintenance_end_gravitational_energy=0.25 maintenance_end_gravitational_potential_power=-0.5 "
          "maintenance_end_liquid_gas_surface_energy=0.65 maintenance_end_solid_liquid_wall_energy=0 "
          "maintenance_end_surface_wall_potential_power=0 maintenance_end_volume_constraint_potential_power=0 "
          "maintenance_end_bulk_viscous_dissipation_rate=2.3547703453374605e-31 "
          "maintenance_end_external_pressure_power=-5 maintenance_end_modeled_stored_energy=2.15 "
          "physical_transport_endpoint_residual_available=true physical_transport_endpoint_residual=0 "
          "numerical_maintenance_endpoint_residual_available=false numerical_maintenance_endpoint_residual=0 "
          "complete_time_discrete_energy_identity=false",
      "[INFO] LevelSetEnergyBalance: maintenance physical endpoint channels "
          "diagnostic=level_set_maintenance_physical_endpoint_channels step=1 attempt=2 time=0.05 dt=0.05 "
          "preceding_accepted_step=0 preceding_accepted_time=0 preceding_state_revision=2893168374572038224 "
          "preceding_snapshot_set_revision=11989716653797592680 "
          "preceding_mesh_topology_set_revision=13726351510862537522 "
          "preceding_cut_topology_set_revision=17640211728268170462 "
          "preceding_extension_map_revision_available=false preceding_extension_map_revision=0 "
          "preceding_functional_count=1 preceding_surface_wall_energy=0.65 "
          "post_transport_algebraic_state_revision=9137140031915180080 "
          "post_transport_snapshot_set_revision=11989716653797592680 "
          "post_transport_mesh_topology_set_revision=13726351510862537522 "
          "post_transport_cut_topology_set_revision=17640211728268170462 "
          "post_transport_extension_map_revision=0 active_volume_owner_available=true "
          "active_volume_owner_interface_marker=707 preceding_gravitational_energy_available=true "
          "preceding_gravitational_energy=0.25 surface_wall_energy_change_available=true "
          "surface_wall_energy_change=0 surface_transport_coupling_work_available=true "
          "surface_transport_coupling_work=0 gravitational_energy_change_available=true "
          "gravitational_energy_change=0 gravitational_transport_coupling_work_available=true "
          "gravitational_transport_coupling_work=0.025 bulk_viscous_dissipation_rate_available=true "
          "bulk_viscous_dissipation_rate=2.3547703453374605e-31 external_pressure_work_available=true "
          "external_pressure_work=-0.25 convection_work_available=true convection_work=-2.999999999999999 "
          "pressure_continuity_work_available=true pressure_continuity_work=0 "
          "nonconservative_body_force_work_available=true nonconservative_body_force_work=0 "
          "weak_boundary_work_available=true weak_boundary_work=0 vms_pspg_work_available=true vms_pspg_work=0 "
          "cut_stabilization_work_available=true cut_stabilization_work=0 ghost_penalty_work_available=true "
          "ghost_penalty_work=0 complete_energy_record_connected=false",
      svmp::FE::test::kConsoleLineAtDefaultPrecision,
  };
  const std::vector<std::string> expected_published{
      "[INFO] LevelSetEnergyParticipant: maintenance-to-accepted endpoint connection "
          "diagnostic=level_set_maintenance_accepted_endpoint_connection step=1 attempt=2 "
          "maintenance_endpoint_available=true "
          "maintenance_endpoint_algebraic_state_revision=9137140031915180080 "
          "accepted_endpoint_algebraic_state_revision=9137140031915180080 "
          "accepted_endpoint_matches_maintenance_end=true "
          "accepted_endpoint_match_scope=algebraic_state_revision_only "
          "subsequent_state_change_requires_separate_work=false complete_energy_record_connected=false",
      "[INFO] FunctionalRecords: accepted free-surface functionals "
          "diagnostic=free_surface_discrete_functional_history accepted_step=1 accepted_time=0.05 dt=0.05 "
          "pre_maintenance_endpoint_state_revision=9137140031915180080 state_revision=9137140031915180080 "
          "extension_map_revision_available=false extension_map_revision=0 interface_marker=707 "
          "level_set_field=0 velocity_field=1 capillary_balance_method=discrete_energy_volume_stationarity "
          "capillary_balance_qualification=prerequisite_only geometry_source_id='field:0' "
          "geometry_domain_id='functional_interface' geometry_isovalue=0 source_layout_revision=2 "
          "source_value_revision=1 mesh_geometry_revision=2 mesh_topology_revision=4 ownership_revision=0 "
          "numbering_revision=4 quadrature_policy_key=2272921290413692836 "
          "snapshot_revision=15071409561667923068 cut_topology_revision=4585104538675855035 "
          "geometry_pruning_occurred=false liquid_side=Negative surface_tension=0.65 volume_multiplier=0 "
          "liquid_volume=0.25 liquid_gas_area=1 wetted_wall_area=0 contact_measure=0 "
          "liquid_gas_surface_energy=0.65 young_wall_energy=0 volume_constraint_potential=0 "
          "total_potential=0.65 wall_count=0 owner='ApplicationDriverLevelSetWorkflows.EnergyGolden' "
          "endpoint_liquid_volume_power=2 endpoint_liquid_gas_area_power=0 endpoint_wetted_wall_area_power=0 "
          "endpoint_liquid_gas_surface_energy_power=0 endpoint_young_wall_energy_power=0 "
          "endpoint_volume_constraint_power=0 endpoint_total_functional_power=0 active_volume_qpoints=6 "
          "active_volume_liquid_measure=0.25 kinetic_energy=1.25 gravitational_energy=0.25 "
          "gravitational_potential_power=-0.5 active_volume_total_energy=1.5 "
          "active_volume_dissipation_qpoints=6 active_volume_dissipation_liquid_measure=0.25 "
          "bulk_viscous_dissipation_rate=2.3547703453374605e-31 exterior_pressure_surface_qpoints=2 "
          "exterior_pressure_surface_area=1 exterior_pressure_outward_liquid_flux_rate=2 exterior_pressure=2.5 "
          "exterior_pressure_power=-5 energy_law_previous_velocity_revision=1346415707148826007 "
          "energy_law_endpoint_velocity_revision=5546723351392402615 "
          "energy_law_kinetic_before_on_sample_domain=0.25 energy_law_kinetic_after=1.25 "
          "energy_law_kinetic_change_on_sample_domain=1 energy_law_step_integrated_inertia_work=1.5 "
          "energy_law_time_discretization_loss=0.5 "
          "energy_law_kinetic_identity_residual=-2.7755575615628914e-16 "
          "energy_law_kinetic_after_on_sample_domain=1.25 energy_law_energy_after=1.2500000000000002 "
          "energy_law_energy_before=0.25000000000000006 energy_law_remainder=0.5000000000000001 "
          "energy_law_pairing_sum_square=1.625 energy_law_pairing_difference_square=0.125 "
          "energy_law_identity_left=1.875 energy_law_kinetic_transport_input=0.25 energy_law_sample_qpoints=6",
      "[INFO] AcceptedFunctionalRecorder: declared functional absolute masses "
          "diagnostic=functional_absolute_mass accepted_step=1 interface_marker=707 liquid_volume=0.25 "
          "liquid_gas_area=1 liquid_gas_surface_energy=0.65 kinetic_energy=1.25 gravitational_energy=0.25 "
          "gravitational_potential_power=0.5 bulk_viscous_dissipation_rate=2.3547703453374605e-31 "
          "external_pressure_power=5 liquid_volume_flux=2 liquid_gas_area_rate=2.220446049250313e-16 "
          "liquid_volume_rate=2 kinetic_energy_before_on_sample_domain=0.25 "
          "time_discretization_loss=0.5000000000000001",
      "[INFO] LevelSetEnergyParticipant: maintenance-to-current functional endpoint "
          "diagnostic=level_set_maintenance_current_functional_endpoint step=1 attempt=2 "
          "maintenance_algebraic_state_revision=9137140031915180080 "
          "current_algebraic_state_revision=9137140031915180080 algebraic_revision_matches=true "
          "maintenance_snapshot_set_revision=11989716653797592680 "
          "current_snapshot_set_revision=11989716653797592680 snapshot_revision_matches=true "
          "maintenance_mesh_topology_set_revision=13726351510862537522 "
          "current_mesh_topology_set_revision=13726351510862537522 mesh_topology_revision_matches=true "
          "maintenance_cut_topology_set_revision=17640211728268170462 "
          "current_cut_topology_set_revision=17640211728268170462 cut_topology_revision_matches=true "
          "cut_topology_source=accepted_functional_state maintenance_extension_map_revision_available=false "
          "current_extension_map_revision_available=false maintenance_extension_map_revision=0 "
          "current_extension_map_revision=0 extension_revision_matches=true "
          "kinetic_energy_change_available=true kinetic_energy_change=0 "
          "gravitational_energy_change_available=true gravitational_energy_change=0 "
          "liquid_gas_surface_energy_change=0 solid_liquid_wall_energy_change=0 "
          "modeled_stored_energy_change_available=true modeled_stored_energy_change=0 "
          "unclassified_post_maintenance_work_required=false stored_energy_endpoint_match_available=true "
          "stored_energy_endpoint_match=true complete_energy_record_connected=false",
      "[INFO] LevelSetEnergyParticipant: complete energy record "
          "diagnostic=free_surface_complete_energy_record status=accepted transaction_id=2 step=1 attempt=2 "
          "time_before=0 time_after=0.05 dt=0.05 temporal_scheme=backward_euler physical_evaluation_time=0.05 "
          "physical_evaluation_stage_fraction=1 algebraic_state_revision_before=2893168374572038224 "
          "physical_endpoint_algebraic_state_revision=9137140031915180080 "
          "algebraic_state_revision_after=9137140031915180080 snapshot_set_revision_before=11989716653797592680 "
          "physical_endpoint_snapshot_set_revision=11989716653797592680 "
          "snapshot_set_revision_after=11989716653797592680 "
          "mesh_topology_set_revision_before=13726351510862537522 "
          "physical_endpoint_mesh_topology_set_revision=13726351510862537522 "
          "mesh_topology_set_revision_after=13726351510862537522 "
          "cut_topology_set_revision_before=17640211728268170462 "
          "physical_endpoint_cut_topology_set_revision=17640211728268170462 "
          "cut_topology_set_revision_after=17640211728268170462 extension_map_revision_present=false "
          "geometry_pruning_occurred=false kinetic_energy_before=0.25 kinetic_energy_physical_endpoint=1.25 "
          "kinetic_energy_after=1.25 gravitational_energy_before=0.25 "
          "gravitational_energy_physical_endpoint=0.25 gravitational_energy_after=0.25 "
          "liquid_gas_surface_energy_before=0.65 liquid_gas_surface_energy_physical_endpoint=0.65 "
          "liquid_gas_surface_energy_after=0.65 solid_liquid_wall_energy_before=0 "
          "solid_liquid_wall_energy_physical_endpoint=0 solid_liquid_wall_energy_after=0 "
          "gas_or_compressibility_energy_before=0 gas_or_compressibility_energy_physical_endpoint=0 "
          "gas_or_compressibility_energy_after=0 gas_energy_applicability=not_applicable "
          "bulk_viscous_dissipation_rate=2.3547703453374605e-31 navier_slip_dissipation_rate=0 "
          "line_friction_dissipation_rate=0 external_pressure_work=-0.25 external_body_force_work=0 "
          "external_imposed_traction_work=0 external_open_boundary_flux_work=0 "
          "numerical_time_discretization_work=-0.5 numerical_kinetic_domain_transport_work=0 "
          "numerical_gravitational_transport_coupling_work=0.025 numerical_convection_work=-2.999999999999999 "
          "numerical_pressure_continuity_work=0 numerical_surface_transport_coupling_work=0 "
          "numerical_weak_boundary_work=0 numerical_vms_pspg_work=0 numerical_cut_stabilization_work=0 "
          "numerical_ghost_penalty_work=0 numerical_aggregation_work=0 numerical_extension_work=0 "
          "numerical_pruning_work=0 numerical_limiting_work=0 numerical_redistancing_work=0 "
          "numerical_local_reconciliation_work=0 numerical_global_correction_work=0 stored_energy_change=1 "
          "physical_stored_energy_change=1 maintenance_stored_energy_change=0 "
          "integrated_physical_dissipation=1.1773851726687303e-32 external_work=-0.25 "
          "numerical_work=-3.474999999999999 accepted_balance_residual=4.725 aggregation_present=false "
          "aggregation_neutral=true aggregation_rooted_row_count=0 aggregation_installed_pin_count=0 "
          "aggregation_maximum_constraint_residual=0 accepted_history_contiguous=true "
          "complete_energy_record_connected=true",
      "[INFO] LevelSetEnergyParticipant: complete energy channel sources "
          "diagnostic=free_surface_complete_energy_channel_sources status=accepted transaction_id=2 step=1 "
          "attempt=2 stored_kinetic_applicability=produced "
          "stored_kinetic_owner=\"FreeSurfaceGeometrySnapshot.active_volume_energy\" "
          "stored_gravitational_applicability=produced "
          "stored_gravitational_owner=\"FreeSurfaceGeometrySnapshot.active_volume_energy\" "
          "stored_liquid_gas_surface_applicability=produced "
          "stored_liquid_gas_surface_owner=\"FreeSurfaceGeometrySnapshot.discrete_functional\" "
          "stored_solid_liquid_wall_applicability=produced "
          "stored_solid_liquid_wall_owner=\"FreeSurfaceGeometrySnapshot.discrete_functional\" "
          "stored_gas_or_compressibility_applicability=not_applicable "
          "stored_gas_or_compressibility_owner=\"OnePhaseLiquidPrescribedExteriorPressure.gas_energy\" "
          "dissipation_bulk_viscous_applicability=produced "
          "dissipation_bulk_viscous_owner=\"FreeSurfaceGeometrySnapshot.active_volume_dissipation\" "
          "dissipation_navier_slip_applicability=not_applicable "
          "dissipation_navier_slip_owner=\"FreeSurfaceGeometrySnapshot.contact_stage_navier_slip\" "
          "dissipation_line_friction_applicability=not_applicable "
          "dissipation_line_friction_owner=\"FreeSurfaceGeometrySnapshot.contact_stage_line_friction\" "
          "external_pressure_applicability=produced "
          "external_pressure_owner=\"FreeSurfaceGeometrySnapshot.external_pressure_power\" "
          "external_body_force_applicability=not_applicable "
          "external_body_force_owner=\"energy.body_force\" "
          "external_imposed_traction_applicability=not_applicable "
          "external_imposed_traction_owner=\"energy.closed_boundary.imposed_traction\" "
          "external_open_boundary_flux_applicability=not_applicable "
          "external_open_boundary_flux_owner=\"energy.closed_boundary.open_boundary_flux\" "
          "numerical_time_discretization_applicability=produced "
          "numerical_time_discretization_owner=\"FreeSurfaceGeometrySnapshot.energy_law_kinetic_work\" "
          "numerical_kinetic_domain_transport_applicability=produced "
          "numerical_kinetic_domain_transport_owner=\"FreeSurfaceGeometrySnapshot.energy_law_kinetic_work\" "
          "numerical_gravitational_transport_coupling_applicability=produced "
          "numerical_gravitational_transport_coupling_owner=\"FreeSurfaceGeometrySnapshot.active_volume_energy\" "
          "numerical_convection_applicability=produced numerical_convection_owner=\"energy.convection\" "
          "numerical_pressure_continuity_applicability=not_applicable "
          "numerical_pressure_continuity_owner=\"energy.pressure_continuity\" "
          "numerical_surface_transport_coupling_applicability=produced "
          "numerical_surface_transport_coupling_owner=\"FreeSurfaceGeometrySnapshot.endpoint_functional_power\" "
          "numerical_weak_boundary_applicability=not_applicable "
          "numerical_weak_boundary_owner=\"energy.weak_boundary\" "
          "numerical_vms_pspg_applicability=not_applicable numerical_vms_pspg_owner=\"energy.vms_pspg\" "
          "numerical_cut_stabilization_applicability=not_applicable "
          "numerical_cut_stabilization_owner=\"energy.cut_stabilization\" "
          "numerical_ghost_penalty_applicability=not_applicable "
          "numerical_ghost_penalty_owner=\"energy.ghost_penalty\" "
          "numerical_aggregation_applicability=not_applicable "
          "numerical_aggregation_owner=\"SmallCutAggregationConstraint.accepted_projection\" "
          "numerical_extension_applicability=not_applicable "
          "numerical_extension_owner=\"LevelSetVelocityExtensionMap.direct_energy_work\" "
          "numerical_pruning_applicability=not_applicable "
          "numerical_pruning_owner=\"FreeSurfaceGeometrySnapshot.pruning\" "
          "numerical_limiting_applicability=not_applicable "
          "numerical_limiting_owner=\"LevelSetMaintenanceWorkLedger.limiting\" "
          "numerical_redistancing_applicability=not_applicable "
          "numerical_redistancing_owner=\"LevelSetMaintenanceWorkLedger.redistancing\" "
          "numerical_local_reconciliation_applicability=not_applicable "
          "numerical_local_reconciliation_owner=\"LevelSetMaintenanceWorkLedger.local_reconciliation\" "
          "numerical_global_correction_applicability=not_applicable "
          "numerical_global_correction_owner=\"LevelSetMaintenanceWorkLedger.global_correction\" "
          "complete_energy_record_connected=true",
      "[INFO] LevelSetEnergyParticipant: residual work stage diagnostic=free_surface_residual_work_stage "
          "status=accepted step=1 attempt_index=1 time=0.05 dt=0.05 "
          "algebraic_state_revision=9137140031915180080 maintenance_chain_start_available=true "
          "maintenance_chain_start_matches=true physical_channel_connection_complete=true "
          "accepted_state_convection_work=-2.999999999999999 accepted_state_pressure_continuity_work=0 "
          "accepted_state_nonconservative_body_force_work=0 accepted_state_weak_boundary_work=0 "
          "accepted_state_vms_pspg_work=0 accepted_state_cut_stabilization_work=0 "
          "accepted_state_ghost_penalty_work=0 complete_energy_record_connected=true",
      svmp::FE::test::kConsoleLineAfterPrecisionChange,
  };
  EXPECT_EQ(baseline, expected_baseline);
  EXPECT_EQ(staged, expected_staged);
  EXPECT_EQ(discarded, expected_discarded);
  EXPECT_EQ(rejected, expected_rejected);
  EXPECT_EQ(restaged, expected_restaged);
  EXPECT_EQ(account, expected_account);
  EXPECT_EQ(published, expected_published);
#endif
}

// The energy participant creates its residual-work scratch for the support it
// is built on, and re-creates it only at the first candidate stage after the
// time loop reports a support installation (OD-P1E-1 (b)).  The retry
// sequence of the golden above runs twice, each time on a fresh run with a
// fresh participant: without a notice the scratch is the construction's vector
// at both stages; with one notice before the first attempt the first stage
// re-creates it (a new vector of the system's DOF count, created while the old
// one still lives) and the second stage keeps that vector.  Both runs print
// the golden's staged and restaged lines.
TEST(ApplicationDriverLevelSetWorkflows,
     EnergyParticipantRecreatesItsScratchOnlyAfterASupportInstallation)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  using energy_golden::linesFromDefaultPrecision;
  const auto staged_line = [](int attempt_index) {
    return "[INFO] LevelSetEnergyParticipant: residual work stage diagnostic=free_surface_residual_work_stage "
           "status=staged step=1 attempt_index=" +
           std::to_string(attempt_index) +
           " time=0.05 dt=0.05 algebraic_state_revision=9137140031915180080 "
           "convection_work=-2.999999999999999 pressure_continuity_work=0 nonconservative_body_force_work=0 "
           "weak_boundary_work=0 vms_pspg_work=0 cut_stabilization_work=0 ghost_penalty_work=0 "
           "accepted_state_contribution=staged_not_published";
  };
  for (const bool notified : {false, true}) {
    SCOPED_TRACE(notified ? "one support installation" : "no support installation");
    energy_golden::CompleteEnergyGoldenRun run;
    auto& h = run.history();
    energy_golden::EnergyParticipant energy(
        run.context(ts::SchemeKind::BackwardEuler, "backward_euler"), energy_golden::energySources());
    const auto* const built = energy.residual_work_scratch.get();
    ASSERT_NE(built, nullptr);
    const auto observation = [&](int attempt_index) {
      return energy_golden::backwardEulerObservation(*run.sim.fe_system, h, 1,
                                                     attempt_index);
    };
    (void)linesFromDefaultPrecision([&] { energy.recordInitialBaseline(h); });
    if (notified) {
      energy.onSupportInstalled(ts::SupportInstallation{.epoch = 1u, .step = 1u});
    }
    energy.requireNoResidualWorkStageAtStepStart();
    energy.beginAttempt(h);
    scatterFeOrderedSolution(h.u(), run.solution);
    const auto staged = linesFromDefaultPrecision(
        [&] { energy.onCandidateStage(observation(0)); });
    const auto* const first = energy.residual_work_scratch.get();
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->size(), run.sim.fe_system->dofHandler().getNumDofs());
    EXPECT_EQ(first == built, !notified);
    (void)linesFromDefaultPrecision([&] {
      energy.discardCandidate();
      energy.recordRejectedAttempt(h, ts::StepRejectReason::NonlinearSolveFailed);
    });
    energy.requireNoResidualWorkStageAtStepStart();
    energy.beginAttempt(h);
    const auto restaged = linesFromDefaultPrecision(
        [&] { energy.onCandidateStage(observation(1)); });
    EXPECT_EQ(energy.residual_work_scratch.get(), first);
    EXPECT_EQ(staged, (std::vector<std::string>{
                          staged_line(0), svmp::FE::test::kConsoleLineAfterPrecisionChange}));
    EXPECT_EQ(restaged, (std::vector<std::string>{
                            staged_line(1), svmp::FE::test::kConsoleLineAfterPrecisionChange}));
  }
#endif
}

// A step whose first attempt fails in a linear solve, in the time loop's
// order: the attempt starts, its solve fails before any candidate stage, the
// time loop restores the accepted state and rejects the attempt with
// LinearSolveFailed, and the step is retried.  The energy participant records
// the rejection (map entry R2.132) with the ledger's nonlinear_solve_failure,
// as for a failed nonlinear iteration (the attempt failed in its solve),
// beside the time loop's own reason; the record differs from the retry
// golden's rejected record above only in that reason.  The retry is staged,
// accepted and published as attempt 2 of the step.
TEST(ApplicationDriverLevelSetWorkflows,
     LinearSolveFailureRejectsTheEnergyAttemptAndTheStepRetries)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  using svmp::FE::systems::EnergyBalanceRejectionReason;
  using energy_golden::linesFromDefaultPrecision;
  energy_golden::CompleteEnergyGoldenRun run;
  auto& h = run.history();
  energy_golden::EnergyParticipant energy(
      run.context(ts::SchemeKind::BackwardEuler, "backward_euler"), energy_golden::energySources());
  ASSERT_TRUE(energy.complete_balance_available);

  (void)linesFromDefaultPrecision([&] { energy.recordInitialBaseline(h); });
  energy.requireNoResidualWorkStageAtStepStart();
  energy.beginAttempt(h);
  std::vector<std::string> rejected;
  ASSERT_NO_THROW(rejected = linesFromDefaultPrecision([&] {
    energy.recordRejectedAttempt(h, ts::StepRejectReason::LinearSolveFailed);
  }));
  const auto& ledger = energy.ledger;
  ASSERT_EQ(ledger.rejectedAttempts().size(), 1u);
  const auto& row = ledger.rejectedAttempts().back();
  EXPECT_EQ(row.rejection_reason,
            EnergyBalanceRejectionReason::NonlinearSolveFailure);
  EXPECT_FALSE(row.balance_staged);
  EXPECT_EQ(row.metadata.transaction_id, 1u);
  EXPECT_EQ(row.metadata.step, 1u);
  EXPECT_EQ(row.metadata.attempt, 1u);
  const std::vector<std::string> expected_rejected{
      "[INFO] LevelSetEnergyParticipant: complete energy record "
          "diagnostic=free_surface_complete_energy_record status=rejected transaction_id=1 step=1 attempt=1 "
          "time_before=0 time_after=0.05 dt=0.05 temporal_scheme=backward_euler "
          "time_loop_rejection_reason=LinearSolveFailed ledger_rejection_reason=nonlinear_solve_failure "
          "algebraic_state_revision_before=2893168374572038224 "
          "snapshot_set_revision_before=11989716653797592680 "
          "mesh_topology_set_revision_before=13726351510862537522 "
          "cut_topology_set_revision_before=17640211728268170462 extension_map_revision_before_available=false "
          "extension_map_revision_before=0 physical_endpoint_metadata_available=false "
          "topology_event_endpoint_metadata_available=false topology_change_mapped_to_preaccept=false "
          "balance_staged=false trial_balance_values_available=false accepted_stored_energy_change=0 "
          "accepted_physical_stored_energy_change=0 accepted_maintenance_stored_energy_change=0 "
          "accepted_integrated_physical_dissipation=0 accepted_external_work=0 accepted_numerical_work=0 "
          "accepted_balance_residual=0 accepted_history_contiguous=true complete_energy_attempt_connected=true",
      svmp::FE::test::kConsoleLineAfterPrecisionChange,
  };
  EXPECT_EQ(rejected, expected_rejected);

  // The retry: attempt 2 of the ledger, attempt index 1 of the time loop.
  const auto published = linesFromDefaultPrecision([&] {
    energy.requireNoResidualWorkStageAtStepStart();
    energy.beginAttempt(h);
    scatterFeOrderedSolution(h.u(), run.solution);
    energy.onCandidateStage(energy_golden::backwardEulerObservation(
        *run.sim.fe_system, h, 1, 1));
    energy.requireStagedResidualWorkForAcceptance(h, 2u);
    energy.requireStagedResidualWorkAtCommitReady(h, 2u);
    h.acceptStep(h.dt());
    energy.requireAcceptedResidualWorkStage(h);
    energy.bindAcceptedEndpoint(h);
    energy.recordAcceptedStepMaintenanceAccount(
        h, run.acceptedStepMaintenance(), 0u, 0u, 2u);
    energy.publishAcceptedEnergy(h);
  });
  ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);
  const auto& accepted = ledger.acceptedAttempts().front();
  EXPECT_EQ(accepted.metadata.transaction_id, 2u);
  EXPECT_EQ(accepted.metadata.step, 1u);
  EXPECT_EQ(accepted.metadata.attempt, 2u);
  EXPECT_EQ(std::count_if(published.begin(), published.end(),
                          [](const std::string& line) {
                            return line.starts_with(
                                "[INFO] LevelSetEnergyParticipant: complete energy record "
                                "diagnostic=free_surface_complete_energy_record status=accepted "
                                "transaction_id=2 step=1 attempt=2 ");
                          }),
            1);
#endif
}

// Byte goldens of the energy participant's records without a complete
// record (F0.5): a participant of a run whose observed integrator issues no
// energy law does not evaluate residual work (map entry R2.133, status
// not_evaluated; the participant of a run whose integrator issues laws at an
// interior stage evaluates it and prints nothing at construction); a step published
// without a preceding accepted group prints the complete energy record as
// not published (R2.132), after the functional records the recorder prints;
// a rejected attempt after it is not published either.  Each call starts
// from the console stream's default precision; only the publication sets 17
// digits.
TEST(ApplicationDriverLevelSetWorkflows,
     EnergyParticipantRecordsWithoutACompleteRecordKeepTheirBytes)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  using energy_golden::linesFromDefaultPrecision;
  energy_golden::CompleteEnergyGoldenRun run;
  auto& h = run.history();
  const auto evaluated = linesFromDefaultPrecision([&] {
    const energy_golden::EnergyParticipant interior_stage(
        run.context(ts::SchemeKind::GeneralizedAlpha, "generalized_alpha"), energy_golden::energySources());
    EXPECT_TRUE(interior_stage.evaluate_residual_work);
  });
  const auto not_evaluated = linesFromDefaultPrecision([&] {
    const energy_golden::EnergyParticipant without_law(run.context(ts::SchemeKind::DG0, "dg0"),
                                                       energy_golden::energySources());
    EXPECT_FALSE(without_law.evaluate_residual_work);
  });
  energy_golden::EnergyParticipant energy(
      run.context(ts::SchemeKind::BackwardEuler, "backward_euler"), energy_golden::energySources());
  energy.beginAttempt(h);
  scatterFeOrderedSolution(h.u(), run.solution);
  h.acceptStep(h.dt());
  energy.bindAcceptedEndpoint(h);
  const auto published =
      linesFromDefaultPrecision([&] { energy.publishAcceptedEnergy(h); });
  EXPECT_FALSE(energy.history_contiguous);
  energy.beginAttempt(h);
  const auto rejected = linesFromDefaultPrecision([&] {
    energy.recordRejectedAttempt(h, ts::StepRejectReason::CutTopologyChanged);
  });

  const std::vector<std::string> expected_evaluated{
      svmp::FE::test::kConsoleLineAtDefaultPrecision,
  };
  const std::vector<std::string> expected_not_evaluated{
      "[INFO] LevelSetEnergyParticipant: residual work stage diagnostic=free_surface_residual_work_stage "
          "status=not_evaluated scheme=dg0 temporal_order=1 "
          "reason=energy_law_or_observation_unavailable",
      svmp::FE::test::kConsoleLineAtDefaultPrecision,
  };
  const std::vector<std::string> expected_published{
      "[INFO] AcceptedFunctionalRecorder: energy-law kinetic work binding "
          "diagnostic=energy_law_kinetic_work_binding status=unavailable accepted_step=1 "
          "reason=no_previously_accepted_endpoint action=record_unbound_and_continue",
      "[INFO] FunctionalRecords: accepted free-surface functionals "
          "diagnostic=free_surface_discrete_functional_history accepted_step=1 accepted_time=0.05 dt=0.05 "
          "pre_maintenance_endpoint_state_revision=9137140031915180080 state_revision=9137140031915180080 "
          "extension_map_revision_available=false extension_map_revision=0 interface_marker=707 "
          "level_set_field=0 velocity_field=1 capillary_balance_method=discrete_energy_volume_stationarity "
          "capillary_balance_qualification=prerequisite_only geometry_source_id='field:0' "
          "geometry_domain_id='functional_interface' geometry_isovalue=0 source_layout_revision=2 "
          "source_value_revision=1 mesh_geometry_revision=2 mesh_topology_revision=4 ownership_revision=0 "
          "numbering_revision=4 quadrature_policy_key=2272921290413692836 "
          "snapshot_revision=15071409561667923068 cut_topology_revision=4585104538675855035 "
          "geometry_pruning_occurred=false liquid_side=Negative surface_tension=0.65 volume_multiplier=0 "
          "liquid_volume=0.25 liquid_gas_area=1 wetted_wall_area=0 contact_measure=0 "
          "liquid_gas_surface_energy=0.65 young_wall_energy=0 volume_constraint_potential=0 "
          "total_potential=0.65 wall_count=0 owner='ApplicationDriverLevelSetWorkflows.EnergyGolden' "
          "endpoint_liquid_volume_power=2 endpoint_liquid_gas_area_power=0 endpoint_wetted_wall_area_power=0 "
          "endpoint_liquid_gas_surface_energy_power=0 endpoint_young_wall_energy_power=0 "
          "endpoint_volume_constraint_power=0 endpoint_total_functional_power=0 active_volume_qpoints=6 "
          "active_volume_liquid_measure=0.25 kinetic_energy=1.25 gravitational_energy=0.25 "
          "gravitational_potential_power=-0.5 active_volume_total_energy=1.5 "
          "active_volume_dissipation_qpoints=6 active_volume_dissipation_liquid_measure=0.25 "
          "bulk_viscous_dissipation_rate=2.3547703453374605e-31 exterior_pressure_surface_qpoints=2 "
          "exterior_pressure_surface_area=1 exterior_pressure_outward_liquid_flux_rate=2 exterior_pressure=2.5 "
          "exterior_pressure_power=-5 energy_law_previous_velocity_revision=1346415707148826007 "
          "energy_law_endpoint_velocity_revision=5546723351392402615 "
          "energy_law_kinetic_before_on_sample_domain=0.25 energy_law_kinetic_after=1.25 "
          "energy_law_kinetic_change_on_sample_domain=1 energy_law_step_integrated_inertia_work=1.5 "
          "energy_law_time_discretization_loss=0.5 "
          "energy_law_kinetic_identity_residual=-2.7755575615628914e-16 "
          "energy_law_kinetic_after_on_sample_domain=1.25 energy_law_energy_after=1.2500000000000002 "
          "energy_law_energy_before=0.25000000000000006 energy_law_remainder=0.5000000000000001 "
          "energy_law_pairing_sum_square=1.625 energy_law_pairing_difference_square=0.125 "
          "energy_law_identity_left=1.875 energy_law_kinetic_transport_input=0.25 energy_law_sample_qpoints=6",
      "[INFO] AcceptedFunctionalRecorder: declared functional absolute masses "
          "diagnostic=functional_absolute_mass accepted_step=1 interface_marker=707 liquid_volume=0.25 "
          "liquid_gas_area=1 liquid_gas_surface_energy=0.65 kinetic_energy=1.25 gravitational_energy=0.25 "
          "gravitational_potential_power=0.5 bulk_viscous_dissipation_rate=2.3547703453374605e-31 "
          "external_pressure_power=5 liquid_volume_flux=2 liquid_gas_area_rate=2.220446049250313e-16 "
          "liquid_volume_rate=2 kinetic_energy_before_on_sample_domain=0.25 "
          "time_discretization_loss=0.5000000000000001",
      "[INFO] LevelSetEnergyParticipant: complete energy record "
          "diagnostic=free_surface_complete_energy_record status=not_published step=1 attempt=1 "
          "preceding_history_complete=false accepted_history_contiguous=false missing_requirement_count=1 "
          "missing_requirements=two_complete_accepted_functional_endpoints aggregation_present=false "
          "aggregation_neutral=true aggregation_rootless=false aggregation_rooted_row_count=0 "
          "aggregation_installed_pin_count=0 aggregation_maximum_constraint_residual=0 "
          "complete_energy_record_connected=false",
      svmp::FE::test::kConsoleLineAfterPrecisionChange,
  };
  const std::vector<std::string> expected_rejected{
      "[INFO] LevelSetEnergyParticipant: complete energy record "
          "diagnostic=free_surface_complete_energy_record status=not_published step=2 attempt=1 "
          "time_loop_rejection_reason=CutTopologyChanged accepted_history_contiguous=false "
          "missing_requirements=preceding_complete_energy_history complete_energy_attempt_connected=false",
      svmp::FE::test::kConsoleLineAtDefaultPrecision,
  };
  EXPECT_EQ(evaluated, expected_evaluated);
  EXPECT_EQ(not_evaluated, expected_not_evaluated);
  EXPECT_EQ(published, expected_published);
  EXPECT_EQ(rejected, expected_rejected);
#endif
}

// Byte goldens of the residual-work stage without a declared functional
// (F0.5, map entry R2.133): the participant stages the residual work of the
// accepted attempt and publishes it with the step, and prints no functional
// or complete energy record.  The accepted residual-work stage is the only
// record of the publication, so the console line after it shows the
// precision that record sets.
TEST(ApplicationDriverLevelSetWorkflows,
     EnergyParticipantResidualWorkWithoutFunctionalsKeepsItsBytes)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  using energy_golden::linesFromDefaultPrecision;
  energy_golden::ResidualWorkGoldenRun run;
  auto& h = run.history();
  energy_golden::EnergyParticipant energy(
      run.context(ts::SchemeKind::BackwardEuler, "backward_euler"), energy_golden::energySources());
  ASSERT_FALSE(energy.has_functional);
  ASSERT_TRUE(energy.evaluate_residual_work);
  energy.requireNoResidualWorkStageAtStepStart();
  energy.beginAttempt(h);
  scatterFeOrderedSolution(h.u(), run.accepted);
  const auto staged = linesFromDefaultPrecision([&] {
    energy.onCandidateStage(energy_golden::backwardEulerObservation(
        *run.sim.fe_system, h, 1, 0));
  });
  energy.requireStagedResidualWorkForAcceptance(h, 1u);
  h.acceptStep(h.dt());
  energy.requireAcceptedResidualWorkStage(h);
  const auto published =
      linesFromDefaultPrecision([&] { energy.publishAcceptedEnergy(h); });
  EXPECT_FALSE(energy.pending_residual_work.has_value());

  const std::vector<std::string> expected_staged{
      "[INFO] LevelSetEnergyParticipant: residual work stage diagnostic=free_surface_residual_work_stage "
          "status=staged step=1 attempt_index=0 time=0.05 dt=0.05 algebraic_state_revision=5397659268742917868 "
          "convection_work=-2.999999999999999 pressure_continuity_work=0 nonconservative_body_force_work=0 "
          "weak_boundary_work=0 vms_pspg_work=0 cut_stabilization_work=0 ghost_penalty_work=0 "
          "accepted_state_contribution=staged_not_published",
      svmp::FE::test::kConsoleLineAfterPrecisionChange,
  };
  const std::vector<std::string> expected_published{
      "[INFO] LevelSetEnergyParticipant: residual work stage diagnostic=free_surface_residual_work_stage "
          "status=accepted step=1 attempt_index=0 time=0.05 dt=0.05 "
          "algebraic_state_revision=5397659268742917868 maintenance_chain_start_available=false "
          "maintenance_chain_start_matches=false physical_channel_connection_complete=false "
          "accepted_state_convection_work=-2.999999999999999 accepted_state_pressure_continuity_work=0 "
          "accepted_state_nonconservative_body_force_work=0 accepted_state_weak_boundary_work=0 "
          "accepted_state_vms_pspg_work=0 accepted_state_cut_stabilization_work=0 "
          "accepted_state_ghost_penalty_work=0 complete_energy_record_connected=false",
      svmp::FE::test::kConsoleLineAfterPrecisionChange,
  };
  EXPECT_EQ(staged, expected_staged);
  EXPECT_EQ(published, expected_published);
#endif
}

// The energy participant evaluates residual work in a run whose integrator
// hands every converged attempt to the candidate stage (its row's
// observation_available) and issues energy laws, and in no other run: of
// the runs below, the observed runs whose integrator issues a law hook the
// candidate stage; an observed run whose integrator issues none, and the
// runs whose attempts the time loop does not observe, evaluate none.  Both
// kinds occur among the runs.
TEST(ApplicationDriverLevelSetWorkflows,
     EnergyParticipantEvaluatesResidualWorkForAnObservedIntegratorThatIssuesLaws)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  energy_golden::ResidualWorkGoldenRun run;
  int evaluated_runs = 0;
  int other_runs = 0;
  for (const auto scheme :
       {ts::SchemeKind::BackwardEuler, ts::SchemeKind::DG0,
        ts::SchemeKind::GeneralizedAlpha, ts::SchemeKind::BDF2,
        ts::SchemeKind::VSVO_BDF, ts::SchemeKind::ThetaMethod}) {
    const auto row = ts::test::issuedRow(scheme);
    const auto name = row.record_name;
    const energy_golden::EnergyParticipant energy(run.context(scheme, name), energy_golden::energySources());
    const bool evaluated =
        row.capabilities.observation_available &&
        ts::issuedEnergyLaw(ts::test::schemeOptions(scheme), 1, 0.05, 0.05).law.has_value();
    (evaluated ? evaluated_runs : other_runs) += 1;
    EXPECT_EQ(energy.evaluate_residual_work, evaluated) << name;
    EXPECT_TRUE(energy.hooks() ==
                (evaluated ? ts::StepHook::CandidateStage | ts::StepHook::SupportInstalled
                           : ts::StepHook::None))
        << name;
  }
  EXPECT_GE(evaluated_runs, 2);
  EXPECT_GE(other_runs, 2);
#endif
}

// The energy participant stages residual work only on a ready level of the
// attempt's energy law.  The backward-Euler level of the attempt is
// staged with its time and step, and the stage keeps the level.  Every observation below is refused with
// the readiness text before any assembly: the levels of other integrators
// (DG0, generalized-alpha, BDF2), a backward-Euler row carrying integrator
// parameters (at alpha_f = 1, so its stage time is the endpoint), temporal
// order two (with the row the integrator answers for that order), a stage
// time one epsilon past the endpoint or not finite, a
// step of zero length or not finite; and the state part: step 0, attempt
// -1, no state vector, a state vector of another size, no stage stamp, a
// stamp of another geometry revision, and a second stage of the attempt.
TEST(ApplicationDriverLevelSetWorkflows,
     EnergyParticipantStagesResidualWorkOnlyOnAReadyEndpointWorkLevel)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  using Level = svmp::FE::systems::OperatorStageMeasurementMetadata;
  energy_golden::ResidualWorkGoldenRun run;
  auto& h = run.history();
  energy_golden::EnergyParticipant energy(
      run.context(ts::SchemeKind::BackwardEuler, "backward_euler"), energy_golden::energySources());
  ASSERT_TRUE(energy.evaluate_residual_work);
  scatterFeOrderedSolution(h.u(), run.accepted);
  const auto stamp =
      svmp::FE::systems::record_support::captureOperatorStageGeometry(
          run.sim.fe_system->meshAccess());
  const auto attempt = energy_golden::historyAttempt(h, 1, 0);
  const auto endpoint = [&](ts::SchemeKind scheme) {
    return ts::test::issuedEndpointLevel(scheme, attempt);
  };
  const auto observe = [&](Level level) {
    return ts::test::issuedObservation(std::move(level), {}, &h.u(), &h.uDot(),
                                       stamp);
  };
  const auto stage = [&](const ts::CandidateStageObservation& observation) {
    try {
      energy.onCandidateStage(observation);
    } catch (const std::exception& error) {
      return std::string(error.what());
    }
    return std::string("staged");
  };
  const std::string not_ready =
      "[svMultiPhysics::Application] Free-surface residual work requires one "
      "fresh observed operator stage of the attempt's energy law with matching "
      "live mesh revisions.";
  const auto backward_euler = [&](auto edit) {
    auto level = endpoint(ts::SchemeKind::BackwardEuler);
    edit(level);
    return observe(std::move(level));
  };
  const auto ready = observe(endpoint(ts::SchemeKind::BackwardEuler));

  std::vector<std::pair<std::string, ts::CandidateStageObservation>> refused;
  refused.emplace_back("DG0 level", observe(endpoint(ts::SchemeKind::DG0)));
  refused.emplace_back(
      "generalized-alpha level",
      observe(ts::test::issuedParameterLevel(0.5, attempt)));
  refused.emplace_back(
      "generalized-alpha level at alpha_f = 1",
      observe(ts::test::issuedParameterLevel(0.0, attempt)));
  refused.emplace_back("BDF2 level", observe(endpoint(ts::SchemeKind::BDF2)));
  {
    auto level = ts::test::issuedParameterLevel(0.0, attempt);
    const auto row = endpoint(ts::SchemeKind::BackwardEuler);
    level.capabilities = row.capabilities;
    level.scheme_name = row.scheme_name;
    ASSERT_EQ(level.state_time, level.step_end_time);
    refused.emplace_back("backward-Euler row with parameters",
                         observe(level));
  }
  refused.emplace_back("temporal order 2", backward_euler([](Level& level) {
                         level.temporal_order = 2;
                         level.capabilities =
                             ts::test::issuedRow(ts::SchemeKind::BackwardEuler,
                                                 2)
                                 .capabilities;
                       }));
  refused.emplace_back("stage time past the endpoint",
                       backward_euler([](Level& level) {
                         level.state_time =
                             ts::test::movedByEpsilons(level.state_time, 1.0);
                       }));
  refused.emplace_back("stage time not finite", backward_euler([](Level& level) {
                         level.state_time =
                             std::numeric_limits<double>::quiet_NaN();
                       }));
  refused.emplace_back("step of zero length",
                       observe(ts::test::issuedEndpointLevel(
                                   ts::SchemeKind::BackwardEuler,
                                   {.step = 1u, .attempt = 0u,
                                    .start = attempt.end, .end = attempt.end,
                                    .dt = 0.0})));
  refused.emplace_back("step not finite", backward_euler([](Level& level) {
                         level.dt = std::numeric_limits<double>::quiet_NaN();
                       }));
  refused.emplace_back("step 0", backward_euler([](Level& level) {
                         level.prospective_accepted_step = 0u;
                       }));
  {
    auto observation = ready;
    // The word the time loop issues for an attempt of -1.
    observation.time_level.prospective_attempt =
        static_cast<std::uint64_t>(-1);
    refused.emplace_back("attempt -1", observation);
  }
  {
    auto observation = ready;
    observation.state_vector = nullptr;
    refused.emplace_back("no state vector", observation);
  }
  const auto other_size = run.sim.backend->createVector(
      run.sim.fe_system->dofHandler().getNumDofs() + 1);
  {
    auto observation = ready;
    observation.state_vector = other_size.get();
    refused.emplace_back("state vector of another size", observation);
  }
  {
    auto observation = ready;
    observation.time_level.expected_stage_geometry.reset();
    refused.emplace_back("no stage stamp", observation);
  }
  {
    auto observation = ready;
    observation.time_level.expected_stage_geometry->geometry_revision += 1u;
    refused.emplace_back("stamp of another geometry", observation);
  }
  // The attempt's energy law and integration are held from its start.
  energy.beginAttempt(h);
  for (const auto& [name, observation] : refused) {
    EXPECT_EQ(stage(observation), not_ready) << name;
    EXPECT_FALSE(energy.pending_residual_work.has_value())
        << name;
  }

  ASSERT_EQ(stage(ready), "staged");
  ASSERT_TRUE(energy.pending_residual_work.has_value());
  const auto& staged = *energy.pending_residual_work;
  EXPECT_EQ(staged.step, 1u);
  EXPECT_EQ(staged.attempt_index, 0);
  EXPECT_EQ(staged.time, attempt.end);
  EXPECT_EQ(staged.dt, attempt.dt);
  EXPECT_EQ(staged.time_level, ready.time_level);
  EXPECT_EQ(stage(ready), not_ready) << "second stage of the attempt";
  energy.discardCandidate();
#endif
}

// The energy participant records an attempt rejected before its balance is
// staged with the attempt's step and interval and the run's capability row:
// step 1, attempt 1 of the ledger, from the accepted time to the history's
// attempt end.  A run whose integrator does not certify endpoint work (DG0)
// records none.
TEST(ApplicationDriverLevelSetWorkflows,
     EnergyParticipantRecordsARejectedAttemptOverTheAttemptInterval)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  using ts::test::bits;
  for (const auto scheme : {ts::SchemeKind::BackwardEuler, ts::SchemeKind::DG0}) {
    const auto name = ts::test::issuedRow(scheme).record_name;
    energy_golden::CompleteEnergyGoldenRun run;
    auto& h = run.history();
    energy_golden::EnergyParticipant energy(run.context(scheme, name), energy_golden::energySources());
    energy.recordInitialBaseline(h);
    energy.beginAttempt(h);
    energy.recordRejectedAttempt(h, ts::StepRejectReason::NonlinearSolveFailed);
    const auto& rejected = energy.ledger.rejectedAttempts();
    if (scheme != ts::SchemeKind::BackwardEuler) {
      EXPECT_TRUE(rejected.empty()) << name;
      continue;
    }
    ASSERT_EQ(rejected.size(), 1u);
    const auto& row = rejected.front().metadata;
    EXPECT_EQ(row.step, 1u);
    EXPECT_EQ(row.attempt, 1u);
    EXPECT_EQ(bits(row.time_before), bits(h.time()));
    EXPECT_EQ(bits(row.time_after), bits(h.attemptEndTime()));
    EXPECT_EQ(bits(row.dt), bits(h.dt()));
    EXPECT_EQ(row.stage_capabilities,
              ts::test::issuedRow(ts::SchemeKind::BackwardEuler).capabilities);
  }
#endif
}

// The energy participant records the step's kinetic work only in a run
// whose energy laws it evaluates: in a run whose integrator issues laws at
// its endpoint stage the initial baseline and the published accepted
// functional record carry the kinetic work; in an observed run whose
// integrator issues no law neither does.  The baseline of a run whose
// integrator issues laws at an interior stage carries it too; its attempt,
// whose observed stage and law samples this test never evaluates, is
// refused when its endpoint is bound.
TEST(ApplicationDriverLevelSetWorkflows,
     EnergyParticipantRecordsKineticWorkOnlyForARunWhoseLawsItEvaluates)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  using energy_golden::linesFromDefaultPrecision;
  const auto kinetic_lines = [](const std::vector<std::string>& lines) {
    return std::count_if(lines.begin(), lines.end(), [](const auto& line) {
      return line.find(" energy_law_kinetic_after=") != std::string::npos;
    });
  };
  for (const auto scheme :
       {ts::SchemeKind::BackwardEuler, ts::SchemeKind::DG0,
        ts::SchemeKind::GeneralizedAlpha}) {
    const auto name = ts::test::issuedRow(scheme).record_name;
    energy_golden::CompleteEnergyGoldenRun run;
    auto& h = run.history();
    energy_golden::EnergyParticipant energy(run.context(scheme, name), energy_golden::energySources());
    const auto baseline =
        linesFromDefaultPrecision([&] { energy.recordInitialBaseline(h); });
    energy.beginAttempt(h);
    scatterFeOrderedSolution(h.u(), run.solution);
    h.acceptStep(h.dt());
    const bool issues_laws =
        ts::issuedEnergyLaw(ts::test::schemeOptions(scheme), 1, h.dt(), h.dt()).law.has_value();
    const long expected = issues_laws ? 1 : 0;
    EXPECT_EQ(kinetic_lines(baseline), expected) << name;
    if (issues_laws && !ts::test::issuedRow(scheme).capabilities.endpoint_stage) {
      EXPECT_THROW(energy.bindAcceptedEndpoint(h), std::runtime_error) << name;
      continue;
    }
    energy.bindAcceptedEndpoint(h);
    const auto published = linesFromDefaultPrecision(
        [&] { energy.publishAcceptedEnergy(h); });
    EXPECT_EQ(kinetic_lines(published), expected) << name;
  }
#endif
}

// The contact-stage candidate of a stage with integrator parameters is built
// from the captured operator stage of the same level, and the stage of a level
// without parameters from the captured stage of its own level when one is
// held.  A missing capture of a stage with parameters is refused with one
// text; a capture whose parameters, stage time or stage fraction differ from
// the stage's (another level's capture for an endpoint stage among them), or
// whose stamp names another geometry, with a second; both before any geometry
// is refreshed.  A consistent capture of either level passes both checks and
// reaches the capture's wall provenance, which this interface declares no
// wall for.
TEST(ApplicationDriverLevelSetWorkflows,
     ContactStageCandidateRequiresTheCaptureOfItsOwnLevel)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  using Level = svmp::FE::systems::OperatorStageMeasurementMetadata;
  energy_golden::CompleteEnergyGoldenRun run;
  ActiveCutContextRefreshCache refresh_cache;
  const auto requests = activeCutVolumeRequests(*run.params);
  const auto stamp =
      svmp::FE::systems::record_support::captureOperatorStageGeometry(
          run.sim.fe_system->meshAccess());
  const ts::test::IssuedAttempt attempt{
      .step = 2u, .attempt = 0u, .start = 0.05, .end = 0.1, .dt = 0.05};
  const auto level = ts::test::issuedParameterLevel(0.5, attempt);
  const auto endpoint =
      ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler, attempt);
  const auto capture_of = [&](const Level& stage) {
    return ts::AttemptStageSnapshot{
        .time_level = stage,
        .stamp = stamp,
        .boundary_fingerprint = 1u,
    };
  };
  const auto build =
      [&](const Level& stage, const ts::AttemptStageSnapshot* capture) {
        try {
          (void)buildAcceptedFreeSurfaceContactStageCandidate(
              run.sim, *run.params, run.lifecycle, refresh_cache, requests,
              stage, 0.05, 3u, 5u, run.previous_solution, run.solution,
              nullptr, contactCaptureContext(*run.sim.fe_system),
              captureOf(capture));
        } catch (const std::invalid_argument& error) {
          return std::string("invalid_argument: ") + error.what();
        } catch (const std::runtime_error& error) {
          return std::string("runtime_error: ") + error.what();
        }
        return std::string("built");
      };
  const std::string presence =
      "runtime_error: [svMultiPhysics::Application] First-order "
      "generalized-alpha contact-stage construction requires its exact "
      "operator-stage field snapshot.";
  const std::string stale =
      "runtime_error: [svMultiPhysics::Application] Exact generalized-alpha "
      "operator-stage base-mesh or contact-wall snapshot is stale for "
      "contact-stage construction.";

  const auto consistent = capture_of(level);
  EXPECT_EQ(build(level, nullptr), presence) << "no capture";
  EXPECT_EQ(build(endpoint, &consistent), stale)
      << "an endpoint stage with another level's capture";
  {
    auto moved = level;
    moved.integrator_parameters.at(2).second += 0.125;
    const auto capture = capture_of(moved);
    EXPECT_EQ(build(level, &capture), stale) << "other parameters";
  }
  {
    auto moved = level;
    moved.state_time += 1.0e-3;
    const auto capture = capture_of(moved);
    EXPECT_EQ(build(level, &capture), stale) << "other stage time";
  }
  {
    auto moved = level;
    moved.stage_fraction += 1.0e-6;
    EXPECT_EQ(build(moved, &consistent), stale) << "other stage fraction";
  }
  {
    auto capture = consistent;
    capture.stamp.geometry_revision += 1u;
    EXPECT_EQ(build(level, &capture), stale) << "stamp of another geometry";
  }
  EXPECT_EQ(build(level, &consistent),
            "invalid_argument: Dynamic-contact wall provenance requires at "
            "least one wall marker.");
  const auto endpoint_capture = capture_of(endpoint);
  EXPECT_EQ(build(endpoint, &endpoint_capture),
            "invalid_argument: Dynamic-contact wall provenance requires at "
            "least one wall marker.")
      << "an endpoint stage with the capture of its own level";
  {
    auto moved = endpoint;
    moved.state_time -= 1.0e-3;
    const auto capture = capture_of(moved);
    EXPECT_EQ(build(endpoint, &capture), stale)
        << "an endpoint stage with a capture of another stage time";
  }
#endif
}

// The contact-stage participant hooks the candidate stage when a dynamic
// contact law is declared and the row the run's integrator answers for a
// system of temporal order one hands every converged attempt to the
// candidate-stage hook (observation_available, the rule the participant
// applies; FE's StepParticipants tests pin which integrators' rows do).
// Every other integrator, or a run without a dynamic contact law, takes no
// hook.  On a system of another temporal order the integrator's row
// certifies nothing, so no integrator takes the hook and none is refused;
// the participant reads the row only, so a row that observes every attempt
// on such a system, which no integrator issues, arms it.
TEST(ApplicationDriverLevelSetWorkflows,
     ContactStageParticipantHooksTheCandidateStageOfEveryObservingIntegrator)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  energy_golden::CompleteEnergyGoldenRun run;
  ASSERT_EQ(run.sim.fe_system->temporalOrder(), 1);
  const auto n = run.sim.fe_system->dofHandler().getNumDofs();
  std::size_t observing = 0u;
  const auto run_contact = contactDeclarations(*run.sim.fe_system);
  for (const auto scheme : ts::test::kSchemeKinds) {
    const auto name = ts::test::issuedRow(scheme).record_name;
    SCOPED_TRACE(std::string(name));
    const bool observed =
        ts::test::issuedRow(scheme).capabilities.observation_available;
    observing += observed ? 1u : 0u;
    const svmp::FE::timestepping::AttemptStageParticipant armed(contactStageContext(run.context(scheme, name),
                                            run_contact, n));
    EXPECT_EQ(armed.hooks(), observed ? ts::StepHook::CandidateStage
                                      : ts::StepHook::None);
    EXPECT_EQ(armed.armed(), observed);
    const svmp::FE::timestepping::AttemptStageParticipant without_contact(contactStageContext(
        run.context(scheme, name), {}, n));
    EXPECT_EQ(without_contact.hooks(), ts::StepHook::None);
  }
  EXPECT_GT(observing, 0u) << "no integrator's row observes its attempts";

  struct StationaryRun : RecorderGoldenFixture, energy_golden::ParticipantRun {
    StationaryRun() { start(sim); }
  };
  StationaryRun stationary;
  ASSERT_EQ(stationary.sim.fe_system->temporalOrder(), 0);
  const auto stationary_n =
      stationary.sim.fe_system->dofHandler().getNumDofs();
  const auto stationary_contact = contactDeclarations(*stationary.sim.fe_system);
  {
    auto order_one_row = stationary.context(ts::SchemeKind::GeneralizedAlpha,
                                            "GeneralizedAlphaFirstOrder");
    order_one_row.transient_scheme.stage_capabilities =
        ts::test::issuedRow(ts::SchemeKind::GeneralizedAlpha, 1).capabilities;
    const svmp::FE::timestepping::AttemptStageParticipant contact(contactStageContext(order_one_row,
                                              stationary_contact, stationary_n));
    EXPECT_EQ(contact.hooks(), ts::StepHook::CandidateStage)
        << "the hand-built order-one row arms it";
  }
  for (const auto scheme : ts::test::kSchemeKinds) {
    const auto name = ts::test::issuedRow(scheme).record_name;
    SCOPED_TRACE(std::string(name));
    EXPECT_EQ(stationary.context(scheme, name).transient_scheme
                  .stage_capabilities,
              svmp::FE::systems::OperatorStageCapabilities{});
    const svmp::FE::timestepping::AttemptStageParticipant contact(contactStageContext(
        stationary.context(scheme, name), stationary_contact, stationary_n));
    EXPECT_EQ(contact.hooks(), ts::StepHook::None);
    const svmp::FE::timestepping::AttemptStageParticipant without_contact(contactStageContext(
        stationary.context(scheme, name), {}, stationary_n));
    EXPECT_EQ(without_contact.hooks(), ts::StepHook::None);
  }
#endif
}

// The contact-stage participant of a generalized-alpha run captures the
// issued stage of its active attempt once, with the attempt's step, attempt,
// times and parameters, its stage stamp, the wall fingerprint and the
// level-set and velocity slices; a second capture of the attempt is refused,
// and the capture must be consumed before the next attempt begins.  It
// refuses the stage of another attempt, a stage whose stamp names another
// geometry, an endpoint level, vectors of another size and a stage before
// any attempt began, and keeps nothing.  Resolution gives the captured stage
// for its attempt and refuses it for another; it refuses a missing capture.
// A run whose row observes its attempts at their end resolves the attempt's
// endpoint while nothing is captured, refuses another integrator's captured
// stage, and captures the endpoint level it issued for its attempt (refusing
// the stage of an exact-capture row) and resolves its contact stage to that
// capture; a run whose row observes without certifying a stage has neither.
TEST(ApplicationDriverLevelSetWorkflows,
     ContactStageParticipantCapturesAndResolvesTheIssuedStageOfTheAttempt)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  using Level = svmp::FE::systems::OperatorStageMeasurementMetadata;
  using ts::test::bits;
  energy_golden::CompleteEnergyGoldenRun run;
  auto& h = run.history();
  const auto n = run.sim.fe_system->dofHandler().getNumDofs();
  const auto records_declarations =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*run.sim.fe_system)).declarations();
  std::vector<svmp::FE::level_set::FunctionalGroupDeclaration> declarations(
      records_declarations.begin(), records_declarations.end());
  ASSERT_EQ(declarations.size(), 1u);
  declarations.front() =
      svmp::Physics::test::FunctionalGroupDeclarationBuilder(declarations.front())
          .contactWall(1, 0.0, fs::FreeSurfaceContactLaw::DynamicRenE, 0.0, 0.0, 0.0)
          .build();
  const auto stamp =
      svmp::FE::systems::record_support::captureOperatorStageGeometry(
          run.sim.fe_system->meshAccess());
  const auto attempt = energy_golden::historyAttempt(h, 1, 0);
  const auto observe = [&](Level level) {
    return ts::test::issuedObservation(std::move(level), {}, &h.u(), &h.uDot(),
                                       stamp);
  };
  const auto ready = observe(ts::test::issuedParameterLevel(0.5, attempt));
  const auto& level = ready.time_level;
  const auto participant = [&](ts::SchemeKind scheme) {
    return std::make_unique<svmp::FE::timestepping::AttemptStageParticipant>(contactStageContext(
        run.context(scheme, ts::test::issuedRow(scheme).record_name),
        declarations, n));
  };
  const auto capture = [](svmp::FE::timestepping::AttemptStageParticipant& contact,
                          const ts::CandidateStageObservation& observation) {
    try {
      contact.onCandidateStage(observation);
    } catch (const std::invalid_argument& error) {
      return std::string("invalid_argument: ") + error.what();
    } catch (const std::logic_error& error) {
      return std::string("logic_error: ") + error.what();
    }
    return std::string("captured");
  };
  const auto resolve = [&](svmp::FE::timestepping::AttemptStageParticipant& contact,
                           int attempt_index) {
    try {
      const auto stage = contact.agreedAttemptTimeLevel(
          h, attempt_index, "contact_stage_participant_test");
      if (stage.integrator_parameters.empty()) {
        EXPECT_EQ(bits(stage.state_time), bits(h.attemptEndTime()));
        EXPECT_EQ(bits(stage.stage_fraction), bits(1.0));
        // The attempt's endpoint level with the run's row and record name.
        const auto run_row = ts::test::issuedRow(ts::SchemeKind::BackwardEuler);
        EXPECT_EQ(stage, ts::endpointTimeLevel(run_row.capabilities,
                                               run_row.record_name, 1, h,
                                               attempt_index));
        return std::string("endpoint");
      }
      EXPECT_EQ(bits(stage.state_time), bits(level.state_time));
      EXPECT_EQ(bits(stage.stage_fraction), bits(level.stage_fraction));
      EXPECT_EQ(stage, level);
      return std::string("captured");
    } catch (const std::logic_error& error) {
      return std::string(error.what());
    }
  };
  const std::string incomplete =
      "Dynamic-contact generalized-alpha provenance requires one complete "
      "temporal-order-one candidate-stage observation.";
  const std::string other_attempt =
      "Dynamic-contact generalized-alpha provenance does not belong to the "
      "active solve/retry attempt.";
  const std::string stale =
      "Dynamic-contact generalized-alpha stage provenance is stale for the "
      "current candidate step.";
  const std::string missing =
      "Dynamic-contact generalized-alpha stage construction is missing its "
      "authentic candidate-stage provenance.";

  auto contact = participant(ts::SchemeKind::GeneralizedAlpha);
  contact->beginAttempt(h);
  EXPECT_EQ(contact->attemptIndex(), 0);
  EXPECT_EQ(resolve(*contact, 0), missing) << "nothing captured yet";
  ASSERT_EQ(capture(*contact, ready), "captured");
  ASSERT_TRUE(contact->pendingCapture().has_value());
  const auto& captured = *contact->pendingCapture();
  EXPECT_EQ(captured.time_level.prospective_accepted_step, 1u);
  EXPECT_EQ(captured.time_level.prospective_attempt, 0u);
  EXPECT_EQ(ts::test::realWords(captured.time_level),
            ts::test::realWords(level));
  EXPECT_EQ(captured.time_level, level);
  EXPECT_EQ(captured.stamp, stamp);
  EXPECT_NE(captured.boundary_fingerprint, 0u);
  EXPECT_EQ(captured.slices.full_state_size, n);
  EXPECT_EQ(captured.slices.slices.size(), 2u);
  EXPECT_EQ(capture(*contact, ready),
            "logic_error: Dynamic-contact generalized-alpha candidate-stage "
            "provenance is not one-shot.");
  EXPECT_EQ(resolve(*contact, 0), "captured");
  EXPECT_EQ(resolve(*contact, 1), stale) << "another attempt";
  try {
    contact->beginAttempt(h);
    ADD_FAILURE() << "a capture survived into the next attempt";
  } catch (const std::logic_error& error) {
    EXPECT_EQ(std::string(error.what()),
              "[svMultiPhysics::Application] Dynamic-contact generalized-alpha "
              "provenance survived into a new solve/retry attempt.");
  }

  const auto other_size = run.sim.backend->createVector(n + 1);
  std::vector<std::pair<std::string, ts::CandidateStageObservation>> refused;
  refused.emplace_back(
      "another attempt",
      observe(ts::test::issuedParameterLevel(
                  0.5, energy_golden::historyAttempt(h, 1, 1))));
  {
    auto observation = ready;
    observation.time_level.expected_stage_geometry->geometry_revision += 1u;
    refused.emplace_back("stamp of another geometry", observation);
  }
  refused.emplace_back(
      "backward-Euler level",
      observe(ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler,
                                            attempt)));
  {
    auto observation = ready;
    observation.state_vector = other_size.get();
    observation.rate_vector = &h.uPrev();
    refused.emplace_back("state vector of another size", observation);
  }
  const std::vector<std::string> texts{
      "invalid_argument: " + other_attempt,
      "invalid_argument: Dynamic-contact generalized-alpha provenance has a "
      "stale candidate-stage mesh revision.",
      "invalid_argument: " + incomplete,
      "invalid_argument: ",
  };
  ASSERT_EQ(refused.size(), texts.size());
  for (std::size_t row = 0u; row < refused.size(); ++row) {
    const auto& [name, observation] = refused[row];
    auto fresh = participant(ts::SchemeKind::GeneralizedAlpha);
    fresh->beginAttempt(h);
    const auto outcome = capture(*fresh, observation);
    if (texts[row] == "invalid_argument: ") {
      EXPECT_EQ(outcome.rfind(texts[row], 0), 0u) << name << ": " << outcome;
    } else {
      EXPECT_EQ(outcome, texts[row]) << name;
    }
    EXPECT_FALSE(fresh->pendingCapture().has_value()) << name;
  }
  {
    auto fresh = participant(ts::SchemeKind::GeneralizedAlpha);
    EXPECT_EQ(capture(*fresh, ready), "invalid_argument: " + other_attempt)
        << "no attempt began";
    EXPECT_FALSE(fresh->pendingCapture().has_value());
  }

  auto backward_euler = participant(ts::SchemeKind::BackwardEuler);
  EXPECT_EQ(backward_euler->hooks(), ts::StepHook::CandidateStage);
  EXPECT_EQ(resolve(*backward_euler, 0), "endpoint") << "nothing captured";
  // A backward-Euler level resolved with the captured stage still pending
  // (the run's own integrator decides only which row it passes).
  const auto backward_euler_row =
      ts::test::issuedRow(ts::SchemeKind::BackwardEuler);
  try {
    (void)contact->attemptTimeLevel(backward_euler_row.capabilities,
                                    backward_euler_row.record_name, 1, h, 0);
    ADD_FAILURE() << "a captured stage was accepted for an endpoint level";
  } catch (const std::logic_error& error) {
    EXPECT_EQ(std::string(error.what()),
              "Endpoint contact-stage construction received generalized-alpha "
              "provenance.");
  }
  // The endpoint row's own capture: the endpoint level that row issued for the
  // attempt, at the converged state, with the wall fingerprint and the
  // level-set and velocity slices; its contact stage is that level.
  backward_euler->beginAttempt(h);
  EXPECT_EQ(capture(*backward_euler, ready), "invalid_argument: " + incomplete)
      << "the stage of an exact-capture row";
  const auto endpoint_ready =
      energy_golden::backwardEulerObservation(*run.sim.fe_system, h, 1, 0);
  ASSERT_EQ(capture(*backward_euler, endpoint_ready), "captured");
  ASSERT_TRUE(backward_euler->pendingCapture().has_value());
  const auto& endpoint_captured = *backward_euler->pendingCapture();
  EXPECT_EQ(endpoint_captured.time_level, endpoint_ready.time_level);
  EXPECT_EQ(endpoint_captured.stamp, stamp);
  EXPECT_NE(endpoint_captured.boundary_fingerprint, 0u);
  EXPECT_EQ(endpoint_captured.slices.full_state_size, n);
  EXPECT_EQ(endpoint_captured.slices.slices.size(), 2u);
  const auto endpoint_stage = backward_euler->agreedAttemptTimeLevel(
      h, 0, "contact_stage_participant_test");
  EXPECT_EQ(endpoint_stage, endpoint_ready.time_level);
  EXPECT_EQ(ts::test::realWords(endpoint_stage),
            ts::test::realWords(endpoint_ready.time_level));
  EXPECT_EQ(resolve(*backward_euler, 1), stale) << "another attempt";
  backward_euler->clearPendingCapture();

  auto dg0 = participant(ts::SchemeKind::DG0);
  EXPECT_EQ(resolve(*dg0, 0), missing);
#endif
}

// Summation order of the physical endpoint channels (F0.5, map entry
// R2.139).  The preceding accepted group has three interfaces whose surface
// and Young-wall energies cancel (CancellingGroupRun): the participant sums
// each interface's surface + wall first, so the preceding surface and wall
// energy is 1 + 1 + 1.5 = 3.5, where sums per channel give 2.  The channels
// then take the change of the post-transport surface and wall energies from
// that sum.  The preceding set revisions are digests over the three
// interfaces.  The maintenance account (R2.135) prints before the channels;
// neither changes the console precision.
TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceEndpointChannelsSumEachInterfaceSurfaceAndWallFirst)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  energy_golden::CancellingGroupRun run;
  std::vector<svmp::FE::level_set::FunctionalGroupRecord> group;
  for (const int marker : {701, 703, 705}) {
    group.push_back(run.state(marker));
  }
  svmp::Physics::test::recordFunctionalGroups(*run.sim.fe_system, 7u, 0.35, 0.05, 61u, 61u, group);
  energy_golden::EnergyParticipant energy(
      run.context(ts::SchemeKind::BackwardEuler, "backward_euler"), energy_golden::energySources());
  ASSERT_TRUE(energy.has_functional);
  ASSERT_FALSE(energy.evaluate_residual_work);
  auto& h = run.history();
  h.setStepIndex(8);
  h.setDt(0.05);
  h.setTime(0.4);

  application::core::MaintenanceSubstageLedger maintenance(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  maintenance.beginTransaction(makeMaintenanceWorkTransaction(401u));
  maintenance.stageRow(
      application::core::MaintenanceSubstage::Transport, 71u,
      72u, {makeModeledMaintenanceFunctionalValue(4.0, 911u, 1.0, 2.0, -0.5)},
      {makeModeledMaintenanceFunctionalValue(4.0, 912u, 1.1, 1.8, -0.5)});
  maintenance.commitTransaction();
  const auto lines = energy_golden::linesFromDefaultPrecision([&] {
    energy.recordAcceptedStepMaintenanceAccount(h, maintenance, 0u, 0u, 2u);
  });
  ASSERT_TRUE(energy.pending_step_endpoint_channels
                  .has_value());
  // The post-transport surface and wall energies are 3 and -0.25.  With the
  // preceding sum per interface, 3.5, the change is -0.75; the per-channel
  // sum of the same terms, 2, would give 0.75.
  EXPECT_EQ(energy.pending_step_endpoint_channels
                ->real("surface_wall_energy_change"),
            std::optional<double>{-0.75});
  const std::vector<std::string> expected_lines{
      "[INFO] LevelSetMaintenanceWorkLedger: accepted-step energy account "
          "diagnostic=level_set_maintenance_accepted_step_energy step=8 attempt=2 time=0.4 dt=0.05 "
          "transaction_count=1 row_count=1 physical_transport_excluded_from_numerical_maintenance=true "
          "transport_row_count=1 transport_modeled_energy_available=true "
          "accepted_transport_modeled_energy_change=-0.09999999999999964 limiting_row_count=0 "
          "limiting_modeled_energy_available=false accepted_limiting_modeled_energy_change=0 "
          "reinitialization_row_count=0 reinitialization_modeled_energy_available=false "
          "accepted_reinitialization_modeled_energy_change=0 geometry_reconciliation_row_count=0 "
          "geometry_reconciliation_modeled_energy_available=false "
          "accepted_geometry_reconciliation_modeled_energy_change=0 global_correction_row_count=0 "
          "global_correction_modeled_energy_available=false accepted_global_correction_modeled_energy_change=0 "
          "numerical_maintenance_total_row_count=0 numerical_maintenance_total_modeled_energy_available=false "
          "accepted_numerical_maintenance_total_modeled_energy_change=0 maintenance_start_available=true "
          "maintenance_start_algebraic_state_revision=71 "
          "maintenance_start_snapshot_set_revision=9331807152557086065 "
          "maintenance_start_mesh_topology_set_revision=1698995065020016636 "
          "maintenance_start_cut_topology_set_revision=11216477510859210616 "
          "maintenance_start_extension_map_revision=313 maintenance_start_modeled_energy_available=true "
          "maintenance_start_gravitational_potential_power_available=true "
          "maintenance_start_surface_wall_potential_power_available=false "
          "maintenance_start_bulk_viscous_dissipation_available=false "
          "maintenance_start_external_pressure_power_available=false maintenance_start_kinetic_energy=1 "
          "maintenance_start_gravitational_energy=2 maintenance_start_gravitational_potential_power=-0.5 "
          "maintenance_start_liquid_gas_surface_energy=3 maintenance_start_solid_liquid_wall_energy=-0.25 "
          "maintenance_start_surface_wall_potential_power=0 "
          "maintenance_start_volume_constraint_potential_power=0 "
          "maintenance_start_bulk_viscous_dissipation_rate=0 maintenance_start_external_pressure_power=0 "
          "maintenance_start_modeled_stored_energy=5.75 post_transport_available=true "
          "post_transport_algebraic_state_revision=72 post_transport_snapshot_set_revision=13202971005992020410 "
          "post_transport_mesh_topology_set_revision=1698995065020016636 "
          "post_transport_cut_topology_set_revision=11216477510859210616 "
          "post_transport_extension_map_revision=313 post_transport_modeled_energy_available=true "
          "post_transport_gravitational_potential_power_available=true "
          "post_transport_surface_wall_potential_power_available=false "
          "post_transport_bulk_viscous_dissipation_available=false "
          "post_transport_external_pressure_power_available=false post_transport_kinetic_energy=1.1 "
          "post_transport_gravitational_energy=1.8 post_transport_gravitational_potential_power=-0.5 "
          "post_transport_liquid_gas_surface_energy=3 post_transport_solid_liquid_wall_energy=-0.25 "
          "post_transport_surface_wall_potential_power=0 post_transport_volume_constraint_potential_power=0 "
          "post_transport_bulk_viscous_dissipation_rate=0 post_transport_external_pressure_power=0 "
          "post_transport_modeled_stored_energy=5.65 maintenance_end_available=true "
          "maintenance_end_algebraic_state_revision=72 "
          "maintenance_end_snapshot_set_revision=13202971005992020410 "
          "maintenance_end_mesh_topology_set_revision=1698995065020016636 "
          "maintenance_end_cut_topology_set_revision=11216477510859210616 "
          "maintenance_end_extension_map_revision=313 maintenance_end_modeled_energy_available=true "
          "maintenance_end_gravitational_potential_power_available=true "
          "maintenance_end_surface_wall_potential_power_available=false "
          "maintenance_end_bulk_viscous_dissipation_available=false "
          "maintenance_end_external_pressure_power_available=false maintenance_end_kinetic_energy=1.1 "
          "maintenance_end_gravitational_energy=1.8 maintenance_end_gravitational_potential_power=-0.5 "
          "maintenance_end_liquid_gas_surface_energy=3 maintenance_end_solid_liquid_wall_energy=-0.25 "
          "maintenance_end_surface_wall_potential_power=0 maintenance_end_volume_constraint_potential_power=0 "
          "maintenance_end_bulk_viscous_dissipation_rate=0 maintenance_end_external_pressure_power=0 "
          "maintenance_end_modeled_stored_energy=5.65 physical_transport_endpoint_residual_available=true "
          "physical_transport_endpoint_residual=0 numerical_maintenance_endpoint_residual_available=false "
          "numerical_maintenance_endpoint_residual=0 complete_time_discrete_energy_identity=false",
      "[INFO] LevelSetEnergyBalance: maintenance physical endpoint channels "
          "diagnostic=level_set_maintenance_physical_endpoint_channels step=8 attempt=2 time=0.4 dt=0.05 "
          "preceding_accepted_step=7 preceding_accepted_time=0.35 preceding_state_revision=61 "
          "preceding_snapshot_set_revision=11761507760817227350 "
          "preceding_mesh_topology_set_revision=6889057851802030900 "
          "preceding_cut_topology_set_revision=2322528850215319983 "
          "preceding_extension_map_revision_available=false preceding_extension_map_revision=0 "
          "preceding_functional_count=3 preceding_surface_wall_energy=3.5 "
          "post_transport_algebraic_state_revision=72 post_transport_snapshot_set_revision=13202971005992020410 "
          "post_transport_mesh_topology_set_revision=1698995065020016636 "
          "post_transport_cut_topology_set_revision=11216477510859210616 "
          "post_transport_extension_map_revision=313 active_volume_owner_available=true "
          "active_volume_owner_interface_marker=701 preceding_gravitational_energy_available=true "
          "preceding_gravitational_energy=-0.125 surface_wall_energy_change_available=true "
          "surface_wall_energy_change=-0.75 surface_transport_coupling_work_available=false "
          "surface_transport_coupling_work=0 gravitational_energy_change_available=true "
          "gravitational_energy_change=1.925 gravitational_transport_coupling_work_available=true "
          "gravitational_transport_coupling_work=1.95 bulk_viscous_dissipation_rate_available=false "
          "bulk_viscous_dissipation_rate=0 external_pressure_work_available=false external_pressure_work=0 "
          "convection_work_available=false convection_work=0 pressure_continuity_work_available=false "
          "pressure_continuity_work=0 nonconservative_body_force_work_available=false "
          "nonconservative_body_force_work=0 weak_boundary_work_available=false weak_boundary_work=0 "
          "vms_pspg_work_available=false vms_pspg_work=0 cut_stabilization_work_available=false "
          "cut_stabilization_work=0 ghost_penalty_work_available=false ghost_penalty_work=0 "
          "complete_energy_record_connected=false",
      svmp::FE::test::kConsoleLineAtDefaultPrecision,
  };
  EXPECT_EQ(lines, expected_lines);
#endif
}

// The refusals of the physical endpoint channels (map entry R2.139), their
// texts and their types: the inputs (a post-transport endpoint, a finite
// positive duration, finite preceding energies) are checked before the
// channels are evaluated, and an input defect wins over a defect of the
// evaluated channels (not finite, or a negative dissipation).  The account
// is built by hand; the evaluation reads only the duration and the
// post-transport endpoint.
TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceEndpointChannelsRefuseInvalidInputsAndResults)
{
  using Account =
      application::core::MaintenanceStepAccount;
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  constexpr double kMaximum = std::numeric_limits<double>::max();
  const std::string input_text =
      "std::invalid_argument Physical endpoint energy channels require a "
      "complete post-Transport endpoint, positive duration, and finite "
      "preceding energies.";
  const std::string result_text =
      "std::overflow_error Physical endpoint energy-channel evaluation is not "
      "finite or has negative dissipation.";
  Account complete{.step = 3u, .attempt = 1u, .time = 0.15, .dt = 0.05};
  complete.post_transport = Account::Endpoint{.algebraic_state_revision = 52u, .values = MaintenanceRow(MaintenanceEndpointChannel::count)};
  complete.post_transport->values[MaintenanceEndpointChannel::gravitational_energy] = 1.5;
  complete.post_transport->values[MaintenanceEndpointChannel::gravitational_potential_power] = -0.5;
  complete.post_transport->values[MaintenanceEndpointChannel::liquid_gas_surface_energy] = 1.25;
  complete.post_transport->values[MaintenanceEndpointChannel::solid_liquid_wall_energy] = -0.25;
  complete.post_transport->values[MaintenanceEndpointChannel::surface_wall_potential_power] = 0.75;
  complete.post_transport->values[MaintenanceEndpointChannel::volume_constraint_potential_power] = 0.0;
  complete.post_transport->values[MaintenanceEndpointChannel::bulk_viscous_dissipation_rate] = 0.125;
  complete.post_transport->values[MaintenanceEndpointChannel::external_pressure_power] = 2.0;
  auto without_endpoint = complete;
  without_endpoint.post_transport.reset();
  auto nan_dt = complete;
  nan_dt.dt = kNaN;
  auto zero_dt = complete;
  zero_dt.dt = 0.0;
  // DBL_MAX + DBL_MAX overflows: the surface and wall change is infinite.
  auto infinite_change = complete;
  infinite_change.post_transport->values[MaintenanceEndpointChannel::liquid_gas_surface_energy] = kMaximum;
  infinite_change.post_transport->values[MaintenanceEndpointChannel::solid_liquid_wall_energy] = kMaximum;
  auto negative_dissipation = complete;
  negative_dissipation.post_transport->values[MaintenanceEndpointChannel::bulk_viscous_dissipation_rate] = -1.0;
  auto input_and_result_defects = negative_dissipation;
  input_and_result_defects.dt = kNaN;
  struct Case {
    std::string name;
    const Account* account;
    std::optional<double> preceding_gravitational_energy;
    std::optional<double> preceding_surface_wall_energy;
  };
  const std::vector<Case> cases{
      {"complete", &complete, 2.0, 1.0},
      {"no post-transport endpoint", &without_endpoint, 2.0, 1.0},
      {"nan dt", &nan_dt, 2.0, 1.0},
      {"zero dt", &zero_dt, 2.0, 1.0},
      {"nan preceding gravitational energy", &complete, kNaN, 1.0},
      {"nan preceding surface and wall energy", &complete, 2.0, kNaN},
      {"infinite surface and wall change", &infinite_change, 2.0, 1.0},
      {"negative dissipation", &negative_dissipation, 2.0, 1.0},
      {"input and result defects", &input_and_result_defects, 2.0, 1.0},
  };
  std::vector<std::string> outcomes;
  for (const auto& entry : cases) {
    std::string outcome = entry.name + ": ";
    try {
      const std::array<std::pair<std::string, std::optional<svmp::FE::Real>>, 2> preceding{{
          {"preceding_gravitational_energy", entry.preceding_gravitational_energy}, {"preceding_surface_wall_energy", entry.preceding_surface_wall_energy}}};
      const auto channels =
          application::core::maintenanceStepEndpointChannels(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(), *entry.account, preceding);
      (void)channels;
      outcome += "evaluated";
    } catch (const std::invalid_argument& error) {
      outcome += std::string("std::invalid_argument ") + error.what();
    } catch (const std::overflow_error& error) {
      outcome += std::string("std::overflow_error ") + error.what();
    }
    outcomes.push_back(std::move(outcome));
  }
  const std::vector<std::string> expected{
      "complete: evaluated",
      "no post-transport endpoint: " + input_text,
      "nan dt: " + input_text,
      "zero dt: " + input_text,
      "nan preceding gravitational energy: " + input_text,
      "nan preceding surface and wall energy: " + input_text,
      "infinite surface and wall change: " + result_text,
      "negative dissipation: " + result_text,
      "input and result defects: " + input_text,
  };
  EXPECT_EQ(outcomes, expected);
}

// The presence branches of the physical endpoint channel record (map entry
// R2.139) that no other golden prints: a present preceding extension-map
// revision, and an absent surface and wall energy change (absent because the
// preceding surface and wall energy is).  The account is the one-row account
// of ApplicationDriverLevelSetWorkflowsMPI.
// EnergyParticipantPrintsItsRecordsOnTheRootOnly; without preceding energies
// and endpoint powers every channel is absent.
TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceEndpointChannelRecordPrintsEveryPresenceBranch)
{
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  application::core::InterfaceChannelValues value{.interface_marker = 733, .snapshot_revision = 41u, .mesh_topology_revision = 42u, .cut_topology_revision = 43u, .values = MaintenanceRow(MaintenanceChannel::count)};
  value.values[MaintenanceChannel::active_measure] = 0.5;
  value.values[MaintenanceChannel::liquid_gas_area] = 2.0;
  value.values[MaintenanceChannel::surface_energy] = 1.3;
  value.values[MaintenanceChannel::total_potential] = 1.3;
  value.values[MaintenanceChannel::wetted_wall_area] = 0.0;
  value.values[MaintenanceChannel::contact_measure] = 0.0;
  value.values[MaintenanceChannel::young_wall_energy] = 0.0;
  value.values[MaintenanceChannel::volume_constraint_potential] = 0.0;
  application::core::MaintenanceSubstageLedger maintenance(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  maintenance.beginTransaction(
      application::core::MaintenanceLedgerTransaction{
          .transaction_id = 1u,
          .step = 3u,
          .attempt = 1u,
          .time = 0.15,
          .dt = 0.05,
          .declared_stage = application::core::LevelSetMaintenanceScheduleStage::
              ProspectiveAcceptedEndpoint,
      });
  maintenance.stageRow(
      application::core::MaintenanceSubstage::Transport, 51u, 52u,
      {value}, {value});
  maintenance.commitTransaction();
  const auto account = svmp::FE::level_set::accumulateMaintenanceStepAccount(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(),
      maintenance.acceptedAttempts(), maintenance.acceptedRows());
  ASSERT_TRUE(account.has_value());
  const std::array<std::pair<std::string, std::optional<svmp::FE::Real>>, 2> preceding{{
      {"preceding_gravitational_energy", std::nullopt}, {"preceding_surface_wall_energy", std::nullopt}}};
  const auto channels = application::core::maintenanceStepEndpointChannels(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(), *account, preceding);
  // The preceding group's surface and wall energy as the log is handed it,
  // without an owner.
  auto logged = channels;
  logged.set("preceding_surface_wall_energy", svmp::FE::Real{1.25}).setAbsent("owner_interface_marker");
  const svmp::FE::systems::EnergyBalanceEndpoint preceding_group{
      .accepted_step = 2u, .accepted_time = 0.1, .state_revision = 61u, .snapshot_set_revision = 62u,
      .mesh_topology_set_revision = 63u, .cut_topology_set_revision = 64u,
      .extension_map_revision = std::uint64_t{7u}};
  const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
    svmp::FE::level_set::logAccountEndpointChannels(
        svmp::Physics::formulations::navier_stokes::post::freeSurfaceEnergyStepSources(), *account, logged,
        preceding_group, 1u);
  });
  const std::vector<std::string> expected{
      "[INFO] LevelSetEnergyBalance: maintenance physical endpoint channels "
          "diagnostic=level_set_maintenance_physical_endpoint_channels step=3 attempt=1 time=0.15 dt=0.05 "
          "preceding_accepted_step=2 preceding_accepted_time=0.1 preceding_state_revision=61 "
          "preceding_snapshot_set_revision=62 preceding_mesh_topology_set_revision=63 "
          "preceding_cut_topology_set_revision=64 preceding_extension_map_revision_available=true "
          "preceding_extension_map_revision=7 preceding_functional_count=1 preceding_surface_wall_energy=1.25 "
          "post_transport_algebraic_state_revision=52 post_transport_snapshot_set_revision=4352230386802321249 "
          "post_transport_mesh_topology_set_revision=6584545793769910658 "
          "post_transport_cut_topology_set_revision=8816861200737500067 post_transport_extension_map_revision=0 "
          "active_volume_owner_available=false active_volume_owner_interface_marker=-1 "
          "preceding_gravitational_energy_available=false preceding_gravitational_energy=0 "
          "surface_wall_energy_change_available=false surface_wall_energy_change=0 "
          "surface_transport_coupling_work_available=false surface_transport_coupling_work=0 "
          "gravitational_energy_change_available=false gravitational_energy_change=0 "
          "gravitational_transport_coupling_work_available=false gravitational_transport_coupling_work=0 "
          "bulk_viscous_dissipation_rate_available=false bulk_viscous_dissipation_rate=0 "
          "external_pressure_work_available=false external_pressure_work=0 convection_work_available=false "
          "convection_work=0 pressure_continuity_work_available=false pressure_continuity_work=0 "
          "nonconservative_body_force_work_available=false nonconservative_body_force_work=0 "
          "weak_boundary_work_available=false weak_boundary_work=0 vms_pspg_work_available=false "
          "vms_pspg_work=0 cut_stabilization_work_available=false cut_stabilization_work=0 "
          "ghost_penalty_work_available=false ghost_penalty_work=0 complete_energy_record_connected=false",
      svmp::FE::test::kConsoleLineAfterPrecisionChange,
  };
  EXPECT_EQ(lines, expected);
}

// Each field of the physical endpoint channel record (map entry R2.139)
// prints a value of its own (booleans aside), through the energy
// participant.  The other R2.139 goldens repeat values across fields: 0 for
// every absent channel and residual work, equal post-transport and
// maintenance-end endpoints, equal preceding and post-transport set
// revisions.  Here the preceding accepted group is CancellingGroupRun's at
// step 7 with extension map 59 (owner 701, preceding gravitational energy
// -0.125, preceding surface and wall energy 3.5); the maintenance chain is a
// transport row and a reinitialization row of one interface whose three
// endpoints differ in every value the record could read; and the
// participant evaluates residual work (the flag is set by hand) with a
// staged stage of seven distinct works for the account's step, attempt and
// maintenance start.  The account record (R2.135) printed before the
// channels is left out.
TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceEndpointChannelRecordPrintsEachFieldFromItsOwnValue)
{
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
  namespace ts = svmp::FE::timestepping;
  energy_golden::CancellingGroupRun run;
  std::vector<svmp::FE::level_set::FunctionalGroupRecord> group;
  for (const int marker : {701, 703, 705}) {
    group.push_back(run.state(marker));
  }
  svmp::Physics::test::recordFunctionalGroups(*run.sim.fe_system, 7u, 0.35, 0.05, 61u, 61u, group, 59u);
  energy_golden::EnergyParticipant energy(
      run.context(ts::SchemeKind::BackwardEuler, "backward_euler"), energy_golden::energySources());
  ASSERT_TRUE(energy.has_functional);
  energy.evaluate_residual_work = true;
  // The attempt's law, as beginAttempt holds it: the attempt is evaluated.
  energy.attempt_energy_law =
      ts::issuedEnergyLaw(ts::test::schemeOptions(ts::SchemeKind::BackwardEuler), 8, 0.05, 0.05).law;
  ASSERT_TRUE(energy.attempt_energy_law.has_value());
  energy.pending_residual_work.emplace(
      energy_golden::EnergyParticipant::StagedResidualWork{
          .step = 8u,
          .attempt_index = 1,
          .time = 0.4,
          .dt = 0.05,
          .algebraic_state_revision = 71u,
          .endpoint_state_revision = 71u,
          // The row of the residual-work record, in its channels' order:
          // convection, pressure continuity, nonconservative body force, weak
          // boundary, VMS PSPG, cut stabilization, ghost penalty.
          .channels = {-0.5, 0.375, -0.0625, 1.125, -1.75, 2.5, -3.25},
      });
  auto& h = run.history();
  h.setStepIndex(8);
  h.setDt(0.05);
  h.setTime(0.4);

  // Interface 409 at one maintenance endpoint.
  struct Endpoint {
    std::uint64_t snapshot{0u};
    std::uint64_t mesh_topology{0u};
    std::uint64_t cut_topology{0u};
    double surface{0.0};
    double wall{0.0};
    double kinetic{0.0};
    double gravitational{0.0};
    double gravitational_power{0.0};
    double surface_wall_power{0.0};
    double volume_constraint_power{0.0};
    double dissipation{0.0};
    double exterior_power{0.0};
  };
  const auto value = [](const Endpoint& endpoint) {
    application::core::InterfaceChannelValues result{.interface_marker = 409, .snapshot_revision = endpoint.snapshot, .mesh_topology_revision = endpoint.mesh_topology, .cut_topology_revision = endpoint.cut_topology, .values = MaintenanceRow(MaintenanceChannel::count)};
    result.values[MaintenanceChannel::active_measure] = 1.25;
    result.values[MaintenanceChannel::liquid_gas_area] = 2.5;
    result.values[MaintenanceChannel::wetted_wall_area] = 0.75;
    result.values[MaintenanceChannel::contact_measure] = 0.5;
    result.values[MaintenanceChannel::surface_energy] = endpoint.surface;
    result.values[MaintenanceChannel::young_wall_energy] = endpoint.wall;
    result.values[MaintenanceChannel::volume_constraint_potential] = 0.5;
    result.values[MaintenanceChannel::total_potential] = endpoint.surface + endpoint.wall + 0.5;
    result.values[MaintenanceChannel::kinetic_energy] = endpoint.kinetic;
    result.values[MaintenanceChannel::gravitational_energy] = endpoint.gravitational;
    result.values[MaintenanceChannel::gravitational_potential_power] = endpoint.gravitational_power;
    result.values[MaintenanceChannel::surface_wall_potential_power] = endpoint.surface_wall_power;
    result.values[MaintenanceChannel::volume_constraint_potential_power] = endpoint.volume_constraint_power;
    result.values[MaintenanceChannel::bulk_viscous_dissipation_rate] = endpoint.dissipation;
    result.values[MaintenanceChannel::external_pressure_power] = endpoint.exterior_power;
    result.values[MaintenanceChannel::modeled_stored_energy] = endpoint.kinetic + endpoint.gravitational +
                                   endpoint.surface + endpoint.wall;
    return result;
  };
  const auto start = value({.snapshot = 921u, .mesh_topology = 27u,
                            .cut_topology = 33u, .surface = 4.25,
                            .wall = -0.625, .kinetic = 0.75,
                            .gravitational = 1.375,
                            .gravitational_power = -1.25,
                            .surface_wall_power = 0.625,
                            .volume_constraint_power = 0.0625,
                            .dissipation = 0.1875, .exterior_power = 3.5});
  const auto post_transport = value(
      {.snapshot = 922u, .mesh_topology = 29u, .cut_topology = 35u,
       .surface = 4.5, .wall = -0.75, .kinetic = 0.875,
       .gravitational = 0.875, .gravitational_power = -2.0,
       .surface_wall_power = 1.5, .volume_constraint_power = 0.125,
       .dissipation = 0.3125, .exterior_power = 4.0});
  const auto end = value({.snapshot = 923u, .mesh_topology = 31u,
                          .cut_topology = 37u, .surface = 4.75,
                          .wall = -0.875, .kinetic = 1.0,
                          .gravitational = 0.625,
                          .gravitational_power = -2.25,
                          .surface_wall_power = 1.75,
                          .volume_constraint_power = 0.1875,
                          .dissipation = 0.4375, .exterior_power = 4.5});
  application::core::MaintenanceSubstageLedger maintenance(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  maintenance.beginTransaction(makeMaintenanceWorkTransaction(401u));
  maintenance.stageRow(
      application::core::MaintenanceSubstage::Transport, 71u,
      72u, {start}, {post_transport}, 317u);
  maintenance.stageRow(
      application::core::MaintenanceSubstage::Reinitialization,
      72u, 73u, {post_transport}, {end}, 331u);
  maintenance.commitTransaction();
  const auto lines = svmp::FE::test::withoutDiagnostics(
      energy_golden::linesFromDefaultPrecision([&] {
        energy.recordAcceptedStepMaintenanceAccount(h, maintenance, 0u, 0u,
                                                    2u);
      }),
      {"level_set_maintenance_accepted_step_energy"});
  // Channels: (4.5 - 0.75) - 3.5 = 0.25 and 0.25 - 0.05 * 1.5 = 0.175;
  // 0.875 - (-0.125) = 1 and 1 - 0.05 * (-2) = 1.1; dissipation 0.3125;
  // 0.05 * 4 = 0.2.
  const std::vector<std::string> expected_lines{
      "[INFO] LevelSetEnergyBalance: maintenance physical endpoint channels "
          "diagnostic=level_set_maintenance_physical_endpoint_channels step=8 attempt=2 time=0.4 dt=0.05 "
          "preceding_accepted_step=7 preceding_accepted_time=0.35 preceding_state_revision=61 "
          "preceding_snapshot_set_revision=11761507760817227350 "
          "preceding_mesh_topology_set_revision=6889057851802030900 "
          "preceding_cut_topology_set_revision=2322528850215319983 "
          "preceding_extension_map_revision_available=true preceding_extension_map_revision=59 "
          "preceding_functional_count=3 preceding_surface_wall_energy=3.5 "
          "post_transport_algebraic_state_revision=72 post_transport_snapshot_set_revision=16690841695018671210 "
          "post_transport_mesh_topology_set_revision=14704348199885861416 "
          "post_transport_cut_topology_set_revision=11416159021888355286 "
          "post_transport_extension_map_revision=317 active_volume_owner_available=true "
          "active_volume_owner_interface_marker=701 preceding_gravitational_energy_available=true "
          "preceding_gravitational_energy=-0.125 surface_wall_energy_change_available=true "
          "surface_wall_energy_change=0.25 surface_transport_coupling_work_available=true "
          "surface_transport_coupling_work=0.175 gravitational_energy_change_available=true "
          "gravitational_energy_change=1 gravitational_transport_coupling_work_available=true "
          "gravitational_transport_coupling_work=1.1 bulk_viscous_dissipation_rate_available=true "
          "bulk_viscous_dissipation_rate=0.3125 external_pressure_work_available=true "
          "external_pressure_work=0.2 convection_work_available=true convection_work=-0.5 "
          "pressure_continuity_work_available=true pressure_continuity_work=0.375 "
          "nonconservative_body_force_work_available=true nonconservative_body_force_work=-0.0625 "
          "weak_boundary_work_available=true weak_boundary_work=1.125 vms_pspg_work_available=true "
          "vms_pspg_work=-1.75 cut_stabilization_work_available=true cut_stabilization_work=2.5 "
          "ghost_penalty_work_available=true ghost_penalty_work=-3.25 complete_energy_record_connected=false",
      svmp::FE::test::kConsoleLineAtDefaultPrecision,
  };
  EXPECT_EQ(lines, expected_lines);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceWorkLedgerCountsOneBulkOwnerAcrossMultipleInterfaces)
{
  application::core::MaintenanceSubstageLedger ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  ledger.beginTransaction(makeMaintenanceWorkTransaction(110u));
  auto secondary_before = makeMaintenanceFunctionalValue(
      /*total_potential=*/1.5,
      /*snapshot_revision=*/653u,
      /*mesh_topology_revision=*/19u,
      /*cut_topology_revision=*/23u,
      /*interface_marker=*/408);
  secondary_before.values[MaintenanceChannel::surface_energy] = 1.0;
  secondary_before.values[MaintenanceChannel::young_wall_energy] = -0.1;
  secondary_before.values[MaintenanceChannel::volume_constraint_potential] =
      secondary_before.values[MaintenanceChannel::total_potential].value() -
      secondary_before.values[MaintenanceChannel::surface_energy].value() -
      secondary_before.values[MaintenanceChannel::young_wall_energy].value();
  auto secondary_after = makeMaintenanceFunctionalValue(
      /*total_potential=*/1.75,
      /*snapshot_revision=*/654u,
      /*mesh_topology_revision=*/19u,
      /*cut_topology_revision=*/23u,
      /*interface_marker=*/408);
  secondary_after.values[MaintenanceChannel::surface_energy] = 1.2;
  secondary_after.values[MaintenanceChannel::young_wall_energy] = -0.05;
  secondary_after.values[MaintenanceChannel::volume_constraint_potential] =
      secondary_after.values[MaintenanceChannel::total_potential].value() -
      secondary_after.values[MaintenanceChannel::surface_energy].value() -
      secondary_after.values[MaintenanceChannel::young_wall_energy].value();

  ledger.stageRow(
      application::core::MaintenanceSubstage::
          Reinitialization,
      2601u,
      2602u,
      {makeModeledMaintenanceFunctionalValue(
           /*total_potential=*/4.0,
           /*snapshot_revision=*/651u,
           /*kinetic_energy=*/1.0,
           /*gravitational_energy=*/2.0,
           /*gravitational_potential_power=*/-0.5),
       secondary_before},
      {makeModeledMaintenanceFunctionalValue(
           /*total_potential=*/4.0,
           /*snapshot_revision=*/652u,
           /*kinetic_energy=*/1.5,
           /*gravitational_energy=*/1.8,
           /*gravitational_potential_power=*/-0.4),
       secondary_after});

  ASSERT_EQ(ledger.trialRows().size(), 1u);
  ASSERT_TRUE(
      ledger.trialRows()
          .front()
          .modeled_energy_numerical_work.has_value());
  EXPECT_NEAR(
      *ledger.trialRows()
           .front()
           .modeled_energy_numerical_work,
      0.55,
      2.0e-15);
  ledger.commitTransaction();
  ASSERT_EQ(ledger.acceptedRows().size(), 1u);
  ASSERT_TRUE(
      ledger.acceptedRows()
          .front()
          .accepted_modeled_energy_numerical_work.has_value());
  EXPECT_NEAR(
      *ledger.acceptedRows()
           .front()
           .accepted_modeled_energy_numerical_work,
      0.55,
      2.0e-15);
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceWorkLedgerRejectsDuplicateBulkEnergyOwners)
{
  application::core::MaintenanceSubstageLedger ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  ledger.beginTransaction(makeMaintenanceWorkTransaction(111u));
  auto second_before = makeModeledMaintenanceFunctionalValue(
      /*total_potential=*/2.0,
      /*snapshot_revision=*/655u,
      /*kinetic_energy=*/0.5,
      /*gravitational_energy=*/0.75,
      /*gravitational_potential_power=*/-0.2);
  second_before.interface_marker = 408;
  auto second_after = second_before;
  second_after.snapshot_revision = 656u;

  EXPECT_THROW(
      ledger.stageRow(
          application::core::MaintenanceSubstage::
              Reinitialization,
          2701u,
          2702u,
          {makeModeledMaintenanceFunctionalValue(
               /*total_potential=*/4.0,
               /*snapshot_revision=*/651u,
               /*kinetic_energy=*/1.0,
               /*gravitational_energy=*/2.0,
               /*gravitational_potential_power=*/-0.5),
           second_before},
          {makeModeledMaintenanceFunctionalValue(
               /*total_potential=*/4.0,
               /*snapshot_revision=*/652u,
               /*kinetic_energy=*/1.5,
               /*gravitational_energy=*/1.8,
               /*gravitational_potential_power=*/-0.4),
           second_after}),
      std::invalid_argument);
  EXPECT_TRUE(ledger.trialRows().empty());
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceWorkLedgerReportsSameStateAsZeroWork)
{
  application::core::MaintenanceSubstageLedger ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  ledger.beginTransaction(makeMaintenanceWorkTransaction(103u));
  const auto state = makeMaintenanceFunctionalValue(4.5, 701u);
  ledger.stageRow(
      application::core::MaintenanceSubstage::
          GlobalCorrection,
      3001u,
      3001u,
      {state},
      {state});
  ledger.commitTransaction();

  ASSERT_EQ(ledger.acceptedRows().size(), 1u);
  EXPECT_DOUBLE_EQ(ledger.acceptedRows().front().numerical_work, 0.0);
  EXPECT_DOUBLE_EQ(
      ledger.acceptedRows().front().accepted_numerical_work, 0.0);
  EXPECT_EQ(
      ledger.acceptedRows().front().snapshot_set_revision_before,
      ledger.acceptedRows().front().snapshot_set_revision_after);
  EXPECT_EQ(
      ledger.acceptedRows().front().mesh_topology_set_revision_before,
      ledger.acceptedRows().front().mesh_topology_set_revision_after);
  EXPECT_EQ(
      ledger.acceptedRows().front().cut_topology_set_revision_before,
      ledger.acceptedRows().front().cut_topology_set_revision_after);
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceWorkLedgerRollbackPublishesNoAcceptedRow)
{
  application::core::MaintenanceSubstageLedger ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  ledger.beginTransaction(makeMaintenanceWorkTransaction(104u));
  ledger.stageRow(
      application::core::MaintenanceSubstage::
          Reinitialization,
      4001u,
      4002u,
      {makeModeledMaintenanceFunctionalValue(
          5.0, 801u, 1.0, 2.0, -0.5)},
      {makeModeledMaintenanceFunctionalValue(
          5.75, 802u, 1.2, 2.1, -0.4)});
  ledger.rejectTransaction();

  EXPECT_TRUE(ledger.trialRows().empty());
  EXPECT_TRUE(ledger.acceptedRows().empty());
  ASSERT_EQ(ledger.rejectedRows().size(), 1u);
  EXPECT_EQ(
      ledger.rejectedRows().front().status,
      application::core::EnergyBalanceAttemptStatus::Rejected);
  EXPECT_DOUBLE_EQ(
      ledger.rejectedRows().front().numerical_work, 0.75);
  EXPECT_DOUBLE_EQ(
      ledger.rejectedRows().front().accepted_numerical_work, 0.0);
  ASSERT_TRUE(
      ledger.rejectedRows()
          .front()
          .modeled_energy_numerical_work.has_value());
  EXPECT_NEAR(
      *ledger.rejectedRows()
           .front()
           .modeled_energy_numerical_work,
      0.3,
      1.0e-15);
  ASSERT_TRUE(
      ledger.rejectedRows()
          .front()
          .accepted_modeled_energy_numerical_work.has_value());
  EXPECT_DOUBLE_EQ(
      *ledger.rejectedRows()
           .front()
           .accepted_modeled_energy_numerical_work,
      0.0);
  ASSERT_EQ(ledger.rejectedAttempts().size(), 1u);
  EXPECT_EQ(
      ledger.rejectedAttempts().front().status,
      application::core::EnergyBalanceAttemptStatus::Rejected);
  EXPECT_EQ(ledger.rejectedAttempts().front().row_count, 1u);
  EXPECT_DOUBLE_EQ(
      ledger.rejectedAttempts().front().accepted_numerical_work,
      0.0);
  ASSERT_TRUE(
      ledger.rejectedAttempts()
          .front()
          .accepted_modeled_energy_numerical_work.has_value());
  EXPECT_DOUBLE_EQ(
      *ledger.rejectedAttempts()
           .front()
           .accepted_modeled_energy_numerical_work,
      0.0);
  const auto& rejected_breakdown =
      ledger.rejectedAttempts()
          .front()
          .modeled_energy_breakdown;
  EXPECT_EQ(rejected_breakdown.reinitialization.row_count, 1u);
  ASSERT_TRUE(
      rejected_breakdown.reinitialization
          .modeled_energy_change.has_value());
  ASSERT_TRUE(
      rejected_breakdown.reinitialization
          .accepted_modeled_energy_change.has_value());
  EXPECT_NEAR(
      *rejected_breakdown.reinitialization
           .modeled_energy_change,
      0.3,
      1.0e-15);
  EXPECT_DOUBLE_EQ(
      *rejected_breakdown.reinitialization
           .accepted_modeled_energy_change,
      0.0);
  ASSERT_TRUE(
      rejected_breakdown.numerical_maintenance_total
          .accepted_modeled_energy_change.has_value());
  EXPECT_DOUBLE_EQ(
      *rejected_breakdown.numerical_maintenance_total
           .accepted_modeled_energy_change,
      0.0);
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceWorkLedgerRejectsDiscontinuousRows)
{
  application::core::MaintenanceSubstageLedger ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  ledger.beginTransaction(makeMaintenanceWorkTransaction(105u));
  const auto initial =
      makeMaintenanceFunctionalValue(6.0, 901u, 21u, 31u);
  const auto intermediate =
      makeMaintenanceFunctionalValue(6.2, 902u, 21u, 31u);
  const auto final =
      makeMaintenanceFunctionalValue(6.1, 903u, 21u, 31u);
  ledger.stageRow(
      application::core::MaintenanceSubstage::
          Reinitialization,
      5001u,
      5002u,
      {initial},
      {intermediate},
      314u);

  EXPECT_THROW(
      ledger.stageRow(
          application::core::MaintenanceSubstage::
              GlobalCorrection,
          5999u,
          5003u,
          {intermediate},
          {final}),
      std::invalid_argument);
  auto discontinuous_functional = intermediate;
  discontinuous_functional.values[MaintenanceChannel::total_potential].value() += 0.25;
  EXPECT_THROW(
      ledger.stageRow(
          application::core::MaintenanceSubstage::
              GlobalCorrection,
          5002u,
          5003u,
          {discontinuous_functional},
          {final}),
      std::invalid_argument);
  ASSERT_TRUE(ledger.transactionActive());
  ASSERT_EQ(ledger.trialRows().size(), 1u);

  ledger.stageRow(
      application::core::MaintenanceSubstage::
          GlobalCorrection,
      5002u,
      5003u,
      {intermediate},
      {final});
  ledger.commitTransaction();
  ASSERT_EQ(ledger.acceptedRows().size(), 2u);
  ASSERT_TRUE(
      ledger.acceptedRows()[1].extension_map_revision_before.has_value());
  ASSERT_TRUE(
      ledger.acceptedRows()[1].extension_map_revision_after.has_value());
  EXPECT_EQ(
      *ledger.acceptedRows()[1].extension_map_revision_before, 314u);
  EXPECT_EQ(
      *ledger.acceptedRows()[1].extension_map_revision_after, 314u);
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceWorkLedgerPublishesZeroRowAttemptOutcomes)
{
  application::core::MaintenanceSubstageLedger ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  ledger.beginTransaction(makeMaintenanceWorkTransaction(106u));
  ledger.rejectTransaction();
  EXPECT_TRUE(ledger.rejectedRows().empty());
  ASSERT_EQ(ledger.rejectedAttempts().size(), 1u);
  EXPECT_EQ(ledger.rejectedAttempts().front().row_count, 0u);
  EXPECT_DOUBLE_EQ(
      ledger.rejectedAttempts().front().numerical_work, 0.0);
  EXPECT_DOUBLE_EQ(
      ledger.rejectedAttempts().front().accepted_numerical_work,
      0.0);
  EXPECT_FALSE(
      ledger.rejectedAttempts()
          .front()
          .modeled_energy_numerical_work.has_value());
  EXPECT_FALSE(
      ledger.rejectedAttempts()
          .front()
          .accepted_modeled_energy_numerical_work.has_value());
  EXPECT_EQ(
      ledger.rejectedAttempts()
          .front()
          .modeled_energy_breakdown
          .numerical_maintenance_total.row_count,
      0u);
  EXPECT_FALSE(
      ledger.rejectedAttempts()
          .front()
          .modeled_energy_breakdown
          .numerical_maintenance_total.modeled_energy_change
          .has_value());

  ledger.beginTransaction(makeMaintenanceWorkTransaction(107u));
  ledger.commitTransaction();
  EXPECT_TRUE(ledger.acceptedRows().empty());
  ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);
  EXPECT_EQ(ledger.acceptedAttempts().front().row_count, 0u);
  EXPECT_DOUBLE_EQ(
      ledger.acceptedAttempts().front().accepted_numerical_work,
      0.0);
  EXPECT_FALSE(
      ledger.acceptedAttempts()
          .front()
          .modeled_energy_numerical_work.has_value());
  EXPECT_FALSE(
      ledger.acceptedAttempts()
          .front()
          .accepted_modeled_energy_numerical_work.has_value());
  EXPECT_EQ(
      ledger.acceptedAttempts()
          .front()
          .modeled_energy_breakdown.transport.row_count,
      0u);
  const auto zero_row_step_account =
      svmp::FE::level_set::accumulateMaintenanceStepAccount(*svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema(),
              ledger.acceptedAttempts(), ledger.acceptedRows());
  ASSERT_TRUE(zero_row_step_account.has_value());
  EXPECT_EQ(zero_row_step_account->transaction_count, 1u);
  EXPECT_EQ(zero_row_step_account->row_count, 0u);
  EXPECT_FALSE(
      zero_row_step_account->maintenance_start.has_value());
  EXPECT_FALSE(
      zero_row_step_account->post_transport.has_value());
  EXPECT_FALSE(
      zero_row_step_account->maintenance_end.has_value());
  EXPECT_FALSE(
      zero_row_step_account
          ->numerical_maintenance_endpoint_residual.has_value());
  EXPECT_THROW(
      ledger.beginTransaction(makeMaintenanceWorkTransaction(107u)),
      std::invalid_argument);
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceWorkLedgerRequiresExplicitCutTopologyProvenance)
{
  application::core::MaintenanceSubstageLedger ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  ledger.beginTransaction(makeMaintenanceWorkTransaction(108u));
  auto missing_topology =
      makeMaintenanceFunctionalValue(7.0, 1001u);
  missing_topology.cut_topology_revision = 0u;
  EXPECT_THROW(
      ledger.stageRow(
          application::core::MaintenanceSubstage::
              Reinitialization,
          6001u,
          6002u,
          {missing_topology},
          {makeMaintenanceFunctionalValue(7.1, 1002u)}),
      std::invalid_argument);
  EXPECT_TRUE(ledger.trialRows().empty());
  ledger.rejectTransaction();
  ASSERT_EQ(ledger.rejectedAttempts().size(), 1u);
  EXPECT_EQ(ledger.rejectedAttempts().front().row_count, 0u);
}

TEST(ApplicationDriverLevelSetWorkflows,
     MaintenanceWorkLedgerRejectsInvalidFunctionalIdentityBeforeStaging)
{
  application::core::MaintenanceSubstageLedger initial_epoch_ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  initial_epoch_ledger.beginTransaction(
      makeMaintenanceWorkTransaction(111u));
  auto initial_epoch_before =
      makeMaintenanceFunctionalValue(7.0, 1001u);
  initial_epoch_before.mesh_topology_revision = 0u;
  auto initial_epoch_after =
      makeMaintenanceFunctionalValue(7.1, 1002u);
  initial_epoch_after.mesh_topology_revision = 0u;
  EXPECT_NO_THROW(
      initial_epoch_ledger.stageRow(
          application::core::MaintenanceSubstage::
              Reinitialization,
          6101u,
          6102u,
          {initial_epoch_before},
          {initial_epoch_after}));
  ASSERT_EQ(initial_epoch_ledger.trialRows().size(), 1u);
  EXPECT_NE(
      initial_epoch_ledger.trialRows()
          .front()
          .mesh_topology_set_revision_before,
      0u);
  EXPECT_EQ(
      initial_epoch_ledger.trialRows()
          .front()
          .mesh_topology_set_revision_before,
      initial_epoch_ledger.trialRows()
          .front()
          .mesh_topology_set_revision_after);
  initial_epoch_ledger.rejectTransaction();

  application::core::MaintenanceSubstageLedger ledger(svmp::Physics::formulations::navier_stokes::post::maintenanceLedgerSchema());
  ledger.beginTransaction(makeMaintenanceWorkTransaction(112u));
  const auto valid =
      makeMaintenanceFunctionalValue(7.1, 1002u);

  EXPECT_THROW(
      ledger.stageRow(
          static_cast<
              application::core::MaintenanceSubstage>(
              255u),
          6101u,
          6102u,
          {makeMaintenanceFunctionalValue(7.0, 1001u)},
          {valid}),
      std::invalid_argument);
  EXPECT_TRUE(ledger.trialRows().empty());

  auto negative_measure =
      makeMaintenanceFunctionalValue(7.0, 1001u);
  negative_measure.values[MaintenanceChannel::active_measure] = -0.25;
  EXPECT_THROW(
      ledger.stageRow(
          application::core::MaintenanceSubstage::
              Reinitialization,
          6101u,
          6102u,
          {negative_measure},
          {valid}),
      std::invalid_argument);
  EXPECT_TRUE(ledger.trialRows().empty());

  auto inconsistent_potential =
      makeMaintenanceFunctionalValue(7.0, 1001u);
  inconsistent_potential.values[MaintenanceChannel::total_potential].value() += 0.125;
  EXPECT_THROW(
      ledger.stageRow(
          application::core::MaintenanceSubstage::
              Reinitialization,
          6101u,
          6102u,
          {inconsistent_potential},
          {valid}),
      std::invalid_argument);
  EXPECT_TRUE(ledger.trialRows().empty());

  ledger.rejectTransaction();
  ASSERT_EQ(ledger.rejectedAttempts().size(), 1u);
  EXPECT_EQ(ledger.rejectedAttempts().front().row_count, 0u);
}

TEST(ApplicationDriverLevelSetWorkflows,
     ConvergedMaintenanceAppliesOneRepresentationDeltaToEveryHistoryLevel)
{
  // The frozen WP-8 matrix records this name.  Decision D47 retired the
  // projection reinitialization that the test first used as its maintenance
  // operation; the sign-definite patch bounds now produce the representation
  // change.  The single triangle lies in one phase, so every node is clamped
  // into the range of the previous accepted state.
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  const auto capture_gate = lifecycle_capture::captureGate();
  auto mesh = makeWorkflowTriangleMesh();
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Triangle3,
      /*order=*/1);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi",
      .space = scalar_space,
      .components = 1,
  });
  ASSERT_NO_THROW(system->setup({}));
  lifecycle_capture::ScalarP1VertexMap canonical_map;
  if (capture_gate.enabled) {
    const std::array<std::string_view, 1> expected_fields{"phi"};
    canonical_map = lifecycle_capture::captureScalarP1VertexMap(
        *system, *mesh, expected_fields);
    ASSERT_EQ(canonical_map.rows.size(), 3u);
  }

  const auto make_plane = [&](svmp::FE::Real offset,
                              svmp::FE::Real gradient_scale) {
    std::vector<svmp::FE::Real> values(mesh->n_vertices(), 0.0);
    for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
      values[vertex] = gradient_scale *
          (workflowVertexPoint(*mesh, vertex)[0] - offset);
    }
    const auto coefficients = projectWorkflowVertexValues(
        *system,
        phi,
        values,
        /*components=*/1u,
        "ApplicationDriver maintenance-history plane");
    std::vector<svmp::FE::Real> solution(
        static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
    writeWorkflowFieldSlice(*system, phi, coefficients, solution);
    return solution;
  };
  // phi = x - 2 is negative on the whole triangle, with range [-2, -1].  The
  // transported endpoint is three times steeper; every node leaves that
  // range and is clamped to -2.
  const auto previous_accepted = make_plane(2.0, 1.0);
  const auto current_before = make_plane(2.0, 3.0);
  const auto previous_before = make_plane(2.1, 1.0);
  const auto previous2_before = make_plane(2.2, 1.0);

  std::unique_ptr<svmp::FE::backends::BackendFactory> factory;
  try {
    factory = svmp::FE::backends::BackendFactory::create(
        svmp::FE::backends::BackendKind::FSILS);
  } catch (const std::exception&) {
    GTEST_SKIP() << "Requires an available FE vector backend.";
  }
  auto history = svmp::FE::timestepping::TimeHistory::allocate(
      *factory,
      system->dofHandler().getNumDofs(),
      /*history_depth=*/2,
      /*allocate_second_order_state=*/true);
  history.setStepIndex(1);
  history.setDt(0.1);
  history.setPrevDt(0.1);
  scatterFeOrderedSolution(history.u(), current_before);
  scatterFeOrderedSolution(history.uPrev(), previous_before);
  scatterFeOrderedSolution(history.uPrev2(), previous2_before);
  std::vector<svmp::FE::Real> rate_before(current_before.size(), 0.375);
  scatterFeOrderedSolution(history.uDot(), rate_before);
  const auto current_revision_before =
      capture_gate.enabled ? history.u().valueRevision() : 0u;
  const auto previous_revision_before =
      capture_gate.enabled ? history.uPrev().valueRevision() : 0u;
  const auto previous2_revision_before =
      capture_gate.enabled ? history.uPrev2().valueRevision() : 0u;
  const auto rate_revision_before =
      capture_gate.enabled ? history.uDot().valueRevision() : 0u;
  if (capture_gate.enabled) {
    lifecycle_capture::validateCompleteOwnedVector(
        history.u(), canonical_map, current_before);
    lifecycle_capture::validateCompleteOwnedVector(
        history.uPrev(), canonical_map, previous_before);
    lifecycle_capture::validateCompleteOwnedVector(
        history.uPrev2(), canonical_map, previous2_before);
    lifecycle_capture::validateCompleteOwnedVector(
        history.uDot(), canonical_map, rate_before);
  }

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);

  application::core::ResolvedLevelSetMaintenanceCompatibilityConfiguration request_configuration;
  request_configuration.transport.level_set.field_name = "phi";
  request_configuration.transport.sign_definite_patch_bounds.enabled = true;
  auto request = freezeMaintenanceConfiguration(
      std::move(request_configuration));
  std::vector<LevelSetMaintenanceRequest> requests{request};
  const std::vector<LevelSetKinematicBaseline> kinematic_baselines{
      makeLevelSetKinematicBaseline(
          *sim.fe_system, request, previous_accepted,
          history.stepIndex() - 1)};
  const auto request_before_maintenance =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests,
          LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep,
          history.stepIndex());
  recordMaintenanceSchedule(
      "r1_converged_history_request_before", request_before_maintenance);
  std::vector<application::core::MaintenanceSubstage>
      observed_substages;
  std::vector<std::pair<std::uint64_t, std::uint64_t>>
      observed_state_revisions;
  std::vector<svmp::FE::Real> observed_stage_input;
  std::vector<svmp::FE::Real> observed_stage_output;
  const LevelSetMaintenanceStageObserver observe_stage =
      [&](application::core::MaintenanceSubstage substage,
          std::span<const svmp::FE::Real> before,
          std::span<const svmp::FE::Real> after) {
        observed_substages.push_back(substage);
        observed_state_revisions.emplace_back(
            levelSetMaintenanceAlgebraicRevision(before),
            levelSetMaintenanceAlgebraicRevision(after));
        if (capture_gate.enabled) {
          observed_stage_input.assign(before.begin(), before.end());
          observed_stage_output.assign(after.begin(), after.end());
        }
      };

  testing::internal::CaptureStdout();
  const bool changed = applyLevelSetMaintenance(
      sim,
      history,
      requests,
      {},
      observe_stage,
      nullptr,
      nullptr,
      kinematic_baselines);
  const auto output = testing::internal::GetCapturedStdout();
  const auto request_after_maintenance =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests,
          LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep,
          history.stepIndex());
  recordMaintenanceSchedule(
      "r1_converged_history_request_after", request_after_maintenance);
  ASSERT_TRUE(changed);
  EXPECT_NE(output.find("LevelSetMaintenancePipeline: sign-definite patch "
                        "bounds diagnostic=level_set_sign_definite_patch_bounds "
                        "field='phi'"),
            std::string::npos);
  EXPECT_NE(output.find("temporal_increments=preserved"), std::string::npos);
  ASSERT_EQ(observed_substages.size(), 1u);
  EXPECT_EQ(
      observed_substages.front(),
      application::core::MaintenanceSubstage::Limiting);
  ASSERT_EQ(observed_state_revisions.size(), 1u);
  EXPECT_NE(
      observed_state_revisions.front().first,
      observed_state_revisions.front().second);

  const auto current_after = gatherFeOrderedSolution(history.u());
  const auto previous_after = gatherFeOrderedSolution(history.uPrev());
  const auto previous2_after = gatherFeOrderedSolution(history.uPrev2());
  ASSERT_EQ(current_after.size(), current_before.size());
  bool saw_nonzero_delta = false;
  for (std::size_t i = 0; i < current_after.size(); ++i) {
    EXPECT_NEAR(current_after[i], svmp::FE::Real{-2.0}, 1.0e-12)
        << "global DOF " << i;
    const auto current_delta = current_after[i] - current_before[i];
    saw_nonzero_delta = saw_nonzero_delta ||
                        std::abs(current_delta) > 1.0e-12;
    EXPECT_NEAR(previous_after[i] - previous_before[i],
                current_delta,
                1.0e-12)
        << "global DOF " << i;
    EXPECT_NEAR(previous2_after[i] - previous2_before[i],
                current_delta,
                1.0e-12)
        << "global DOF " << i;
    EXPECT_NEAR((current_after[i] - previous_after[i]),
                (current_before[i] - previous_before[i]),
                1.0e-12)
        << "current/previous increment at global DOF " << i;
    EXPECT_NEAR((previous_after[i] - previous2_after[i]),
                (previous_before[i] - previous2_before[i]),
                1.0e-12)
        << "previous/older increment at global DOF " << i;
  }
  EXPECT_TRUE(saw_nonzero_delta);
  EXPECT_EQ(gatherFeOrderedSolution(history.uDot()), rate_before);
  if (capture_gate.enabled) {
    const auto rate_after = gatherFeOrderedSolution(history.uDot());
    lifecycle_capture::validateCompleteOwnedVector(
        history.u(), canonical_map, current_after);
    lifecycle_capture::validateCompleteOwnedVector(
        history.uPrev(), canonical_map, previous_after);
    lifecycle_capture::validateCompleteOwnedVector(
        history.uPrev2(), canonical_map, previous2_after);
    lifecycle_capture::validateCompleteOwnedVector(
        history.uDot(), canonical_map, rate_after);
    ASSERT_EQ(observed_stage_input.size(), canonical_map.rows.size());
    ASSERT_EQ(observed_stage_output.size(), canonical_map.rows.size());
    lifecycle_capture::publish(
        capture_gate,
        "ApplicationLifecycleSerial/converged_maintenance_history_delta.json",
        "ApplicationDriverLevelSetWorkflows",
        "ConvergedMaintenanceAppliesOneRepresentationDeltaToEveryHistoryLevel",
        "one-rank scalar P1 maintenance representation synchronization fixture; not a BDF solve or complete simulation",
        lifecycle_capture::jsonObject({
            {"map", lifecycle_capture::scalarP1VertexMapJson(canonical_map)},
            {"time", lifecycle_capture::jsonObject({
                {"step_index", lifecycle_capture::jsonInteger(history.stepIndex())},
                {"time", lifecycle_capture::jsonReal(history.time())},
                {"dt", lifecycle_capture::jsonReal(history.dt())},
                {"dt_prev", lifecycle_capture::jsonReal(history.dtPrev())},
            })},
            {"request", lifecycle_capture::jsonObject({
                {"field_name", lifecycle_capture::jsonString(request.configuration->transport.level_set.field_name)},
                {"sign_definite_patch_bounds_enabled", lifecycle_capture::jsonBool(request.configuration->transport.sign_definite_patch_bounds.enabled)},
            })},
            {"observer", lifecycle_capture::jsonObject({
                {"callback_count", lifecycle_capture::jsonInteger(observed_substages.size())},
                {"substage", lifecycle_capture::jsonString("limiting")},
                {"algebraic_revision_before", lifecycle_capture::jsonInteger(observed_state_revisions.front().first)},
                {"algebraic_revision_after", lifecycle_capture::jsonInteger(observed_state_revisions.front().second)},
                {"stage_input", lifecycle_capture::vectorSnapshotJson(
                    "observer", "patch_bounds_stage_input",
                    observed_stage_input)},
                {"stage_output", lifecycle_capture::vectorSnapshotJson(
                    "observer", "patch_bounds_stage_output",
                    observed_stage_output)},
            })},
            {"snapshots", lifecycle_capture::jsonArray({
                lifecycle_capture::vectorSnapshotJson(
                    "pre_maintenance", "current", current_before,
                    current_revision_before),
                lifecycle_capture::vectorSnapshotJson(
                    "pre_maintenance", "previous", previous_before,
                    previous_revision_before),
                lifecycle_capture::vectorSnapshotJson(
                    "pre_maintenance", "previous2", previous2_before,
                    previous2_revision_before),
                lifecycle_capture::vectorSnapshotJson(
                    "pre_maintenance", "rate", rate_before,
                    rate_revision_before),
                lifecycle_capture::vectorSnapshotJson(
                    "post_maintenance", "current", current_after,
                    history.u().valueRevision()),
                lifecycle_capture::vectorSnapshotJson(
                    "post_maintenance", "previous", previous_after,
                    history.uPrev().valueRevision()),
                lifecycle_capture::vectorSnapshotJson(
                    "post_maintenance", "previous2", previous2_after,
                    history.uPrev2().valueRevision()),
                lifecycle_capture::vectorSnapshotJson(
                    "post_maintenance", "rate", rate_after,
                    history.uDot().valueRevision()),
            })},
            {"diagnostic_context", lifecycle_capture::jsonObject({
                {"comparison_inclusion", lifecycle_capture::jsonString("excluded")},
                {"raw_stdout_sidecar", lifecycle_capture::jsonString("diagnostics/converged_maintenance_history_delta.stdout.log")},
                {"required_substring", lifecycle_capture::jsonString("temporal_increments=preserved")},
            })},
            {"comparison_contract", lifecycle_capture::jsonObject({
                {"common_delta_absolute_tolerance", lifecycle_capture::jsonReal(1.0e-12)},
                {"temporal_increment_absolute_tolerance", lifecycle_capture::jsonReal(1.0e-12)},
                {"rate_comparison", lifecycle_capture::jsonString("exact")},
                {"nonzero_delta_threshold", lifecycle_capture::jsonReal(1.0e-12)},
            })},
            {"unavailable_or_outside_scope", lifecycle_capture::jsonObject({
                {"u_ddot", lifecycle_capture::jsonString("allocated but uninitialized and unread")},
                {"deeper_history", lifecycle_capture::jsonString("not allocated")},
                {"solver_identity", lifecycle_capture::jsonString("not a BDF solve")},
            })},
        }),
        "ApplicationLifecycleSerial/diagnostics/converged_maintenance_history_delta.stdout.log",
        output);
  }
#endif
}

TEST(ApplicationDriverLevelSetMaintenance,
     KinematicReconciliationAloneCreatesAScheduledRequest)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Enable_kinematic_reconciliation>true</Enable_kinematic_reconciliation>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  const auto requests = legacyMaintenanceRequestsForTest(*params);
  ASSERT_EQ(requests.size(), 1u);
  const auto& transport = requests.front().configuration->transport;
  EXPECT_TRUE(transport.kinematic_reconciliation.enabled);
  EXPECT_FALSE(svmp::FE::level_set::shouldApplyLevelSetKinematicReconciliation(
      transport.kinematic_reconciliation, 0));
  EXPECT_TRUE(svmp::FE::level_set::shouldApplyLevelSetKinematicReconciliation(
      transport.kinematic_reconciliation, 1));
  const auto initial = canonicalLevelSetMaintenanceRequestSchedule(
      requests, LevelSetMaintenanceScheduleStage::TransientInitialization, 0);
  const auto post_step = canonicalLevelSetMaintenanceRequestSchedule(
      requests, LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep, 1);
  ASSERT_TRUE(initial.supported);
  ASSERT_TRUE(post_step.supported);
  ASSERT_GT(post_step.words.size(), 5u);
  EXPECT_NE(post_step.words[4] & (1ull << 12u), 0u);
  EXPECT_EQ(initial.words[4] & (1ull << 12u), 0u);
}

TEST(ApplicationDriverLevelSetMaintenance,
     SignDefinitePatchBoundsAloneCreateAScheduledRequest)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Enable_sign_definite_patch_bounds>true</Enable_sign_definite_patch_bounds>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  const auto requests = legacyMaintenanceRequestsForTest(*params);
  ASSERT_EQ(requests.size(), 1u);
  const auto& transport = requests.front().configuration->transport;
  EXPECT_TRUE(transport.sign_definite_patch_bounds.enabled);
  EXPECT_FALSE(transport.kinematic_reconciliation.enabled);
  EXPECT_FALSE(svmp::FE::level_set::shouldApplyLevelSetSignDefinitePatchBounds(
      transport.sign_definite_patch_bounds, 0));
  EXPECT_TRUE(svmp::FE::level_set::shouldApplyLevelSetSignDefinitePatchBounds(
      transport.sign_definite_patch_bounds, 1));
  const auto initial = canonicalLevelSetMaintenanceRequestSchedule(
      requests, LevelSetMaintenanceScheduleStage::TransientInitialization, 0);
  const auto post_step = canonicalLevelSetMaintenanceRequestSchedule(
      requests, LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep, 1);
  ASSERT_TRUE(initial.supported);
  ASSERT_TRUE(post_step.supported);
  ASSERT_GT(post_step.words.size(), 5u);
  EXPECT_NE(post_step.words[4] & (1ull << 13u), 0u);
  EXPECT_EQ(initial.words[4] & (1ull << 13u), 0u);
  EXPECT_EQ(post_step.words[4] & (1ull << 12u), 0u);
}

TEST(ApplicationDriverLevelSetMaintenance,
     ParsesAndSchedulesConservativePhaseBoundaryFluxPolicy)
{
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Enable_conservative_phase_transport>true</Enable_conservative_phase_transport>
    <Conservative_phase_boundary_flux_policy>globally_balanced_discrete_q_flux</Conservative_phase_boundary_flux_policy>
  </Add_equation>
</svMultiPhysicsFile>
)xml");

  const auto requests = legacyMaintenanceRequestsForTest(*params);
  ASSERT_EQ(requests.size(), 1u);
  EXPECT_EQ(
      requests.front().configuration->transport.conservative_phase.boundary_flux_policy,
      svmp::FE::level_set::
          LevelSetConservativePhaseBoundaryFluxPolicy::
              GloballyBalancedDiscreteQFlux);
  const auto canonical = canonicalLevelSetMaintenanceRequestSchedule(
      requests,
      LevelSetMaintenanceScheduleStage::TransientInitialization,
      /*completed_step=*/0);
  ASSERT_TRUE(canonical.supported);
  recordMaintenanceSchedule(
      "r1_boundary_flux_policy_balanced", canonical);
  auto changed = requests;
  changed.front() = withMaintenanceConfiguration(
      changed.front(), [&](auto& configured) {
        configured.transport.conservative_phase.boundary_flux_policy =
            svmp::FE::level_set::
            LevelSetConservativePhaseBoundaryFluxPolicy::
            ClosedDomainDiscreteQFluxOnly;
      });
  const auto changed_canonical =
      canonicalLevelSetMaintenanceRequestSchedule(
          changed,
          LevelSetMaintenanceScheduleStage::TransientInitialization,
          /*completed_step=*/0);
  EXPECT_NE(canonical.words, changed_canonical.words);
  recordMaintenanceSchedule(
      "r1_boundary_flux_policy_closed", changed_canonical);
}

TEST(ApplicationDriverLevelSetMaintenance,
     CanonicalScheduleMatrixPreservesStagesActionsOrderingTargetsAndSupport)
{
  const std::vector<LevelSetMaintenanceRequest> empty_requests;
  const auto empty_steady = canonicalLevelSetMaintenanceRequestSchedule(
      empty_requests,
      LevelSetMaintenanceScheduleStage::SteadyInitialization,
      /*completed_step=*/0);
  const auto empty_transient = canonicalLevelSetMaintenanceRequestSchedule(
      empty_requests,
      LevelSetMaintenanceScheduleStage::TransientInitialization,
      /*completed_step=*/0);
  ASSERT_TRUE(empty_steady.supported);
  ASSERT_TRUE(empty_transient.supported);
  ASSERT_EQ(empty_steady.words.size(), 5u);
  ASSERT_EQ(empty_transient.words.size(), 5u);
  EXPECT_EQ(empty_steady.words[0], 4u);
  EXPECT_EQ(empty_steady.words[4], 0u);
  EXPECT_EQ(empty_transient.words[4], 0u);
  EXPECT_NE(empty_steady.words, empty_transient.words);
  recordMaintenanceSchedule("r1_matrix_empty_steady_step_0", empty_steady);
  recordMaintenanceSchedule(
      "r1_matrix_empty_transient_step_0", empty_transient);

  application::core::ResolvedLevelSetMaintenanceCompatibilityConfiguration first_configuration;
  first_configuration.transport.level_set.field_name = "phi_alpha";
  first_configuration.transport.advection.source =
      svmp::FE::level_set::LevelSetAdvectionSource::ConstantVector;
  first_configuration.transport.advection.constant_value = {{0.25, -0.5, 0.75}};
  auto first = freezeMaintenanceConfiguration(
      std::move(first_configuration));

  application::core::ResolvedLevelSetMaintenanceCompatibilityConfiguration second_configuration;
  second_configuration.transport.level_set.field_name = "phi_beta";
  second_configuration.transport.advection.source =
      svmp::FE::level_set::LevelSetAdvectionSource::CoupledField;
  second_configuration.transport.advection.field_name = "velocity_beta";
  second_configuration.transport.conservative_phase.enabled = true;
  second_configuration.transport.conservative_phase.phase_indicator.field_name = "phase_beta";
  second_configuration.transport.conservative_phase.write_flux_artifacts = true;
  second_configuration.transport.conservative_phase.flux_artifact_cadence_steps = 2;
  second_configuration.transport.conservative_phase.reconcile_geometry = true;
  second_configuration.static_capillary_equilibrium_enabled = true;
  auto second = freezeMaintenanceConfiguration(
      std::move(second_configuration));
  svmp::FE::level_set::LevelSetP1PhaseTransportGraph second_graph;
  second_graph.success = true;
  second_graph.partition_of_unity_satisfied = true;
  second_graph.dimension = 2;
  second_graph.parallel_size = 1;
  second_graph.cells = 1u;
  second_graph.nodes = 2u;
  second_graph.dof_layout_revision = 29u;
  second_graph.lumped_control_volume = {0.5, 0.5};
  second_graph.diagonal_gradient.resize(2u);
  second_graph.boundary_column_sum.resize(2u);
  second.runtime.conservative_phase_graph = std::move(second_graph);

  const std::vector<LevelSetMaintenanceRequest> ordered{first, second};
  EXPECT_FALSE(ordered[0].runtime.conservative_phase_graph.has_value());
  EXPECT_TRUE(ordered[1].runtime.conservative_phase_graph.has_value());
  struct MatrixCase {
    const char* property;
    LevelSetMaintenanceScheduleStage stage;
    int completed_step;
    std::uint64_t aggregate_action_bits;
  };
  const std::array<MatrixCase, 8> cases{{
      {"r1_matrix_two_steady_step_0",
       LevelSetMaintenanceScheduleStage::SteadyInitialization, 0, 3865u},
      {"r1_matrix_two_transient_step_0",
       LevelSetMaintenanceScheduleStage::TransientInitialization, 0, 3865u},
      {"r1_matrix_two_prospective_step_1",
       LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint, 1,
       3353u},
      {"r1_matrix_two_prospective_step_2",
       LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint, 2,
       3865u},
      {"r1_matrix_two_prospective_step_6",
       LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint, 6,
       3865u},
      {"r1_matrix_two_post_step_1",
       LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep, 1,
       3353u},
      {"r1_matrix_two_post_step_2",
       LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep, 2,
       3865u},
      {"r1_matrix_two_post_step_6",
       LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep, 6,
       3865u},
  }};
  for (const auto& matrix_case : cases) {
    const auto schedule = canonicalLevelSetMaintenanceRequestSchedule(
        ordered, matrix_case.stage, matrix_case.completed_step);
    ASSERT_TRUE(schedule.supported) << matrix_case.property;
    ASSERT_GT(schedule.words.size(), 5u) << matrix_case.property;
    EXPECT_EQ(schedule.words[0], 4u) << matrix_case.property;
    EXPECT_EQ(schedule.words[3], 2u) << matrix_case.property;
    EXPECT_EQ(schedule.words[4], matrix_case.aggregate_action_bits)
        << matrix_case.property;
    recordMaintenanceSchedule(matrix_case.property, schedule);
  }

  auto measured = ordered;
  measured[1].runtime.measured_static_capillary_target = 8.5;
  measured[1].runtime.static_capillary_equilibrium_initialized = true;
  const auto configured_target = canonicalLevelSetMaintenanceRequestSchedule(
      ordered,
      LevelSetMaintenanceScheduleStage::TransientInitialization,
      /*completed_step=*/0);
  const auto measured_target = canonicalLevelSetMaintenanceRequestSchedule(
      measured,
      LevelSetMaintenanceScheduleStage::TransientInitialization,
      /*completed_step=*/0);
  EXPECT_NE(configured_target.words, measured_target.words);
  recordMaintenanceSchedule(
      "r1_matrix_configured_target", configured_target);
  recordMaintenanceSchedule("r1_matrix_measured_target", measured_target);

  auto reversed = ordered;
  std::reverse(reversed.begin(), reversed.end());
  const auto reversed_schedule = canonicalLevelSetMaintenanceRequestSchedule(
      reversed,
      LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint,
      /*completed_step=*/2);
  EXPECT_NE(
      reversed_schedule.words,
      canonicalLevelSetMaintenanceRequestSchedule(
          ordered,
          LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint,
          /*completed_step=*/2)
          .words);
  recordMaintenanceSchedule("r1_matrix_reversed_order", reversed_schedule);

  auto unsupported = ordered;
  unsupported.front() = withMaintenanceConfiguration(
      unsupported.front(), [&](auto& configured) {
        configured.transport.advection.space =
            svmp::FE::spaces::SpaceFactory::create_h1(
            svmp::FE::ElementType::Triangle3,
            /*order=*/1);
      });
  const auto unsupported_schedule =
      canonicalLevelSetMaintenanceRequestSchedule(
          unsupported,
          LevelSetMaintenanceScheduleStage::TransientInitialization,
          /*completed_step=*/0);
  EXPECT_FALSE(unsupported_schedule.supported);
  recordMaintenanceSchedule(
      "r1_matrix_nonempty_velocity_space_unsupported",
      unsupported_schedule);
}

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
namespace {

TEST(ApplicationDriverConservativePhaseVelocity,
     SamplesTheDeclaredCommonInterfaceVelocityAtEveryGraphNode)
{
  auto mesh = makeWorkflowTriangleMesh();
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Triangle3,
      /*order=*/1);
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi",
      .space = scalar_space,
      .components = 1,
  });
  const auto phase = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phase",
      .space = scalar_space,
      .components = 1,
  });
  const auto negative_velocity =
      system->addField(svmp::FE::systems::FieldSpec{
          .name = "u_negative",
          .space = velocity_space,
          .components = 2,
      });
  const auto positive_velocity =
      system->addField(svmp::FE::systems::FieldSpec{
          .name = "u_positive",
          .space = velocity_space,
          .components = 2,
      });
  constexpr int interface_marker = 911;
  system->declareMaterialInterfaceTransportVelocity(
      svmp::FE::interfaces::MaterialInterfaceTransportVelocityDeclaration{
          .dimension = 2,
          .interface_marker = interface_marker,
          .level_set_field = phi,
          .negative_velocity_field = negative_velocity,
          .positive_velocity_field = positive_velocity,
          .level_set_isovalue = 0.0,
          .negative_trace_weight = 0.25,
          .positive_trace_weight = 0.75,
          .geometry_domain_id = "material_interface",
          .owner_component = "two_fluid_test",
      });
  ASSERT_NO_THROW(system->setup({}));

  const std::vector<svmp::FE::Real> phi_vertex_values{-1.0, 0.0, 1.0};
  const std::vector<svmp::FE::Real> negative_vertex_values{
      1.0, 2.0,
      3.0, 4.0,
      5.0, 6.0,
  };
  const std::vector<svmp::FE::Real> positive_vertex_values{
      9.0, 10.0,
      11.0, 12.0,
      13.0, 14.0,
  };
  const auto phi_coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      phi_vertex_values,
      1u,
      "ApplicationDriver material velocity phi");
  const auto negative_coefficients = projectWorkflowVertexValues(
      *system,
      negative_velocity,
      negative_vertex_values,
      2u,
      "ApplicationDriver negative material velocity");
  const auto positive_coefficients = projectWorkflowVertexValues(
      *system,
      positive_velocity,
      positive_vertex_values,
      2u,
      "ApplicationDriver positive material velocity");
  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()),
      svmp::FE::Real{0.0});
  writeWorkflowFieldSlice(*system, phi, phi_coefficients, solution);
  writeWorkflowFieldSlice(
      *system, negative_velocity, negative_coefficients, solution);
  writeWorkflowFieldSlice(
      *system, positive_velocity, positive_coefficients, solution);

  svmp::FE::level_set::LevelSetP1PhaseGraphOptions graph_options;
  const auto graph =
      svmp::FE::level_set::buildLevelSetP1PhaseTransportGraph(
          *system, phase, graph_options);
  ASSERT_TRUE(graph.success) << graph.diagnostic;

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  application::core::ResolvedLevelSetMaintenanceCompatibilityConfiguration request_configuration;
  request_configuration.transport.level_set.field_name = "phi";
  request_configuration.transport.conservative_phase.phase_indicator.field_name = "phase";
  request_configuration.transport.advection.source =
      svmp::FE::level_set::LevelSetAdvectionSource::
          MaterialInterfacePhasePair;
  request_configuration.transport.advection.material_interface_marker = interface_marker;
  auto request = freezeMaintenanceConfiguration(
      std::move(request_configuration));
  svmp::FE::systems::SystemStateView state;
  state.u = std::span<const svmp::FE::Real>(
      solution.data(), solution.size());

  const auto sampled = sampleConservativePhaseVelocity(
      sim, request, graph, state);
  ASSERT_EQ(sampled.size(), graph.nodes);
  const auto* phase_entities =
      sim.fe_system->fieldDofHandler(phase).getEntityDofMap();
  ASSERT_NE(phase_entities, nullptr);
  const std::array<std::array<svmp::FE::Real, 2>, 3> expected{{
      {{7.0, 8.0}},
      {{9.0, 10.0}},
      {{11.0, 12.0}},
  }};
  for (std::size_t vertex = 0u; vertex < mesh->n_vertices(); ++vertex) {
    const auto dofs = phase_entities->getVertexDofs(
        static_cast<svmp::FE::GlobalIndex>(vertex));
    ASSERT_EQ(dofs.size(), 1u);
    ASSERT_GE(dofs.front(), 0);
    const auto node = static_cast<std::size_t>(dofs.front());
    ASSERT_LT(node, sampled.size());
    EXPECT_NEAR(sampled[node][0], expected[vertex][0], 1.0e-14);
    EXPECT_NEAR(sampled[node][1], expected[vertex][1], 1.0e-14);
    EXPECT_EQ(sampled[node][2], 0.0);
  }
}

class ApplicationDriverConservativePhaseCandidatesTest
    : public ::testing::Test {
protected:
  virtual std::shared_ptr<svmp::Mesh> makePhaseMesh()
  {
    return makeWorkflowTriangleMesh();
  }

  virtual void addVelocityFields(svmp::FE::systems::FESystem&) {}

  void SetUp() override
  {
    const auto *test_info = ::testing::UnitTest::GetInstance()->current_test_info();
    if (test_info != nullptr &&
        std::string_view(test_info->name()) ==
            "LaterRejectionRestoresTheRawCandidateAndEveryGeometryRevision") {
      lifecycle_capture_gate_ = lifecycle_capture::captureGate();
    }
    mesh_ = makePhaseMesh();
    (void)svmp::MeshFields::attach_field(
        mesh_->local_mesh(),
        svmp::EntityKind::Vertex,
        "phi",
        svmp::FieldScalarType::Float64,
        1);
    auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
        svmp::FE::ElementType::Triangle3,
        /*order=*/1);
    auto system =
        std::make_unique<svmp::FE::systems::FESystem>(mesh_);
    phi_ = system->addField(svmp::FE::systems::FieldSpec{
        .name = "phi",
        .space = scalar_space,
        .components = 1,
    });
    phase_ = system->addField(svmp::FE::systems::FieldSpec{
        .name = "phase",
        .space = scalar_space,
        .components = 1,
    });
    addVelocityFields(*system);
    ASSERT_NO_THROW(system->setup({}));

    sim_.primary_mesh = mesh_;
    sim_.fe_system = std::move(system);
    sim_.backend = svmp::FE::backends::BackendFactory::create(
        svmp::FE::backends::BackendKind::FSILS);
    ASSERT_NE(sim_.backend, nullptr);
    auto allocated_history =
        svmp::FE::timestepping::TimeHistory::allocate(
            *sim_.backend,
            sim_.fe_system->dofHandler().getNumDofs(),
            /*history_depth=*/2,
            /*allocate_second_order_state=*/true);
    sim_.time_history =
        std::make_unique<svmp::FE::timestepping::TimeHistory>(
            std::move(allocated_history));
    history().setDt(0.05);
    history().setPrevDt(0.05);

    std::vector<svmp::FE::Real> phi_vertex_values(
        mesh_->n_vertices(), svmp::FE::Real{0.0});
    for (std::size_t vertex = 0u; vertex < mesh_->n_vertices(); ++vertex) {
      phi_vertex_values[vertex] =
          workflowVertexPoint(*mesh_, vertex)[0] - svmp::FE::Real{0.75};
    }
    const auto phi_coefficients = projectWorkflowVertexValues(
        *sim_.fe_system,
        phi_,
        phi_vertex_values,
        /*components=*/1u,
        "ApplicationDriver conservative phase phi");
    std::vector<svmp::FE::Real> initial(solutionSize(),
                                         svmp::FE::Real{0.0});
    writeWorkflowFieldSlice(
        *sim_.fe_system, phi_, phi_coefficients, initial);
    scatterFeOrderedSolution(history().u(), initial);
    scatterFeOrderedSolution(history().uPrev(), initial);
    scatterFeOrderedSolution(history().uPrev2(), initial);
    std::vector<svmp::FE::Real> initial_rates(
        solutionSize(), svmp::FE::Real{0.5});
    scatterFeOrderedSolution(history().uDot(), initial_rates);
    scatterFeOrderedSolution(history().uDDot(), initial_rates);

    params_ = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="level_set">
    <Level_set_field_name>phi</Level_set_field_name>
    <Velocity_source>constant</Velocity_source>
    <Constant_velocity>0.0 0.0 0.0</Constant_velocity>
    <Enable_conservative_phase_transport>true</Enable_conservative_phase_transport>
    <Conservative_phase_field_name>phase</Conservative_phase_field_name>
  </Add_equation>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>conservative_phase_interface</Generated_interface_domain_id>
      <Interface_marker>911</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
    active_requests_ = activeCutVolumeRequests(*params_);
    ASSERT_EQ(active_requests_.size(), 1u);
    requests_ = legacyMaintenanceRequestsForTest(*params_);
    ASSERT_EQ(requests_.size(), 1u);
    ASSERT_TRUE(requests_.front().configuration->transport.conservative_phase.enabled);
    ASSERT_TRUE(requests_.front().configuration->volume_cut_request.has_value());

    const auto initial_refresh = refreshActiveCutIntegrationContextCached(
        sim_,
        *params_,
        history().u(),
        lifecycle_,
        refresh_cache_,
        "application-driver-conservative-phase-initial");
    ASSERT_TRUE(initial_refresh.refreshed);
    ASSERT_NO_THROW(initializeConservativePhaseStates(sim_, requests_));
    ASSERT_TRUE(requests_.front().runtime.conservative_phase_initialized);
    initialized_solution_ = gatherFeOrderedSolution(history().u());
  }

  [[nodiscard]] svmp::FE::timestepping::TimeHistory& history()
  {
    return *sim_.time_history;
  }

  struct PreparedConservativePhaseCandidateStage {
    std::vector<ConservativePhaseFixedGraphBinding> fixed_graph_bindings{};
    ConservativePhaseCandidateStageSnapshot snapshot{};
    std::uint64_t expected_attempt{1u};
  };

  [[nodiscard]] PreparedConservativePhaseCandidateStage
  prepareConservativePhaseCandidateStage()
  {
    const auto comm = activeFESystemCommunicator(*sim_.fe_system);
    PreparedConservativePhaseCandidateStage prepared;
    prepared.fixed_graph_bindings =
        captureConservativePhaseFixedGraphBindings(
            *sim_.fe_system, requests_, comm);
    prepared.snapshot = buildConservativePhaseCandidateStageSnapshot(
        sim_,
        history(),
        requests_,
        prepared.fixed_graph_bindings,
        energy_golden::backwardEulerObservation(
            *sim_.fe_system, history(), history().stepIndex() + 1, 0),
        comm);
    return prepared;
  }

  [[nodiscard]] ConservativePhaseCandidateResult
  applyPreparedConservativePhaseCandidate(
      PreparedConservativePhaseCandidateStage& prepared,
      const ConservativePhaseContactStageBuilder& contact_stage_builder = {},
      const LevelSetMaintenanceStageObserver& observe_stage = {})
  {
    return applyConservativePhaseCandidates(
        sim_,
        history(),
        requests_,
        *params_,
        lifecycle_,
        refresh_cache_,
        active_requests_,
        prepared.snapshot,
        prepared.fixed_graph_bindings,
        prepared.expected_attempt,
        contact_stage_builder,
        observe_stage);
  }

  [[nodiscard]] ConservativePhaseCandidateResult
  applyPreparedConservativePhaseCandidate(
      const ConservativePhaseContactStageBuilder& contact_stage_builder = {},
      const LevelSetMaintenanceStageObserver& observe_stage = {})
  {
    auto prepared = prepareConservativePhaseCandidateStage();
    return applyPreparedConservativePhaseCandidate(
        prepared, contact_stage_builder, observe_stage);
  }

  [[nodiscard]] std::size_t solutionSize() const
  {
    return static_cast<std::size_t>(
        sim_.fe_system->dofHandler().getNumDofs());
  }

  [[nodiscard]] std::size_t fieldOffset(svmp::FE::FieldId field) const
  {
    const auto offset = sim_.fe_system->fieldDofOffset(field);
    if (offset < 0) {
      throw std::runtime_error(
          "ApplicationDriver conservative phase test has no field offset");
    }
    return static_cast<std::size_t>(offset);
  }

  [[nodiscard]] std::size_t fieldCount(svmp::FE::FieldId field) const
  {
    return static_cast<std::size_t>(
        sim_.fe_system->fieldDofHandler(field).getNumDofs());
  }

  [[nodiscard]] std::vector<svmp::FE::Real> fieldSlice(
      std::span<const svmp::FE::Real> solution,
      svmp::FE::FieldId field) const
  {
    const auto offset = fieldOffset(field);
    const auto count = fieldCount(field);
    if (offset + count > solution.size()) {
      throw std::runtime_error(
          "ApplicationDriver conservative phase test slice is out of range");
    }
    return std::vector<svmp::FE::Real>(
        solution.begin() + static_cast<std::ptrdiff_t>(offset),
        solution.begin() + static_cast<std::ptrdiff_t>(offset + count));
  }

  void refreshCurrentCandidate(const char* provenance)
  {
    (void)refreshActiveCutIntegrationContextCached(
        sim_,
        *params_,
        history().u(),
        lifecycle_,
        refresh_cache_,
        provenance);
  }

  lifecycle_capture::CaptureGate lifecycle_capture_gate_{};
  std::shared_ptr<svmp::Mesh> mesh_{};
  svmp::FE::FieldId phi_{svmp::FE::INVALID_FIELD_ID};
  svmp::FE::FieldId phase_{svmp::FE::INVALID_FIELD_ID};
  application::core::SimulationComponents sim_{};
  std::unique_ptr<Parameters> params_{};
  std::vector<ActiveCutVolumeRequest> active_requests_{};
  std::vector<LevelSetMaintenanceRequest> requests_{};
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle_{};
  ActiveCutContextRefreshCache refresh_cache_{};
  std::vector<svmp::FE::Real> initialized_solution_{};
};

class ApplicationDriverConservativeP2VelocityTest
    : public ApplicationDriverConservativePhaseCandidatesTest {
protected:
  void addVelocityFields(svmp::FE::systems::FESystem& system) override
  {
    const auto scalar = std::make_shared<svmp::FE::spaces::H1Space>(
        svmp::FE::ElementType::Triangle3, 2);
    const auto space = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar, 2);
    velocity_ = system.addField({.name = "u", .space = space, .components = 2});
    const auto positive = system.addField({.name = "u_plus", .space = space, .components = 2});
    system.declareMaterialInterfaceTransportVelocity({
        .dimension = 2, .interface_marker = 911, .level_set_field = phi_,
        .negative_velocity_field = velocity_, .positive_velocity_field = positive,
        .negative_trace_weight = 0.25, .positive_trace_weight = 0.75,
        .geometry_domain_id = "conservative_phase_interface", .owner_component = "test"});
  }

  using Value = svmp::FE::spaces::FunctionSpace::Value;
  void interpolateVelocity(const svmp::FE::spaces::FunctionSpace::ValueFunction& field)
  {
    auto& system = *sim_.fe_system;
    std::vector<svmp::FE::Real> local;
    system.fieldRecord(velocity_).space->interpolate(field, local);
    auto endpoint = gatherFeOrderedSolution(history().u());
    const auto dofs = system.fieldDofHandler(velocity_).getCellDofs(0);
    ASSERT_EQ(dofs.size(), local.size());
    for (std::size_t k = 0; k < dofs.size(); ++k) {
      endpoint[fieldOffset(velocity_) + dofs[k]] = local[k];
    }
    scatterFeOrderedSolution(history().u(), endpoint);
  }

  svmp::FE::FieldId velocity_{svmp::FE::INVALID_FIELD_ID};
};

TEST_F(ApplicationDriverConservativeP2VelocityTest, IntegratesEdgeModesForFluxAndCourant)
{
  using Source = svmp::FE::level_set::LevelSetAdvectionSource;
  auto& system = *sim_.fe_system;
  interpolateVelocity([](const Value& x) {
    return Value{0.0, 4.0 * x[0] * (1.0 - x[0]), 0.0};
  });
  for (const auto source : {Source::CoupledField, Source::MaterialInterfacePhasePair}) {
    SCOPED_TRACE(static_cast<int>(source));
    requests_.front() = withMaintenanceConfiguration(requests_.front(), [&](auto& c) {
      c.transport.advection.source = source;
      c.transport.advection.field_name = "u";
      c.transport.advection.material_interface_marker = 911;
      c.transport.conservative_phase.write_flux_artifacts = true;
      c.transport.conservative_phase.boundary_flux_policy = svmp::FE::level_set::
          LevelSetConservativePhaseBoundaryFluxPolicy::GloballyBalancedDiscreteQFlux;
    });
    auto result = applyPreparedConservativePhaseCandidate();
    ASSERT_TRUE(result.accept_step);
    ASSERT_EQ(result.maintenance_ledgers.size(), 1u);
    const auto& stage = result.maintenance_ledgers.front().transport_stage;
    const auto weight = source == Source::CoupledField ? 1.0 : 0.25;
    // On the unit triangle, integrals of N_i u_y are 1/10, 2/15, 1/10.
    // The y-gradients are -1, 0, 1. They give a maximum graph CFL of 2 dt.
    EXPECT_NEAR(stage.maximum_courant, weight * 2.0 * history().dt(), 1.e-13);
    const auto* map = system.fieldDofHandler(phase_).getEntityDofMap();
    ASSERT_NE(map, nullptr);
    for (int vertex = 0; vertex < 3; ++vertex) {
      const auto node = map->getVertexDofs(vertex).front();
      const double boundary = vertex == 0 ? -1.0 / 3.0 :
                              vertex == 2 ? 1.0 / 3.0 : 0.0;
      EXPECT_NEAR(stage.physical_boundary_mass_transfer.at(node),
                  -history().dt() * weight * boundary *
                      stage.correction.nodes.at(node).previous_phase_indicator,
                  1.e-13);
    }
    const auto& ledger = result.maintenance_ledgers.front();
    ASSERT_TRUE(ledger.split_stage_provenance.has_value());
    auto forged = stage;
    ASSERT_FALSE(forged.integrated_velocity_couplings.empty());
    forged.integrated_velocity_couplings.back() += 0.125;
    auto claimed = *ledger.split_stage_provenance;
    claimed.nodal_advection_revision =
        svmp::FE::level_set::levelSetP1PhaseVelocityContentRevision(
            forged.sampled_nodal_velocity, forged.integrated_velocity_couplings);
    claimed.final_flux_ledger_digest = svmp::FE::level_set::levelSetP1PhaseFluxLedgerDigest(forged);
    const auto verification = svmp::FE::level_set::validateLevelSetP1PhaseSplitStage(
        *requests_.front().runtime.conservative_phase_graph,
        fieldSlice(gatherFeOrderedSolution(history().uPrev()), phase_), forged, claimed);
    EXPECT_FALSE(verification.valid);

    if (source == Source::MaterialInterfacePhasePair) {
      result.geometry_transaction->commit();
      result.geometry_transaction.reset();
      const auto directory = std::filesystem::temp_directory_path() /
          ("svmp-phase-velocity-quadrature-" +
           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
      params_->general_simulation_parameters.save_results_in_folder.set(directory.string());
      writeAcceptedConservativePhaseArtifacts(*params_, requests_, result, 1u, 0.05, 0.05,
          history().u().valueRevision(), svmp::MeshComm::world());
      std::ifstream artifact(directory / "conservative_phase_flux" /
                            "conservative_phase_flux_phase_step_00000001.json");
      ASSERT_TRUE(artifact);
      const std::string contents{std::istreambuf_iterator<char>{artifact}, {}};
      artifact.close();
      std::filesystem::remove_all(directory);
      EXPECT_NE(contents.find("\"integrated_velocity_couplings\":["), std::string::npos);
    } else {
      result.geometry_transaction->rollback();
    }
  }
}

TEST_F(ApplicationDriverConservativeP2VelocityTest, RejectsUnresolvedNormalEdgeFluxAtTheCourantLimit)
{
  interpolateVelocity([](const Value& x) {
    return Value{4.0 * x[0] * (1.0 - x[0] - x[1]), 0.0, 0.0};
  });
  auto& system = *sim_.fe_system;
  const auto endpoint = gatherFeOrderedSolution(history().u());
  const auto field = svmp::FE::interfaces::makeSnapshotVectorFieldEvaluator(
      svmp::FE::systems::snapshotFieldAccess(system, velocity_), endpoint, "phase test");
  constexpr double cut = 0.75;
  // On x=3/4 the edge mode is linear in y; the midpoint integrates it exactly.
  // Its common trace has weight 1/4 and the tested shape N_1=x.
  const auto u = field.value(0, {cut, (1.0 - cut) / 2, 0.0}, {});
  EXPECT_NEAR((1.0 - cut) * cut * 0.25 * u[0], 9.0 / 512.0, 1.e-14);
  requests_.front() = withMaintenanceConfiguration(requests_.front(), [](auto& c) {
    c.transport.advection.source = svmp::FE::level_set::LevelSetAdvectionSource::MaterialInterfacePhasePair;
    c.transport.advection.material_interface_marker = 911;
    c.transport.conservative_phase.maximum_courant = 0.01;
    c.transport.conservative_phase.enforce_courant_limit = true;
  });
  // The exact maximum CFL is dt/4 = 0.0125, although every vertex velocity vanishes.
  const auto result = applyPreparedConservativePhaseCandidate();
  EXPECT_FALSE(result.accept_step);
  EXPECT_EQ(gatherFeOrderedSolution(history().u()), endpoint);
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       RequestCopyIsolatesGraphVectorsMetadataAndRuntimeTargets)
{
  ASSERT_EQ(requests_.size(), 1u);
  ASSERT_TRUE(requests_.front().runtime.conservative_phase_graph.has_value());
  const auto& accepted_graph =
      *requests_.front().runtime.conservative_phase_graph;
  ASSERT_FALSE(accepted_graph.lumped_control_volume.empty());
  const auto accepted_lumped_value =
      accepted_graph.lumped_control_volume.front();
  const auto accepted_layout_revision = accepted_graph.dof_layout_revision;
  const std::array<std::uint64_t, 4> accepted_rank_local_stamps{{
      accepted_graph.geometry_revision,
      accepted_graph.topology_revision,
      accepted_graph.ownership_revision,
      accepted_graph.numbering_revision}};
  const auto accepted_static_target =
      effectiveStaticCapillaryEquilibriumOptions(requests_.front()).target_active_measure;
  const auto accepted_before =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests_,
          LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint,
          /*completed_step=*/2);

  auto trial = requests_;
  ASSERT_TRUE(trial.front().runtime.conservative_phase_graph.has_value());
  EXPECT_EQ(
      trial.front().runtime.conservative_phase_graph->collective_state,
      accepted_graph.collective_state);
  trial.front().runtime.conservative_phase_graph->lumped_control_volume.front() +=
      svmp::FE::Real{0.25};
  trial.front().runtime.conservative_phase_graph->geometry_revision += 11u;
  trial.front().runtime.conservative_phase_graph->topology_revision += 13u;
  trial.front().runtime.conservative_phase_graph->ownership_revision += 17u;
  trial.front().runtime.conservative_phase_graph->numbering_revision += 19u;
  EXPECT_NE(
      trial.front().runtime.conservative_phase_graph->lumped_control_volume.front(),
      accepted_lumped_value);
  const auto vector_only = canonicalLevelSetMaintenanceRequestSchedule(
      trial,
      LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint,
      /*completed_step=*/2);
  EXPECT_EQ(vector_only.words, accepted_before.words);

  ++trial.front().runtime.conservative_phase_graph->dof_layout_revision;
  const auto layout_only = canonicalLevelSetMaintenanceRequestSchedule(
      trial,
      LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint,
      /*completed_step=*/2);
  EXPECT_NE(layout_only.words, accepted_before.words);
  trial.front().runtime.measured_static_capillary_target = 3.25;
  trial.front().runtime.static_capillary_equilibrium_initialized = true;
  const auto changed_trial = canonicalLevelSetMaintenanceRequestSchedule(
      trial,
      LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint,
      /*completed_step=*/2);
  EXPECT_NE(changed_trial.words, accepted_before.words);

  EXPECT_DOUBLE_EQ(
      requests_.front().runtime.conservative_phase_graph
          ->lumped_control_volume.front(),
      accepted_lumped_value);
  EXPECT_EQ(
      requests_.front().runtime.conservative_phase_graph->dof_layout_revision,
      accepted_layout_revision);
  EXPECT_EQ(
      (std::array<std::uint64_t, 4>{{
          requests_.front().runtime.conservative_phase_graph->geometry_revision,
          requests_.front().runtime.conservative_phase_graph->topology_revision,
          requests_.front().runtime.conservative_phase_graph->ownership_revision,
          requests_.front().runtime.conservative_phase_graph->numbering_revision}}),
      accepted_rank_local_stamps);
  EXPECT_DOUBLE_EQ(
      effectiveStaticCapillaryEquilibriumOptions(requests_.front()).target_active_measure,
      accepted_static_target);
  trial.front().runtime.conservative_phase_graph.reset();
  EXPECT_TRUE(requests_.front().runtime.conservative_phase_graph.has_value());

  const auto accepted_after =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests_,
          LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint,
          /*completed_step=*/2);
  EXPECT_EQ(accepted_after.words, accepted_before.words);
  recordMaintenanceSchedule(
      "r1_request_copy_accepted_before", accepted_before);
  recordMaintenanceSchedule(
      "r1_request_copy_omitted_graph_state_trial", vector_only);
  recordMaintenanceSchedule(
      "r1_request_copy_layout_only_trial", layout_only);
  recordMaintenanceSchedule(
      "r1_request_copy_metadata_target_trial", changed_trial);
  recordMaintenanceSchedule(
      "r1_request_copy_accepted_after", accepted_after);
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       ActiveCutRefreshObserverSeesVectorAndSpanCachePaths)
{
  TransientCutTopologyAttemptTracker tracker;
  std::size_t observations = 0u;
  std::size_t rebuilds = 0u;
  std::size_t cache_hits = 0u;
  refresh_cache_.observer =
      [&](const ActiveCutContextRefreshReport& report,
          std::string_view provenance) {
        ++observations;
        rebuilds += report.refreshed ? 1u : 0u;
        cache_hits += report.refreshed ? 0u : 1u;
        tracker.observe(report, provenance);
      };

  tracker.beginAttempt();
  const auto before_solve = refreshActiveCutIntegrationContextCached(
      sim_,
      *params_,
      history().u(),
      lifecycle_,
      refresh_cache_,
      "before_physics_solve");
  EXPECT_FALSE(before_solve.refreshed);
  ASSERT_NO_THROW(tracker.requireAcceptedBaseline());
  const auto accepted_topology_key = before_solve.topology_key;
  ASSERT_NE(accepted_topology_key, 0u);

  auto vector_candidate = gatherFeOrderedSolution(history().u());
  const auto offset = fieldOffset(phi_);
  const auto count = fieldCount(phi_);
  for (std::size_t i = 0u; i < count; ++i) {
    vector_candidate[offset + i] += svmp::FE::Real{1.0e-7};
  }
  scatterFeOrderedSolution(history().u(), vector_candidate);
  const auto vector_rebuild = refreshActiveCutIntegrationContextCached(
      sim_,
      *params_,
      history().u(),
      lifecycle_,
      refresh_cache_,
      "accepted_newton_iterate");
  EXPECT_TRUE(vector_rebuild.refreshed);
  EXPECT_EQ(vector_rebuild.topology_key, accepted_topology_key);

  auto span_candidate = gatherFeOrderedSolution(history().u());
  for (std::size_t i = 0u; i < count; ++i) {
    span_candidate[offset + i] += svmp::FE::Real{1.0e-7};
  }
  const auto span_rebuild =
      refreshActiveCutIntegrationContextFromSolutionCached(
          sim_,
          *params_,
          span_candidate,
          lifecycle_,
          refresh_cache_,
          "accepted_step_maintenance_candidate",
          "staged_fe_solution");
  EXPECT_TRUE(span_rebuild.refreshed);
  EXPECT_EQ(span_rebuild.topology_key, accepted_topology_key);

  const auto final_cache_hit =
      refreshActiveCutIntegrationContextFromSolutionCached(
          sim_,
          *params_,
          span_candidate,
          lifecycle_,
          refresh_cache_,
          "final_candidate_topology_gate",
          "staged_fe_solution");
  EXPECT_FALSE(final_cache_hit.refreshed);
  EXPECT_EQ(final_cache_hit.topology_key, accepted_topology_key);
  EXPECT_EQ(observations, 4u);
  EXPECT_EQ(rebuilds, 2u);
  EXPECT_EQ(cache_hits, 2u);
  EXPECT_FALSE(tracker.attemptTainted());
  EXPECT_FALSE(
      tracker.candidateMustReject(refresh_cache_.topology_key));
  EXPECT_NO_THROW(
      tracker.completeAttempt(refresh_cache_.topology_key));
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       ExactNodeCandidateChangesTopologyAndExactRollbackRestoresIt)
{
  const auto make_solution =
      [&](const std::array<svmp::FE::Real, 3>& vertex_values) {
        auto solution = initialized_solution_;
        const auto coefficients = projectWorkflowVertexValues(
            *sim_.fe_system,
            phi_,
            vertex_values,
            /*components=*/1u,
            "ApplicationDriver exact-node topology round trip");
        writeWorkflowFieldSlice(
            *sim_.fe_system, phi_, coefficients, solution);
        return solution;
      };

  const auto exact_state = make_solution({{-1.0, 0.0, 1.0}});
  const auto moved_state = make_solution({{-1.0, 1.0e-7, 1.0}});
  const auto baseline =
      refreshActiveCutIntegrationContextFromSolutionCached(
          sim_,
          *params_,
          exact_state,
          lifecycle_,
          refresh_cache_,
          "before_physics_solve",
          "staged_fe_solution");
  const auto candidate =
      refreshActiveCutIntegrationContextFromSolutionCached(
          sim_,
          *params_,
          moved_state,
          lifecycle_,
          refresh_cache_,
          "outer_fixed_point",
          "staged_fe_solution");
  const auto restored =
      refreshActiveCutIntegrationContextFromSolutionCached(
          sim_,
          *params_,
          exact_state,
          lifecycle_,
          refresh_cache_,
          "restored_outer_fixed_point",
          "staged_fe_solution");

  EXPECT_TRUE(baseline.refreshed);
  EXPECT_TRUE(candidate.refreshed);
  EXPECT_TRUE(restored.refreshed);
  EXPECT_NE(baseline.topology_key, 0u);
  EXPECT_NE(candidate.topology_key, baseline.topology_key);
  EXPECT_EQ(restored.topology_key, baseline.topology_key);

  TransientCutTopologyAttemptTracker tracker;
  tracker.beginAttempt();
  tracker.observe(baseline, "before_physics_solve");
  tracker.observe(candidate, "outer_fixed_point");
  tracker.observe(restored, "restored_outer_fixed_point");
  EXPECT_TRUE(tracker.attemptTainted());
  EXPECT_TRUE(tracker.candidateMustReject(restored.topology_key));
  ASSERT_TRUE(tracker.firstMismatchedTopologyKey().has_value());
  EXPECT_EQ(*tracker.firstMismatchedTopologyKey(), candidate.topology_key);
  EXPECT_EQ(tracker.firstMismatchProvenance(), "outer_fixed_point");
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       IdenticalDofRedistributionKeepsTheCutContextCurrent)
{
  const auto solution = gatherFeOrderedSolution(history().u());
  const std::span<const svmp::FE::Real> span(solution.data(),
                                             solution.size());
  (void)refreshActiveCutIntegrationContextFromSolutionCached(
      sim_, *params_, span, lifecycle_, refresh_cache_,
      "before_physics_solve", "staged_fe_solution");
  const auto* installed = sim_.fe_system->cutIntegrationContext();
  ASSERT_NE(installed, nullptr);
  const auto before = activeCutContextRefreshSignature(
      sim_, active_requests_, span);
  ASSERT_TRUE(before.has_value());

  // setup() redistributes the same layout and advances the system DOF and
  // block layout revisions, as the per-step structural constraint refresh
  // does in a transient run.
  const auto dof_layout_revision = sim_.fe_system->dofLayoutRevision();
  const auto block_layout_revision = sim_.fe_system->blockLayoutRevision();
  ASSERT_NO_THROW(sim_.fe_system->setup({}));
  ASSERT_NE(sim_.fe_system->dofLayoutRevision(), dof_layout_revision);
  ASSERT_NE(sim_.fe_system->blockLayoutRevision(), block_layout_revision);
  const auto after = activeCutContextRefreshSignature(
      sim_, active_requests_, span);
  ASSERT_TRUE(after.has_value());
  EXPECT_NE(after->system_dof_layout_revision,
            before->system_dof_layout_revision);
  EXPECT_EQ(after->level_set_dof_layout_key,
            before->level_set_dof_layout_key);
  EXPECT_EQ(*after, *before);

  const auto unchanged =
      refreshActiveCutIntegrationContextFromSolutionCached(
          sim_, *params_, span, lifecycle_, refresh_cache_,
          "outer_fixed_point", "staged_fe_solution");
  EXPECT_FALSE(unchanged.refreshed);
  EXPECT_EQ(sim_.fe_system->cutIntegrationContext(), installed);
  EXPECT_EQ(unchanged.topology_key, refresh_cache_.topology_key.value_or(0u));

  // A value-revision signature is meaningful only for an unchanged vector
  // layout, so its fast path still observes the layout revisions.
  auto vector_before = *before;
  vector_before.solution_signature_kind =
      ActiveCutContextRefreshSignature::SolutionSignatureKind::
          VectorValueRevision;
  auto vector_after = *after;
  vector_after.solution_signature_kind =
      vector_before.solution_signature_kind;
  EXPECT_FALSE(vector_after == vector_before);
  // A different level-set DOF layout always invalidates.
  auto relabeled = *after;
  relabeled.level_set_dof_layout_key ^= 1u;
  EXPECT_FALSE(relabeled == *before);

  // The level set itself still drives the refresh.
  auto moved = solution;
  const auto offset = static_cast<std::size_t>(
      sim_.fe_system->fieldDofOffset(phi_));
  moved[offset] += svmp::FE::Real{1.0e-7};
  const auto rebuilt =
      refreshActiveCutIntegrationContextFromSolutionCached(
          sim_, *params_,
          std::span<const svmp::FE::Real>(moved.data(), moved.size()),
          lifecycle_, refresh_cache_, "outer_fixed_point",
          "staged_fe_solution");
  EXPECT_TRUE(rebuilt.refreshed);
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       VectorCutCacheSeesLevelSetValuesOutsideTheirStorageSlice)
{
  // With two DOFs per node, as the simulation builder configures FSILS, the
  // state vector stores phi and phase node-interleaved, so the FE offsets of
  // phi address a storage slice that holds only some phi coefficients.
  // Changing a phi coefficient stored outside that slice must still rebuild
  // the cut.
  const auto offset = fieldOffset(phi_);
  const auto count = fieldCount(phi_);
  auto permutation = std::make_shared<svmp::FE::backends::DofPermutation>();
  permutation->forward.assign(solutionSize(), svmp::FE::INVALID_GLOBAL_INDEX);
  permutation->inverse.assign(solutionSize(), svmp::FE::INVALID_GLOBAL_INDEX);
  permutation->owner_rank.assign(solutionSize(), 0);
  for (const auto& [field, component] :
       {std::pair{phi_, 0}, std::pair{phase_, 1}}) {
    const auto* map = sim_.fe_system->fieldDofHandler(field).getEntityDofMap();
    ASSERT_NE(map, nullptr);
    for (svmp::FE::GlobalIndex vertex = 0; vertex < 3; ++vertex) {
      const auto fe_dof =
          sim_.fe_system->fieldDofOffset(field) + map->getVertexDofs(vertex)[0];
      const auto backend_dof = 2 * vertex + component;
      permutation->forward[static_cast<std::size_t>(fe_dof)] = backend_dof;
      permutation->inverse[static_cast<std::size_t>(backend_dof)] = fe_dof;
    }
  }
  svmp::FE::backends::BackendFactory::CreateOptions options;
  options.dof_per_node = 2;
  options.dof_permutation = permutation;
  const auto factory = svmp::FE::backends::BackendFactory::create(
      svmp::FE::backends::BackendKind::FSILS, options);
  const auto n = static_cast<svmp::FE::GlobalIndex>(solutionSize());
  svmp::FE::sparsity::SparsityPattern pattern(n, n);
  for (svmp::FE::GlobalIndex row = 0; row < n; ++row) {
    for (svmp::FE::GlobalIndex column = 0; column < n; ++column) {
      pattern.addEntry(row, column);
    }
  }
  pattern.finalize();
  const auto matrix = factory->createMatrix(pattern);
  auto state = factory->createVector(n);
  ASSERT_NE(state, nullptr);

  const auto negative_area = [&] {
    svmp::FE::Real area{0.0};
    for (const auto& rule :
         sim_.fe_system->cutIntegrationContext()->volumeRules()) {
      if (rule.side == svmp::FE::geometry::CutIntegrationSide::Negative) {
        area += rule.measure;
      }
    }
    return area;
  };
  const auto write_phi = [&](const std::array<svmp::FE::Real, 3>& phi) {
    auto solution = initialized_solution_;
    writeWorkflowFieldSlice(
        *sim_.fe_system, phi_,
        projectWorkflowVertexValues(*sim_.fe_system, phi_, phi, 1u,
                                    "vector cut cache phi"),
        solution);
    scatterFeOrderedSolution(*state, solution);
    const auto& stored = *state;
    const auto values = stored.localSpan();
    return std::vector<svmp::FE::Real>(values.begin(), values.end());
  };
  const auto refresh = [&](const char* provenance) {
    return refreshActiveCutIntegrationContextCached(
        sim_, *params_, *state, lifecycle_, refresh_cache_, provenance);
  };

  // The cut x + y = 1/2 leaves the negative area 1/8.
  constexpr std::array<svmp::FE::Real, 3> base_phi{{-1.0, 1.0, 1.0}};
  const auto base_storage = write_phi(base_phi);
  ASSERT_EQ(base_storage.size(), solutionSize());
  EXPECT_TRUE(refresh("before_physics_solve").refreshed);
  EXPECT_NEAR(negative_area(), svmp::FE::Real{0.125}, 1.0e-14);

  // Tripling phi at vertex 0 moves the cut to x + y = 3/4 (area 9/32); at
  // vertex 1 or 2 it leaves the area 1/16. Use a vertex whose coefficient is
  // stored outside the FE-offset slice.
  std::optional<std::size_t> moved_vertex;
  for (std::size_t vertex = 0u; vertex < 3u && !moved_vertex; ++vertex) {
    auto phi = base_phi;
    phi[vertex] *= svmp::FE::Real{3.0};
    const auto moved_storage = write_phi(phi);
    if (std::equal(base_storage.begin() + offset,
                   base_storage.begin() + offset + count,
                   moved_storage.begin() + offset)) {
      moved_vertex = vertex;
    }
  }
  ASSERT_TRUE(moved_vertex.has_value());

  const auto* installed = sim_.fe_system->cutIntegrationContext();
  EXPECT_TRUE(refresh("outer_fixed_point").refreshed);
  EXPECT_NE(sim_.fe_system->cutIntegrationContext(), installed);
  EXPECT_NEAR(negative_area(),
              *moved_vertex == 0u ? svmp::FE::Real{9.0} / 32.0
                                  : svmp::FE::Real{1.0} / 16.0,
              1.0e-14);
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       RestoredStateReinstallsTheRetainedEntryGeometry)
{
  const auto entry_solution = gatherFeOrderedSolution(history().u());
  auto moved_solution = entry_solution;
  const auto offset = static_cast<std::size_t>(
      sim_.fe_system->fieldDofOffset(phi_));
  moved_solution[offset] += svmp::FE::Real{1.0e-7};
  const auto state_for = [](const std::vector<svmp::FE::Real>& values) {
    svmp::FE::systems::SystemStateView state;
    state.u = std::span<const svmp::FE::Real>(values.data(), values.size());
    return state;
  };
  const auto refresh = [&](const std::vector<svmp::FE::Real>& values,
                           const char* provenance) {
    return refreshActiveCutIntegrationContextCached(
        sim_, *params_, state_for(values), lifecycle_, refresh_cache_,
        provenance);
  };

  // Without the opt-in nothing is retained.
  {
    armActiveCutRestoreRetention(refresh_cache_);
    retainActiveCutContextAtAttemptEntry(
        sim_, refresh_cache_, /*outer_fixed_point_state=*/true,
        /*projected_outer_fixed_point_state=*/false);
    EXPECT_FALSE(refresh_cache_.retained_restore_context.has_value());
  }
  WorkflowScopedEnvVar retain(
      "SVMP_RETAIN_RESTORED_CUT_CONTEXT", std::string("1"));

  // Attempt entry: before_physics_solve arms the retention, the entry outer
  // fixed-point synchronization retains the installed geometry.
  armActiveCutRestoreRetention(refresh_cache_);
  (void)refresh(entry_solution, "before_physics_solve");
  const auto entry = refresh(entry_solution, "outer_fixed_point");
  retainActiveCutContextAtAttemptEntry(
      sim_, refresh_cache_, /*outer_fixed_point_state=*/true,
      /*projected_outer_fixed_point_state=*/false);
  (void)refresh(entry_solution, "projected_outer_fixed_point");
  retainActiveCutContextAtAttemptEntry(
      sim_, refresh_cache_, false, /*projected_outer_fixed_point_state=*/true);
  ASSERT_TRUE(refresh_cache_.retained_restore_context.has_value());
  const auto* entry_context = sim_.fe_system->cutIntegrationContext();
  ASSERT_NE(entry_context, nullptr);
  EXPECT_EQ(refresh_cache_.retained_restore_context->context.get(),
            entry_context);
  const auto entry_revisions = refresh_cache_.evaluated_state_source_revisions;
  const auto entry_topology_key = refresh_cache_.topology_key.value_or(0u);
  ASSERT_NE(entry_topology_key, 0u);

  // A later outer pass moves the level set and rebuilds; it ends the
  // retention window without replacing the retained geometry.
  const auto later = refresh(moved_solution, "outer_fixed_point");
  retainActiveCutContextAtAttemptEntry(sim_, refresh_cache_, true, false);
  EXPECT_TRUE(later.refreshed);
  ASSERT_NE(sim_.fe_system->cutIntegrationContext(), entry_context);
  ASSERT_TRUE(refresh_cache_.retained_restore_context.has_value());
  EXPECT_EQ(refresh_cache_.retained_restore_context->context.get(),
            entry_context);

  // A restored state with other content is not served by the retained
  // geometry.
  auto other_solution = entry_solution;
  other_solution[offset] -= svmp::FE::Real{2.0e-7};
  EXPECT_FALSE(reinstallRetainedActiveCutContextForRestoredState(
                   sim_, *params_, state_for(other_solution),
                   refresh_cache_, "restored_outer_fixed_point")
                   .has_value());
  EXPECT_NE(sim_.fe_system->cutIntegrationContext(), entry_context);

  // Rolling back to the entry state reinstalls the retained geometry.
  const auto restored = reinstallRetainedActiveCutContextForRestoredState(
      sim_, *params_, state_for(entry_solution), refresh_cache_,
      "restored_outer_fixed_point");
  ASSERT_TRUE(restored.has_value());
  EXPECT_TRUE(restored->refreshed);
  EXPECT_EQ(restored->topology_key, entry_topology_key);
  EXPECT_EQ(restored->evaluated_state_source_revisions, entry_revisions);
  EXPECT_EQ(sim_.fe_system->cutIntegrationContext(), entry_context);
  EXPECT_EQ(refresh_cache_.evaluated_state_source_revisions, entry_revisions);

  // The reinstalled geometry is current: an ordinary refresh of the same
  // state (for example the accepted state after a time-step rollback) skips,
  // and a second reinstall is unnecessary.
  const auto after_restore = refresh(entry_solution, "restored_time_step");
  EXPECT_FALSE(after_restore.refreshed);
  EXPECT_EQ(sim_.fe_system->cutIntegrationContext(), entry_context);
  EXPECT_FALSE(reinstallRetainedActiveCutContextForRestoredState(
                   sim_, *params_, state_for(entry_solution),
                   refresh_cache_, "restored_time_step")
                   .has_value());
  EXPECT_EQ(entry.topology_key, entry_topology_key);

  // Disabled reuse falls back to rebuilding.
  (void)refresh(moved_solution, "outer_fixed_point");
  {
    WorkflowScopedEnvVar disable(
        "SVMP_RETAIN_RESTORED_CUT_CONTEXT", std::string("0"));
    EXPECT_FALSE(reinstallRetainedActiveCutContextForRestoredState(
                     sim_, *params_, state_for(entry_solution),
                     refresh_cache_, "restored_outer_fixed_point")
                     .has_value());
  }

  releaseActiveCutRestoreRetention(refresh_cache_);
  EXPECT_FALSE(refresh_cache_.retained_restore_context.has_value());
  EXPECT_FALSE(reinstallRetainedActiveCutContextForRestoredState(
                   sim_, *params_, state_for(entry_solution),
                   refresh_cache_, "restored_outer_fixed_point")
                   .has_value());
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       CachedRefreshRebuildsARevisionStaleContextOnBothInputPaths)
{
  const auto clone_current_context = [&]() {
    const auto* context = sim_.fe_system->cutIntegrationContext();
    EXPECT_NE(context, nullptr);
    return context != nullptr
               ? std::make_shared<svmp::FE::assembly::CutIntegrationContext>(
                     *context)
               : std::shared_ptr<
                     svmp::FE::assembly::CutIntegrationContext>{};
  };
  const auto context_is_current = [&](const auto& context) {
    return context != nullptr &&
           context->levelSetGeometrySnapshotsMatchCurrentMeshRevision(
               sim_.fe_system->meshAccess());
  };

  auto stale_for_vector = clone_current_context();
  ASSERT_TRUE(context_is_current(stale_for_vector));
  sim_.fe_system->setCutIntegrationContext(stale_for_vector);
  mesh_->event_bus().notify(svmp::MeshEvent::NumberingChanged);
  ASSERT_FALSE(context_is_current(stale_for_vector));
  const auto current_vector_signature =
      activeCutContextRefreshSignature(
          sim_, active_requests_, history().u());
  ASSERT_TRUE(current_vector_signature.has_value());
  // Reproduce a cache record advanced independently from the retained
  // context.  Signature equality alone used to accept this stale snapshot.
  refresh_cache_.last_vector_signature = *current_vector_signature;

  const auto vector_recovery = refreshActiveCutIntegrationContextCached(
      sim_,
      *params_,
      history().u(),
      lifecycle_,
      refresh_cache_,
      "vector_stale_context_recovery");
  EXPECT_TRUE(vector_recovery.refreshed);
  ASSERT_NE(sim_.fe_system->cutIntegrationContext(), nullptr);
  EXPECT_TRUE(
      sim_.fe_system->cutIntegrationContext()
          ->levelSetGeometrySnapshotsMatchCurrentMeshRevision(
              sim_.fe_system->meshAccess()));

  auto stale_for_span = clone_current_context();
  ASSERT_TRUE(context_is_current(stale_for_span));
  sim_.fe_system->setCutIntegrationContext(stale_for_span);
  mesh_->event_bus().notify(svmp::MeshEvent::NumberingChanged);
  const auto staged_solution = gatherFeOrderedSolution(history().u());
  ASSERT_FALSE(context_is_current(stale_for_span));
  const auto current_span_signature = activeCutContextRefreshSignature(
      sim_, active_requests_, staged_solution);
  ASSERT_TRUE(current_span_signature.has_value());
  // Exercise the staged-span cache independently of the vector fast path.
  refresh_cache_.last_signature = *current_span_signature;
  refresh_cache_.last_vector_signature.reset();

  const auto span_recovery =
      refreshActiveCutIntegrationContextFromSolutionCached(
          sim_,
          *params_,
          staged_solution,
          lifecycle_,
          refresh_cache_,
          "span_stale_context_recovery",
          "staged_fe_solution");
  EXPECT_TRUE(span_recovery.refreshed);
  ASSERT_NE(sim_.fe_system->cutIntegrationContext(), nullptr);
  EXPECT_TRUE(
      sim_.fe_system->cutIntegrationContext()
          ->levelSetGeometrySnapshotsMatchCurrentMeshRevision(
              sim_.fe_system->meshAccess()));
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       CurrentCandidateTruthTableProducerLinkage)
{
  const auto current = gatherFeOrderedSolution(history().u());
  const auto phi_offset = fieldOffset(phi_);
  const auto phi_count = fieldCount(phi_);
  ASSERT_GE(phi_count, 2u);
  ASSERT_LE(phi_offset + phi_count, current.size());
  ASSERT_NE(current[phi_offset], current[phi_offset + 1u]);

  const auto cache_before = refresh_cache_;
  LevelSetMaintenanceGeometryTransaction transaction(
      sim_, lifecycle_, refresh_cache_, active_requests_);
  const auto fresh_report = transaction.refresh(
      *params_, current, /*force_rebuild=*/true);
  ASSERT_TRUE(fresh_report.refreshed);
  EXPECT_TRUE(transaction.currentCandidateProducerLinkage(
      *params_, current, fresh_report).success);

  const auto reused_report = transaction.refresh(*params_, current);
  EXPECT_FALSE(reused_report.refreshed);
  EXPECT_TRUE(transaction.currentCandidateProducerLinkage(
      *params_, current, reused_report).success);

  auto unrelated_field_change = current;
  unrelated_field_change[fieldOffset(phase_)] += svmp::FE::Real{0.125};
  EXPECT_TRUE(transaction.currentCandidateProducerLinkage(
      *params_, unrelated_field_change, reused_report).success);

  auto permuted = current;
  std::swap(permuted[phi_offset], permuted[phi_offset + 1u]);
  const auto permuted_linkage = transaction.currentCandidateProducerLinkage(
      *params_, permuted, reused_report);
  EXPECT_FALSE(permuted_linkage.success);
  EXPECT_EQ(permuted_linkage.diagnostic,
            "current_candidate_producer_linkage_span_signature_mismatch");

  auto rescaled = current;
  for (std::size_t dof = 0u; dof < phi_count; ++dof) {
    rescaled[phi_offset + dof] *= svmp::FE::Real{2.0};
  }
  const auto rescaled_linkage = transaction.currentCandidateProducerLinkage(
      *params_, rescaled, reused_report);
  EXPECT_FALSE(rescaled_linkage.success);
  EXPECT_EQ(rescaled_linkage.diagnostic,
            "current_candidate_producer_linkage_span_signature_mismatch");

  const auto rescaled_report = transaction.refresh(*params_, rescaled);
  ASSERT_TRUE(rescaled_report.refreshed);
  EXPECT_TRUE(transaction.currentCandidateProducerLinkage(
      *params_, rescaled, rescaled_report).success);
  EXPECT_FALSE(transaction.currentCandidateProducerLinkage(
      *params_, current, rescaled_report).success);

  auto missing_sources = rescaled_report;
  missing_sources.evaluated_state_source_revisions.clear();
  const auto missing_source_linkage =
      transaction.currentCandidateProducerLinkage(
          *params_, rescaled, missing_sources);
  EXPECT_FALSE(missing_source_linkage.success);
  EXPECT_EQ(
      missing_source_linkage.diagnostic,
      "current_candidate_producer_linkage_report_source_mapping_mismatch");

  auto stale_source = rescaled_report;
  ASSERT_FALSE(stale_source.evaluated_state_source_revisions.empty());
  ++stale_source.evaluated_state_source_revisions.begin()->second;
  const auto stale_source_linkage =
      transaction.currentCandidateProducerLinkage(
          *params_, rescaled, stale_source);
  EXPECT_FALSE(stale_source_linkage.success);
  EXPECT_EQ(
      stale_source_linkage.diagnostic,
      "current_candidate_producer_linkage_report_source_mapping_mismatch");

  auto stale_topology = rescaled_report;
  ++stale_topology.topology_key;
  const auto stale_topology_linkage =
      transaction.currentCandidateProducerLinkage(
          *params_, rescaled, stale_topology);
  EXPECT_FALSE(stale_topology_linkage.success);
  EXPECT_EQ(
      stale_topology_linkage.diagnostic,
      "current_candidate_producer_linkage_report_topology_mismatch");

  auto missing_topology = rescaled_report;
  missing_topology.topology_key = 0u;
  const auto missing_topology_linkage =
      transaction.currentCandidateProducerLinkage(
          *params_, rescaled, missing_topology);
  EXPECT_FALSE(missing_topology_linkage.success);
  EXPECT_EQ(
      missing_topology_linkage.diagnostic,
      "current_candidate_producer_linkage_report_topology_mismatch");

  auto stale_policy = rescaled_report;
  ++stale_policy.request_policy_key;
  const auto stale_policy_linkage =
      transaction.currentCandidateProducerLinkage(
          *params_, rescaled, stale_policy);
  EXPECT_FALSE(stale_policy_linkage.success);
  EXPECT_EQ(
      stale_policy_linkage.diagnostic,
      "current_candidate_producer_linkage_report_policy_mismatch");

  const auto current_cache = refresh_cache_;
  refresh_cache_.invalidateGeneratedState();
  const auto cleared_cache_linkage =
      transaction.currentCandidateProducerLinkage(
          *params_, rescaled, rescaled_report);
  EXPECT_FALSE(cleared_cache_linkage.success);
  EXPECT_EQ(
      cleared_cache_linkage.diagnostic,
      "current_candidate_producer_linkage_cache_signature_unavailable");
  refresh_cache_ = current_cache;

  mesh_->event_bus().notify(svmp::MeshEvent::NumberingChanged);
  EXPECT_FALSE(transaction.currentCandidateProducerLinkage(
      *params_, rescaled, rescaled_report).success);

  ASSERT_NO_THROW(transaction.rollback());
  ASSERT_EQ(refresh_cache_.last_signature.has_value(),
            cache_before.last_signature.has_value());
  ASSERT_EQ(refresh_cache_.last_vector_signature.has_value(),
            cache_before.last_vector_signature.has_value());
  EXPECT_EQ(refresh_cache_.evaluated_state_source_revisions,
            cache_before.evaluated_state_source_revisions);
  EXPECT_EQ(refresh_cache_.topology_key, cache_before.topology_key);
  const auto rolled_back_linkage =
      transaction.currentCandidateProducerLinkage(
          *params_, current, reused_report);
  EXPECT_FALSE(rolled_back_linkage.success);
  EXPECT_EQ(
      rolled_back_linkage.diagnostic,
      "current_candidate_producer_linkage_transaction_inactive");

  LevelSetMaintenanceGeometryTransaction restored_transaction(
      sim_, lifecycle_, refresh_cache_, active_requests_);
  const auto restored_report =
      restored_transaction.refresh(*params_, current);
  EXPECT_FALSE(restored_report.refreshed);
  EXPECT_TRUE(restored_transaction.currentCandidateProducerLinkage(
      *params_, current, restored_report).success);
  ASSERT_NO_THROW(restored_transaction.rollback());
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       InitializesEveryHistoryLevelAndOnlyItsRateSlices)
{
  const auto current = gatherFeOrderedSolution(history().u());
  const auto previous = gatherFeOrderedSolution(history().uPrev());
  const auto older = gatherFeOrderedSolution(history().uPrev2());
  const auto current_phase = fieldSlice(current, phase_);
  EXPECT_EQ(current_phase, fieldSlice(previous, phase_));
  EXPECT_EQ(current_phase, fieldSlice(older, phase_));
  for (const auto value : current_phase) {
    EXPECT_GE(value, svmp::FE::Real{0.0});
    EXPECT_LE(value, svmp::FE::Real{1.0});
  }

  const auto rate = gatherFeOrderedSolution(history().uDot());
  const auto acceleration = gatherFeOrderedSolution(history().uDDot());
  for (const auto value : fieldSlice(rate, phase_)) {
    EXPECT_DOUBLE_EQ(value, svmp::FE::Real{0.0});
  }
  for (const auto value : fieldSlice(acceleration, phase_)) {
    EXPECT_DOUBLE_EQ(value, svmp::FE::Real{0.0});
  }
  for (const auto value : fieldSlice(rate, phi_)) {
    EXPECT_DOUBLE_EQ(value, svmp::FE::Real{0.5});
  }
  for (const auto value : fieldSlice(acceleration, phi_)) {
    EXPECT_DOUBLE_EQ(value, svmp::FE::Real{0.5});
  }
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       PreservesSuppliedOlderPhaseAtColdStartup)
{
  auto older = gatherFeOrderedSolution(history().uPrev2());
  older[fieldOffset(phase_)] = 0.375;
  scatterFeOrderedSolution(history().uPrev2(), older);
  auto initial = initialized_solution_;
  std::fill_n(initial.begin() + fieldOffset(phase_), fieldCount(phase_), 0.0);
  scatterFeOrderedSolution(history().u(), initial);
  scatterFeOrderedSolution(history().uPrev(), initial);

  requests_.front().runtime.conservative_phase_initialized = false;
  initializeConservativePhaseStates(sim_, requests_);
  EXPECT_EQ(gatherFeOrderedSolution(history().u()), initialized_solution_);
  EXPECT_EQ(gatherFeOrderedSolution(history().uPrev()), initialized_solution_);
  EXPECT_EQ(gatherFeOrderedSolution(history().uPrev2()), older);
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       PreservesAcceptedPhaseHistoryAndRatesOnRestart)
{
  history().setStepIndex(3);
  history().setTime(0.15);
  std::array<svmp::FE::backends::GenericVector*, 5> states{
      &history().u(), &history().uPrev(), &history().uPrev2(),
      &history().uDot(), &history().uDDot()};
  std::array<std::vector<svmp::FE::Real>, 5> saved;
  for (std::size_t i = 0; i < states.size(); ++i) {
    saved[i] = gatherFeOrderedSolution(*states[i]);
    std::fill_n(saved[i].begin() + fieldOffset(phase_),
                fieldCount(phase_), 0.1 * (i + 1));
    scatterFeOrderedSolution(*states[i], saved[i]);
  }
  requests_.front().runtime.conservative_phase_initialized = false;
  requests_.front().runtime.conservative_phase_graph.reset();
  initializeConservativePhaseStates(sim_, requests_);

  EXPECT_TRUE(requests_.front().runtime.conservative_phase_initialized);
  EXPECT_TRUE(requests_.front().runtime.conservative_phase_graph.has_value());
  for (std::size_t i = 0; i < states.size(); ++i) {
    EXPECT_EQ(gatherFeOrderedSolution(*states[i]), saved[i]) << "state " << i;
  }
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       ExplicitPointwiseWallVelocityContractIsMarkedUnsupported)
{
  EXPECT_FALSE(
      hasExplicitUnsupportedConservativePhasePointwiseWallContract(
          requests_));
  requests_.front() = withMaintenanceConfiguration(
      requests_.front(), [&](auto& configured) {
        configured.transport.conservative_phase.pointwise_impermeable_velocity_tolerance_explicitly_requested =
            true;
      });
  EXPECT_TRUE(
      hasExplicitUnsupportedConservativePhasePointwiseWallContract(
          requests_));
  requests_.front() = withMaintenanceConfiguration(
      requests_.front(), [&](auto& configured) {
        configured.transport.conservative_phase.enabled = false;
      });
  EXPECT_FALSE(
      hasExplicitUnsupportedConservativePhasePointwiseWallContract(
          requests_));
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       StagesAndCommitsTheTransportedPhaseAgainstAuthoritativeGeometry)
{
  auto raw_candidate = initialized_solution_;
  const auto phase_offset = fieldOffset(phase_);
  for (std::size_t i = 0u; i < fieldCount(phase_); ++i) {
    raw_candidate[phase_offset + i] =
        svmp::FE::Real{0.9} -
        svmp::FE::Real{0.05} * static_cast<svmp::FE::Real>(i);
  }
  scatterFeOrderedSolution(history().u(), raw_candidate);
  refreshCurrentCandidate(
      "application-driver-conservative-phase-commit-raw");
  const auto previous_phase = fieldSlice(
      gatherFeOrderedSolution(history().uPrev()), phase_);
  std::vector<application::core::MaintenanceSubstage>
      observed_substages;

  auto result = applyPreparedConservativePhaseCandidate(
      {},
      [&](application::core::MaintenanceSubstage substage,
          std::span<const svmp::FE::Real>,
          std::span<const svmp::FE::Real>) {
        observed_substages.push_back(substage);
      });
  EXPECT_TRUE(result.accept_step);
  EXPECT_TRUE(result.changed);
  ASSERT_NE(result.geometry_transaction, nullptr);
  ASSERT_GE(observed_substages.size(), 2u);
  EXPECT_EQ(
      observed_substages[0],
      application::core::MaintenanceSubstage::Transport);
  EXPECT_EQ(
      observed_substages[1],
      application::core::MaintenanceSubstage::Limiting);
  EXPECT_NE(
      std::find(
          observed_substages.begin(),
          observed_substages.end(),
          application::core::MaintenanceSubstage::
              GeometryReconciliation),
      observed_substages.end());
  EXPECT_EQ(fieldSlice(gatherFeOrderedSolution(history().u()), phase_),
            previous_phase);
  EXPECT_EQ(fieldSlice(gatherFeOrderedSolution(history().uPrev()), phase_),
            previous_phase);
  ASSERT_NO_THROW(result.geometry_transaction->commit());
  EXPECT_TRUE(result.geometry_transaction->publicationStarted());
  EXPECT_FALSE(result.geometry_transaction->active());
  EXPECT_THROW(
      result.geometry_transaction->rollback(), std::logic_error);
  result.geometry_transaction.reset();
  EXPECT_FALSE(sim_.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle_.transactionActive());

  const auto projection = projectCurrentConservativePhaseGeometry(
      *sim_.fe_system, requests_.front());
  ASSERT_TRUE(projection.success) << projection.diagnostic;
  auto& graph = requireCurrentConservativePhaseGraph(
      *sim_.fe_system, requests_.front());
  svmp::FE::Real accepted_measure = svmp::FE::Real{0.0};
  const auto accepted_phase = fieldSlice(
      gatherFeOrderedSolution(history().u()), phase_);
  for (std::size_t i = 0u; i < graph.nodes; ++i) {
    accepted_measure += graph.lumped_control_volume[i] * accepted_phase[i];
  }
  EXPECT_NEAR(projection.retained_active_measure,
              accepted_measure,
              1.0e-10);
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       RollbackRemainsActiveAndRetriesAfterCutContextCallbackFailure)
{
  const auto* context_before =
      sim_.fe_system->cutIntegrationContext();
  ASSERT_NE(context_before, nullptr);
  const auto lifecycle_revision_before = lifecycle_.valueRevision();
  const auto constraint_revision_before =
      sim_.fe_system->constraintLayoutRevision();
  const auto sparsity_revision_before =
      sim_.fe_system->sparsityPatternRevision();
  const auto constraint_count_before =
      sim_.fe_system->constraints().numConstraints();
  const auto refresh_cache_before = refresh_cache_;
  const auto mesh_revisions_before =
      mesh_->event_bus().revision_state();
  const auto phi_handle = mesh_->field_handle(
      svmp::EntityKind::Vertex, "phi");
  const auto phi_value_count =
      mesh_->field_components(phi_handle) *
      mesh_->field_entity_count(phi_handle);
  const auto* phi_before_data =
      static_cast<const double*>(mesh_->field_data(phi_handle));
  ASSERT_NE(phi_before_data, nullptr);
  const std::vector<double> phi_before(
      phi_before_data, phi_before_data + phi_value_count);

  auto candidate = gatherFeOrderedSolution(history().u());
  candidate[fieldOffset(phi_)] += svmp::FE::Real{0.2};
  LevelSetMaintenanceGeometryTransaction transaction(
      sim_, lifecycle_, refresh_cache_, active_requests_);
  ASSERT_NO_THROW(
      (void)transaction.refresh(*params_, candidate));
  ASSERT_TRUE(transaction.active());
  ASSERT_TRUE(
      sim_.fe_system->cutIntegrationContextTransactionActive());
  ASSERT_TRUE(lifecycle_.transactionActive());

  auto throw_once = std::make_shared<bool>(true);
  auto callback_calls = std::make_shared<int>(0);
  sim_.fe_system->addCutIntegrationContextUpdateCallback(
      svmp::FE::systems::CutIntegrationContextUpdateCallback{
          .name = "application-driver-rollback-retry-test",
          .callback =
              [throw_once, callback_calls](
                  const svmp::FE::assembly::CutIntegrationContext*) {
                ++*callback_calls;
                if (*throw_once) {
                  *throw_once = false;
                  throw std::runtime_error(
                      "injected one-shot cut-context rollback failure");
                }
              },
      });

  EXPECT_THROW(transaction.rollback(), std::runtime_error);
  EXPECT_TRUE(transaction.active());
  EXPECT_TRUE(
      sim_.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle_.transactionActive());

  ASSERT_NO_THROW(transaction.rollback());
  EXPECT_FALSE(transaction.active());
  EXPECT_FALSE(
      sim_.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle_.transactionActive());
  EXPECT_GE(*callback_calls, 2);
  EXPECT_EQ(sim_.fe_system->cutIntegrationContext(), context_before);
  EXPECT_EQ(lifecycle_.valueRevision(), lifecycle_revision_before);
  EXPECT_EQ(
      sim_.fe_system->constraintLayoutRevision(),
      constraint_revision_before);
  EXPECT_EQ(
      sim_.fe_system->sparsityPatternRevision(),
      sparsity_revision_before);
  EXPECT_EQ(
      sim_.fe_system->constraints().numConstraints(),
      constraint_count_before);
  EXPECT_EQ(
      mesh_->event_bus().revision_state().reference_geometry,
      mesh_revisions_before.reference_geometry);
  EXPECT_EQ(
      mesh_->event_bus().revision_state().current_geometry,
      mesh_revisions_before.current_geometry);
  EXPECT_EQ(
      mesh_->event_bus().revision_state().reference_rebase,
      mesh_revisions_before.reference_rebase);
  EXPECT_EQ(
      mesh_->event_bus().revision_state().geometry,
      mesh_revisions_before.geometry);
  EXPECT_EQ(
      mesh_->event_bus().revision_state().topology,
      mesh_revisions_before.topology);
  EXPECT_EQ(
      mesh_->event_bus().revision_state().ownership,
      mesh_revisions_before.ownership);
  EXPECT_EQ(
      mesh_->event_bus().revision_state().numbering,
      mesh_revisions_before.numbering);
  EXPECT_EQ(
      mesh_->event_bus().revision_state().field_layout,
      mesh_revisions_before.field_layout);
  EXPECT_EQ(
      mesh_->event_bus().revision_state().labels,
      mesh_revisions_before.labels);
  EXPECT_EQ(
      mesh_->event_bus().revision_state().active_configuration,
      mesh_revisions_before.active_configuration);
  const auto* phi_after_data =
      static_cast<const double*>(mesh_->field_data(phi_handle));
  ASSERT_NE(phi_after_data, nullptr);
  EXPECT_EQ(
      std::vector<double>(
          phi_after_data, phi_after_data + phi_value_count),
      phi_before);
  EXPECT_EQ(
      refresh_cache_.last_signature.has_value(),
      refresh_cache_before.last_signature.has_value());
  if (refresh_cache_.last_signature.has_value()) {
    EXPECT_EQ(
        *refresh_cache_.last_signature,
        *refresh_cache_before.last_signature);
  }
  EXPECT_EQ(
      refresh_cache_.last_vector_signature.has_value(),
      refresh_cache_before.last_vector_signature.has_value());
  if (refresh_cache_.last_vector_signature.has_value()) {
    EXPECT_EQ(
        *refresh_cache_.last_vector_signature,
        *refresh_cache_before.last_vector_signature);
  }
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       TransportOnlyKeepsAnAlreadyConsistentGeometryUnchanged)
{
  requests_.front() = withMaintenanceConfiguration(
      requests_.front(), [&](auto& configured) {
        configured.transport.conservative_phase.reconcile_geometry = false;
      });

  auto result = applyPreparedConservativePhaseCandidate();
  ASSERT_TRUE(result.accept_step);
  EXPECT_FALSE(result.changed);
  ASSERT_EQ(result.maintenance_ledgers.size(), 1u);
  const auto& ledger = result.maintenance_ledgers.front();
  EXPECT_TRUE(ledger.transport_stage.success);
  EXPECT_EQ(ledger.reconciliation.iterations, 0);
  EXPECT_LE(ledger.post_correction_mismatch.maximum_nodal_residual,
            svmp::FE::Real{1.0e-10});
  ASSERT_NE(result.geometry_transaction, nullptr);
  ASSERT_NO_THROW(result.geometry_transaction->commit());
  result.geometry_transaction.reset();
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       ImmutableEndpointVelocityIsConsumedOnceAndRetainedInTheStageLedger)
{
  requests_.front() = withMaintenanceConfiguration(
      requests_.front(), [&](auto& configured) {
        configured.transport.conservative_phase.reconcile_geometry = false;
      });
  auto prepared = prepareConservativePhaseCandidateStage();
  ASSERT_EQ(prepared.snapshot.requests.size(), requests_.size());
  ASSERT_FALSE(
      prepared.snapshot.requests.front().sampled_nodal_velocity.empty());
  const auto sampled_velocity_revision =
      svmp::FE::level_set::levelSetP1PhaseVelocityContentRevision(
          prepared.snapshot.requests.front().sampled_nodal_velocity);

  auto result = applyPreparedConservativePhaseCandidate(prepared);

  EXPECT_TRUE(
      prepared.snapshot.requests.front().sampled_nodal_velocity.empty());
  ASSERT_EQ(result.maintenance_ledgers.size(), requests_.size());
  const auto& ledger = result.maintenance_ledgers.front();
  ASSERT_TRUE(ledger.split_stage_provenance.has_value());
  EXPECT_NE(ledger.split_stage_provenance->operator_state_revision, 0u);
  EXPECT_EQ(
      ledger.split_stage_provenance->nodal_advection_revision,
      sampled_velocity_revision);
  EXPECT_EQ(
      svmp::FE::level_set::levelSetP1PhaseVelocityContentRevision(
          ledger.transport_stage.sampled_nodal_velocity),
      sampled_velocity_revision);
  EXPECT_EQ(ledger.split_stage_provenance->attempt, 1u);
  ASSERT_NE(result.geometry_transaction, nullptr);
  ASSERT_NO_THROW(result.geometry_transaction->commit());
  result.geometry_transaction.reset();
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       StaleRetryAttemptSnapshotFailsBeforeCandidateMutation)
{
  auto prepared = prepareConservativePhaseCandidateStage();
  ++prepared.snapshot.attempt;
  const auto before = gatherFeOrderedSolution(history().u());

  EXPECT_THROW(
      (void)applyPreparedConservativePhaseCandidate(prepared),
      std::runtime_error);

  EXPECT_EQ(gatherFeOrderedSolution(history().u()), before);
  EXPECT_FALSE(sim_.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle_.transactionActive());
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       FixedBackgroundRevisionDriftFailsBeforeCandidateMutation)
{
  auto prepared = prepareConservativePhaseCandidateStage();
  const auto solution_before = gatherFeOrderedSolution(history().u());
  mesh_->event_bus().notify(svmp::MeshEvent::GeometryChanged);
  const auto* cut_context_before_apply =
      sim_.fe_system->cutIntegrationContext();
  const auto lifecycle_revision_before_apply = lifecycle_.valueRevision();

  EXPECT_THROW(
      (void)applyPreparedConservativePhaseCandidate(prepared),
      std::runtime_error);

  EXPECT_EQ(gatherFeOrderedSolution(history().u()), solution_before);
  EXPECT_EQ(
      sim_.fe_system->cutIntegrationContext(), cut_context_before_apply);
  EXPECT_EQ(lifecycle_.valueRevision(), lifecycle_revision_before_apply);
  EXPECT_FALSE(sim_.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle_.transactionActive());
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       RequestDriftDoesNotResampleTheImmutableEndpointVelocity)
{
  auto prepared = prepareConservativePhaseCandidateStage();
  requests_.front() = withMaintenanceConfiguration(
      requests_.front(), [&](auto& configured) {
        configured.transport.advection.constant_value[0] = svmp::FE::Real{0.25};
      });
  const auto before = gatherFeOrderedSolution(history().u());

  EXPECT_THROW(
      (void)applyPreparedConservativePhaseCandidate(prepared),
      std::runtime_error);

  EXPECT_EQ(gatherFeOrderedSolution(history().u()), before);
  EXPECT_FALSE(sim_.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle_.transactionActive());
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       ClosedDomainRejectsDiscretePhaseBoundaryTransfer)
{
  requests_.front() = withMaintenanceConfiguration(
      requests_.front(), [&](auto& configured) {
        configured.transport.conservative_phase.reconcile_geometry = false;
        configured.transport.conservative_phase.enforce_courant_limit = false;
        configured.transport.advection.constant_value = {
            svmp::FE::Real{0.25}, svmp::FE::Real{0.0}, svmp::FE::Real{0.0}};
      });
  const auto before = gatherFeOrderedSolution(history().u());

  try {
    auto result = applyPreparedConservativePhaseCandidate();
    if (result.geometry_transaction) {
      result.geometry_transaction->rollback();
    }
    FAIL() << "Expected nonzero closed-domain discrete q boundary transfer to be rejected";
  } catch (const std::runtime_error& error) {
    const std::string diagnostic = error.what();
    EXPECT_NE(
        diagnostic.find("discrete q boundary flux above its invariant tolerance"),
        std::string::npos);
    EXPECT_NE(
        diagnostic.find("not a pointwise velocity-normal test"),
        std::string::npos);
  }

  EXPECT_EQ(gatherFeOrderedSolution(history().u()), before);
  EXPECT_FALSE(sim_.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle_.transactionActive());
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       GloballyBalancedPolicyPreservesStationaryTangentialPhaseGeometry)
{
  requests_.front() = withMaintenanceConfiguration(
      requests_.front(), [&](auto& configured) {
        configured.transport.conservative_phase.reconcile_geometry = true;
        configured.transport.conservative_phase.enforce_courant_limit = false;
        configured.transport.conservative_phase.boundary_flux_policy =
            svmp::FE::level_set::
            LevelSetConservativePhaseBoundaryFluxPolicy::
            GloballyBalancedDiscreteQFlux;
        configured.transport.advection.constant_value = {
            svmp::FE::Real{0.0}, svmp::FE::Real{0.25}, svmp::FE::Real{0.0}};
      });

  auto result = applyPreparedConservativePhaseCandidate();

  ASSERT_TRUE(result.accept_step);
  ASSERT_EQ(result.maintenance_ledgers.size(), 1u);
  const auto& ledger = result.maintenance_ledgers.front();
  EXPECT_EQ(
      ledger.boundary_flux_policy,
      svmp::FE::level_set::
          LevelSetConservativePhaseBoundaryFluxPolicy::
              GloballyBalancedDiscreteQFlux);
  EXPECT_GT(ledger.maximum_nodal_boundary_mass_transfer,
            ledger.boundary_mass_tolerance);
  EXPECT_LE(
      std::abs(ledger.transport_stage.correction
                   .total_physical_boundary_mass_transfer),
      ledger.boundary_mass_tolerance);
  EXPECT_EQ(ledger.reconciliation.diagnostic,
            "stationary_geometry_equilibrium_projection");
  EXPECT_EQ(ledger.reconciliation.iterations, 0);
  EXPECT_GT(ledger.reconciliation.initial_residual_norm,
            svmp::FE::Real{0.0});
  EXPECT_EQ(ledger.reconciliation.final_residual_norm,
            svmp::FE::Real{0.0});
  EXPECT_LE(ledger.post_correction_mismatch.maximum_nodal_residual,
            requests_.front().configuration->transport.conservative_phase
                .geometry_measure_tolerance);
  EXPECT_DOUBLE_EQ(ledger.post_correction_phase_measure,
                   ledger.post_correction_geometry_measure);
  EXPECT_EQ(fieldSlice(gatherFeOrderedSolution(history().u()), phase_),
            fieldSlice(initialized_solution_, phase_));
  EXPECT_FALSE(result.changed);
  ASSERT_NE(result.geometry_transaction, nullptr);
  ASSERT_NO_THROW(result.geometry_transaction->commit());
  result.geometry_transaction.reset();
}

// The conservative-phase transport binds one candidate stage: the exact end
// stage of the history's next attempt, issued by an integrator that observes
// every attempt at its end.  The split reads only that end state, so it asks
// the integrator for nothing more: a row that also certifies endpoint work is
// not needed, and a row that certifies endpoint work without observing the
// end is refused.  The snapshot copies its words bit for bit; every other
// stage is refused with one text, whichever word differs.
TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       CandidateStageSnapshotTakesOnlyAnExactObservedEndpointStage)
{
  namespace ts = svmp::FE::timestepping;
  using Level = svmp::FE::systems::OperatorStageMeasurementMetadata;
  const auto comm = activeFESystemCommunicator(*sim_.fe_system);
  const auto bindings = captureConservativePhaseFixedGraphBindings(
      *sim_.fe_system, requests_, comm);
  const auto stamp =
      svmp::FE::systems::record_support::captureOperatorStageGeometry(
          sim_.fe_system->meshAccess());
  const int step = history().stepIndex() + 1;
  const auto attempt = energy_golden::historyAttempt(history(), step, 0);
  const auto observed = [&](Level level) {
    return ts::test::issuedObservation(std::move(level), {},
                                       &history().u(), &history().uDot(),
                                       stamp);
  };
  const auto endpoint = [&](ts::SchemeKind scheme,
                            const ts::test::IssuedAttempt& issued) {
    return observed(ts::test::issuedEndpointLevel(scheme, issued));
  };
  const auto snapshot = [&](const ts::CandidateStageObservation& observation) {
    return buildConservativePhaseCandidateStageSnapshot(
        sim_, history(), requests_, bindings, observation, comm);
  };
  const auto bits = [](double value) {
    return std::bit_cast<std::uint64_t>(value);
  };

  const auto accepted =
      snapshot(endpoint(ts::SchemeKind::BackwardEuler, attempt));
  EXPECT_EQ(accepted.temporal_order, 1);
  EXPECT_EQ(accepted.prospective_step, static_cast<std::uint64_t>(step));
  EXPECT_EQ(accepted.attempt, 1u);
  EXPECT_EQ(bits(accepted.step_start_time), bits(history().time()));
  EXPECT_EQ(bits(accepted.step_end_time), bits(history().attemptEndTime()));
  EXPECT_EQ(bits(accepted.q_input_time), bits(history().time()));
  EXPECT_EQ(bits(accepted.stage_state_time),
            bits(history().attemptEndTime()));
  EXPECT_EQ(bits(accepted.time_step), bits(history().dt()));
  auto retry = attempt;
  retry.attempt = 2u;
  EXPECT_EQ(snapshot(endpoint(ts::SchemeKind::BackwardEuler, retry)).attempt,
            3u);
  {
    // A row that observes every attempt at its end and certifies no endpoint
    // work (no integrator issues it today) binds the same words.
    auto level = ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler,
                                               attempt);
    level.capabilities.endpoint_work_eligible = false;
    const auto observed_end = snapshot(observed(std::move(level)));
    EXPECT_EQ(observed_end.temporal_order, accepted.temporal_order);
    EXPECT_EQ(observed_end.prospective_step, accepted.prospective_step);
    EXPECT_EQ(observed_end.attempt, accepted.attempt);
    EXPECT_EQ(bits(observed_end.step_start_time),
              bits(accepted.step_start_time));
    EXPECT_EQ(bits(observed_end.step_end_time), bits(accepted.step_end_time));
    EXPECT_EQ(bits(observed_end.q_input_time), bits(accepted.q_input_time));
    EXPECT_EQ(bits(observed_end.stage_state_time),
              bits(accepted.stage_state_time));
    EXPECT_EQ(bits(observed_end.time_step), bits(accepted.time_step));
  }

  const std::string refusal =
      "[svMultiPhysics::Application] Conservative phase transport requires "
      "one exact temporal-order-one Backward Euler endpoint-stage observation "
      "on every active FE rank.";
  const auto refused = [&](const char* name,
                           const ts::CandidateStageObservation& observation) {
    SCOPED_TRACE(name);
    try {
      (void)snapshot(observation);
      ADD_FAILURE() << "the stage was accepted";
    } catch (const std::runtime_error& error) {
      EXPECT_EQ(std::string(error.what()), refusal);
    }
  };
  const auto parameters =
      ts::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
  refused("an observed stage that is not the end (DG0)",
          endpoint(ts::SchemeKind::DG0, attempt));
  // Endpoint work alone does not admit a stage: rows that certify it without
  // observing the end (no integrator issues them) are refused.
  for (const auto& [name, row] :
       std::vector<std::pair<const char*,
                             svmp::FE::systems::OperatorStageCapabilities>>{
           {"endpoint work without an observation",
            {.endpoint_stage = true, .endpoint_work_eligible = true}},
           {"endpoint work at an observed stage that is not the end",
            {.observation_available = true, .endpoint_work_eligible = true}}}) {
    auto level = ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler,
                                               attempt);
    level.capabilities = row;
    refused(name, observed(std::move(level)));
  }
  refused("a captured stage",
          observed(ts::test::issuedParameterLevel(parameters, attempt)));
  {
    auto level = ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler,
                                               attempt);
    const auto captured = ts::test::issuedParameterLevel(parameters, attempt);
    level.integrator_parameters = captured.integrator_parameters;
    refused("an endpoint stage with integrator parameters",
            observed(std::move(level)));
  }
  {
    // The row the integrator answers for a system of temporal order two.
    const auto run_row = ts::test::issuedRow(ts::SchemeKind::BackwardEuler, 2);
    refused("temporal order two",
            observed(ts::endpointTimeLevel(
                         run_row.capabilities, run_row.record_name, 2,
                         attempt.step, attempt.attempt, attempt.start,
                         attempt.end, attempt.dt)));
  }
  refused("a step after the next",
          endpoint(ts::SchemeKind::BackwardEuler,
                   energy_golden::historyAttempt(history(), step + 1, 0)));
  refused("the largest attempt index",
          endpoint(ts::SchemeKind::BackwardEuler,
                   energy_golden::historyAttempt(
                       history(), step, std::numeric_limits<int>::max())));
  refused("a negative attempt index",
          endpoint(ts::SchemeKind::BackwardEuler,
                   energy_golden::historyAttempt(history(), step, -1)));
  const double up = std::numeric_limits<double>::infinity();
  for (const auto& [name, word] :
       std::vector<std::pair<const char*, svmp::FE::Real Level::*>>{
           {"a start one ulp late", &Level::step_start_time},
           {"an end one ulp late", &Level::step_end_time},
           {"a state time one ulp late", &Level::state_time},
           {"a rate time one ulp late", &Level::rate_time},
           {"a step one ulp long", &Level::dt}}) {
    auto level = ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler,
                                               attempt);
    level.*word = std::nextafter(level.*word, up);
    refused(name, observed(std::move(level)));
  }
  {
    auto observation = endpoint(ts::SchemeKind::BackwardEuler, attempt);
    observation.time_level.expected_stage_geometry.reset();
    refused("no mesh stamp", observation);
  }
  {
    auto observation = endpoint(ts::SchemeKind::BackwardEuler, attempt);
    ++observation.time_level.expected_stage_geometry->geometry_revision;
    refused("a stale mesh stamp", observation);
  }
  {
    auto observation = endpoint(ts::SchemeKind::BackwardEuler, attempt);
    observation.state_vector = nullptr;
    refused("no stage state", observation);
  }
}

class ApplicationDriverConservativePhaseSquareTest
    : public ApplicationDriverConservativePhaseCandidatesTest {
  std::shared_ptr<svmp::Mesh> makePhaseMesh() override
  {
    auto base = std::make_shared<svmp::MeshBase>();
    const svmp::CellShape triangle{svmp::CellFamily::Triangle, 3, 1};
    base->build_from_arrays(
        2, {0., 0., 1., 0., 1., 1., 0., 1., 0.5, 0.5},
        {0, 3, 6, 9, 12}, {0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4},
        {triangle, triangle, triangle, triangle});
    base->finalize();
    return svmp::create_mesh(std::move(base));
  }
};

TEST_F(ApplicationDriverConservativePhaseSquareTest,
       RecordsSignedStationaryProjectionTransferAtEveryNode)
{
  requests_.front() = withMaintenanceConfiguration(
      requests_.front(), [&](auto& configured) {
        configured.transport.conservative_phase.reconcile_geometry = true;
        configured.transport.conservative_phase.enforce_courant_limit = false;
        configured.transport.conservative_phase.write_flux_artifacts = true;
        configured.transport.conservative_phase.boundary_flux_policy =
            svmp::FE::level_set::
            LevelSetConservativePhaseBoundaryFluxPolicy::
            GloballyBalancedDiscreteQFlux;
        configured.transport.advection.constant_value = {
            svmp::FE::Real{0.0}, svmp::FE::Real{3.2}, svmp::FE::Real{0.0}};
      });

  auto result = applyPreparedConservativePhaseCandidate();

  ASSERT_TRUE(result.accept_step);
  ASSERT_EQ(result.maintenance_ledgers.size(), 1u);
  const auto& ledger = result.maintenance_ledgers.front();
  ASSERT_EQ(ledger.reconciliation.diagnostic,
            "stationary_geometry_equilibrium_projection");
  ASSERT_NE(result.geometry_transaction, nullptr);
  result.geometry_transaction->commit();
  result.geometry_transaction.reset();
  const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto directory = std::filesystem::temp_directory_path() /
      ("svmp-phase-stationary-transfer-" + std::to_string(unique));
  params_->general_simulation_parameters.save_results_in_folder.set(directory.string());
  writeAcceptedConservativePhaseArtifacts(
      *params_, requests_, result, 1u, 0.05, 0.05,
      history().u().valueRevision(), svmp::MeshComm::world());
  std::ifstream artifact(directory / "conservative_phase_flux" /
      "conservative_phase_flux_phase_step_00000001.json");
  ASSERT_TRUE(artifact);
  const std::string contents{std::istreambuf_iterator<char>{artifact}, {}};
  artifact.close();
  std::filesystem::remove_all(directory);

  const auto accepted = fieldSlice(gatherFeOrderedSolution(history().u()), phase_);
  // Integrating the five vertex hats over x <= 3/4 gives wet masses
  // (21, 9, 9, 21, 36)/128. For dt = 1/20 and vertical speed 16/5,
  // the bounded consistent-mass step changes them by the opposite of these transfers.
  constexpr std::array<svmp::FE::Real, 5> vertex_transfers{
      31343.0 / 4960000.0, 0.0, -35199.0 / 4960000.0, 0.0, 241.0 / 310000.0};
  const auto expected_transfers = projectWorkflowVertexValues(
      *sim_.fe_system, phase_, vertex_transfers, 1u, "stationary projection transfer");
  ASSERT_EQ(ledger.transport_stage.correction.nodes.size(), expected_transfers.size());
  const std::string key = "\"stationary_projection_mass_transfer\":";
  std::size_t position = 0u;
  svmp::FE::Real sum = 0.0;
  for (const auto& node : ledger.transport_stage.correction.nodes) {
    position = contents.find(key, position);
    ASSERT_NE(position, std::string::npos) << "missing transfer for node " << node.node;
    position += key.size();
    const auto transfer = std::stod(contents.substr(position));
    EXPECT_NEAR(transfer, expected_transfers.at(node.node), 1.e-14) << "node " << node.node;
    const auto final_mass = node.lumped_control_volume * accepted.at(node.node);
    EXPECT_NEAR(node.lumped_control_volume * node.limited_phase_indicator + transfer,
                final_mass, 1.e-14) << "node " << node.node;
    sum += transfer;
  }
  EXPECT_EQ(contents.find(key, position), std::string::npos);
  EXPECT_NEAR(sum, 0.0, 1.e-14);
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       ReconciliationOnlyRepairsTransportedGeometryLocally)
{
  auto raw_candidate = initialized_solution_;
  const auto phi_offset = fieldOffset(phi_);
  for (std::size_t i = 0u; i < fieldCount(phi_); ++i) {
    raw_candidate[phi_offset + i] *= svmp::FE::Real{1.5};
  }
  raw_candidate[phi_offset] += svmp::FE::Real{0.01};
  scatterFeOrderedSolution(history().u(), raw_candidate);
  refreshCurrentCandidate(
      "application-driver-conservative-phase-reconciliation-only-raw");
  requests_.front() = withMaintenanceConfiguration(
      requests_.front(), [&](auto& configured) {
        configured.transport.conservative_phase.reconcile_geometry = true;
      });

  auto result = applyPreparedConservativePhaseCandidate();
  ASSERT_TRUE(result.accept_step);
  EXPECT_TRUE(result.changed);
  ASSERT_EQ(result.maintenance_ledgers.size(), 1u);
  const auto& ledger = result.maintenance_ledgers.front();
  EXPECT_TRUE(ledger.transport_stage.success);
  EXPECT_DOUBLE_EQ(ledger.raw_post_transport_geometry_measure,
                   ledger.post_reinitialization_geometry_measure);
  EXPECT_GT(ledger.post_reinitialization_mismatch.maximum_nodal_residual,
            ledger.post_correction_mismatch.maximum_nodal_residual +
                svmp::FE::Real{1.0e-8});
  EXPECT_GT(ledger.reconciliation.iterations, 0);
  EXPECT_LE(ledger.post_correction_mismatch.maximum_nodal_residual,
            svmp::FE::Real{1.0e-10});
  ASSERT_NE(result.geometry_transaction, nullptr);
  ASSERT_NO_THROW(result.geometry_transaction->commit());
  result.geometry_transaction.reset();
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       ReinitializesBeforeLocalReconciliationAndRetainsEveryStage)
{
  // The frozen WP-6 matrix records this name.  Decision D47 retired the
  // projection reinitialization stage; the candidate still passes every
  // other stage, and the post-refresh measures precede the local
  // reconciliation.
  auto raw_candidate = initialized_solution_;
  const auto phi_offset = fieldOffset(phi_);
  for (std::size_t i = 0u; i < fieldCount(phi_); ++i) {
    raw_candidate[phi_offset + i] *= svmp::FE::Real{2.0};
  }
  raw_candidate[phi_offset] += svmp::FE::Real{0.01};
  scatterFeOrderedSolution(history().u(), raw_candidate);
  refreshCurrentCandidate(
      "application-driver-conservative-phase-every-stage-raw");

  testing::internal::CaptureStdout();
  auto result = applyPreparedConservativePhaseCandidate();
  const auto output = testing::internal::GetCapturedStdout();

  ASSERT_TRUE(result.accept_step);
  ASSERT_TRUE(result.changed);
  ASSERT_NE(result.geometry_transaction, nullptr);
  ASSERT_EQ(result.maintenance_ledgers.size(), requests_.size());
  const auto& ledger = result.maintenance_ledgers.front();
  EXPECT_TRUE(ledger.transport_stage.success);
  EXPECT_TRUE(ledger.transport_stage.correction.success);
  EXPECT_TRUE(
      ledger.transport_stage.correction.component_balance_satisfied);
  EXPECT_TRUE(ledger.transport_stage.correction
                  .component_measure_closure_satisfied);
  EXPECT_DOUBLE_EQ(
      ledger.transport_stage.correction.component_activity_tolerance,
      requests_.front().configuration->transport.conservative_phase.component_activity_tolerance);
  EXPECT_EQ(ledger.transport_stage.correction.nodes.size(),
            fieldCount(phase_));
  EXPECT_FALSE(ledger.transport_stage.correction.edges.empty());
  EXPECT_FALSE(ledger.transport_stage.correction.components.empty());
  EXPECT_DOUBLE_EQ(ledger.raw_post_transport_geometry_measure,
                   ledger.post_reinitialization_geometry_measure);
  EXPECT_NEAR(ledger.raw_post_transport_phase_measure,
              ledger.post_limit_phase_measure,
              svmp::FE::Real{1.0e-12});
  EXPECT_GT(
      ledger.post_reinitialization_mismatch.maximum_nodal_residual,
      ledger.post_correction_mismatch.maximum_nodal_residual +
          svmp::FE::Real{1.0e-8});
  EXPECT_LE(ledger.post_correction_mismatch.maximum_nodal_residual,
            svmp::FE::Real{1.0e-10});
  EXPECT_NE(output.find("raw_post_transport_phase_measure="),
            std::string::npos);
  EXPECT_NE(output.find("post_limit_phase_measure="),
            std::string::npos);
  EXPECT_NE(output.find("post_reinitialization_geometry_measure="),
            std::string::npos);
  EXPECT_NE(output.find("post_correction_geometry_measure="),
            std::string::npos);
  EXPECT_NE(output.find("transport_nodes="), std::string::npos);
  EXPECT_NE(output.find("transport_edges="), std::string::npos);
  EXPECT_NE(output.find("transport_components="), std::string::npos);
  EXPECT_NE(output.find("transport_component_activity_tolerance="),
            std::string::npos);
  EXPECT_NE(output.find("transport_subthreshold_component_present="),
            std::string::npos);
  EXPECT_NE(
      output.find(
          "transport_limited_component_transfer_closure_residual="),
      std::string::npos);
  EXPECT_NE(output.find("diagnostic=conservative_phase_component_ledger"),
            std::string::npos);

  const auto projection = projectCurrentConservativePhaseGeometry(
      *sim_.fe_system, requests_.front());
  ASSERT_TRUE(projection.success) << projection.diagnostic;
  auto& graph = requireCurrentConservativePhaseGraph(
      *sim_.fe_system, requests_.front());
  const auto accepted_phase = fieldSlice(
      gatherFeOrderedSolution(history().u()), phase_);
  ASSERT_EQ(projection.active_phase_mass.size(), graph.nodes);
  for (std::size_t node = 0u; node < graph.nodes; ++node) {
    EXPECT_NEAR(projection.active_phase_mass[node],
                graph.lumped_control_volume[node] * accepted_phase[node],
                svmp::FE::Real{1.0e-10});
  }

  ASSERT_NO_THROW(result.geometry_transaction->commit());
  result.geometry_transaction.reset();
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       WritesFluxArtifactOnlyAfterAnAcceptedCadenceStep)
{
  const auto unique = std::chrono::steady_clock::now()
                          .time_since_epoch()
                          .count();
  const auto output_directory =
      std::filesystem::temp_directory_path() /
      ("svmp-conservative-phase-workflow-artifact-" +
       std::to_string(unique));
  params_->general_simulation_parameters.save_results_in_folder.set(
      output_directory.string());
  requests_.front() = withMaintenanceConfiguration(
      requests_.front(), [&](auto& configured) {
        configured.transport.conservative_phase.write_flux_artifacts = true;
        configured.transport.conservative_phase.flux_artifact_cadence_steps = 2;
        configured.transport.conservative_phase.fixed_flux_regions =
            svmp::FE::level_set::parseLevelSetPhaseRegionBoxes(
            "test_film|wall_film|*|*|*|*|*|*",
            &application_test::conservativePhaseRegionKinds);
      });

  auto result = applyPreparedConservativePhaseCandidate();
  ASSERT_TRUE(result.accept_step);
  ASSERT_NE(result.geometry_transaction, nullptr);
  ASSERT_NO_THROW(result.geometry_transaction->commit());
  result.geometry_transaction.reset();

  ASSERT_NO_THROW(writeAcceptedConservativePhaseArtifacts(
      *params_,
      requests_,
      result,
      1u,
      svmp::FE::Real{0.05},
      svmp::FE::Real{0.05},
      history().u().valueRevision(),
      svmp::MeshComm::world()));
  EXPECT_FALSE(std::filesystem::exists(
      output_directory / "conservative_phase_flux"));

  requests_.front() = withMaintenanceConfiguration(
      requests_.front(), [&](auto& configured) {
        configured.transport.conservative_phase.flux_artifact_cadence_steps = 1;
      });
  ASSERT_NO_THROW(writeAcceptedConservativePhaseArtifacts(
      *params_,
      requests_,
      result,
      1u,
      svmp::FE::Real{0.05},
      svmp::FE::Real{0.05},
      history().u().valueRevision(),
      svmp::MeshComm::world()));
  const auto artifact_path =
      output_directory / "conservative_phase_flux" /
      "conservative_phase_flux_phase_step_00000001.json";
  ASSERT_TRUE(std::filesystem::is_regular_file(artifact_path));
  std::ifstream input(artifact_path);
  ASSERT_TRUE(input.is_open());
  const std::string contents{
      std::istreambuf_iterator<char>{input},
      std::istreambuf_iterator<char>{}};
  EXPECT_NE(contents.find(
                "\"maintenance_ordering\":\"conservative_phase_transport_then_raw_geometry_rebuild_then_local_geometry_reconciliation_then_validation_then_commit\""),
            std::string::npos);
  EXPECT_NE(contents.find("\"artifact_schema_version\":3"), std::string::npos);
  for (const auto* key : {"previous_liquid_measure", "total_limited_liquid_measure",
                          "minimum_low_order_liquid_indicator", "limited_liquid_indicator"}) {
    EXPECT_NE(contents.find(std::string("\"") + key + "\":"), std::string::npos) << key;
  }
  EXPECT_NE(contents.find("\"raw_post_transport_phase_measure\":"),
            std::string::npos);
  EXPECT_NE(contents.find("\"post_reinitialization_phase_measure\":"),
            std::string::npos);
  EXPECT_NE(contents.find("\"post_correction_phase_measure\":"),
            std::string::npos);
  EXPECT_NE(contents.find("\"tracked_regions\":1"),
            std::string::npos);
  EXPECT_NE(contents.find(
                "\"regions\":[{\"name\":\"test_film\",\"kind\":\"wall_film\""),
            std::string::npos);
  EXPECT_THROW(
      writeAcceptedConservativePhaseArtifacts(
          *params_,
          requests_,
          result,
          1u,
          svmp::FE::Real{0.05},
          svmp::FE::Real{0.05},
          history().u().valueRevision(),
          svmp::MeshComm::world()),
      std::runtime_error);

  const auto duplicate_request = requests_.front();
  ASSERT_TRUE(result.maintenance_ledgers.front()
                  .split_stage_provenance.has_value());
  auto& second_step_provenance =
      *result.maintenance_ledgers.front().split_stage_provenance;
  second_step_provenance.prospective_step = 2u;
  second_step_provenance.step_start_time = svmp::FE::Real{0.05};
  second_step_provenance.step_end_time = svmp::FE::Real{0.10};
  second_step_provenance.q_input_time = svmp::FE::Real{0.05};
  second_step_provenance.stage_state_time = svmp::FE::Real{0.10};
  second_step_provenance.time_step = svmp::FE::Real{0.05};
  const auto duplicate_ledger = result.maintenance_ledgers.front();
  requests_.push_back(duplicate_request);
  result.maintenance_ledgers.push_back(duplicate_ledger);
  const auto second_step_artifact_path =
      output_directory / "conservative_phase_flux" /
      "conservative_phase_flux_phase_step_00000002.json";
  EXPECT_THROW(
      writeAcceptedConservativePhaseArtifacts(
          *params_,
          requests_,
          result,
          2u,
          svmp::FE::Real{0.10},
          svmp::FE::Real{0.05},
          history().u().valueRevision(),
          svmp::MeshComm::world()),
      std::runtime_error);
  EXPECT_FALSE(std::filesystem::exists(second_step_artifact_path))
      << "A later artifact failure must remove every earlier file from the "
         "same accepted-step batch.";
  requests_.pop_back();
  result.maintenance_ledgers.pop_back();

  std::error_code cleanup_error;
  std::filesystem::remove_all(output_directory, cleanup_error);
  EXPECT_FALSE(cleanup_error);
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       PostAcceptanceMaintenanceDoesNotRepeatCandidateOwnedRepair)
{
  requests_.front() = withMaintenanceConfiguration(
      requests_.front(), [&](auto& configured) {
        configured.transport.sign_definite_patch_bounds.enabled = true;
      });
  const auto before = gatherFeOrderedSolution(history().u());

  EXPECT_FALSE(applyLevelSetMaintenance(sim_, history(), requests_));
  EXPECT_EQ(gatherFeOrderedSolution(history().u()), before);
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       LastAllowedGeometryIterationMayReachTheTarget)
{
  // A step that reaches the moment target on the last allowed iteration
  // was rejected; one more allowed iteration accepted the same state.
  auto& graph = requireCurrentConservativePhaseGraph(
      *sim_.fe_system, requests_.front());
  auto raw_candidate = initialized_solution_;
  raw_candidate[fieldOffset(phi_)] += svmp::FE::Real{0.01};
  scatterFeOrderedSolution(history().u(), raw_candidate);
  refreshCurrentCandidate("application-driver-conservative-phase-last-iteration");
  const auto candidate = gatherFeOrderedSolution(history().u());
  const auto previous_phase = fieldSlice(
      gatherFeOrderedSolution(history().uPrev()), phase_);
  std::vector<svmp::FE::Real> target_mass(graph.nodes, svmp::FE::Real{0.0});
  for (std::size_t node = 0u; node < graph.nodes; ++node) {
    target_mass[node] = graph.lumped_control_volume[node] * previous_phase[node];
  }
  const auto reconcile = [&](int iterations, std::vector<svmp::FE::Real>& trial) {
    auto request = withMaintenanceConfiguration(requests_.front(), [&](auto& configured) {
      configured.transport.conservative_phase.geometry_correction_max_iterations = iterations;
      configured.transport.conservative_phase.geometry_measure_tolerance = 1.0e-6;
    });
    trial = candidate;
    LevelSetMaintenanceGeometryTransaction transaction(
        sim_, lifecycle_, refresh_cache_, active_requests_);
    const auto result = reconcileConservativePhaseGeometry(
        sim_, request, *params_, target_mass, trial, transaction);
    transaction.rollback();
    return result;
  };
  std::vector<svmp::FE::Real> two_step;
  const auto two = reconcile(2, two_step);
  ASSERT_TRUE(two.success) << two.diagnostic;
  ASSERT_EQ(two.iterations, 1);
  std::vector<svmp::FE::Real> one_step;
  const auto one = reconcile(1, one_step);
  EXPECT_TRUE(one.success) << one.diagnostic;
  EXPECT_TRUE(one.target_reached);
  EXPECT_EQ(one_step, two_step);
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       ContactParentProtectionRejectsAnIncompatibleGeometryTarget)
{
  auto& graph = requireCurrentConservativePhaseGraph(
      *sim_.fe_system, requests_.front());
  const auto& mesh_access = sim_.fe_system->meshAccess();
  const auto parent_global_id = mesh_access.globalEntityIdsAvailable()
      ? mesh_access.getCellGlobalId(0)
      : svmp::FE::GlobalIndex{0};
  const std::array<
      svmp::FE::level_set::LevelSetContactCellConstraint, 1>
      constraints{{
          svmp::FE::level_set::LevelSetContactCellConstraint{
              .interface_marker = 911,
              .boundary_marker = 41,
              .parent_cell_global_id = parent_global_id,
              .geometry_revision = 1u,
          },
      }};
  const auto protected_nodes = conservativePhaseContactProtectedNodes(
      *sim_.fe_system,
      requests_.front(),
      graph,
      constraints);
  ASSERT_EQ(protected_nodes.size(), graph.nodes);
  EXPECT_EQ(std::count(protected_nodes.begin(), protected_nodes.end(), 1u),
            static_cast<std::ptrdiff_t>(graph.nodes));

  auto raw_candidate = initialized_solution_;
  raw_candidate[fieldOffset(phi_)] += svmp::FE::Real{0.01};
  scatterFeOrderedSolution(history().u(), raw_candidate);
  refreshCurrentCandidate(
      "application-driver-conservative-phase-contact-protection-raw");
  auto candidate = gatherFeOrderedSolution(history().u());
  const auto candidate_before = candidate;
  const auto previous_phase = fieldSlice(
      gatherFeOrderedSolution(history().uPrev()), phase_);
  std::vector<svmp::FE::Real> target_mass(
      graph.nodes, svmp::FE::Real{0.0});
  for (std::size_t node = 0u; node < graph.nodes; ++node) {
    target_mass[node] =
        graph.lumped_control_volume[node] * previous_phase[node];
  }

  LevelSetMaintenanceGeometryTransaction transaction(
      sim_, lifecycle_, refresh_cache_, active_requests_);
  const auto reconciliation = reconcileConservativePhaseGeometry(
      sim_,
      requests_.front(),
      *params_,
      target_mass,
      candidate,
      transaction,
      protected_nodes);
  EXPECT_FALSE(reconciliation.success);
  EXPECT_FALSE(reconciliation.target_reached);
  EXPECT_EQ(reconciliation.contact_protected_nodes, graph.nodes);
  EXPECT_GT(reconciliation.maximum_removed_contact_increment,
            svmp::FE::Real{0.0});
  EXPECT_NE(reconciliation.diagnostic.find(
                "without changing accepted wall-contact parent cells"),
            std::string::npos);
  EXPECT_EQ(candidate, candidate_before);
  ASSERT_NO_THROW(transaction.rollback());
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       LaterRejectionRestoresTheRawCandidateAndEveryGeometryRevision)
{
  const auto &capture_gate = lifecycle_capture_gate_;
  lifecycle_capture::ScalarP1VertexMap canonical_map;
  if (capture_gate.enabled) {
    const std::array<std::string_view, 2> expected_fields{"phi", "phase"};
    canonical_map = lifecycle_capture::captureScalarP1VertexMap(
        *sim_.fe_system, *mesh_, expected_fields);
    ASSERT_EQ(canonical_map.rows.size(), 6u);
  }
  auto raw_candidate = initialized_solution_;
  raw_candidate[fieldOffset(phi_)] += svmp::FE::Real{0.01};
  const auto phase_offset = fieldOffset(phase_);
  for (std::size_t i = 0u; i < fieldCount(phase_); ++i) {
    raw_candidate[phase_offset + i] = svmp::FE::Real{0.8};
  }
  scatterFeOrderedSolution(history().u(), raw_candidate);
  refreshCurrentCandidate(
      "application-driver-conservative-phase-rollback-raw");
  if (capture_gate.enabled) {
    lifecycle_capture::validateCompleteOwnedVector(
        history().u(), canonical_map, raw_candidate);
  }
  const auto* raw_context = sim_.fe_system->cutIntegrationContext();
  ASSERT_NE(raw_context, nullptr);
  const auto raw_context_content_revision =
      capture_gate.enabled ? raw_context->contentRevision() : 0u;
  const auto raw_solution_value_revision =
      capture_gate.enabled ? history().u().valueRevision() : 0u;
  const auto lifecycle_revision = lifecycle_.valueRevision();
  const auto constraint_revision =
      sim_.fe_system->constraintLayoutRevision();
  const auto sparsity_revision = sim_.fe_system->sparsityPatternRevision();
  const auto cache_before = refresh_cache_;
  const auto capture_mesh_state = [&]() {
    std::array<std::uint64_t, 8> values{};
    if (capture_gate.enabled) {
      const auto &mesh_access = sim_.fe_system->meshAccess();
      values = {mesh_access.geometryRevision(), mesh_access.topologyRevision(),
                mesh_access.ownershipRevision(), mesh_access.numberingRevision(),
                mesh_access.fieldLayoutRevision(), mesh_access.labelRevision(),
                mesh_access.activeConfigurationEpoch(),
                mesh_access.coordinateConfigurationKey()};
    }
    return values;
  };
  const auto raw_mesh_state = capture_mesh_state();
  const auto request_before_candidate =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests_,
          LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint,
          history().stepIndex() + 1);
  recordMaintenanceSchedule(
      "r1_later_rejection_request_before", request_before_candidate);

  auto prepared = prepareConservativePhaseCandidateStage();
  auto result = applyPreparedConservativePhaseCandidate(prepared);
  const auto request_during_candidate =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests_,
          LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint,
          history().stepIndex() + 1);
  recordMaintenanceSchedule(
      "r1_later_rejection_request_trial", request_during_candidate);
  EXPECT_TRUE(result.accept_step);
  EXPECT_TRUE(result.changed);
  if (capture_gate.enabled) {
    EXPECT_EQ(result.original_solution, raw_candidate);
  }
  ASSERT_NE(result.geometry_transaction, nullptr);
  ASSERT_EQ(result.maintenance_ledgers.size(), requests_.size());
  EXPECT_TRUE(sim_.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_TRUE(lifecycle_.transactionActive());
  EXPECT_NE(sim_.fe_system->cutIntegrationContext(), raw_context);
  const bool staged_accept_step = capture_gate.enabled && result.accept_step;
  const bool staged_changed = capture_gate.enabled && result.changed;
  const bool staged_geometry_transaction_present =
      capture_gate.enabled && result.geometry_transaction != nullptr;
  const bool staged_context_differs_from_raw =
      capture_gate.enabled && sim_.fe_system->cutIntegrationContext() != raw_context;
  const auto staged_context_content_revision =
      capture_gate.enabled ? sim_.fe_system->cutIntegrationContext()->contentRevision() : 0u;
  const auto staged_mesh_state = capture_mesh_state();
  const auto staged_lifecycle_revision =
      capture_gate.enabled ? lifecycle_.valueRevision() : 0u;
  const auto staged_constraint_revision =
      capture_gate.enabled ? sim_.fe_system->constraintLayoutRevision() : 0u;
  const auto staged_sparsity_revision =
      capture_gate.enabled ? sim_.fe_system->sparsityPatternRevision() : 0u;
  const auto staged_refresh_signature = capture_gate.enabled
      ? refresh_cache_.last_signature : decltype(refresh_cache_.last_signature){};
  const auto staged_vector_signature = capture_gate.enabled
      ? refresh_cache_.last_vector_signature : decltype(refresh_cache_.last_vector_signature){};

  const auto staged_solution = gatherFeOrderedSolution(history().u());
  const auto staged_solution_value_revision =
      capture_gate.enabled ? history().u().valueRevision() : 0u;
  const auto staged_phi = fieldSlice(staged_solution, phi_);
  const auto raw_phi = fieldSlice(raw_candidate, phi_);
  ASSERT_EQ(staged_phi.size(), raw_phi.size());
  std::vector<svmp::FE::Real> coefficient_updates(staged_phi.size());
  for (std::size_t node = 0u; node < staged_phi.size(); ++node) {
    coefficient_updates[node] = staged_phi[node] - raw_phi[node];
  }
  const auto [minimum_update, maximum_update] = std::minmax_element(
      coefficient_updates.begin(), coefficient_updates.end());
  ASSERT_NE(minimum_update, coefficient_updates.end());
  ASSERT_NE(maximum_update, coefficient_updates.end());
  EXPECT_GT(*maximum_update - *minimum_update,
            svmp::FE::Real{1.0e-5});

  const auto staged_projection = projectCurrentConservativePhaseGeometry(
      *sim_.fe_system, requests_.front());
  ASSERT_TRUE(staged_projection.success) << staged_projection.diagnostic;
  auto& graph = requireCurrentConservativePhaseGraph(
      *sim_.fe_system, requests_.front());
  const auto staged_phase = fieldSlice(staged_solution, phase_);
  ASSERT_EQ(staged_projection.active_phase_mass.size(), graph.nodes);
  ASSERT_EQ(staged_phase.size(), graph.nodes);
  for (std::size_t node = 0u; node < graph.nodes; ++node) {
    EXPECT_NEAR(staged_projection.active_phase_mass[node],
                graph.lumped_control_volume[node] * staged_phase[node],
                svmp::FE::Real{1.0e-10});
  }
  svmp::FE::level_set::LevelSetP1PhaseGraphIdentity graph_identity{};
  std::vector<svmp::FE::Real> staged_lumped_control_volume;
  std::vector<lifecycle_capture::CanonicalRow> graph_node_rows;
  std::exception_ptr capture_failure;
  if (capture_gate.enabled) {
    try {
      lifecycle_capture::validateCompleteOwnedVector(
          history().u(), canonical_map, staged_solution);
      graph_identity = svmp::FE::level_set::levelSetP1PhaseGraphIdentity(graph);
      staged_lumped_control_volume = graph.lumped_control_volume;
      const auto &handler = sim_.fe_system->fieldDofHandler(phase_);
      const auto *entities = handler.getEntityDofMap();
      const auto &vertices = mesh_->local_mesh().vertex_gids();
      if (!graph.success || graph.nodes != 3u || handler.getNumDofs() != 3 ||
          graph.dof_layout_revision != handler.dofLayoutRevision() ||
          vertices.size() != 3u || entities == nullptr || !entities->isFinalized()) {
        throw std::runtime_error("phase graph requires three finalized vertex DOFs");
      }
      // The graph builder and projection index the phase field-local DOFs.
      // Resolve every vertex through that field's actual entity map.
      std::set<std::uint64_t> seen_nodes;
      for (std::size_t vertex = 0u; vertex < vertices.size(); ++vertex) {
        const auto dofs = entities->getVertexDofs(
            static_cast<svmp::FE::GlobalIndex>(vertex));
        if (dofs.size() != 1u || dofs.front() < 0 ||
            static_cast<std::size_t>(dofs.front()) >= graph.nodes ||
            !seen_nodes.insert(static_cast<std::uint64_t>(dofs.front())).second) {
          throw std::runtime_error("phase graph vertex-to-node map is not bijective");
        }
        const auto node = static_cast<std::uint64_t>(dofs.front());
        const auto row = std::find_if(canonical_map.rows.begin(), canonical_map.rows.end(),
            [&](const auto &entry) {
              return entry.field_name == "phase" && entry.field_local_row == node &&
                     entry.entity_gid == static_cast<std::uint64_t>(vertices[vertex]) &&
                     entry.public_fe_row == static_cast<std::uint64_t>(
                         sim_.fe_system->fieldDofOffset(phase_) + dofs.front());
            });
        if (row == canonical_map.rows.end()) {
          throw std::runtime_error("phase graph node has no matching canonical vertex row");
        }
        graph_node_rows.push_back(*row);
      }
      std::sort(graph_node_rows.begin(), graph_node_rows.end(),
          [](const auto &left, const auto &right) {
            return left.field_local_row < right.field_local_row;
          });
    } catch (...) {
      capture_failure = std::current_exception();
    }
  }

  ASSERT_NO_THROW(rollbackConservativePhaseCandidate(history(), result));
  const auto request_after_rollback =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests_,
          LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint,
          history().stepIndex() + 1);
  EXPECT_EQ(request_after_rollback.words, request_before_candidate.words);
  recordMaintenanceSchedule(
      "r1_later_rejection_request_restored", request_after_rollback);
  EXPECT_EQ(gatherFeOrderedSolution(history().u()), raw_candidate);
  EXPECT_EQ(sim_.fe_system->cutIntegrationContext(), raw_context);
  EXPECT_EQ(lifecycle_.valueRevision(), lifecycle_revision);
  EXPECT_EQ(sim_.fe_system->constraintLayoutRevision(),
            constraint_revision);
  EXPECT_EQ(sim_.fe_system->sparsityPatternRevision(),
            sparsity_revision);
  EXPECT_FALSE(sim_.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle_.transactionActive());
  ASSERT_EQ(refresh_cache_.last_signature.has_value(),
            cache_before.last_signature.has_value());
  if (refresh_cache_.last_signature.has_value()) {
    EXPECT_TRUE(*refresh_cache_.last_signature ==
                *cache_before.last_signature);
  }
  ASSERT_EQ(refresh_cache_.last_vector_signature.has_value(),
            cache_before.last_vector_signature.has_value());
  if (refresh_cache_.last_vector_signature.has_value()) {
    EXPECT_TRUE(*refresh_cache_.last_vector_signature ==
                *cache_before.last_vector_signature);
  }
  if (capture_gate.enabled) {
    if (capture_failure) {
      std::rethrow_exception(capture_failure);
    }
    const auto restored_solution = gatherFeOrderedSolution(history().u());
    const auto restored_solution_value_revision = history().u().valueRevision();
    lifecycle_capture::validateCompleteOwnedVector(
        history().u(), canonical_map, restored_solution);
    const auto prepared_stage =
        lifecycle_capture::conservativeCandidateStageJson(prepared.snapshot);
    std::vector<std::string> maintenance_ledgers;
    for (const auto &ledger : result.maintenance_ledgers) {
      maintenance_ledgers.push_back(
          lifecycle_capture::conservativeMaintenanceLedgerJson(ledger));
    }
    std::vector<std::string> graph_node_map;
    for (const auto &row : graph_node_rows) {
      graph_node_map.push_back(lifecycle_capture::jsonObject({
          {"graph_node", lifecycle_capture::jsonInteger(row.field_local_row)},
          {"field_local_row", lifecycle_capture::jsonInteger(row.field_local_row)},
          {"public_fe_row", lifecycle_capture::jsonInteger(row.public_fe_row)},
          {"field_name", lifecycle_capture::jsonString(row.field_name)},
          {"component", "0"},
          {"entity_kind", lifecycle_capture::jsonString("vertex")},
          {"entity_gid", lifecycle_capture::jsonInteger(row.entity_gid)},
          {"basis_ordinal", "0"},
      }));
    }
    const auto mesh_state_json = [](const std::array<std::uint64_t, 8> &values) {
      const std::array<const char *, 8> names{
          "geometry_revision", "topology_revision", "ownership_revision",
          "numbering_revision", "field_layout_revision", "label_revision",
          "active_configuration_epoch", "coordinate_configuration_key"};
      lifecycle_capture::JsonFields fields;
      for (std::size_t index = 0u; index < names.size(); ++index) {
        fields.emplace_back(names[index], lifecycle_capture::jsonInteger(values[index]));
      }
      return lifecycle_capture::jsonObject(fields);
    };
    const bool restored_context_matches_raw =
        sim_.fe_system->cutIntegrationContext() == raw_context;
    const auto restored_context_content_revision =
        sim_.fe_system->cutIntegrationContext()->contentRevision();
    const auto restored_mesh_state = capture_mesh_state();
    lifecycle_capture::publish(
        capture_gate,
        "ApplicationLifecycleSerial/conservative_phase_later_rejection_rollback.json",
        "ApplicationDriverConservativePhaseCandidatesTest",
        "LaterRejectionRestoresTheRawCandidateAndEveryGeometryRevision",
        "one-rank scalar P1 conservative-phase candidate staging and rejection rollback fixture",
        lifecycle_capture::jsonObject({
            {"map", lifecycle_capture::scalarP1VertexMapJson(canonical_map)},
            {"phi_field_submap", lifecycle_capture::fieldSubmapJson(canonical_map, "phi")},
            {"phase_field_submap", lifecycle_capture::fieldSubmapJson(canonical_map, "phase")},
            {"time", lifecycle_capture::jsonObject({
                {"accepted_step", lifecycle_capture::jsonInteger(history().stepIndex())},
                {"candidate_step", lifecycle_capture::jsonInteger(history().stepIndex() + 1)},
                {"attempt", lifecycle_capture::jsonInteger(prepared.expected_attempt)},
                {"time", lifecycle_capture::jsonReal(history().time())},
                {"dt", lifecycle_capture::jsonReal(history().dt())},
                {"dt_prev", lifecycle_capture::jsonReal(history().dtPrev())},
            })},
            {"request_policy", lifecycle_capture::jsonObject({
                {"level_set_field_name", lifecycle_capture::jsonString(requests_.front().configuration->transport.level_set.field_name)},
                {"phase_field_name", lifecycle_capture::jsonString(requests_.front().configuration->transport.conservative_phase.phase_indicator.field_name)},
                {"reconcile_geometry", lifecycle_capture::jsonBool(requests_.front().configuration->transport.conservative_phase.reconcile_geometry)},
            })},
            {"candidate_stage", prepared_stage},
            {"candidate_result", lifecycle_capture::jsonObject({
                {"accept_step", lifecycle_capture::jsonBool(staged_accept_step)},
                {"changed", lifecycle_capture::jsonBool(staged_changed)},
                {"geometry_transaction_present", lifecycle_capture::jsonBool(staged_geometry_transaction_present)},
                {"maintenance_ledger_count", lifecycle_capture::jsonInteger(maintenance_ledgers.size())},
            })},
            {"snapshots", lifecycle_capture::jsonArray({
                lifecycle_capture::vectorSnapshotJson(
                    "accepted_initialized", "base", initialized_solution_),
                lifecycle_capture::vectorSnapshotJson(
                    "before_maintenance", "candidate_raw", raw_candidate,
                    raw_solution_value_revision),
                lifecycle_capture::vectorSnapshotJson(
                    "transaction_checkpoint", "candidate_raw",
                    result.original_solution),
                lifecycle_capture::vectorSnapshotJson(
                    "transaction_active", "candidate_staged",
                    staged_solution, staged_solution_value_revision),
                lifecycle_capture::vectorSnapshotJson(
                    "post_rollback", "candidate_restored_raw",
                    restored_solution, restored_solution_value_revision),
            })},
            {"field_local_arrays", lifecycle_capture::jsonObject({
                {"raw_phi", lifecycle_capture::jsonRealArray(std::span<const svmp::FE::Real>(raw_phi))},
                {"staged_phi", lifecycle_capture::jsonRealArray(std::span<const svmp::FE::Real>(staged_phi))},
                {"phi_coefficient_updates", lifecycle_capture::jsonRealArray(std::span<const svmp::FE::Real>(coefficient_updates))},
                {"staged_phase", lifecycle_capture::jsonRealArray(std::span<const svmp::FE::Real>(staged_phase))},
            })},
            {"phase_graph_algebra", lifecycle_capture::jsonObject({
                {"semantic_role", lifecycle_capture::jsonString("computed_staged_phase_graph_arrays_from_physical_fixture")},
                {"ordering", lifecycle_capture::jsonString("graph_node_equals_phase_field_local_row")},
                {"graph_node_map", lifecycle_capture::jsonArray(graph_node_map)},
                {"identity", lifecycle_capture::phaseGraphIdentityJson(graph_identity)},
                {"active_phase_mass", lifecycle_capture::jsonRealArray(std::span<const svmp::FE::Real>(staged_projection.active_phase_mass))},
                {"lumped_control_volume", lifecycle_capture::jsonRealArray(std::span<const svmp::FE::Real>(staged_lumped_control_volume))},
                {"comparison_tolerance", lifecycle_capture::jsonReal(1.0e-10)},
            })},
            {"maintenance_ledgers", lifecycle_capture::jsonArray(maintenance_ledgers)},
            {"lifecycle", lifecycle_capture::jsonObject({
                {"raw", lifecycle_capture::jsonObject({
                    {"cut_context_present", "true"},
                    {"cut_context_content_revision", lifecycle_capture::jsonInteger(raw_context_content_revision)},
                    {"context_transaction_active", "false"},
                    {"lifecycle_transaction_active", "false"},
                    {"lifecycle_value_revision", lifecycle_capture::jsonInteger(lifecycle_revision)},
                    {"constraint_layout_revision", lifecycle_capture::jsonInteger(constraint_revision)},
                    {"sparsity_pattern_revision", lifecycle_capture::jsonInteger(sparsity_revision)},
                    {"mesh", mesh_state_json(raw_mesh_state)},
                    {"refresh_signature", lifecycle_capture::refreshSignatureJson(cache_before.last_signature)},
                    {"vector_signature", lifecycle_capture::refreshSignatureJson(cache_before.last_vector_signature)},
                })},
                {"staged", lifecycle_capture::jsonObject({
                    {"cut_context_present", "true"},
                    {"context_differs_from_raw", lifecycle_capture::jsonBool(staged_context_differs_from_raw)},
                    {"cut_context_content_revision", lifecycle_capture::jsonInteger(staged_context_content_revision)},
                    {"context_transaction_active", "true"},
                    {"lifecycle_transaction_active", "true"},
                    {"lifecycle_value_revision", lifecycle_capture::jsonInteger(staged_lifecycle_revision)},
                    {"constraint_layout_revision", lifecycle_capture::jsonInteger(staged_constraint_revision)},
                    {"sparsity_pattern_revision", lifecycle_capture::jsonInteger(staged_sparsity_revision)},
                    {"mesh", mesh_state_json(staged_mesh_state)},
                    {"refresh_signature", lifecycle_capture::refreshSignatureJson(staged_refresh_signature)},
                    {"vector_signature", lifecycle_capture::refreshSignatureJson(staged_vector_signature)},
                })},
                {"restored", lifecycle_capture::jsonObject({
                    {"cut_context_present", "true"},
                    {"context_matches_raw", lifecycle_capture::jsonBool(restored_context_matches_raw)},
                    {"cut_context_content_revision", lifecycle_capture::jsonInteger(restored_context_content_revision)},
                    {"context_transaction_active", lifecycle_capture::jsonBool(sim_.fe_system->cutIntegrationContextTransactionActive())},
                    {"lifecycle_transaction_active", lifecycle_capture::jsonBool(lifecycle_.transactionActive())},
                    {"lifecycle_value_revision", lifecycle_capture::jsonInteger(lifecycle_.valueRevision())},
                    {"constraint_layout_revision", lifecycle_capture::jsonInteger(sim_.fe_system->constraintLayoutRevision())},
                    {"sparsity_pattern_revision", lifecycle_capture::jsonInteger(sim_.fe_system->sparsityPatternRevision())},
                    {"mesh", mesh_state_json(restored_mesh_state)},
                    {"refresh_signature", lifecycle_capture::refreshSignatureJson(refresh_cache_.last_signature)},
                    {"vector_signature", lifecycle_capture::refreshSignatureJson(refresh_cache_.last_vector_signature)},
                })},
            })},
            {"comparison_contract", lifecycle_capture::jsonObject({
                {"full_vector_rollback", lifecycle_capture::jsonString("exact")},
                {"raw_checkpoint_identity", lifecycle_capture::jsonString("exact")},
                {"geometry_revision_restoration", lifecycle_capture::jsonString("exact")},
                {"phase_mass_absolute_tolerance", lifecycle_capture::jsonReal(1.0e-10)},
                {"nonuniform_phi_update_spread_threshold", lifecycle_capture::jsonReal(1.0e-5)},
            })},
            {"unavailable_or_outside_scope", lifecycle_capture::jsonObject({
                {"u_prev", lifecycle_capture::jsonString("candidate-stage behavior unobserved")},
                {"u_prev2", lifecycle_capture::jsonString("candidate-stage behavior unobserved")},
                {"u_dot", lifecycle_capture::jsonString("candidate-stage behavior unobserved")},
                {"u_ddot", lifecycle_capture::jsonString("candidate-stage behavior unobserved")},
                {"implementation_local_candidates", lifecycle_capture::jsonString("not exposed by returned result")},
            })},
        }));
  }
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       CourantRejectionLeavesTheRawCandidateAndGeometryUntouched)
{
  history().setDt(1.0);
  auto raw_candidate = initialized_solution_;
  const auto phase_offset = fieldOffset(phase_);
  for (std::size_t i = 0u; i < fieldCount(phase_); ++i) {
    raw_candidate[phase_offset + i] = svmp::FE::Real{0.7};
  }
  scatterFeOrderedSolution(history().u(), raw_candidate);
  refreshCurrentCandidate(
      "application-driver-conservative-phase-courant-raw");
  const auto* raw_context = sim_.fe_system->cutIntegrationContext();
  requests_.front() = withMaintenanceConfiguration(
      requests_.front(), [&](auto& configured) {
        configured.transport.advection.constant_value = {
            svmp::FE::Real{10.0}, svmp::FE::Real{0.0}, svmp::FE::Real{0.0}};
        configured.transport.conservative_phase
            .impermeable_normal_velocity_tolerance = svmp::FE::Real{2.0};
      });

  const auto result = applyPreparedConservativePhaseCandidate();
  EXPECT_FALSE(result.accept_step);
  EXPECT_FALSE(result.changed);
  EXPECT_EQ(result.geometry_transaction, nullptr);
  EXPECT_EQ(gatherFeOrderedSolution(history().u()), raw_candidate);
  EXPECT_EQ(sim_.fe_system->cutIntegrationContext(), raw_context);
  EXPECT_FALSE(sim_.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle_.transactionActive());
}

TEST_F(ApplicationDriverConservativePhaseCandidatesTest,
       GeometryDisplacementRejectionLeavesTheRawCandidateAndGeometryUntouched)
{
  auto raw_candidate = initialized_solution_;
  raw_candidate[fieldOffset(phi_)] += svmp::FE::Real{0.5};
  scatterFeOrderedSolution(history().u(), raw_candidate);
  refreshCurrentCandidate(
      "application-driver-conservative-phase-displacement-raw");
  const auto* raw_context = sim_.fe_system->cutIntegrationContext();
  ASSERT_NE(raw_context, nullptr);
  const auto lifecycle_revision = lifecycle_.valueRevision();

  const auto result = applyPreparedConservativePhaseCandidate();
  EXPECT_FALSE(result.accept_step);
  EXPECT_FALSE(result.changed);
  EXPECT_EQ(result.geometry_transaction, nullptr);
  EXPECT_EQ(gatherFeOrderedSolution(history().u()), raw_candidate);
  EXPECT_EQ(sim_.fe_system->cutIntegrationContext(), raw_context);
  EXPECT_EQ(lifecycle_.valueRevision(), lifecycle_revision);
  EXPECT_FALSE(sim_.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle_.transactionActive());
}

TEST(ApplicationDriverLevelSetVolumeCorrection,
     FirstKinematicBaselineCarriesTheExtendedInitialVelocity)
{
  // A unit-height interface x = 1.5 translating at 1 m/s, dt = 0.1.  Before
  // the first step the velocity extension still holds its initial value.  A
  // baseline captured then integrates the first step's flux with a zero
  // previous velocity and targets dt/2 = 0.05 instead of dt = 0.1.
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int kInterfaceMarker = 811;
  constexpr svmp::FE::Real dt = 0.1;
  auto mesh = makeWorkflowThreeQuadStripTriangleMesh();
  (void)svmp::MeshFields::attach_field(
      mesh->local_mesh(), svmp::EntityKind::Vertex, "phi",
      svmp::FieldScalarType::Float64, 1);
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Triangle3, /*order=*/1);
  auto vector_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi", .space = scalar_space, .components = 1});
  const auto source_velocity = system->addField(svmp::FE::systems::FieldSpec{
      .name = "Velocity", .space = vector_space, .components = 2});
  const auto target_velocity = system->addField(svmp::FE::systems::FieldSpec{
      .name = "LevelSetAdvectionVelocity",
      .space = vector_space,
      .components = 2,
      .source_kind = svmp::FE::systems::FieldSourceKind::PrescribedData});
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> phi_values(mesh->n_vertices());
  std::vector<svmp::FE::Real> transported_values(mesh->n_vertices());
  std::vector<svmp::FE::Real> velocity_values(2u * mesh->n_vertices(), 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    const auto x = workflowVertexPoint(*mesh, vertex)[0];
    phi_values[vertex] = x - 1.5;
    transported_values[vertex] = x - 1.5 - dt;
    velocity_values[2u * vertex] = 1.0;
  }
  const auto phi_coefficients = projectWorkflowVertexValues(
      *system, phi, phi_values, 1u, "first baseline phi");
  const auto transported = projectWorkflowVertexValues(
      *system, phi, transported_values, 1u, "first baseline transported phi");
  const auto velocity_coefficients = projectWorkflowVertexValues(
      *system, source_velocity, velocity_values, 2u, "first baseline velocity");
  std::vector<svmp::FE::Real> solution(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(*system, phi, phi_coefficients, solution);
  writeWorkflowFieldSlice(*system, source_velocity, velocity_coefficients, solution);
  // The extension field starts at rest.
  const std::vector<svmp::FE::Real> at_rest(
      static_cast<std::size_t>(system->fieldDofHandler(target_velocity).getNumDofs()), 0.0);
  system->setPrescribedFieldCoefficients(target_velocity, at_rest);

  std::unique_ptr<svmp::FE::backends::BackendFactory> factory;
  try {
    factory = svmp::FE::backends::BackendFactory::create(
        svmp::FE::backends::BackendKind::FSILS);
  } catch (const std::exception&) {
    GTEST_SKIP() << "Requires an available FE vector backend.";
  }
  auto history = svmp::FE::timestepping::TimeHistory::allocate(
      *factory, system->dofHandler().getNumDofs(), /*history_depth=*/2);
  scatterFeOrderedSolution(history.u(), solution);
  scatterFeOrderedSolution(history.uPrev(), solution);
  scatterFeOrderedSolution(history.uPrev2(), solution);
  history.setStepIndex(0);
  history.setDt(dt);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>first_baseline_interface</Generated_interface_domain_id>
      <Interface_marker>811</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  ASSERT_TRUE(refreshActiveCutIntegrationContextFromSolution(
                  sim, *params,
                  std::span<const svmp::FE::Real>(solution.data(), solution.size()),
                  lifecycle, "first-kinematic-baseline-test")
                  .refreshed);

  LevelSetAdvectionVelocityRequest extension{};
  extension.level_set_field_name = "phi";
  extension.source_velocity_field_name = "Velocity";
  extension.target_velocity_field_name = "LevelSetAdvectionVelocity";
  extension.extension_method = "pde_harmonic";
  extension.enforce_wall_impermeability = false;
  extension.active_side = application::core::LevelSetActiveSide::Negative;
  extension.isovalue = 0.0;
  extension.requested_interface_marker = kInterfaceMarker;
  extension.active_cut_request_index = 0u;

  application::core::ResolvedLevelSetMaintenanceCompatibilityConfiguration configuration;
  configuration.transport.level_set.field_name = "phi";
  configuration.transport.advection.field_name = "LevelSetAdvectionVelocity";
  configuration.transport.kinematic_reconciliation.enabled = true;
  const std::vector<LevelSetMaintenanceRequest> requests{
      freezeMaintenanceConfiguration(std::move(configuration))};

  const auto target = [&](const LevelSetKinematicBaseline& baseline) {
    const auto& w_dofs = sim.fe_system->fieldDofHandler(target_velocity);
    std::vector<svmp::FE::Real> reconciled;
    const auto result = svmp::FE::level_set::reconcileLevelSetWithKinematicFlux(
        sim.fe_system->meshAccess(), sim.fe_system->fieldDofHandler(phi), w_dofs,
        0.0, 1.0e-12, dt, baseline.level_set, transported, baseline.advection,
        std::vector<svmp::FE::Real>(velocity_coefficients.begin(), velocity_coefficients.end()),
        reconciled, sim.fe_system->fieldRecord(target_velocity).space.get());
    EXPECT_TRUE(result.success) << result.diagnostic;
    return result.kinematic_volume_change;
  };
  // Captured before the extension is refreshed (the former first baseline).
  const auto stale = captureLevelSetKinematicBaselines(sim, history, requests);
  ASSERT_EQ(stale.size(), 1u);
  EXPECT_NEAR(target(stale.front()), 0.5 * dt, 1.0e-12);

  const auto baselines = initialLevelSetKinematicBaselines(
      sim, history, requests, {extension});
  ASSERT_EQ(baselines.size(), 1u);
  ASSERT_EQ(baselines.front().advection.size(), velocity_coefficients.size());
  for (std::size_t i = 0; i < velocity_coefficients.size(); ++i) {
    EXPECT_NEAR(baselines.front().advection[i], velocity_coefficients[i], 1.0e-12) << "dof " << i;
  }
  EXPECT_NEAR(target(baselines.front()), dt, 1.0e-12);
#endif
}

TEST(ApplicationDriverLevelSetVolumeCorrection,
     CandidateGeometryFailureRestoresCompleteMaintenanceTransaction)
{
  // The frozen WP-8 matrix records this name.  Decision D47 retired the
  // global volume correction that the test first used as its maintenance
  // operation; the kinematic reconciliation now produces the candidate.  A
  // transported level set is shifted with zero transport velocity, so the
  // reconciliation restores the previous accepted level set exactly.
#if !(defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH)
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
#else
  constexpr int interface_marker = 809;
  auto mesh = makeWorkflowTriangleMesh();
  (void)svmp::MeshFields::attach_field(
      mesh->local_mesh(),
      svmp::EntityKind::Vertex,
      "phi",
      svmp::FieldScalarType::Float64,
      1);
  auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
      svmp::FE::ElementType::Triangle3,
      /*order=*/1);
  auto system = std::make_unique<svmp::FE::systems::FESystem>(mesh);
  const auto phi = system->addField(svmp::FE::systems::FieldSpec{
      .name = "phi",
      .space = scalar_space,
      .components = 1,
  });
  auto velocity_space =
      std::make_shared<svmp::FE::spaces::ProductSpace>(scalar_space, 2);
  (void)system->addField(svmp::FE::systems::FieldSpec{
      .name = "Velocity",
      .space = velocity_space,
      .components = 2,
  });
  ASSERT_NO_THROW(system->setup({}));

  std::vector<svmp::FE::Real> phi_vertex_values(mesh->n_vertices(), 0.0);
  std::vector<svmp::FE::Real> transported_vertex_values(
      mesh->n_vertices(), 0.0);
  for (std::size_t vertex = 0; vertex < mesh->n_vertices(); ++vertex) {
    phi_vertex_values[vertex] =
        workflowVertexPoint(*mesh, vertex)[0] - svmp::FE::Real{0.5};
    transported_vertex_values[vertex] =
        workflowVertexPoint(*mesh, vertex)[0] - svmp::FE::Real{0.3};
  }
  const auto coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      phi_vertex_values,
      /*components=*/1u,
      "ApplicationDriver maintenance transaction phi");
  const auto transported_coefficients = projectWorkflowVertexValues(
      *system,
      phi,
      transported_vertex_values,
      /*components=*/1u,
      "ApplicationDriver maintenance transaction transported phi");
  // The previous accepted state (zero velocity) and the transported endpoint.
  std::vector<svmp::FE::Real> initial(
      static_cast<std::size_t>(system->dofHandler().getNumDofs()), 0.0);
  writeWorkflowFieldSlice(*system, phi, coefficients, initial);
  std::vector<svmp::FE::Real> transported(initial.size(), 0.0);
  writeWorkflowFieldSlice(*system, phi, transported_coefficients, transported);

  std::unique_ptr<svmp::FE::backends::BackendFactory> factory;
  try {
    factory = svmp::FE::backends::BackendFactory::create(
        svmp::FE::backends::BackendKind::FSILS);
  } catch (const std::exception&) {
    GTEST_SKIP() << "Requires an available FE vector backend.";
  }
  auto history = svmp::FE::timestepping::TimeHistory::allocate(
      *factory,
      system->dofHandler().getNumDofs(),
      /*history_depth=*/2,
      /*allocate_second_order_state=*/true);
  history.setStepIndex(1);
  history.setDt(0.1);
  history.setPrevDt(0.1);
  scatterFeOrderedSolution(history.u(), transported);
  scatterFeOrderedSolution(history.uPrev(), transported);
  scatterFeOrderedSolution(history.uPrev2(), transported);
  std::vector<svmp::FE::Real> rates(initial.size(), 0.375);
  scatterFeOrderedSolution(history.uDot(), rates);

  application::core::SimulationComponents sim;
  sim.primary_mesh = mesh;
  sim.fe_system = std::move(system);
  auto params = parseWorkflowParametersXml(R"xml(
<svMultiPhysicsFile>
  <Add_equation type="fluid">
    <Add_BC name="free_surface">
      <Type>Free_surface</Type>
      <Implementation>UnfittedLevelSet</Implementation>
      <Level_set_field_name>phi</Level_set_field_name>
      <Generated_interface_domain_id>transaction_interface</Generated_interface_domain_id>
      <Interface_marker>809</Interface_marker>
      <Allow_corner_linearized_cut_geometry>true</Allow_corner_linearized_cut_geometry>
      <Active_domain>LevelSetNegative</Active_domain>
    </Add_BC>
  </Add_equation>
</svMultiPhysicsFile>
)xml");
  const auto active_requests = activeCutVolumeRequests(*params);
  ASSERT_EQ(active_requests.size(), 1u);
  svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle lifecycle;
  ActiveCutContextRefreshCache refresh_cache;
  const auto initial_refresh_report =
      refreshActiveCutIntegrationContextFromSolutionCached(
          sim,
          *params,
          transported,
          lifecycle,
          refresh_cache,
          "application-driver-maintenance-transaction-initial");
  ASSERT_TRUE(initial_refresh_report.refreshed);
  ASSERT_NE(initial_refresh_report.topology_key, 0u);

  const auto* original_context = sim.fe_system->cutIntegrationContext();
  ASSERT_NE(original_context, nullptr);
  ASSERT_TRUE(original_context->hasGeneratedInterfaceMarker(interface_marker));
  const auto lifecycle_revision_before = lifecycle.valueRevision();
  const auto constraint_revision_before =
      sim.fe_system->constraintLayoutRevision();
  const auto sparsity_revision_before =
      sim.fe_system->sparsityPatternRevision();
  const auto constraint_count_before =
      sim.fe_system->constraints().numConstraints();
  const auto mesh_revisions_before = mesh->event_bus().revision_state();
  const auto refresh_cache_before = refresh_cache;
  const auto mesh_phi_handle = mesh->field_handle(
      svmp::EntityKind::Vertex, "phi");
  const auto mesh_phi_count =
      mesh->field_components(mesh_phi_handle) *
      mesh->field_entity_count(mesh_phi_handle);
  const auto* mesh_phi_data_before =
      static_cast<const double*>(mesh->field_data(mesh_phi_handle));
  ASSERT_NE(mesh_phi_data_before, nullptr);
  const std::vector<double> mesh_phi_before(
      mesh_phi_data_before, mesh_phi_data_before + mesh_phi_count);

  const auto current_revision_before = history.u().valueRevision();
  const auto previous_revision_before = history.uPrev().valueRevision();
  const auto previous2_revision_before = history.uPrev2().valueRevision();
  const auto rate_revision_before = history.uDot().valueRevision();
  const auto current_before = gatherFeOrderedSolution(history.u());
  const auto previous_before = gatherFeOrderedSolution(history.uPrev());
  const auto previous2_before = gatherFeOrderedSolution(history.uPrev2());
  const auto rates_before = gatherFeOrderedSolution(history.uDot());

  application::core::ResolvedLevelSetMaintenanceCompatibilityConfiguration request_configuration;
  request_configuration.transport.level_set.field_name = "phi";
  request_configuration.transport.advection.field_name = "Velocity";
  request_configuration.transport.kinematic_reconciliation.enabled = true;
  auto request = freezeMaintenanceConfiguration(
      std::move(request_configuration));
  std::vector<LevelSetMaintenanceRequest> requests{request};
  const std::vector<LevelSetKinematicBaseline> kinematic_baselines{
      makeLevelSetKinematicBaseline(
          *sim.fe_system, request, initial, history.stepIndex() - 1)};
  const auto request_before_failure =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests,
          LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep,
          history.stepIndex());
  recordMaintenanceSchedule(
      "r1_geometry_failure_request_before", request_before_failure);
  std::unique_ptr<LevelSetMaintenanceGeometryTransaction>
      geometry_transaction;
  std::optional<CanonicalLevelSetMaintenanceSchedule>
      rejected_trial_schedule;
  bool candidate_context_replaced = false;
  const LevelSetMaintenanceCandidateValidator reject_candidate =
      [&](std::span<const svmp::FE::Real> candidate) {
        rejected_trial_schedule =
            canonicalLevelSetMaintenanceRequestSchedule(
                requests,
                LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep,
                history.stepIndex());
        geometry_transaction =
            std::make_unique<LevelSetMaintenanceGeometryTransaction>(
                sim, lifecycle, refresh_cache, active_requests);
        const auto report = geometry_transaction->refresh(*params, candidate);
        candidate_context_replaced =
            report.refreshed &&
            sim.fe_system->cutIntegrationContext() != original_context;
        throw std::runtime_error(
            "injected post-refresh maintenance validation failure");
      };

  testing::internal::CaptureStdout();
  EXPECT_THROW(
      (void)applyLevelSetMaintenance(
          sim,
          history,
          requests,
          reject_candidate,
          {},
          nullptr,
          nullptr,
          kinematic_baselines),
      std::runtime_error);
  const auto output = testing::internal::GetCapturedStdout();
  ASSERT_NE(geometry_transaction, nullptr);
  ASSERT_NO_THROW(geometry_transaction->rollback());
  EXPECT_TRUE(candidate_context_replaced);
  EXPECT_EQ(output.find("diagnostic=level_set_kinematic_reconciliation"),
            std::string::npos);
  ASSERT_EQ(requests.size(), 1u);
  ASSERT_TRUE(rejected_trial_schedule.has_value());
  recordMaintenanceSchedule(
      "r1_geometry_failure_request_trial",
      *rejected_trial_schedule);
  const auto request_after_failure =
      canonicalLevelSetMaintenanceRequestSchedule(
          requests,
          LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep,
          history.stepIndex());
  EXPECT_EQ(request_after_failure.words, request_before_failure.words);
  recordMaintenanceSchedule(
      "r1_geometry_failure_request_restored", request_after_failure);

  EXPECT_EQ(gatherFeOrderedSolution(history.u()), current_before);
  EXPECT_EQ(gatherFeOrderedSolution(history.uPrev()), previous_before);
  EXPECT_EQ(gatherFeOrderedSolution(history.uPrev2()), previous2_before);
  EXPECT_EQ(gatherFeOrderedSolution(history.uDot()), rates_before);
  EXPECT_EQ(history.u().valueRevision(), current_revision_before);
  EXPECT_EQ(history.uPrev().valueRevision(), previous_revision_before);
  EXPECT_EQ(history.uPrev2().valueRevision(), previous2_revision_before);
  EXPECT_EQ(history.uDot().valueRevision(), rate_revision_before);

  EXPECT_EQ(sim.fe_system->cutIntegrationContext(), original_context);
  EXPECT_FALSE(sim.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle.transactionActive());
  EXPECT_EQ(lifecycle.valueRevision(), lifecycle_revision_before);
  EXPECT_EQ(sim.fe_system->constraintLayoutRevision(),
            constraint_revision_before);
  EXPECT_EQ(sim.fe_system->sparsityPatternRevision(),
            sparsity_revision_before);
  EXPECT_EQ(sim.fe_system->constraints().numConstraints(),
            constraint_count_before);
  ASSERT_EQ(refresh_cache.last_signature.has_value(),
            refresh_cache_before.last_signature.has_value());
  if (refresh_cache.last_signature.has_value()) {
    EXPECT_TRUE(*refresh_cache.last_signature ==
                *refresh_cache_before.last_signature);
  }
  ASSERT_EQ(refresh_cache.last_vector_signature.has_value(),
            refresh_cache_before.last_vector_signature.has_value());
  if (refresh_cache.last_vector_signature.has_value()) {
    EXPECT_TRUE(*refresh_cache.last_vector_signature ==
                *refresh_cache_before.last_vector_signature);
  }

  const auto mesh_revisions_after = mesh->event_bus().revision_state();
  EXPECT_EQ(mesh_revisions_after.geometry, mesh_revisions_before.geometry);
  EXPECT_EQ(mesh_revisions_after.reference_geometry,
            mesh_revisions_before.reference_geometry);
  EXPECT_EQ(mesh_revisions_after.current_geometry,
            mesh_revisions_before.current_geometry);
  EXPECT_EQ(mesh_revisions_after.reference_rebase,
            mesh_revisions_before.reference_rebase);
  EXPECT_EQ(mesh_revisions_after.topology, mesh_revisions_before.topology);
  EXPECT_EQ(mesh_revisions_after.ownership, mesh_revisions_before.ownership);
  EXPECT_EQ(mesh_revisions_after.numbering, mesh_revisions_before.numbering);
  EXPECT_EQ(mesh_revisions_after.field_layout,
            mesh_revisions_before.field_layout);
  EXPECT_EQ(mesh_revisions_after.labels, mesh_revisions_before.labels);
  EXPECT_EQ(mesh_revisions_after.active_configuration,
            mesh_revisions_before.active_configuration);
  const auto* mesh_phi_data_after =
      static_cast<const double*>(mesh->field_data(mesh_phi_handle));
  ASSERT_NE(mesh_phi_data_after, nullptr);
  EXPECT_EQ(std::vector<double>(
                mesh_phi_data_after, mesh_phi_data_after + mesh_phi_count),
            mesh_phi_before);

  const auto cached_report =
      refreshActiveCutIntegrationContextFromSolutionCached(
          sim,
          *params,
          transported,
          lifecycle,
          refresh_cache,
          "application-driver-maintenance-transaction-restored");
  EXPECT_FALSE(cached_report.refreshed);
  EXPECT_EQ(
      cached_report.topology_key,
      initial_refresh_report.topology_key);
  EXPECT_EQ(sim.fe_system->cutIntegrationContext(), original_context);
  EXPECT_EQ(lifecycle.valueRevision(), lifecycle_revision_before);

  std::vector<svmp::FE::Real> committed_candidate;
  bool committed_candidate_refreshed = false;
  bool forced_certificate_refresh_rebuilt_same_topology = false;
  const LevelSetMaintenanceCandidateValidator accept_candidate =
      [&](std::span<const svmp::FE::Real> candidate) {
        committed_candidate.assign(candidate.begin(), candidate.end());
        geometry_transaction =
            std::make_unique<LevelSetMaintenanceGeometryTransaction>(
                sim, lifecycle, refresh_cache, active_requests);
        const auto report = geometry_transaction->refresh(*params, candidate);
        const auto forced_report =
            geometry_transaction->refresh(
                *params,
                candidate,
                /*force_rebuild=*/true);
        committed_candidate_refreshed =
            report.refreshed &&
            sim.fe_system->cutIntegrationContext() != original_context;
        forced_certificate_refresh_rebuilt_same_topology =
            forced_report.refreshed &&
            forced_report.topology_key == report.topology_key;
      };
  ASSERT_TRUE(applyLevelSetMaintenance(
      sim,
      history,
      requests,
      accept_candidate,
      {},
      nullptr,
      nullptr,
      kinematic_baselines));
  ASSERT_NE(geometry_transaction, nullptr);
  ASSERT_NO_THROW(geometry_transaction->commit());
  EXPECT_TRUE(committed_candidate_refreshed);
  EXPECT_TRUE(forced_certificate_refresh_rebuilt_same_topology);
  EXPECT_FALSE(sim.fe_system->cutIntegrationContextTransactionActive());
  EXPECT_FALSE(lifecycle.transactionActive());
  EXPECT_NE(sim.fe_system->cutIntegrationContext(), original_context);
  ASSERT_EQ(requests.size(), 1u);
  ASSERT_EQ(committed_candidate.size(), initial.size());
  for (std::size_t i = 0u; i < initial.size(); ++i) {
    EXPECT_NEAR(committed_candidate[i], initial[i], 1.0e-12) << "dof " << i;
  }
  EXPECT_EQ(gatherFeOrderedSolution(history.u()), committed_candidate);
  EXPECT_EQ(gatherFeOrderedSolution(history.uPrev()), committed_candidate);
  EXPECT_EQ(gatherFeOrderedSolution(history.uPrev2()), committed_candidate);
  EXPECT_EQ(gatherFeOrderedSolution(history.uDot()), rates_before);
  EXPECT_EQ(history.uDot().valueRevision(), rate_revision_before);
  const auto committed_cached_report =
      refreshActiveCutIntegrationContextFromSolutionCached(
          sim,
          *params,
          committed_candidate,
          lifecycle,
          refresh_cache,
          "application-driver-maintenance-transaction-committed");
  EXPECT_FALSE(committed_cached_report.refreshed);
  EXPECT_NE(committed_cached_report.topology_key, 0u);
#endif
}

TEST(ApplicationDriverLevelSetWorkflows,
     GeneratedCutGhostLayerRestrictionKeepsNearCellsInOrder)
{
  // Cells 0..5 at face layers 0, 3, 1, 2, 4 and unreachable.
  const std::vector<int> layers{
      0, 3, 1, 2, 4, std::numeric_limits<int>::max()};
  svmp::FE::interfaces::CutInterfaceDomainRequest request;
  request.interface_marker = 41;
  const auto make_domain = [&] {
    svmp::FE::interfaces::LevelSetInterfaceDomain domain(request);
    for (svmp::FE::MeshIndex cell = 0; cell < 6; ++cell) {
      svmp::FE::interfaces::CutInterfaceFragment fragment;
      fragment.parent_cell = cell;
      fragment.local_fragment_index = 0;
      fragment.stable_id = 100u + static_cast<std::uint64_t>(cell);
      domain.addFragment(fragment);
      for (const auto side : {svmp::FE::geometry::CutIntegrationSide::Negative,
                              svmp::FE::geometry::CutIntegrationSide::Positive}) {
        svmp::FE::interfaces::CutInterfaceVolumeRegion region;
        region.parent_cell = cell;
        region.local_region_index =
            side == svmp::FE::geometry::CutIntegrationSide::Negative ? 0 : 1;
        region.side = side;
        region.stable_id = 200u + 2u * static_cast<std::uint64_t>(cell) +
                           static_cast<std::uint64_t>(region.local_region_index);
        domain.addVolumeRegion(region);
      }
      svmp::FE::interfaces::GeneratedInterfaceSensitivityRecord record;
      record.parent_cell = cell;
      record.source_stable_id = 300u + static_cast<std::uint64_t>(cell);
      domain.addSensitivityRecord(record);
    }
    return domain;
  };
  const auto parents = [](const auto& records) {
    std::vector<svmp::FE::MeshIndex> cells;
    for (const auto& record : records) {
      cells.push_back(record.parent_cell);
    }
    return cells;
  };

  auto domain = make_domain();
  const auto withheld = withholdGhostCutLayersBeyond(domain, layers, 2);
  EXPECT_EQ(withheld.fragments, 3u);
  EXPECT_EQ(withheld.regions, 6u);
  EXPECT_EQ(withheld.sensitivity_records, 3u);
  EXPECT_EQ(parents(domain.fragments()),
            (std::vector<svmp::FE::MeshIndex>{0, 2, 3}));
  EXPECT_EQ(parents(domain.volumeRegions()),
            (std::vector<svmp::FE::MeshIndex>{0, 0, 2, 2, 3, 3}));
  EXPECT_EQ(parents(domain.sensitivityRecords()),
            (std::vector<svmp::FE::MeshIndex>{0, 2, 3}));
  ASSERT_EQ(domain.fragments().size(), 3u);
  EXPECT_EQ(domain.fragments()[1].stable_id, 102u);
  EXPECT_EQ(domain.volumeRegions()[3].stable_id, 205u);
  EXPECT_EQ(domain.sensitivityRecords()[2].source_stable_id, 303u);

  // Keeping as many layers as the halo holds keeps every reachable cell;
  // records of a cell outside every layer are always withheld.
  auto wide = make_domain();
  const auto withheld_wide = withholdGhostCutLayersBeyond(wide, layers, 12);
  EXPECT_EQ(withheld_wide.fragments, 1u);
  EXPECT_EQ(parents(wide.fragments()),
            (std::vector<svmp::FE::MeshIndex>{0, 1, 2, 3, 4}));
}

} // namespace
#else
TEST(ApplicationDriverLevelSetMeshWorkflows,
     RequiresMeshIntegration)
{
  GTEST_SKIP() << "Requires FE built with Mesh integration.";
}
#endif
