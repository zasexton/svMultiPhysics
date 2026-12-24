/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_PHYSICS_TESTS_SUPPORT_TWO_FLUID_STAGE_RECORD_BUILDER_H
#define SVMP_PHYSICS_TESTS_SUPPORT_TWO_FLUID_STAGE_RECORD_BUILDER_H

/**
 * @file TwoFluidStageRecordBuilder.h
 * @brief Test support: the two-fluid accepted-stage group of the formulation
 *        (FE::level_set two-sided stage groups) built from the formulation's
 *        own data, records finalised from hand-made sums, and a record's
 *        values by name.
 *
 * A declaration holds the module's catalogues, evaluation data and the
 * prefix of its functionals (NavierStokesPostProcessing.h,
 * IncompressibleNavierStokesVMSModule.h) and the coefficients of a test, and
 * no functionals: it is finalised, never installed.  A record of a test is
 * stated as the sums of its group by channel name and finalised as FE
 * finalises an
 * evaluated group (FE::level_set::finalizeTwoSidedStage), so the tests and
 * production share one finalisation; a record is then read and edited by
 * the names of the record catalogue (FE::level_set::twoSidedStageRecordValues,
 * FE::systems::rowFromValues).
 */

#include "FE/Core/LogRecord.h"
#include "FE/Core/ParameterValue.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "FE/Systems/EnergyBalanceLedger.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace svmp::Physics::test::two_fluid_group {

namespace FE = svmp::FE;
namespace ns = svmp::Physics::formulations::navier_stokes;
namespace post = svmp::Physics::formulations::navier_stokes::post;

using Record = FE::level_set::TwoSidedStageRecord;
using Declaration = FE::level_set::TwoSidedStageDeclaration;
using Coefficient = post::TwoFluidStageCoefficient;
using FE::RecordValues;

constexpr std::uint32_t kAudit =
    static_cast<std::uint32_t>(FE::level_set::TwoSidedStageSwitch::PhaseIntegralAudit);
constexpr std::uint32_t kEvidence =
    static_cast<std::uint32_t>(FE::level_set::TwoSidedStageSwitch::SolveEvidence);

/// The coefficients of a hand-made declaration (the module's coefficients).
struct Coefficients {
  int dimension{2};
  FE::Real negative_density{1.0};
  FE::Real positive_density{1.0};
  FE::Real negative_viscosity{1.0};
  FE::Real positive_viscosity{1.0};
  FE::Real nitsche_gamma{1.0};
  FE::Real surface_tension{0.0};
  bool include_transient_penalty{false};
  FE::Real pressure_stabilization_coefficient{1.0};
  std::optional<FE::Real> prescribed_pressure_jump{};
  std::optional<std::array<FE::Real, 3>> prescribed_viscous_traction_jump{};
  std::array<FE::Real, 3> body_force{{0.0, 0.0, 0.0}};
};

/// A declaration of interface @p marker with @p c and the module's catalogues,
/// evaluation data and functional prefix; its level set is field 0 and its
/// slots the fields 2 (u-), 4 (p-), 3 (u+) and 5 (p+).
inline Declaration declaration(const Coefficients& c, int marker = 71) {
  const auto slot = [](std::size_t index, FE::FieldId field, bool minus, bool vector) {
    return FE::level_set::FieldSlot{
        .name = std::string(ns::kTwoFluidStageSlotNames[index]),
        .requirement = {.field = field,
                        .required = FE::assembly::RequiredData::SolutionValues |
                                    FE::assembly::RequiredData::SolutionGradients,
                        .interface_side = minus ? FE::assembly::FieldEvaluationSide::Minus
                                                : FE::assembly::FieldEvaluationSide::Plus},
        .shape = vector ? FE::systems::FieldShapeKind::VectorField : FE::systems::FieldShapeKind::ScalarField,
        .scope = FE::systems::FieldScope::VolumeCell,
        .in_unknown_vector = true};
  };
  using Slot = ns::TwoFluidStageSlot;
  Declaration d{
      .interface = {.level_set_field = 0, .domain_id = "two_fluid_interface", .isovalue = 0.0,
                    .interface_marker = marker},
      .fields = {slot(Slot::negative_velocity, 2, true, true), slot(Slot::negative_pressure, 4, true, false),
                 slot(Slot::positive_velocity, 3, false, true), slot(Slot::positive_pressure, 5, false, false)},
      .operator_tag = "equations",
      .switches = kEvidence,
      .coefficients = std::vector<std::optional<FE::params::Value>>(Coefficient::count),
      .prefix = ns::twoFluidStageFunctionalPrefix(marker),
      .owner = "incompressible_two_fluid",
      .catalogue = post::twoFluidStageCatalogue(),
      .evaluation_catalogue = post::twoFluidStageEvaluationCatalogue(),
      .evaluation = post::twoFluidStageEvaluation()};
  auto& v = d.coefficients;
  v[Coefficient::dimension] = c.dimension;
  v[Coefficient::negative_density] = c.negative_density;
  v[Coefficient::positive_density] = c.positive_density;
  v[Coefficient::negative_viscosity] = c.negative_viscosity;
  v[Coefficient::positive_viscosity] = c.positive_viscosity;
  v[Coefficient::nitsche_gamma] = c.nitsche_gamma;
  v[Coefficient::surface_tension] = c.surface_tension;
  v[Coefficient::include_transient_penalty] = c.include_transient_penalty;
  v[Coefficient::pressure_stabilization_coefficient] = c.pressure_stabilization_coefficient;
  v[Coefficient::prescribed_pressure_jump] = c.prescribed_pressure_jump;
  v[Coefficient::prescribed_viscous_traction_jump] = c.prescribed_viscous_traction_jump;
  v[Coefficient::body_force] = c.body_force;
  return d;
}

/// The gathered check-step flags of @p catalogue.
inline std::vector<std::vector<FE::systems::ChannelDeclaration>> stepFlags(
    const FE::systems::RecordCatalogue& catalogue) {
  return FE::systems::gatherCheckStepFlags(catalogue);
}

/// The sums of the group with every read of its evaluation catalogue zero (a
/// point count 0, an integral or a largest value +0.0, per component), the
/// sums of the prescribed jumps present as @p d holds their targets, as the
/// module declares their functionals
/// (Factories::incompressibleTwoFluidStageFunctionals).
inline RecordValues zeroSums(const Declaration& d) {
  const bool pressure = d.coefficients[Coefficient::prescribed_pressure_jump].has_value();
  const bool viscous = d.coefficients[Coefficient::prescribed_viscous_traction_jump].has_value();
  const auto present = [&](std::string_view name) {
    if (name == "prescribed_pressure_jump_error_sq") return pressure;
    if (name == "prescribed_viscous_traction_jump_error_sq") return viscous;
    if (name == "prescribed_stress_jump_residual_sq") return pressure || viscous;
    return true;
  };
  RecordValues sums;
  for (const auto& channel : d.evaluation_catalogue->channels) {
    if (!channel.functional_read.has_value()) {
      continue;
    }
    const bool per_side = FE::systems::isInstanceChannel(channel);
    for (std::size_t side = 0; side < (per_side ? 2u : 1u); ++side) {
      const auto name = FE::systems::catalogueEntryName(
          channel.name, {},
          per_side ? std::optional<std::string_view>(d.evaluation->sides[side]) : std::nullopt);
      if (!present(channel.name)) {
        sums.setAbsent(name);
      } else if (*channel.functional_read == FE::systems::FunctionalValueRead::Count) {
        sums.set(name, std::uint64_t{0});
      } else if (channel.components > 1u) {
        sums.set(name, std::vector<FE::Real>(channel.components, FE::Real{0.0}));
      } else {
        sums.set(name, FE::Real{0.0});
      }
    }
  }
  return sums;
}

/// The geometry revision of a snapshot of @p d's interface: source value
/// revision 7, snapshot 91.
inline FE::interfaces::LevelSetGeometryRevision geometryRevision(const Declaration& d) {
  return FE::interfaces::LevelSetGeometryRevision{
      .source_id = FE::interfaces::LevelSetInterfaceSource::fromField(d.interface.level_set_field).identifier(),
      .domain_id = d.interface.domain_id,
      .interface_marker = d.interface.interface_marker,
      .isovalue = d.interface.isovalue,
      .source_value_revision = 7u,
      .snapshot_revision_key = 91u,
  };
}

/// The record of @p d finalised from @p sums on the snapshot of @p revision
/// at the time word @p time_word (FE::level_set::finalizeTwoSidedStage).
inline Record finalize(const Declaration& d, RecordValues sums, const FE::interfaces::LevelSetGeometryRevision& revision,
                FE::Real time_word) {
  return FE::level_set::finalizeTwoSidedStage(d, stepFlags(*d.evaluation_catalogue), revision, {}, std::move(sums),
                                              time_word);
}

/// The refusal of finalize (std::invalid_argument), or "finalized".
inline std::string finalizeText(const Declaration& d, RecordValues sums, FE::Real time_word = 0.1) {
  try {
    (void)finalize(d, std::move(sums), geometryRevision(d), time_word);
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return "finalized";
}

/// The named values of @p record (FE::level_set::twoSidedStageRecordValues).
inline RecordValues valuesOf(const Record& record) {
  return FE::level_set::twoSidedStageRecordValues(record, 0u);
}

/// @p record with the rows of @p values.
inline Record withValues(Record record, const RecordValues& values) {
  const auto& catalogue = *record.declaration.catalogue;
  const auto& sides = record.declaration.evaluation->sides;
  record.values = FE::systems::rowFromValues<FE::RecordValue>(catalogue, values);
  for (std::size_t side = 0; side < 2u; ++side) {
    record.sides[side] = FE::systems::rowFromValues<FE::RecordValue>(catalogue, values, {}, sides[side]);
  }
  return record;
}

/// @p record with @p edit applied to its named values.
template <class Edit>
inline Record edited(const Record& record, Edit&& edit) {
  auto values = valuesOf(record);
  edit(values);
  return withValues(record, values);
}

/// A present real value of @p values.
inline FE::Real real(const RecordValues& values, std::string_view name) {
  const auto* value = values.find(name);
  EXPECT_NE(value, nullptr) << name;
  return value != nullptr && std::holds_alternative<FE::Real>(*value) ? std::get<FE::Real>(*value)
                                                                      : std::numeric_limits<FE::Real>::quiet_NaN();
}

/// A present real array of @p values.
inline std::vector<FE::Real> reals(const RecordValues& values, std::string_view name) {
  const auto* value = values.find(name);
  EXPECT_NE(value, nullptr) << name;
  return value != nullptr && std::holds_alternative<std::vector<FE::Real>>(*value)
             ? std::get<std::vector<FE::Real>>(*value)
             : std::vector<FE::Real>{};
}

/// A present unsigned value of @p values.
inline std::uint64_t count(const RecordValues& values, std::string_view name) {
  const auto* value = values.find(name);
  EXPECT_NE(value, nullptr) << name;
  return value != nullptr && std::holds_alternative<std::uint64_t>(*value) ? std::get<std::uint64_t>(*value) : 0u;
}

/// Whether @p values holds @p name present.
inline bool present(const RecordValues& values, std::string_view name) {
  const auto* value = values.find(name);
  return value != nullptr && !std::holds_alternative<std::monostate>(*value);
}

/// Component @p k of the real array @p name of @p values, set to @p value.
inline void setComponent(RecordValues& values, std::string_view name, std::size_t k, FE::Real value) {
  auto array = reals(values, name);
  array.at(k) = value;
  values.set(name, array);
}

/// Component @p k of the real array @p name of @p values, added @p delta.
inline void addToComponent(RecordValues& values, std::string_view name, std::size_t k, FE::Real delta) {
  setComponent(values, name, k, reals(values, name).at(k) + delta);
}

/// @p record as evaluated on another snapshot of its interface: the source
/// value revision @p source_value_revision and the snapshot @p snapshot.
inline Record onSnapshot(Record record, std::uint64_t source_value_revision, std::uint64_t snapshot) {
  record.geometry_revision.source_value_revision = source_value_revision;
  record.geometry_revision.snapshot_revision_key = snapshot;
  return edited(record, [&](RecordValues& values) { values.set("snapshot_revision", snapshot); });
}

/// The phase-integral channels of a phase: its density, volume, mass,
/// momentum and largest quadrature speed.
struct PhaseChannels {
  FE::Real density{1.0};
  FE::Real volume{1.0};
  FE::Real mass{1.0};
  std::array<FE::Real, 3> momentum{{0.0, 0.0, 0.0}};
  FE::Real maximum_quadrature_speed{0.0};
};

/// A record of @p d on the snapshot of @p revision whose phases hold the
/// phase-integral channels @p phases (negative first), every other value that
/// of a finalised state of unit measures.
inline Record phaseIntegralRecord(const Declaration& d, const FE::interfaces::LevelSetGeometryRevision& revision,
                           const std::array<PhaseChannels, 2>& phases) {
  auto sums = zeroSums(d);
  sums.set("interface_quadrature_points", std::uint64_t{1});
  sums.set("interface_measure", FE::Real{1.0});
  for (const auto& side : d.evaluation->sides) {
    sums.set(side + ".quadrature_point_count", std::uint64_t{1});
    sums.set(side + ".volume", FE::Real{1.0});
  }
  return edited(finalize(d, std::move(sums), revision, FE::Real{0.1}), [&](RecordValues& values) {
    for (std::size_t index = 0; index < 2u; ++index) {
      const auto& side = d.evaluation->sides[index];
      values.set(side + ".density", phases[index].density);
      values.set(side + ".volume", phases[index].volume);
      values.set(side + ".mass", phases[index].mass);
      values.set(side + ".momentum", phases[index].momentum);
      values.set(side + ".maximum_quadrature_speed", phases[index].maximum_quadrature_speed);
    }
  });
}

} // namespace svmp::Physics::test::two_fluid_group

#endif // SVMP_PHYSICS_TESTS_SUPPORT_TWO_FLUID_STAGE_RECORD_BUILDER_H
