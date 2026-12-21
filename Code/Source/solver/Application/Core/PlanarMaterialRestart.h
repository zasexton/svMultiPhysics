/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "FE/Systems/SystemCollectives.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace svmp::FE::timestepping {
struct TimeLoopOptions;
}

namespace application::core {
struct SimulationComponents;
struct VtkTimeSeriesCollection {
  struct Entry {
    double time{};
    std::string file;
    unsigned part{};
  };
  std::filesystem::path pvd_path;
  std::vector<Entry> entries;
};

struct PlanarMaterialScheduleOrigin {
  int step{};
  double time{};
};

using PlanarMaterialStepTime = PlanarMaterialScheduleOrigin;

struct RetainedMaterialScalarHistory {
  PlanarMaterialStepTime endpoint{};
  std::optional<std::string> bytes;
};

struct PlanarMaterialRestartPolicy {
  double nominal_dt{}, accepted_time{};
  std::string controller;
  // V5 records where the current step allowance started, including on a rebased branch.
  std::optional<PlanarMaterialScheduleOrigin> budget_origin;
};

/// The integrator words of V1-V6: the scheme word and a spectral radius.
struct PlanarMaterialRestartTwoWordIntegrator {
  std::uint64_t scheme{};
  double spectral_radius{};
};

struct PlanarMaterialRestart {
  // V7 holds the identity words FE/TimeStepping issues for the run's integrator
  // (svmp::FE::timestepping::integratorIdentityWords) and every section of V6.
  std::variant<std::vector<std::uint64_t>, PlanarMaterialRestartTwoWordIntegrator> integrator;
  double density{}, map_elapsed{}, next_dt{};
  int accepted_step{};
  std::vector<std::uint64_t> geometry, history, background;
  std::map<std::string, double> initial_wet_volume;
  std::uint64_t maintenance_sequence{}, energy_sequence{};
  bool energy_history_contiguous{};
  // V2 frame paths could be relative to the configured, symlinked prefix.
  bool legacy_lexical_output_directory{};
  std::optional<std::filesystem::path> output_directory;
  std::vector<VtkTimeSeriesCollection::Entry> outputs;
  // V4 includes the physical schedule and the enabled writer's complete accepted CSV.
  std::optional<PlanarMaterialRestartPolicy> policy;
  std::optional<std::string> scalar_history;
  // V6 identifies the endpoint of the retained scalar prefix across disabled intervals.
  // Step zero denotes a branch with no recorded observations.
  std::optional<PlanarMaterialStepTime> scalar_endpoint;
};

/// Collective reads and writes. Rank zero publishes complete files with the
/// configured restart prefix and the usual _last.bin and numbered filenames.
void prepareMaterialRestartDirectory(const std::filesystem::path&,
    const svmp::FE::systems::CollectiveCommunicator&);
void writePlanarMaterialRestart(const std::filesystem::path& prefix, bool overwrite,
    const PlanarMaterialRestart&, const svmp::FE::systems::CollectiveCommunicator&);
PlanarMaterialRestart readPlanarMaterialRestart(const std::filesystem::path& prefix,
    const svmp::FE::systems::CollectiveCommunicator&);

/// Whether the integrator words of a restart were written under the integrator of the options:
/// V7's identity words through integratorIdentityWordsMatch, the two words of V1-V6 through integratorWordsMatch.
bool materialRestartIntegratorMatches(const PlanarMaterialRestart&, const svmp::FE::timestepping::TimeLoopOptions&);
std::size_t restoreMaterialOutputCollection(VtkTimeSeriesCollection&, const PlanarMaterialRestart&,
    const std::filesystem::path& prefix, const svmp::FE::systems::CollectiveCommunicator&);

/// Read the preceding scalar observations for a disabled writer without changing the live CSV.
RetainedMaterialScalarHistory retainMaterialScalarHistory(const std::filesystem::path& destination,
    const PlanarMaterialRestart&, const std::filesystem::path& prefix, double accepted_time,
    const svmp::FE::systems::CollectiveCommunicator&);

/// Install the accepted CSV in the selected directory and return its bytes on rank zero.
std::string restoreMaterialScalarHistory(const std::filesystem::path& destination, const std::string& header,
    const PlanarMaterialRestart&, const std::filesystem::path& prefix, double accepted_time,
    const svmp::FE::systems::CollectiveCommunicator&, bool& new_segment);

/// Preserve both the prescribed P1 field and all vertex output components.
std::vector<std::uint64_t> packMaterialBackgroundField(const SimulationComponents&, svmp::FE::FieldId);
void restoreMaterialBackgroundField(SimulationComponents&, svmp::FE::FieldId, std::span<const std::uint64_t>);
} // namespace application::core
