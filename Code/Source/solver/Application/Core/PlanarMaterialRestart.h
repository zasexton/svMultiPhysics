/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "FE/Systems/SystemCollectives.h"

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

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

struct PlanarMaterialRestart {
  std::uint64_t scheme{};
  double spectral_radius{}, density{}, map_elapsed{}, next_dt{};
  int accepted_step{};
  std::vector<std::uint64_t> geometry, history, background;
  std::map<std::string, double> initial_wet_volume;
  std::uint64_t maintenance_sequence{}, energy_sequence{};
  bool energy_history_contiguous{};
  // V2 frame paths could be relative to the configured, symlinked prefix.
  bool legacy_lexical_output_directory{};
  std::optional<std::filesystem::path> output_directory;
  std::vector<VtkTimeSeriesCollection::Entry> outputs;
};

/// Collective reads and writes. Rank zero publishes complete files with the
/// configured restart prefix and the usual _last.bin and numbered filenames.
void prepareMaterialRestartDirectory(const std::filesystem::path&,
    const svmp::FE::systems::CollectiveCommunicator&);
void writePlanarMaterialRestart(const std::filesystem::path& prefix, bool overwrite,
    const PlanarMaterialRestart&, const svmp::FE::systems::CollectiveCommunicator&);
PlanarMaterialRestart readPlanarMaterialRestart(const std::filesystem::path& prefix,
    const svmp::FE::systems::CollectiveCommunicator&);
std::size_t restoreMaterialOutputCollection(VtkTimeSeriesCollection&, const PlanarMaterialRestart&,
    const std::filesystem::path& prefix, const svmp::FE::systems::CollectiveCommunicator&);

/// Preserve both the prescribed P1 field and all vertex output components.
std::vector<std::uint64_t> packMaterialBackgroundField(const SimulationComponents&, svmp::FE::FieldId);
void restoreMaterialBackgroundField(SimulationComponents&, svmp::FE::FieldId, std::span<const std::uint64_t>);
} // namespace application::core
