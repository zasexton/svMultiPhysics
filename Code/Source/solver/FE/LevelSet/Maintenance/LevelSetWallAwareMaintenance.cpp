/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/Maintenance/LevelSetWallAwareMaintenance.h"

#include "Assembly/CutIntegrationContext.h"
#include "Core/LogRecord.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "LevelSet/AcceptedInterfaceRecords.h"
#include "LevelSet/LevelSetGeometry.h"
#include "Systems/FESystem.h"
#include "Systems/SystemCollectives.h"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace svmp {
namespace FE {
namespace level_set {

namespace {

// The moved bodies keep the names of the callers' communicator helpers; each
// forwards to the FE/Systems collective that those helpers call.
double globalMinDouble(
    double local, const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveMinDouble(local, comm);
}

std::pair<std::uint64_t, std::uint64_t> globalMinMaxUint64(
    std::uint64_t local,
    const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveMinMaxUint64(local, comm);
}

std::size_t globalSumSize(
    std::size_t local, const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveSumSize(local, comm);
}

/// FNV-1a signature of the rank-independent members of @p input.
std::uint64_t wallAwareInputSignature(
    const LevelSetWallAwareMaintenanceInput& input) noexcept
{
  std::uint64_t signature = 1469598103934665603ull;
  const auto mix = [&signature](std::uint64_t value) {
    signature ^= value;
    signature *= 1099511628211ull;
  };
  mix(static_cast<std::uint64_t>(input.interfaces.size()));
  for (const auto& field_interface : input.interfaces) {
    mix(static_cast<std::uint64_t>(
        static_cast<std::int64_t>(field_interface.interface_marker)));
    mix(field_interface.accepted_stage_geometry_revision);
    mix(static_cast<std::uint64_t>(field_interface.walls.size()));
    for (const auto& wall : field_interface.walls) {
      mix(static_cast<std::uint64_t>(
          static_cast<std::int64_t>(wall.boundary_marker)));
      mix(static_cast<std::uint64_t>(wall.source));
    }
  }
  return signature;
}

} // namespace

svmp::FE::level_set::LevelSetContactCellConstraint
makeAcceptedSnapshotContactConstraint(
    const svmp::FE::interfaces::LevelSetGeometryRuleRecord& record,
    int interface_marker,
    std::uint64_t snapshot_revision)
{
  // Decision D4: the constraint names the accepted contact cell; no angle or
  // physical frame is read.
  const auto parent =
      record.reference_rule.provenance.parent_entity_global_id;
  if (record.role !=
          svmp::FE::interfaces::LevelSetGeometryRuleRole::Contact ||
      record.retention !=
          svmp::FE::interfaces::LevelSetGeometryRetention::Retained ||
      parent == svmp::FE::INVALID_GLOBAL_INDEX || snapshot_revision == 0u ||
      record.reference_rule.provenance.level_set_snapshot_revision_key !=
          snapshot_revision ||
      record.physical_rule.level_set_snapshot_revision_key !=
          snapshot_revision) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Accepted contact geometry cannot "
        "provide a wall-contact constraint for interface marker " +
        std::to_string(interface_marker) + ", boundary marker " +
        std::to_string(record.physical_boundary_marker) +
        ": the retained rule has incomplete or stale provenance.");
  }
  return svmp::FE::level_set::LevelSetContactCellConstraint{
      .interface_marker = interface_marker,
      .boundary_marker = record.physical_boundary_marker,
      .parent_cell_global_id = parent,
      .geometry_revision = snapshot_revision,
  };
}

std::vector<svmp::FE::level_set::LevelSetContactCellConstraint>
canonicalizeAcceptedContactConstraints(
    std::vector<svmp::FE::level_set::LevelSetContactCellConstraint>
        constraints,
    const svmp::FE::systems::CollectiveCommunicator& comm,
    std::string_view source)
{
  const auto order = [](const auto& left, const auto& right) {
    return std::tie(left.parent_cell_global_id,
                    left.interface_marker,
                    left.boundary_marker,
                    left.geometry_revision) <
           std::tie(right.parent_cell_global_id,
                    right.interface_marker,
                    right.boundary_marker,
                    right.geometry_revision);
  };
  std::sort(constraints.begin(), constraints.end(), order);
  std::vector<svmp::FE::level_set::LevelSetContactCellConstraint> unique;
  unique.reserve(constraints.size());
  bool local_conflict = false;
  for (const auto& constraint : constraints) {
    if (!unique.empty()) {
      const auto& previous = unique.back();
      if (previous.parent_cell_global_id == constraint.parent_cell_global_id &&
          previous.interface_marker == constraint.interface_marker) {
        if (previous.geometry_revision != constraint.geometry_revision) {
          local_conflict = true;
        } else if (previous.boundary_marker == constraint.boundary_marker) {
          continue;
        }
      }
    }
    unique.push_back(constraint);
  }
  if (globalMinDouble(local_conflict ? 0.0 : 1.0, comm) != 1.0) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] " + std::string(source) +
        " assigns inconsistent geometry revisions to one interface on a contact cell.");
  }
  return unique;
}

std::vector<svmp::FE::level_set::LevelSetContactCellConstraint>
snapshotContactRuleConstraints(
    const svmp::FE::interfaces::LevelSetGeometrySnapshot& snapshot,
    int interface_marker,
    std::span<const int> boundary_markers,
    std::uint64_t snapshot_revision,
    const svmp::FE::systems::CollectiveCommunicator& comm,
    const ContactRuleConstraintTexts& texts)
{
  std::vector<svmp::FE::level_set::LevelSetContactCellConstraint>
      constraints;
  bool local_parent_ids_valid = true;
  bool local_rules_valid = true;
  std::string local_rule_diagnostic;
  svmp::FE::interfaces::forEachOwnedRetainedRule(
      snapshot,
      [&](const svmp::FE::interfaces::LevelSetGeometryRuleRecord& record) {
    if (record.role != svmp::FE::interfaces::
                           LevelSetGeometryRuleRole::Contact ||
        !std::binary_search(boundary_markers.begin(),
                            boundary_markers.end(),
                            record.physical_boundary_marker)) {
      return;
    }
    const auto parent =
        record.reference_rule.provenance.parent_entity_global_id;
    local_parent_ids_valid =
        parent != svmp::FE::INVALID_GLOBAL_INDEX &&
        local_parent_ids_valid;
    if (parent == svmp::FE::INVALID_GLOBAL_INDEX) {
      return;
    }
    try {
      constraints.push_back(makeAcceptedSnapshotContactConstraint(
          record,
          interface_marker,
          snapshot_revision));
    } catch (const std::exception& error) {
      local_rules_valid = false;
      local_rule_diagnostic = error.what();
    }
  });
  if (svmp::FE::systems::collectiveMinDouble(
          local_parent_ids_valid ? 1.0 : 0.0, comm) != 1.0) {
    throw std::runtime_error(texts.parent_identity);
  }
  if (svmp::FE::systems::collectiveMinDouble(
          local_rules_valid ? 1.0 : 0.0, comm) != 1.0) {
    throw std::runtime_error(
        texts.stale_rule +
        (local_rule_diagnostic.empty()
             ? std::string{"."}
             : std::string{": "} + local_rule_diagnostic));
  }
  return canonicalizeAcceptedContactConstraints(
      std::move(constraints), comm, texts.canonical_source);
}

std::vector<svmp::FE::level_set::LevelSetContactCellConstraint>
resolveLevelSetWallContactConstraints(
    const svmp::FE::systems::FESystem& system,
    const LevelSetWallAwareMaintenanceInput& input,
    std::span<const svmp::FE::level_set::LevelSetContactCellConstraint>
        accepted_stage_constraints)
{
  const auto comm = systems::activeCollectiveCommunicator(system);
  const auto [minimum_input_signature, maximum_input_signature] =
      globalMinMaxUint64(wallAwareInputSignature(input), comm);
  if (minimum_input_signature != maximum_input_signature) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Wall-aware level-set maintenance input differs across the FE communicator.");
  }
  std::vector<svmp::FE::level_set::LevelSetContactCellConstraint>
      local_constraints;
  if (input.interfaces.empty()) {
    return local_constraints;
  }

  const auto* context = system.cutIntegrationContext();
  if (globalMinDouble(context != nullptr ? 1.0 : 0.0, comm) != 1.0) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Wall-aware level-set maintenance requires an authoritative geometry snapshot on every rank.");
  }

  for (const auto& field_interface : input.interfaces) {
    if (field_interface.walls.empty()) {
      continue;
    }
    const auto find_wall = [&field_interface](int boundary_marker)
        -> const LevelSetWallAwareWall* {
      const auto found = std::find_if(
          field_interface.walls.begin(),
          field_interface.walls.end(),
          [boundary_marker](const auto& wall) {
            return wall.boundary_marker == boundary_marker;
          });
      return found != field_interface.walls.end() ? &*found : nullptr;
    };
    const bool has_accepted_stage_wall = std::any_of(
        field_interface.walls.begin(),
        field_interface.walls.end(),
        [](const auto& wall) {
          return wall.source == LevelSetWallContactSource::AcceptedStage;
        });

    if (has_accepted_stage_wall) {
      std::map<int, std::size_t> local_rule_count_by_wall;
      std::vector<svmp::FE::level_set::LevelSetContactCellConstraint>
          declaration_constraints;
      bool local_constraints_valid = true;
      for (const auto& constraint : accepted_stage_constraints) {
        if (constraint.interface_marker !=
            field_interface.interface_marker) {
          continue;
        }
        const auto* wall = find_wall(constraint.boundary_marker);
        const bool accepted_stage_wall =
            wall != nullptr &&
            wall->source == LevelSetWallContactSource::AcceptedStage;
        local_constraints_valid =
            accepted_stage_wall &&
            constraint.parent_cell_global_id !=
                svmp::FE::INVALID_GLOBAL_INDEX &&
            constraint.geometry_revision ==
                field_interface.accepted_stage_geometry_revision &&
            local_constraints_valid;
        if (!accepted_stage_wall ||
            constraint.parent_cell_global_id ==
                svmp::FE::INVALID_GLOBAL_INDEX ||
            constraint.geometry_revision !=
                field_interface.accepted_stage_geometry_revision) {
          continue;
        }
        declaration_constraints.push_back(constraint);
      }
      if (globalMinDouble(local_constraints_valid ? 1.0 : 0.0, comm) !=
          1.0) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Wall-aware level-set maintenance rejected a captured contact constraint that does not match its accepted stage.");
      }
      declaration_constraints = canonicalizeAcceptedContactConstraints(
          std::move(declaration_constraints),
          comm,
          "Accepted contact-stage wall-aware maintenance");
      for (const auto& constraint : declaration_constraints) {
        local_constraints.push_back(constraint);
        ++local_rule_count_by_wall[constraint.boundary_marker];
      }
      for (const auto& wall : field_interface.walls) {
        if (wall.source != LevelSetWallContactSource::AcceptedStage) {
          continue;
        }
        const auto global_rule_count = globalSumSize(
            local_rule_count_by_wall[wall.boundary_marker], comm);
        if (wall.accepted_stage_has_owned_contact !=
            (global_rule_count > 0u)) {
          throw std::runtime_error(
              "[svMultiPhysics::Application] Wall-aware level-set maintenance contact-rule coverage disagrees with the accepted dynamic wall state for boundary marker " +
              std::to_string(wall.boundary_marker) + ".");
        }
      }
    }

    // The interface's agreed snapshot: present, of one revision and stored
    // on every rank, and every snapshot current.
    const auto& snapshot = agreedInterfaceSnapshot(
        *context,
        system.meshAccess(),
        field_interface.interface_marker,
        comm,
        {.missing =
             "[svMultiPhysics::Application] Wall-aware level-set maintenance is missing the authoritative snapshot for interface marker {}.",
         .revision_differs =
             "[svMultiPhysics::Application] Wall-aware level-set maintenance found different geometry revisions across ranks for interface marker {}.",
         .revision_detail = false,
         .storage_incomplete =
             "[svMultiPhysics::Application] Wall-aware level-set maintenance found incomplete snapshot storage for interface marker {}.",
         .stale =
             "[svMultiPhysics::Application] Wall-aware level-set maintenance rejected a stale geometry snapshot for interface marker {}."});
    const auto snapshot_revision =
        context->levelSetGeometrySnapshotRevisionForMarker(
            field_interface.interface_marker);
    const bool local_snapshot_matches_declaration =
        snapshot.revision().complete() &&
        snapshot.revision().interface_marker ==
            field_interface.interface_marker &&
        snapshot.revision().snapshot_revision_key == snapshot_revision;
    if (globalMinDouble(local_snapshot_matches_declaration ? 1.0 : 0.0,
                        comm) != 1.0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Wall-aware level-set maintenance snapshot provenance does not match interface marker " +
          std::to_string(field_interface.interface_marker) + ".");
    }
    for (const auto& wall : field_interface.walls) {
      if (wall.source != LevelSetWallContactSource::EndpointSnapshot) {
        continue;
      }
      const int boundary_marker = wall.boundary_marker;
      const auto snapshot_constraints = snapshotContactRuleConstraints(
          snapshot,
          field_interface.interface_marker,
          std::span<const int>(&boundary_marker, 1u),
          snapshot_revision,
          comm,
          {.parent_identity =
               "[svMultiPhysics::Application] Wall-aware level-set maintenance found a contact rule without a partition-independent parent identity.",
           .stale_rule =
               "[svMultiPhysics::Application] Wall-aware level-set maintenance rejected a prescribed-angle contact rule with incomplete or stale provenance",
           .canonical_source =
               "Prescribed wall-aware level-set maintenance"});
      local_constraints.insert(
          local_constraints.end(),
          snapshot_constraints.begin(),
          snapshot_constraints.end());
    }
  }
  return canonicalizeAcceptedContactConstraints(
      std::move(local_constraints),
      comm,
      "Wall-aware level-set maintenance");
}

std::vector<svmp::FE::level_set::LevelSetContactCellConstraint>
captureAcceptedStageBoundaryConstraints(
    const svmp::FE::systems::FESystem& system,
    std::span<const FunctionalGroupDeclaration> declarations,
    std::span<const FunctionalGroupRecord> stage_records)
{
  const auto* store = system.findAttachment<FunctionalGroupStore>();
  if (store == nullptr || !store->texts.has_value()) {
    throw std::invalid_argument(
        "captureAcceptedStageBoundaryConstraints: the system's functional "
        "groups hold no owner's data.");
  }
  const auto& data = store->texts->stage_constraints;
  const auto constrained = [&data](const GroupBoundaryDeclaration& boundary) {
    return (boundary.tags & data.boundary_tags) != 0u;
  };
  std::vector<svmp::FE::level_set::LevelSetContactCellConstraint> captured;
  const auto comm = systems::activeCollectiveCommunicator(system);
  const auto* context = system.cutIntegrationContext();
  if (systems::collectiveMinDouble(context != nullptr ? 1.0 : 0.0, comm) !=
      1.0) {
    throw std::runtime_error(data.context_missing);
  }
  bool local_snapshots_current = true;
  try {
    context->assertAllLevelSetGeometrySnapshotsCurrent(system.meshAccess());
  } catch (const std::exception&) {
    local_snapshots_current = false;
  }
  if (systems::collectiveMinDouble(local_snapshots_current ? 1.0 : 0.0,
                                   comm) != 1.0) {
    throw std::runtime_error(data.snapshot_stale);
  }
  // The own stage block of each stage-only record that carries one, by its
  // interface marker.
  std::map<int, const AcceptedInterfaceStage*> stage_by_interface;
  bool local_stage_map_valid = true;
  for (const auto& record : stage_records) {
    const auto* stage = ownStage(record);
    if (stage == nullptr) {
      continue;
    }
    const int marker = stage->geometry_revision.interface_marker;
    local_stage_map_valid =
        marker >= 0 && stage_by_interface.emplace(marker, stage).second &&
        local_stage_map_valid;
  }
  if (systems::collectiveMinDouble(local_stage_map_valid ? 1.0 : 0.0,
                                   comm) != 1.0) {
    throw std::runtime_error(data.stage_markers);
  }

  for (const auto& declaration : declarations) {
    if (std::none_of(declaration.boundaries.begin(),
                     declaration.boundaries.end(),
                     constrained)) {
      continue;
    }
    const int interface_marker = declaration.interface.interface_marker;
    const auto stage_it = stage_by_interface.find(interface_marker);
    const bool local_stage_available = stage_it != stage_by_interface.end();
    if (systems::collectiveMinDouble(local_stage_available ? 1.0 : 0.0,
                                     comm) != 1.0) {
      throw std::runtime_error(RecordValues::instanceText(
          data.stage_missing, std::to_string(interface_marker)));
    }
    const auto& stage = *stage_it->second;
    const auto snapshot_revision =
        stage.geometry_revision.snapshot_revision_key;
    const auto found =
        context->levelSetGeometrySnapshotForRevision(snapshot_revision);
    if (systems::collectiveMinDouble(found != nullptr ? 1.0 : 0.0, comm) !=
        1.0) {
      throw std::runtime_error(RecordValues::instanceText(
          data.stage_snapshot_missing, std::to_string(interface_marker)));
    }
    const auto& snapshot = *found;
    const bool local_revision_valid =
        stage.geometry_revision.complete() &&
        snapshot.revision().snapshot_revision_key == snapshot_revision &&
        snapshot.revision().interface_marker == interface_marker;
    if (systems::collectiveMinDouble(local_revision_valid ? 1.0 : 0.0,
                                     comm) != 1.0) {
      throw std::runtime_error(data.stage_snapshot_provenance);
    }

    std::vector<int> boundary_markers;
    for (const auto& boundary : declaration.boundaries) {
      if (constrained(boundary)) {
        boundary_markers.push_back(boundary.marker);
      }
    }
    std::sort(boundary_markers.begin(), boundary_markers.end());
    boundary_markers.erase(
        std::unique(boundary_markers.begin(), boundary_markers.end()),
        boundary_markers.end());
    const auto group_constraints = snapshotContactRuleConstraints(
        snapshot, interface_marker, boundary_markers, snapshot_revision, comm,
        data.rules);
    captured.insert(captured.end(),
                    group_constraints.begin(),
                    group_constraints.end());
  }
  return captured;
}

} // namespace level_set
} // namespace FE
} // namespace svmp
