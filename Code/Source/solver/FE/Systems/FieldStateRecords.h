/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_SYSTEMS_FIELD_STATE_RECORDS_H
#define SVMP_FE_SYSTEMS_FIELD_STATE_RECORDS_H

/**
 * @file FieldStateRecords.h
 * @brief Partition-independent files of the coefficient vectors of an FESystem.
 *
 * A field-state record set stores named coefficient vectors of an FESystem (for
 * example every level of a time history) keyed by persistent mesh identity
 * instead of DOF numbers, so that it can be read back on another DOF numbering
 * or another number of ranks.
 *
 * Key of a record: one record per (field, entity, phase) holds every DOF of the
 * entity that the writing rank owns:
 *  - entity kind and identity: a vertex gid, the two vertex gids of an edge, the
 *    sorted vertex gids of a face, a cell gid, or (Global, 0) for a global field;
 *  - phase: reserved for the side or region of a cut cell (written 0);
 *  - basis version: a fingerprint of the field's space and basis (per record, so
 *    that a later change of basis on part of the mesh needs no format change);
 *  - frame: the writer's vertex gids in the order of the entity's DOF list
 *    (faces and cells with more than one mode per component);
 *  - slots: positions in the entity's DOF list (component-major), with one
 *    value per slot and named level.
 * A reader whose entity lists its vertices in another order (a permuted cell
 * or face) maps the modes through the reference-element symmetry between the
 * two frames. Values are copied, never recombined, so the restored vectors do
 * not depend on the number of ranks that read them.
 *
 * Layout on disk: a directory with one binary part per writing rank
 * (`part-<rank>.bin`) and a text `manifest` (written last, with a checksum
 * of its body). A write goes to `<directory>.partial` and replaces
 * `<directory>` by renames only when complete, so a failed write leaves the
 * previous checkpoint of that directory intact.
 *
 * PersistentRowIdentity states the persistent identity of every row for a
 * support whose rows are not mesh entities: the owner of the support keys the
 * rows itself, and a time-history packet (TimeHistoryCheckpoint.h) restores
 * values by those keys.
 */

#include "Core/Types.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace backends {
class GenericVector;
}
namespace systems {

class FESystem;

/// A named coefficient vector to write (FE global numbering of the system).
struct FieldStateLevel {
    std::string name;
    const backends::GenericVector* vector{nullptr};
};

/// A named coefficient vector to fill on read (owned entries are set and the
/// ghosts updated).
struct FieldStateTarget {
    std::string name;
    backends::GenericVector* vector{nullptr};
};

struct FieldStateFieldEntry {
    std::string name;
    std::uint64_t basis_version{0};
    int components{0};
    std::string signature{};
};

struct FieldStatePartEntry {
    std::uint64_t records{0};
    std::uint64_t bytes{0};
    std::uint64_t checksum{0};
};

/// The text manifest of a record set.
struct FieldStateManifest {
    int format_version{0};
    int writer_ranks{0};
    std::string id_source{};
    std::uint64_t connectivity_fingerprint{0};
    std::uint64_t geometry_fingerprint{0};
    std::uint64_t slot_count{0};
    std::vector<FieldStateFieldEntry> fields{};
    std::vector<std::string> levels{};
    std::vector<FieldStatePartEntry> parts{};
    std::vector<std::pair<std::string, std::string>> metadata{};

    /// The value of a metadata key, or nullptr.
    [[nodiscard]] const std::string* find(std::string_view key) const;
    /// The value of a metadata key; throws when it is missing.
    [[nodiscard]] const std::string& at(std::string_view key) const;
};

/**
 * @brief Write named coefficient vectors of @p system to @p directory (collective).
 *
 * Every vector must have the system's DOF count and the same owned rows. The
 * system must keep no state outside its unknown vector that a restart would
 * need (auxiliary state, a material-state provider, global-kernel state,
 * bordered global fields, bound mesh-motion fields, a cut-integration
 * context): such systems are refused, as are local (non-persistent) entity
 * ids under MPI. @p metadata is stored verbatim in the manifest (keys and values
 * without line breaks; keys without blanks).
 */
void writeFieldStateRecords(const FESystem& system,
                            const std::filesystem::path& directory,
                            std::span<const FieldStateLevel> levels,
                            std::span<const std::pair<std::string, std::string>> metadata);

/**
 * @brief Read and validate the manifest of @p directory against @p system (collective).
 *
 * Refuses a different set of unknown fields, a field whose space or basis
 * differs, and a mesh whose connectivity or geometry fingerprint differs.
 */
[[nodiscard]] FieldStateManifest readFieldStateManifest(const FESystem& system,
                                                        const std::filesystem::path& directory);

/**
 * @brief Fill @p targets from the records of @p directory (collective).
 *
 * The targets are written only after every rank has found exactly one value
 * for each owned DOF and every record has been used; otherwise all ranks
 * throw and the targets are unchanged.
 */
void readFieldStateRecords(const FESystem& system,
                           const std::filesystem::path& directory,
                           const FieldStateManifest& manifest,
                           std::span<const FieldStateTarget> targets);

/// Values of a named level at a rank's owned rows (backend-free form).
struct FieldStateValues {
    std::string name;
    std::span<const Real> values;
};

/// Storage for a named level at a rank's owned rows (backend-free form).
struct FieldStateOutput {
    std::string name;
    std::span<Real> values;
};

/**
 * @brief writeFieldStateRecords() for values given at @p owned_rows (FE global
 * numbering; the rows of all ranks must cover every DOF exactly once).
 */
void writeFieldStateRecords(const FESystem& system,
                            const std::filesystem::path& directory,
                            std::span<const GlobalIndex> owned_rows,
                            std::span<const FieldStateValues> levels,
                            std::span<const std::pair<std::string, std::string>> metadata);

/// readFieldStateRecords() into values at @p owned_rows.
void readFieldStateRecords(const FESystem& system,
                           const std::filesystem::path& directory,
                           const FieldStateManifest& manifest,
                           std::span<const GlobalIndex> owned_rows,
                           std::span<const FieldStateOutput> outputs);

/// The checksum of a manifest body (every line before its `checksum` line),
/// for tools that edit a manifest on purpose.
[[nodiscard]] std::uint64_t fieldStateManifestChecksum(std::string_view manifest_body);

/// Hex-float text of a double (exact round trip), and its inverse.
[[nodiscard]] std::string fieldStateDoubleText(double value);
[[nodiscard]] double fieldStateDoubleFromText(std::string_view text);

/// Persistent keys of 64-bit words, each with the rows of an FESystem that it identifies.
using PersistentRowKeys = std::vector<std::pair<std::vector<std::uint64_t>, std::vector<GlobalIndex>>>;

/**
 * @brief The persistent identity of every row of an FESystem, stated by the owner of the rows' support, so that
 * values can be restored on another field numbering, row numbering or number of ranks
 * (timestepping::writeTimeHistoryPacket, readTimeHistoryPacket).
 *
 * The providers are collective: each use calls support, restricted_rows and other_rows once each, in this order, on
 * every rank, and every rank must receive the same result. Together the keys identify every row exactly once. A
 * packet holds the keys but not the number of rows under each key, so the providers fix that number: every key of
 * one provider has the same number of words, every key of restricted_rows the same number of rows, and every key of
 * other_rows one row.
 */
struct PersistentRowIdentity {
    /// The restricted fields, each with whether EndpointAlgebraicFields (StageEndpointMap.h) must declare it
    /// algebraic; the system must hold that declaration.
    std::vector<std::pair<FieldId, bool>> restricted_fields{};
    /// The identity words of the rows' support.
    std::function<std::vector<std::uint64_t>()> support{};
    /// Groups of rows of the restricted fields, each under its key, in the owner's order.
    std::function<PersistentRowKeys()> restricted_rows{};
    /// Every other row under a key whose first word is the FieldId of the row's field, or the maximum word for a row
    /// of no field.
    std::function<PersistentRowKeys()> other_rows{};
};

} // namespace systems
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_SYSTEMS_FIELD_STATE_RECORDS_H
