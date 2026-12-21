/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_TIME_HISTORY_CHECKPOINT_H
#define SVMP_FE_TIMESTEPPING_TIME_HISTORY_CHECKPOINT_H

/**
 * @file TimeHistoryCheckpoint.h
 * @brief Checkpoint and restart of a time-dependent FE state, on any number of ranks.
 *
 * A checkpoint holds the accepted state a TimeLoop continues from: every
 * TimeHistory level (u, u_prev1..u_prevD and, when present, the carried rates
 * uDot and uDDot) as partition-independent field-state records
 * (Systems/FieldStateRecords.h), the time, step size, previous step sizes and
 * step index, the loop's next step size and order, the step controller's
 * state, and a signature of the time integrator. A run restarted from it on
 * the same number of ranks continues bit for bit as the uninterrupted run; on
 * another number of ranks the restored state is the same and only the solves
 * see the rank count.
 *
 * Write it from TimeLoopCallbacks::on_step_completed. Restart with the same
 * TimeLoopOptions (scheme, controller, t_end, max_steps) after
 * readTimeHistoryCheckpoint() and set `t0` and `dt` from its result.
 *
 * A time-history packet (writeTimeHistoryPacket, readTimeHistoryPacket) holds
 * the same history as one word stream, every rank the same words, for a support
 * whose rows are not the mesh entities of FieldStateRecords: the owner of the
 * support identifies every row by a persistent key through collective
 * providers, and the packet copies values from row to row, never recombined.
 */

#include "Systems/FieldStateRecords.h"
#include "TimeStepping/TimeLoop.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace svmp {
namespace FE {
namespace systems {
class TransientSystem;
}
namespace timestepping {

struct TimeHistoryResume {
    double t0{0.0};      ///< the accepted time to put in TimeLoopOptions::t0
    double dt{0.0};      ///< the next step size to put in TimeLoopOptions::dt
    int step_index{0};   ///< accepted steps of the restored history
};

/// The name a checkpoint records for @p scheme ("BackwardEuler", "BDF2", ..., "CG"); "unknown" otherwise.
[[nodiscard]] std::string_view schemeName(SchemeKind scheme) noexcept;

/**
 * @brief Canonical description of the time integration a checkpoint depends on.
 *
 * The scheme with its parameters, the system's temporal order, the integrator
 * a one-step scheme takes from the transient system, and the step controller's
 * signature. A restart refuses a different signature.
 */
[[nodiscard]] std::string integratorSignature(const systems::TransientSystem& transient,
                                              const TimeLoopOptions& options);

/**
 * @brief Whether a record that keeps only a scheme word and a spectral radius was written with @p options.
 *
 * Compares through the per-scheme switch of integratorSignature: the scheme words must be equal, and every
 * option of the scheme's restart identity must be the spectral radius and equal (==) to the recorded one, so
 * -0 equals +0 and NaN never matches.  Schemes whose identity holds other options (theta, TRBDF2, Newmark,
 * the collocation schemes) are refused, because two words cannot identify them; the integrator name of the
 * one-step schemes is not recorded and not compared.  A record written from integratorIdentityWords compares
 * through integratorIdentityWordsMatch, which identifies every scheme.
 */
[[nodiscard]] bool integratorWordsMatch(const TimeLoopOptions& options,
                                        std::uint64_t recorded_scheme,
                                        double recorded_spectral_radius) noexcept;

/**
 * @brief The words that identify the integrator of @p options in a persisted record.
 *
 * The scheme word (the SchemeKind value), then one canonical word (Core/WordDigest.h) per option of the
 * scheme's restart identity, in signature order, through the per-scheme switch of integratorSignature: a real
 * option by its IEEE bits, an integral or enumeration option sign-extended.  As in integratorWordsMatch, the
 * integrator name of the one-step schemes is not part of the words, and neither are the system's temporal
 * order and the step controller, which a record keeps or checks on its own.
 */
[[nodiscard]] std::vector<std::uint64_t> integratorIdentityWords(const TimeLoopOptions& options);

/**
 * @brief Whether @p recorded, written by integratorIdentityWords, identifies the integrator of @p options.
 *
 * The scheme words must be equal and @p recorded must hold exactly one word per option of the scheme's
 * identity.  A real option compares by value (==), so -0 equals +0 and NaN never matches, as in
 * integratorWordsMatch; any other option compares by its word.
 */
[[nodiscard]] bool integratorIdentityWordsMatch(const TimeLoopOptions& options,
                                                std::span<const std::uint64_t> recorded);

/**
 * @brief Write the accepted state of @p history to @p directory (collective).
 *
 * @p next is the StepResume that TimeLoopCallbacks::on_step_completed passes.
 * Refuses Newton extensions with initializers (their consumption is not
 * recorded) and every system state that FieldStateRecords refuses.
 */
void writeTimeHistoryCheckpoint(const systems::TransientSystem& transient,
                                const TimeHistory& history,
                                const TimeLoopOptions& options,
                                const StepResume& next,
                                const std::filesystem::path& directory);

/**
 * @brief Restore @p history and the step controller of @p options from @p directory (collective).
 *
 * @p history must have the checkpoint's depth (TimeHistory::allocate with the
 * system's DOF count); its vectors are replaced only when every check passes:
 * the same unknown fields, spaces and mesh, the same integrator signature,
 * depth and rate storage, and one value for every DOF.
 */
[[nodiscard]] TimeHistoryResume readTimeHistoryCheckpoint(const systems::TransientSystem& transient,
                                                          const backends::BackendFactory& factory,
                                                          TimeHistory& history,
                                                          const TimeLoopOptions& options,
                                                          const std::filesystem::path& directory);

/**
 * @brief The texts of a time-history packet, supplied by the packet's owner as data.
 *
 * A "_label" member names a collective phase or a rank agreement; write_size is the text of the
 * std::length_error of a packet too large to hold; every other member is the text of a std::invalid_argument.
 * Each must outlive the call that uses it.
 */
struct TimeHistoryPacketTexts {
    // The rows (both directions)
    std::string_view rows_label;   ///< identify every row of the packet and form the identity words
    std::string_view rows_fields;  ///< a restricted field's algebraic endpoint declaration is not the stated one
    std::string_view rows_space;   ///< a field has no function space
    std::string_view rows_repeated; ///< a row is out of range or identified twice
    std::string_view rows_missing; ///< a row is not identified
    std::string_view clock;        ///< the clock or a step interval is invalid
    // writeTimeHistoryPacket
    std::string_view write_label;           ///< check the slots and form the clock words
    std::string_view write_slots;           ///< no previous slot, intervals not one per previous slot, or one rate only
    std::string_view write_slot_size;       ///< a slot does not have one entry per row
    std::string_view write_size;            ///< std::length_error: the packet cannot be held
    std::string_view write_agreement_label; ///< agreement of the identity and clock words before the slots are read
    std::string_view write_disagreement;    ///< that agreement fails
    // readTimeHistoryPacket
    std::string_view read_agreement_label; ///< agreement of the received words
    std::string_view read_disagreement;    ///< that agreement fails
    std::string_view read_check_label;     ///< check the version word and the digest
    std::string_view read_check;           ///< another version word, or a digest that does not match
    std::string_view read_validate_label;  ///< compare the identity words and read the clock header
    std::string_view read_identity;        ///< another support, field schema, basis or row identity
    std::string_view read_clock_header;    ///< the clock header is invalid
    std::string_view read_count;           ///< the payload is not one value per row and slot
    std::string_view read_allocate_label;  ///< allocate the receiving history and set its clock
    // The receiving history's vectors
    std::string_view receiving_label;               ///< check the receiving vectors' layouts
    std::string_view receiving_rows;                ///< owned rows not ordered, unique and in range
    std::string_view receiving_layouts;             ///< the vectors' local layouts differ
    std::string_view receiving_view;                ///< no assembly view and an incomplete local span
    std::string_view receiving_communication_label; ///< agreement of the vectors' communication words
    std::string_view receiving_communication;       ///< that agreement fails
    std::string_view receiving_owners;              ///< the owned rows do not add up to one owner per row
    std::string_view receiving_ownership_label;     ///< gather the owned rows
    std::string_view receiving_coverage_label;      ///< check the gathered rows
    std::string_view receiving_multiple_owners;     ///< a row has more than one owner
};

/**
 * @brief The words of a time-history packet of @p history on @p system (collective; every rank receives them).
 *
 * The words are, in order: the version word; the support's identity words; the row count; the field schema (every
 * unknown field in name order with its name, participant, block, its place in @p identity's restricted fields, its
 * algebraic endpoint declaration, scope, space and basis identity); the count and keys of the restricted rows in
 * their order; the count and keys of the other rows in key order; the depth, rate flag, step index, time, step,
 * previous step and step intervals; one payload per slot in TimeHistory::forEachSlot order, row after row in key
 * order; and a digest of every word before it.
 *
 * The owner of the support identifies the rows through @p identity (systems::PersistentRowIdentity); the packet
 * calls its providers once each, in their order, before it forms the rows, and checks each restricted field's stated
 * algebraic endpoint declaration against the system's. In each key of the other rows the packet writes the field's
 * place in the name-ordered schema in place of the FieldId, so the key survives another field numbering. The history
 * needs at least one previous slot, one step interval per previous slot, the rate and the second rate together, and
 * a valid clock. Every rank throws with @p texts when a check fails on a rank, or when the identity and clock words
 * differ across ranks.
 */
[[nodiscard]] std::vector<std::uint64_t> writeTimeHistoryPacket(const systems::FESystem& system,
                                                                const TimeHistory& history,
                                                                const systems::PersistentRowIdentity& identity,
                                                                const TimeHistoryPacketTexts& texts);

/**
 * @brief The history of a time-history packet on the receiving @p system (collective).
 *
 * Every rank must pass the same @p words. The receiving system identifies its rows through @p identity, as
 * writeTimeHistoryPacket does; the packet's identity words must equal the receiving ones (the same support, field
 * schema, basis and row keys), so each value goes to the row of its key. The history is allocated by the vector
 * allocation factory of @p factory (BackendFactory::requireCompatibleVectorCreation) with the packet's depth, rates
 * and clock; its vectors must have exactly one backend owner per row, the same local layout and the same
 * communication on every rank. Every rank throws with @p texts when a check fails on a rank.
 */
[[nodiscard]] TimeHistory readTimeHistoryPacket(const systems::FESystem& system,
                                                const backends::BackendFactory& factory,
                                                const systems::PersistentRowIdentity& identity,
                                                std::span<const std::uint64_t> words,
                                                const TimeHistoryPacketTexts& texts);

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_TIME_HISTORY_CHECKPOINT_H
