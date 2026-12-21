/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "TimeStepping/TimeHistoryCheckpoint.h"

#include "Backends/Interfaces/GenericVector.h"
#include "Basis/BasisFunction.h"
#include "Core/FEException.h"
#include "Core/WordDigest.h"
#include "Dofs/DofHandler.h"
#include "Spaces/FunctionSpace.h"
#include "Systems/FESystem.h"
#include "Systems/FieldStateRecords.h"
#include "Systems/StageEndpointMap.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemsExceptions.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace timestepping {

namespace {

using systems::fieldStateDoubleFromText;
using systems::fieldStateDoubleText;

std::string levelName(int k)
{
    return "u_prev" + std::to_string(k);
}

std::string joinNumbers(const std::vector<double>& values)
{
    if (values.empty()) {
        return "-";
    }
    std::string out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        out += (i ? " " : "") + fieldStateDoubleText(values[i]);
    }
    return out;
}

// Manifest values, each parsed with a message that names its key.
const std::string& metaText(const systems::FieldStateManifest& m, const char* key)
{
    const auto* v = m.find(key);
    FE_THROW_IF(v == nullptr, InvalidArgumentException,
                std::string("TimeHistoryCheckpoint: the checkpoint manifest has no '") + key + "' entry");
    return *v;
}

double metaDouble(const systems::FieldStateManifest& m, const char* key)
{
    const auto& text = metaText(m, key);
    double value = 0.0;
    try {
        value = fieldStateDoubleFromText(text);
    } catch (const std::exception&) {
        FE_THROW(InvalidArgumentException, std::string("TimeHistoryCheckpoint: manifest entry '") + key +
                                               "' is not a number: '" + text + "'");
    }
    FE_THROW_IF(!std::isfinite(value), InvalidArgumentException,
                std::string("TimeHistoryCheckpoint: manifest entry '") + key + "' is not finite: '" + text + "'");
    return value;
}

int metaInt(const systems::FieldStateManifest& m, const char* key)
{
    const auto& text = metaText(m, key);
    std::size_t used = 0;
    int value = 0;
    try {
        value = std::stoi(text, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    FE_THROW_IF(text.empty() || used != text.size(), InvalidArgumentException,
                std::string("TimeHistoryCheckpoint: manifest entry '") + key + "' is not an integer: '" + text + "'");
    return value;
}

std::vector<double> metaNumbers(const systems::FieldStateManifest& m, const char* key)
{
    const auto& text = metaText(m, key);
    std::vector<double> out;
    if (text == "-") {
        return out;
    }
    std::istringstream is(text);
    std::string token;
    while (is >> token) {
        try {
            out.push_back(fieldStateDoubleFromText(token));
        } catch (const std::exception&) {
            FE_THROW(InvalidArgumentException, std::string("TimeHistoryCheckpoint: manifest entry '") + key +
                                                   "' holds '" + token + "', which is not a number");
        }
    }
    return out;
}

/// Copy owned entries from @p source (same owned rows) and refresh ghosts.
void copyAcrossLayouts(backends::GenericVector& destination, backends::GenericVector& source)
{
    const auto rows = destination.ownedGlobalRows();
    FE_THROW_IF(rows != source.ownedGlobalRows(), systems::InvalidStateException,
                "TimeHistoryCheckpoint: staging and history vectors own different rows");
    backends::copyOwnedEntriesBetweenLayouts(destination, source, rows);
    destination.updateGhosts();
}

/**
 * The one per-scheme switch of an integrator's restart identity, shared by the signature text and the word
 * comparison.  In signature order it calls option(key, member) for every option of options.scheme, with a
 * pointer to its TimeLoopOptions member, and integrator_name() where the identity names the integrator that the
 * transient system supplies.
 */
template <class IntegratorName, class Option>
void visitIntegratorIdentity(const TimeLoopOptions& options, IntegratorName&& integrator_name, Option&& option)
{
    switch (options.scheme) {
        case SchemeKind::BackwardEuler:
        case SchemeKind::DG0:
            integrator_name();
            break;
        case SchemeKind::ThetaMethod:
            option(std::string_view{"theta"}, &TimeLoopOptions::theta);
            break;
        case SchemeKind::TRBDF2:
            option(std::string_view{"gamma"}, &TimeLoopOptions::trbdf2_gamma);
            break;
        case SchemeKind::GeneralizedAlpha:
            option(std::string_view{"rho_inf"}, &TimeLoopOptions::generalized_alpha_rho_inf);
            break;
        case SchemeKind::Newmark:
            option(std::string_view{"beta"}, &TimeLoopOptions::newmark_beta);
            option(std::string_view{"gamma"}, &TimeLoopOptions::newmark_gamma);
            break;
        case SchemeKind::DG1:
        case SchemeKind::DG:
        case SchemeKind::CG1:
        case SchemeKind::CG2:
        case SchemeKind::CG:
            option(std::string_view{"dg_degree"}, &TimeLoopOptions::dg_degree);
            option(std::string_view{"cg_degree"}, &TimeLoopOptions::cg_degree);
            option(std::string_view{"collocation"}, &TimeLoopOptions::collocation_solve);
            option(std::string_view{"outer_iterations"}, &TimeLoopOptions::collocation_max_outer_iterations);
            option(std::string_view{"outer_tolerance"}, &TimeLoopOptions::collocation_outer_tolerance);
            break;
        case SchemeKind::BDF2:
        case SchemeKind::VSVO_BDF:
            break;
    }
}

} // namespace

std::string_view schemeName(SchemeKind scheme) noexcept
{
    switch (scheme) {
        case SchemeKind::BackwardEuler: return "BackwardEuler";
        case SchemeKind::BDF2: return "BDF2";
        case SchemeKind::ThetaMethod: return "ThetaMethod";
        case SchemeKind::TRBDF2: return "TRBDF2";
        case SchemeKind::GeneralizedAlpha: return "GeneralizedAlpha";
        case SchemeKind::Newmark: return "Newmark";
        case SchemeKind::VSVO_BDF: return "VSVO_BDF";
        case SchemeKind::DG0: return "DG0";
        case SchemeKind::DG1: return "DG1";
        case SchemeKind::DG: return "DG";
        case SchemeKind::CG1: return "CG1";
        case SchemeKind::CG2: return "CG2";
        case SchemeKind::CG: return "CG";
    }
    return "unknown";
}

std::string integratorSignature(const systems::TransientSystem& transient, const TimeLoopOptions& options)
{
    std::ostringstream os;
    os << "scheme=" << schemeName(options.scheme);
    visitIntegratorIdentity(
        options,
        [&] { os << ";integrator=" << transient.integrator().name(); },
        [&](std::string_view key, auto member) {
            os << ';' << key << '=';
            if constexpr (std::is_same_v<decltype(member), double TimeLoopOptions::*>) {
                os << fieldStateDoubleText(options.*member);
            } else {
                os << static_cast<int>(options.*member);
            }
        });
    os << ";temporal_order=" << transient.system().temporalOrder();
    os << ";controller=" << (options.step_controller ? options.step_controller->checkpointSignature() : "fixed");
    auto text = os.str();
    for (auto& c : text) {
        if (c == '\n' || c == '\r') {
            c = ' ';
        }
    }
    return text;
}

bool integratorWordsMatch(const TimeLoopOptions& options,
                          std::uint64_t recorded_scheme,
                          double recorded_spectral_radius) noexcept
{
    if (recorded_scheme != static_cast<std::uint64_t>(options.scheme)) {
        return false;
    }
    // The record keeps no integrator name, so the name mark compares nothing, as before; an option other than
    // the spectral radius cannot be identified by the two recorded words.
    bool match = true;
    visitIntegratorIdentity(
        options,
        [] {},
        [&](std::string_view, auto member) {
            if constexpr (std::is_same_v<decltype(member), double TimeLoopOptions::*>) {
                if (member == &TimeLoopOptions::generalized_alpha_rho_inf) {
                    match = match && options.*member == recorded_spectral_radius;
                    return;
                }
            }
            match = false;
        });
    return match;
}

std::vector<std::uint64_t> integratorIdentityWords(const TimeLoopOptions& options)
{
    CanonicalWords words;
    appendCanonicalSignExtended(words, options.scheme);
    visitIntegratorIdentity(
        options,
        [] {},
        [&](std::string_view, auto member) {
            if constexpr (std::is_same_v<decltype(member), double TimeLoopOptions::*>) {
                appendCanonicalReal(words, options.*member);
            } else {
                appendCanonicalSignExtended(words, options.*member);
            }
        });
    return words;
}

bool integratorIdentityWordsMatch(const TimeLoopOptions& options, std::span<const std::uint64_t> recorded)
{
    const auto issued = integratorIdentityWords(options);
    if (recorded.size() != issued.size() || recorded.front() != issued.front()) {
        return false;
    }
    // Option i of the switch is word i + 1 of both lists.
    std::size_t word = 0;
    bool match = true;
    visitIntegratorIdentity(
        options,
        [] {},
        [&](std::string_view, auto member) {
            ++word;
            if constexpr (std::is_same_v<decltype(member), double TimeLoopOptions::*>) {
                match = match && std::bit_cast<double>(recorded[word]) == options.*member;
            } else {
                match = match && recorded[word] == issued[word];
            }
        });
    return match;
}

void writeTimeHistoryCheckpoint(const systems::TransientSystem& transient,
                                const TimeHistory& history,
                                const TimeLoopOptions& options,
                                const StepResume& next,
                                const std::filesystem::path& directory)
{
    for (const auto& initializer : options.newton.extensions.initializers) {
        FE_THROW_IF(initializer && initializer->enabled(), InvalidArgumentException,
                    "TimeHistoryCheckpoint: the Newton solve has enabled initializers, whose consumption a "
                    "checkpoint does not record");
    }
    FE_THROW_IF(options.step_controller && options.step_controller->checkpointSignature().empty(),
                InvalidArgumentException,
                "TimeHistoryCheckpoint: the step controller does not describe its checkpoint state "
                "(StepController::checkpointSignature/checkpointState/restoreCheckpointState); a restart could lose "
                "its state");
    FE_THROW_IF(history.hasUDotState() != history.hasUDDotState(), InvalidArgumentException,
                "TimeHistoryCheckpoint: a history with only one of uDot and uDDot cannot be checkpointed");

    std::vector<systems::FieldStateLevel> levels;
    history.forEachSlot([&](TimeHistorySlot slot, const backends::GenericVector& vector) {
        using Kind = TimeHistorySlot::Kind;
        levels.push_back({slot.kind == Kind::Current    ? std::string("u")
                          : slot.kind == Kind::Previous ? levelName(slot.previous)
                          : slot.kind == Kind::Rate     ? std::string("u_dot")
                                                        : std::string("u_ddot"),
                          &vector});
    });

    const auto dt_history = history.dtHistory();
    std::vector<std::pair<std::string, std::string>> meta;
    meta.emplace_back("time", fieldStateDoubleText(history.time()));
    meta.emplace_back("dt", fieldStateDoubleText(history.dt()));
    meta.emplace_back("dt_prev", fieldStateDoubleText(history.dtPrev()));
    meta.emplace_back("dt_history", joinNumbers(std::vector<double>(dt_history.begin(), dt_history.end())));
    meta.emplace_back("step_index", std::to_string(history.stepIndex()));
    meta.emplace_back("history_depth", std::to_string(history.historyDepth()));
    meta.emplace_back("has_rates", history.hasUDotState() ? "1" : "0");
    meta.emplace_back("next_dt", fieldStateDoubleText(next.next_dt));
    meta.emplace_back("next_order", std::to_string(next.next_order));
    meta.emplace_back("integrator", integratorSignature(transient, options));
    meta.emplace_back("controller_state",
                      joinNumbers(options.step_controller ? options.step_controller->checkpointState()
                                                          : std::vector<double>{}));
    systems::writeFieldStateRecords(transient.system(), directory, levels, meta);
}

TimeHistoryResume readTimeHistoryCheckpoint(const systems::TransientSystem& transient,
                                            const backends::BackendFactory& factory,
                                            TimeHistory& history,
                                            const TimeLoopOptions& options,
                                            const std::filesystem::path& directory)
{
    const auto& system = transient.system();
    const auto manifest = systems::readFieldStateManifest(system, directory);

    // Parse and check every value before anything is published. Every rank
    // holds the same manifest and options, so these checks agree.
    const auto expected = integratorSignature(transient, options);
    const auto& written = metaText(manifest, "integrator");
    FE_THROW_IF(written != expected, InvalidArgumentException,
                "TimeHistoryCheckpoint: the time integration differs from the checkpoint's: checkpoint {" + written +
                    "}, this run {" + expected + "}");
    const int depth = metaInt(manifest, "history_depth");
    FE_THROW_IF(depth != history.historyDepth(), InvalidArgumentException,
                "TimeHistoryCheckpoint: the checkpoint holds " + std::to_string(depth) +
                    " history levels, this history " + std::to_string(history.historyDepth()));
    const auto& rates_text = metaText(manifest, "has_rates");
    FE_THROW_IF(rates_text != "0" && rates_text != "1", InvalidArgumentException,
                "TimeHistoryCheckpoint: manifest entry 'has_rates' is not 0 or 1: '" + rates_text + "'");
    const bool has_rates = rates_text == "1";
    FE_THROW_IF(!has_rates && history.hasUDotState(), InvalidArgumentException,
                "TimeHistoryCheckpoint: the checkpoint has no carried rates but this history does");
    const auto dt_history = metaNumbers(manifest, "dt_history");
    FE_THROW_IF(static_cast<int>(dt_history.size()) != depth, InvalidArgumentException,
                "TimeHistoryCheckpoint: manifest entry 'dt_history' does not hold one step size per history level");
    const auto controller_state = metaNumbers(manifest, "controller_state");
    FE_THROW_IF(!options.step_controller && !controller_state.empty(), InvalidArgumentException,
                "TimeHistoryCheckpoint: the checkpoint carries step-controller state but this run has none");
    const double time = metaDouble(manifest, "time");
    const double dt = metaDouble(manifest, "dt");
    const double dt_prev = metaDouble(manifest, "dt_prev");
    const double next_dt = metaDouble(manifest, "next_dt");
    const int step_index = metaInt(manifest, "step_index");
    const int next_order = metaInt(manifest, "next_order");
    FE_THROW_IF(!(next_dt > 0.0), InvalidArgumentException,
                "TimeHistoryCheckpoint: manifest entry 'next_dt' is not positive");
    FE_THROW_IF(step_index < 0 || next_order < 0, InvalidArgumentException,
                "TimeHistoryCheckpoint: manifest entries 'step_index' and 'next_order' must not be negative");

    const auto n = system.dofHandler().getNumDofs();
    FE_THROW_IF(history.u().size() != n, InvalidArgumentException,
                "TimeHistoryCheckpoint: the history does not have the system's DOF count");
    std::vector<std::string> names{"u"};
    for (int k = 1; k <= depth; ++k) {
        names.push_back(levelName(k));
    }
    if (has_rates) {
        names.emplace_back("u_dot");
        names.emplace_back("u_ddot");
    }
    std::vector<std::unique_ptr<backends::GenericVector>> staged;
    std::vector<systems::FieldStateTarget> targets;
    for (const auto& name : names) {
        staged.push_back(factory.createVector(n));
        FE_CHECK_NOT_NULL(staged.back().get(), "TimeHistoryCheckpoint: staging vector");
        staged.back()->zero();
        targets.push_back({name, staged.back().get()});
    }
    systems::readFieldStateRecords(system, directory, manifest, targets);

    // The controller may still refuse its state: restore it before the history.
    if (options.step_controller) {
        options.step_controller->restoreCheckpointState(controller_state, next_order);
    }

    // Every check passed on every rank: publish.
    copyAcrossLayouts(history.u(), *staged[0]);
    for (int k = 1; k <= depth; ++k) {
        copyAcrossLayouts(history.uPrevK(k), *staged[static_cast<std::size_t>(k)]);
    }
    if (has_rates) {
        history.ensureSecondOrderState(factory);
        copyAcrossLayouts(history.uDot(), *staged[static_cast<std::size_t>(depth + 1)]);
        copyAcrossLayouts(history.uDDot(), *staged[static_cast<std::size_t>(depth + 2)]);
    }
    history.setTime(time);
    history.setDt(dt);
    history.setDtHistory(dt_history);
    history.setPrevDt(dt_prev);
    history.setStepIndex(step_index);
    return TimeHistoryResume{.t0 = time, .dt = next_dt, .step_index = step_index};
}

namespace {

using PacketWords = std::vector<std::uint64_t>;
// The version word of a time-history packet. The packet holds the identity words (support, row count, field schema
// and row keys), the clock and step intervals, one row-ordered payload per slot, and a digest of the words before it.
constexpr std::uint64_t kHistoryPacketVersion = 0x5356504d48495331ull;
// The first key word of a row of no field.
constexpr auto kNoField = std::numeric_limits<std::uint64_t>::max();

struct PacketRows {
    PacketWords identity;
    // Packet coefficient ordinal -> FE row of the current system.
    std::vector<GlobalIndex> rows;
};

// The digest configuration the packet words have always used.
std::uint64_t packetDigest(std::span<const std::uint64_t> words)
{
    return wordStreamDigest(kBytesStandardAvalanche, words);
}

std::map<FieldId, std::size_t> appendFieldSchema(PacketWords& words, const systems::FESystem& system,
                                                 std::span<const std::pair<FieldId, bool>> restricted,
                                                 const TimeHistoryPacketTexts& texts)
{
    const auto* endpoints = system.findAttachment<systems::EndpointAlgebraicFields>();
    if (!endpoints || std::any_of(restricted.begin(), restricted.end(), [&](const auto& field) {
            return endpoints->algebraic_fields.contains(field.first) != field.second;
        })) {
        throw std::invalid_argument(std::string(texts.rows_fields));
    }
    auto ids = system.unknownFieldIdsInDofMapOrder();
    std::sort(ids.begin(), ids.end(), [&](FieldId a, FieldId b) {
        return system.fieldRecord(a).name < system.fieldRecord(b).name;
    });
    words.push_back(ids.size());
    std::map<FieldId, std::size_t> ordinals;
    for (const auto id : ids) {
        ordinals.emplace(id, ordinals.size());
        const auto& field = system.fieldRecord(id);
        if (!field.space) {
            throw std::invalid_argument(std::string(texts.rows_space));
        }
        const auto& map = system.fieldMap();
        const auto& descriptor = map.getField(static_cast<std::size_t>(map.getFieldIndex(field.name)));
        const auto& space = *field.space;
        appendCanonicalString(words, field.name);
        appendCanonicalString(words, field.participant_name.value_or(""));
        appendCanonicalString(words, field.solver_block);
        for (const auto& restricted_field : restricted) {
            appendCanonicalSignExtended(words, id == restricted_field.first);
        }
        appendCanonicalSignExtended(words, endpoints->algebraic_fields.contains(id));
        appendCanonicalSignExtended(words, field.source_kind);
        appendCanonicalSignExtended(words, field.scope);
        appendCanonicalSignExtended(words, field.interface_marker);
        appendCanonicalSignExtended(words, field.participant_domain_id.has_value());
        appendCanonicalSignExtended(words, field.participant_domain_id.value_or(0));
        appendCanonicalSignExtended(words, field.solver_role.value_or(systems::SolverRole::Primary));
        appendCanonicalSignExtended(words, field.components);
        appendCanonicalSignExtended(words, field.max_time_derivative_order);
        appendCanonicalSignExtended(words, descriptor.component_dof_layout);
        appendCanonicalSignExtended(words, descriptor.n_dofs);
        appendCanonicalSignExtended(words, space.space_type());
        appendCanonicalSignExtended(words, space.field_type());
        appendCanonicalSignExtended(words, space.continuity());
        appendCanonicalSignExtended(words, space.element_type());
        appendCanonicalSignExtended(words, space.polynomial_order());
        appendCanonicalSignExtended(words, space.value_dimension());
        appendCanonicalSignExtended(words, space.dofs_per_element());
        appendCanonicalSignExtended(words, space.is_variable_order());
        const auto& basis = space.element().basis();
        appendCanonicalSignExtended(words, basis.basis_type());
        PacketWords basis_key;
        const bool structured = basis.cache_identity_words(basis_key);
        appendCanonicalSignExtended(words, structured);
        if (structured) {
            appendCanonicalSignExtended(words, basis_key.size());
            words.insert(words.end(), basis_key.begin(), basis_key.end());
        } else {
            appendCanonicalString(words, basis.cache_identity());
        }
    }
    return ordinals;
}

// The providers run first, in their order; then every rank forms the identity words and the packet's row order.
PacketRows packetRows(const systems::FESystem& system, const systems::PersistentRowIdentity& identity,
                      const systems::CollectiveCommunicator& comm, const TimeHistoryPacketTexts& texts)
{
    const auto support = identity.support();
    const auto grouped = identity.restricted_rows();
    const auto others = identity.other_rows();
    PacketRows packet;
    systems::runCollectivePreparation(comm, texts.rows_label, [&] {
        const auto n = static_cast<std::size_t>(system.dofHandler().getNumDofs());
        auto& words = packet.identity;
        words = {kHistoryPacketVersion};
        words.insert(words.end(), support.begin(), support.end());
        words.push_back(n);
        const auto ordinals = appendFieldSchema(words, system, identity.restricted_fields, texts);
        std::vector<bool> used(n);
        packet.rows.reserve(n);
        const auto append_row = [&](GlobalIndex row) {
            if (row < 0 || static_cast<std::size_t>(row) >= n || used[static_cast<std::size_t>(row)]) {
                throw std::invalid_argument(std::string(texts.rows_repeated));
            }
            used[static_cast<std::size_t>(row)] = true;
            packet.rows.push_back(row);
        };
        // Groups of restricted rows in the provider's order.
        words.push_back(grouped.size());
        for (const auto& [key, rows] : grouped) {
            words.insert(words.end(), key.begin(), key.end());
            for (const auto row : rows) {
                append_row(row);
            }
        }
        // The other rows in key order, each field named by its place in the schema.
        std::map<PacketWords, std::vector<GlobalIndex>> named;
        for (const auto& [key, rows] : others) {
            auto persistent = key;
            if (!persistent.empty() && persistent[0] != kNoField) {
                persistent[0] = ordinals.at(static_cast<FieldId>(key[0]));
            }
            named.emplace(std::move(persistent), rows);
        }
        words.push_back(named.size());
        for (const auto& [key, rows] : named) {
            words.insert(words.end(), key.begin(), key.end());
            for (const auto row : rows) {
                append_row(row);
            }
        }
        if (packet.rows.size() != n) {
            throw std::invalid_argument(std::string(texts.rows_missing));
        }
    });
    return packet;
}

void validatePacketClock(int step, double time, double dt, double previous, std::span<const double> intervals,
                         const TimeHistoryPacketTexts& texts)
{
    const auto interval = [](double value) { return value >= 0 && std::isfinite(value); };
    if (step < 0 || !std::isfinite(time) || !interval(dt) || !interval(previous) || intervals.empty() ||
        !std::all_of(intervals.begin(), intervals.end(), interval) ||
        (intervals.front() > 0 && intervals.front() != previous)) {
        throw std::invalid_argument(std::string(texts.clock));
    }
}

void requireReceivingHistoryLayout(TimeHistory& history, std::size_t size, const systems::CollectiveCommunicator& comm,
                                   const TimeHistoryPacketTexts& texts)
{
    PacketWords local_rows, communication;
    systems::runCollectivePreparation(comm, texts.receiving_label, [&] {
        const auto& current = std::as_const(history).u();
        const auto owned = current.ownedGlobalRows();
        const auto local_size = current.localSpan().size();
        local_rows.reserve(owned.size());
        for (const auto row : owned) {
            if (row < 0 || static_cast<std::uint64_t>(row) >= size ||
                (!local_rows.empty() && static_cast<std::uint64_t>(row) <= local_rows.back())) {
                throw std::invalid_argument(std::string(texts.receiving_rows));
            }
            local_rows.push_back(static_cast<std::uint64_t>(row));
        }
        // Time stepping copies local entries between slots on the same layout.
        history.forEachSlot([&](TimeHistorySlot, backends::GenericVector& vector) {
            if (vector.size() != static_cast<GlobalIndex>(size) || std::as_const(vector).localSpan().size() != local_size ||
                (&vector != &current && vector.ownedGlobalRows() != owned)) {
                throw std::invalid_argument(std::string(texts.receiving_layouts));
            }
            const bool has_view = static_cast<bool>(vector.createAssemblyView());
            if (!has_view && local_size != size) {
                throw std::invalid_argument(std::string(texts.receiving_view));
            }
            communication.push_back(static_cast<std::uint64_t>(vector.backendKind()));
            communication.push_back(has_view);
            communication.push_back(vector.ghostUpdateRequiresCollectiveParticipation());
        });
    });
    // Assembly finalization and halo exchanges need matching participants,
    // including ranks whose backend owns no rows.
    if (!systems::collectiveCanonicalWordsAgree(communication, comm, texts.receiving_communication_label)) {
        throw std::invalid_argument(std::string(texts.receiving_communication));
    }
    if (systems::collectiveSumSize(local_rows.size(), comm) != size) {
        throw std::invalid_argument(std::string(texts.receiving_owners));
    }
    const auto owners = systems::collectiveGatherWords(local_rows, comm, texts.receiving_ownership_label);
    systems::runCollectivePreparation(comm, texts.receiving_coverage_label, [&] {
        std::vector<bool> seen(size);
        for (const auto row : owners) {
            if (seen[row]) {
                throw std::invalid_argument(std::string(texts.receiving_multiple_owners));
            }
            seen[row] = true;
        }
    });
}

} // namespace

std::vector<std::uint64_t> writeTimeHistoryPacket(const systems::FESystem& system, const TimeHistory& history,
                                                  const systems::PersistentRowIdentity& identity,
                                                  const TimeHistoryPacketTexts& texts)
{
    const auto comm = systems::activeCollectiveCommunicator(system);
    auto packet = packetRows(system, identity, comm, texts);
    auto words = std::move(packet.identity);
    systems::runCollectivePreparation(comm, texts.write_label, [&] {
        const auto depth = history.historyDepth();
        if (depth <= 0 || history.dtHistory().size() != static_cast<std::size_t>(depth) ||
            history.hasUDotState() != history.hasUDDotState()) {
            throw std::invalid_argument(std::string(texts.write_slots));
        }
        history.forEachSlot([&](TimeHistorySlot, const backends::GenericVector& vector) {
            if (vector.size() != static_cast<GlobalIndex>(packet.rows.size())) {
                throw std::invalid_argument(std::string(texts.write_slot_size));
            }
        });
        validatePacketClock(history.stepIndex(), history.time(), history.dt(), history.dtPrev(), history.dtHistory(),
                            texts);
        words.push_back(static_cast<std::uint64_t>(depth));
        words.push_back(history.hasUDotState());
        words.push_back(static_cast<std::uint64_t>(history.stepIndex()));
        for (const auto value : {history.time(), history.dt(), history.dtPrev()}) {
            words.push_back(std::bit_cast<std::uint64_t>(value));
        }
        for (const auto value : history.dtHistory()) {
            words.push_back(std::bit_cast<std::uint64_t>(value));
        }
        const auto slots = 1u + static_cast<std::size_t>(depth) + (history.hasUDotState() ? 2u : 0u);
        if (words.size() == words.max_size() || packet.rows.size() > (words.max_size() - words.size() - 1) / slots) {
            throw std::length_error(std::string(texts.write_size));
        }
        words.reserve(words.size() + slots * packet.rows.size() + 1);
    });
    // Agree on the identity, clock and slot schedule before entering a collective
    // read for each vector. Local coefficient values belong to their backend owners.
    if (!systems::collectiveCanonicalWordsAgree(words, comm, texts.write_agreement_label)) {
        throw std::invalid_argument(std::string(texts.write_disagreement));
    }
    history.forEachSlot([&](TimeHistorySlot, const backends::GenericVector& vector) {
        const auto values =
            systems::captureFeOrderedVectorCollectively(systems::SystemStateView{.u_vector = &vector}, comm);
        for (const auto row : packet.rows) {
            words.push_back(std::bit_cast<std::uint64_t>(values[static_cast<std::size_t>(row)]));
        }
    });
    words.push_back(packetDigest(words));
    return words;
}

TimeHistory readTimeHistoryPacket(const systems::FESystem& system, const backends::BackendFactory& factory,
                                  const systems::PersistentRowIdentity& identity, std::span<const std::uint64_t> words,
                                  const TimeHistoryPacketTexts& texts)
{
    const auto comm = systems::activeCollectiveCommunicator(system);
    if (!systems::collectiveCanonicalWordsAgree(words, comm, texts.read_agreement_label)) {
        throw std::invalid_argument(std::string(texts.read_disagreement));
    }
    systems::runCollectivePreparation(comm, texts.read_check_label, [&] {
        if (words.size() < 2 || words.front() != kHistoryPacketVersion ||
            words.back() != packetDigest(words.first(words.size() - 1))) {
            throw std::invalid_argument(std::string(texts.read_check));
        }
    });
    const auto packet = packetRows(system, identity, comm, texts);
    int step{};
    bool rates{};
    double time{}, dt{}, previous{};
    std::vector<double> intervals;
    std::vector<Real> values;
    std::span<const std::uint64_t> payload;
    systems::runCollectivePreparation(comm, texts.read_validate_label, [&] {
        auto body = words.first(words.size() - 1);
        if (body.size() < packet.identity.size() ||
            !std::equal(packet.identity.begin(), packet.identity.end(), body.begin())) {
            throw std::invalid_argument(std::string(texts.read_identity));
        }
        body = body.subspan(packet.identity.size());
        constexpr std::size_t clock_size = 6; // depth, rates, step, time, dt, dtPrev
        constexpr auto max_int = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
        if (body.size() < clock_size || body[0] == 0 || body[0] > max_int || body[0] > body.size() - clock_size ||
            body[1] > 1 || body[2] > max_int) {
            throw std::invalid_argument(std::string(texts.read_clock_header));
        }
        const auto depth = static_cast<std::size_t>(body[0]);
        rates = body[1] != 0;
        step = static_cast<int>(body[2]);
        time = std::bit_cast<double>(body[3]);
        dt = std::bit_cast<double>(body[4]);
        previous = std::bit_cast<double>(body[5]);
        const auto slots = 1 + depth + (rates ? 2 : 0);
        payload = body.subspan(clock_size + depth);
        if (payload.size() % slots != 0 || payload.size() / slots != packet.rows.size()) {
            throw std::invalid_argument(std::string(texts.read_count));
        }
        intervals.reserve(depth);
        for (const auto word : body.subspan(clock_size, depth)) {
            intervals.push_back(std::bit_cast<double>(word));
        }
        validatePacketClock(step, time, dt, previous, intervals, texts);
        values.resize(packet.rows.size());
    });
    const auto size = static_cast<GlobalIndex>(packet.rows.size());
    const auto& allocator = factory.requireCompatibleVectorCreation(size, comm);
    TimeHistory history;
    systems::runCollectivePreparation(comm, texts.read_allocate_label, [&] {
        history = TimeHistory::allocate(allocator, size, static_cast<int>(intervals.size()), rates);
        history.setStepIndex(step);
        history.setTime(time);
        history.setDt(dt);
        history.setPrevDt(previous);
        history.setDtHistory(intervals);
    });
    requireReceivingHistoryLayout(history, packet.rows.size(), comm, texts);
    history.forEachSlot([&](TimeHistorySlot, backends::GenericVector& vector) {
        for (std::size_t i = 0; i < packet.rows.size(); ++i) {
            values[static_cast<std::size_t>(packet.rows[i])] = std::bit_cast<Real>(payload[i]);
        }
        payload = payload.subspan(packet.rows.size());
        systems::assignFeOrderedVectorCollectively(vector, values, comm);
    });
    return history;
}

} // namespace timestepping
} // namespace FE
} // namespace svmp
