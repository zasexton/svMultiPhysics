/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "TimeStepping/TimeHistoryCheckpoint.h"

#include "Backends/Interfaces/GenericVector.h"
#include "Core/FEException.h"
#include "Systems/FESystem.h"
#include "Systems/FieldStateRecords.h"
#include "Systems/SystemsExceptions.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"

#include <cmath>
#include <memory>
#include <sstream>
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

} // namespace timestepping
} // namespace FE
} // namespace svmp
