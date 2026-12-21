/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_TimeHistoryCheckpoint.cpp
 * @brief File checkpoint and restart of a time history: bitwise continuation and refusals.
 *
 * Model: the per-cell ODE system of test_CellLocalFieldTimeIntegration.cpp,
 * dz/dt + beta z = g(x, t) on a vector L2 (cell-local) field plus a nodal H1
 * field (scalar, or vector in the second variant), installed compiled. The
 * uninterrupted run writes a checkpoint from TimeLoopCallbacks::on_step_completed
 * at an interior step; a fresh system and history read it and run on to the
 * same end time. Everything after the restart point must agree bit for bit:
 * states, rates, times, step sizes, orders, Newton counts and every attempt.
 *
 * Time-history packets (writeTimeHistoryPacket, readTimeHistoryPacket): every
 * slot of a history written as one word stream, its rows keyed by the
 * independent DOF identity of FieldStateTestSupport.h, and read on a system
 * whose fields and rows are numbered otherwise (the 2- and 4-rank round trip is
 * FieldStateRecordsMPI.TimeHistoryPacketRestoresOnAnotherOwnership).
 */

#include <gtest/gtest.h>

#include "Core/WordDigest.h"
#include "Forms/FormExpr.h"
#include "Forms/Vocabulary.h"
#include "Spaces/SpaceFactory.h"
#include "Systems/FESystem.h"
#include "Systems/FieldBinding.h"
#include "Systems/FieldStateRecords.h"
#include "Systems/FormsInstaller.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "Tests/Unit/Systems/FieldStateTestSupport.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "TimeStepping/StepController.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeHistoryCheckpoint.h"
#include "TimeStepping/TimeLoop.h"
#include "TimeStepping/VSVO_BDF_Controller.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using svmp::FE::ElementType;
using svmp::FE::FieldId;
using svmp::FE::GlobalIndex;
using svmp::FE::Real;
namespace forms = svmp::FE::forms;
namespace spaces = svmp::FE::spaces;
namespace systems = svmp::FE::systems;
namespace ts = svmp::FE::timestepping;
namespace ts_test = svmp::FE::timestepping::test;
namespace fst = svmp::FE::field_state_test;

using Vec = std::vector<double>;

constexpr double kBeta = 2.5;
constexpr double kBetaY = 1.5;
constexpr double kRhoInf = 0.5;
constexpr double kDt = 1.0 / 16.0;

enum class Scheme { BDF2, GeneralizedAlpha, VSVO };

const char* schemeLabel(Scheme s)
{
    switch (s) {
        case Scheme::BDF2: return "BDF2";
        case Scheme::GeneralizedAlpha: return "GA";
        case Scheme::VSVO: return "VSVO";
    }
    return "?";
}

forms::FormExpr vectorLoad(int dim)
{
    const auto x = forms::x();
    const auto t = forms::t();
    const auto one = forms::FormExpr::constant(1.0);
    const auto c = [](double v) { return forms::FormExpr::constant(v); };
    const auto x0 = forms::component(x, 0);
    const auto x1 = forms::component(x, 1);
    const auto a = (one + t - t * t) * (one + c(2.0) * x0 - x1);
    const auto b = forms::exp(-t) * (x0 + c(3.0) * x1);
    if (dim == 2) {
        return forms::as_vector({a, b});
    }
    const auto x2 = forms::component(x, 2);
    return forms::as_vector({a + (one + t - t * t) * x2, b, (c(2.0) + t) * (one - x2 + x0)});
}

forms::FormExpr scalarLoad()
{
    const auto x = forms::x();
    const auto one = forms::FormExpr::constant(1.0);
    return (one + forms::t()) * (forms::FormExpr::constant(2.0) - forms::component(x, 0) + forms::component(x, 1));
}

struct Model {
    std::shared_ptr<fst::MeshDataAccess> mesh;
    std::unique_ptr<systems::FESystem> sys;
    GlobalIndex n{0};
};

/// z: L2 order-1 vector (cell-local); y: H1 P1 scalar, or H1 P1 vector when @p nodal_vector.
Model buildModel(const fst::MeshData& md, bool nodal_vector)
{
    Model m;
    m.mesh = std::make_shared<fst::MeshDataAccess>(md, 0);
    m.sys = std::make_unique<systems::FESystem>(m.mesh);
    systems::FieldBinding fields(*m.sys, "checkpoint test");
    const int dim = md.dim;
    const auto Z = fields.unknown("z", spaces::Space(spaces::SpaceType::L2, md.type, 1, dim));
    const auto Y = fields.unknown("y", spaces::Space(spaces::SpaceType::H1, md.type, 1, nodal_vector ? dim : 1));
    m.sys->addOperator("op");
    const auto beta = forms::FormExpr::constant(kBeta);
    const auto beta_y = forms::FormExpr::constant(kBetaY);
    forms::FormExpr residual = forms::inner(forms::dt(Z.state), Z.test).dx() +
                               (beta * forms::inner(Z.state, Z.test)).dx() - forms::inner(vectorLoad(dim), Z.test).dx();
    if (nodal_vector) {
        residual = residual + forms::inner(forms::dt(Y.state), Y.test).dx() +
                   (beta_y * forms::inner(Y.state, Y.test)).dx() - forms::inner(vectorLoad(dim), Y.test).dx();
    } else {
        residual = residual + (forms::dt(Y.state) * Y.test).dx() + (beta_y * Y.state * Y.test).dx() -
                   (scalarLoad() * Y.test).dx();
    }
    systems::FormInstallOptions install;
    install.compiler_options.jit.enable = true;
    install.compiler_options.use_symbolic_tangent = true;
    (void)systems::installFormulation(*m.sys, "op", {Z.id, Y.id}, residual, install);
    systems::SetupInputs inputs;
    inputs.topology_override = fst::topologyOf(md, 0, 1);
    m.sys->setup({}, inputs);
    m.n = m.sys->dofHandler().getNumDofs();
    return m;
}

/// VSVO controller that rejects the first attempt of one absolute step (same dt and order on retry).
class ForcingVsvoController final : public ts::VSVO_BDF_Controller {
public:
    using ts::VSVO_BDF_Controller::VSVO_BDF_Controller;
    [[nodiscard]] ts::StepDecision onRejected(const ts::StepAttemptInfo& info, ts::StepRejectReason reason) override
    {
        if (forced_pending) {
            forced_pending = false;
            return ts::StepDecision{.accept = false, .retry = true, .next_dt = info.dt, .next_order = info.scheme_order};
        }
        return ts::VSVO_BDF_Controller::onRejected(info, reason);
    }
    bool forced_pending{false};
};

ts::VSVO_BDF_ControllerOptions vsvoOptions()
{
    ts::VSVO_BDF_ControllerOptions o;
    o.abs_tol = 1e-7;
    o.rel_tol = 1e-6;
    o.min_order = 1;
    o.max_order = 3;
    o.initial_order = 1;
    o.max_retries = 10;
    return o;
}

struct Trace {
    bool success{false};
    std::string message{};
    std::vector<int> steps{};
    Vec times{};
    Vec dts{};
    std::vector<int> orders{};
    std::vector<int> newton{};
    std::vector<Vec> states{};
    std::vector<Vec> rates{};
    std::vector<std::string> attempts{};
    int order_at_write{0};
};

Vec copyOf(std::span<const Real> s)
{
    return Vec(s.begin(), s.end());
}

std::string hexf(double v)
{
    char b[64];
    std::snprintf(b, sizeof(b), "%a", v);
    return b;
}

struct RunSpec {
    Scheme scheme{Scheme::BDF2};
    bool hex{false};
    bool nodal_vector{false};
    int write_at{-1};                       ///< write a checkpoint after this accepted step
    std::filesystem::path dir{};
    bool restart{false};                    ///< start from the checkpoint in @ref dir
    int force_reject_at{-1};                ///< reject the first attempt of this absolute step (VSVO)
    std::optional<double> rho_override{};   ///< read with another rho_inf (refusal)
    std::optional<ts::SchemeKind> scheme_override{};
    std::optional<int> depth_override{};
};

double endTime(Scheme s)
{
    return s == Scheme::VSVO ? 2.0 : 0.75;
}

Trace run(const RunSpec& spec)
{
    Trace tr;
    const auto md = spec.hex ? fst::hexMesh(2, 1, 1) : fst::triMesh(3);
    auto m = buildModel(md, spec.nodal_vector);
    auto factory = ts_test::createTestFactory();
    auto linear = factory->createLinearSolver(ts_test::directSolve());
    systems::TransientSystem transient(*m.sys, std::make_shared<systems::BackwardDifferenceIntegrator>());

    ts::TimeLoopOptions opts;
    opts.t0 = 0.0;
    opts.t_end = endTime(spec.scheme);
    opts.dt = kDt;
    opts.max_steps = 10000;
    opts.newton.residual_op = "op";
    opts.newton.jacobian_op = "op";
    opts.newton.max_iterations = 4;
    opts.newton.min_iterations = 1;
    opts.newton.abs_tolerance = 1e-12;
    opts.newton.rel_tolerance = 0.0;
    std::shared_ptr<ForcingVsvoController> vsvo;
    switch (spec.scheme) {
        case Scheme::BDF2: opts.scheme = ts::SchemeKind::BDF2; break;
        case Scheme::GeneralizedAlpha:
            opts.scheme = ts::SchemeKind::GeneralizedAlpha;
            opts.generalized_alpha_rho_inf = kRhoInf;
            break;
        case Scheme::VSVO:
            opts.scheme = ts::SchemeKind::VSVO_BDF;
            vsvo = std::make_shared<ForcingVsvoController>(vsvoOptions());
            opts.step_controller = vsvo;
            break;
    }
    if (spec.rho_override) opts.generalized_alpha_rho_inf = *spec.rho_override;
    if (spec.scheme_override) opts.scheme = *spec.scheme_override;
    const int depth = spec.depth_override.value_or(spec.scheme == Scheme::VSVO ? 5 : 2);

    auto history = ts::TimeHistory::allocate(*factory, m.n, depth);
    if (spec.restart) {
        // A sentinel shows whether a refused read touched the history.
        for (auto& x : history.uSpan()) x = -7.0;
        try {
            const auto resume = ts::readTimeHistoryCheckpoint(transient, *factory, history, opts, spec.dir);
            opts.t0 = resume.t0;
            opts.dt = resume.dt;
        } catch (const std::exception& e) {
            tr.success = false;
            tr.message = e.what();
            bool untouched = true;
            for (const auto x : history.uSpan()) untouched = untouched && (x == -7.0);
            tr.message += untouched ? " [history untouched]" : " [history modified]";
            return tr;
        }
    } else {
        Vec init(static_cast<std::size_t>(m.n));
        for (std::size_t i = 0; i < init.size(); ++i) init[i] = 0.3 + 0.2 * std::sin(1.7 * static_cast<double>(i) + 0.3);
        for (int k = 1; k <= history.historyDepth(); ++k) {
            auto s = history.uPrevK(k).localSpan();
            std::copy(init.begin(), init.end(), s.begin());
        }
        history.resetCurrentToPrevious();
        history.setPrevDt(kDt);
    }

    ts::TimeLoopCallbacks cb;
    int last_newton = 0;
    cb.on_nonlinear_done = [&](const ts::TimeHistory&, const ts::NewtonReport& nr) { last_newton = nr.iterations; };
    cb.on_step_rejected = [&](const ts::TimeHistory& h, ts::StepRejectReason r, const ts::NewtonReport&) {
        tr.attempts.push_back("reject step=" + std::to_string(h.stepIndex() + 1) + " dt=" + hexf(h.dt()) +
                              " reason=" + ts::stepRejectReasonName(r));
    };
    cb.on_step_completed = [&](const ts::TimeHistory& h, const ts::StepResume& next) {
        tr.steps.push_back(h.stepIndex());
        tr.times.push_back(h.time());
        tr.dts.push_back(h.dtPrev());
        tr.orders.push_back(next.next_order);
        tr.newton.push_back(last_newton);
        tr.states.push_back(copyOf(h.uSpan()));
        tr.rates.push_back(h.hasUDotState() ? copyOf(h.uDotSpan()) : Vec{});
        tr.attempts.push_back("accept step=" + std::to_string(h.stepIndex()) + " t=" + hexf(h.time()) +
                              " dt=" + hexf(h.dtPrev()) + " next_dt=" + hexf(next.next_dt) +
                              " next_order=" + std::to_string(next.next_order) + " newton=" +
                              std::to_string(last_newton));
        if (h.stepIndex() == spec.write_at) {
            tr.order_at_write = next.next_order;
            ts::writeTimeHistoryCheckpoint(transient, h, opts, next, spec.dir);
        }
    };
    if (vsvo && spec.force_reject_at > 0) {
        bool forced = false;
        cb.on_step_candidate_ready = [&, forced](ts::TimeHistory& h,
                                                 const ts::NewtonReport&) mutable -> std::optional<ts::StepRejectReason> {
            if (forced || h.stepIndex() + 1 != spec.force_reject_at) {
                return std::nullopt;
            }
            forced = true;
            vsvo->forced_pending = true;
            return ts::StepRejectReason::ErrorTooLarge;
        };
    }
    try {
        const auto report = ts::TimeLoop(opts).run(transient, *factory, *linear, history, cb);
        tr.success = report.success;
        tr.message = report.message;
    } catch (const std::exception& e) {
        tr.success = false;
        tr.message = e.what();
    }
    return tr;
}

std::filesystem::path scratch(const std::string& name)
{
    const char* tmp = std::getenv("TMPDIR");
    auto d = std::filesystem::path(tmp != nullptr ? tmp : "/tmp") / ("svfe_ckpt_" + name);
    std::filesystem::remove_all(d);
    return d;
}

double maxAbsDiff(const Vec& a, const Vec& b)
{
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double d = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
    return d;
}

// P1-H-3: write at an interior step, restart a fresh system and history from the file, continue to the end.
TEST(TimeHistoryCheckpoint, RestartContinuesBitwise)
{
    struct Case {
        Scheme scheme;
        bool hex;
        bool nodal_vector;
        int write_at;
        int force_reject_at;
    };
    const std::vector<Case> cases{
        {Scheme::BDF2, false, false, 3, -1},   {Scheme::BDF2, true, true, 3, -1},
        {Scheme::GeneralizedAlpha, false, false, 3, -1}, {Scheme::GeneralizedAlpha, true, true, 3, -1},
        {Scheme::VSVO, false, false, 6, 8},    {Scheme::VSVO, true, true, 6, 8},
    };
    for (const auto& c : cases) {
        const std::string label = std::string(schemeLabel(c.scheme)) + (c.hex ? " Hex8" : " Tri3") +
                                  (c.nodal_vector ? " (H1 vector)" : " (H1 scalar)");
        const auto dir = scratch(std::string(schemeLabel(c.scheme)) + (c.hex ? "_hex" : "_tri"));
        RunSpec full;
        full.scheme = c.scheme;
        full.hex = c.hex;
        full.nodal_vector = c.nodal_vector;
        full.write_at = c.write_at;
        full.dir = dir;
        full.force_reject_at = c.force_reject_at;
        const auto a = run(full);
        ASSERT_TRUE(a.success) << label << ": " << a.message;

        RunSpec resumed = full;
        resumed.write_at = -1;
        resumed.restart = true;
        const auto b = run(resumed);
        ASSERT_TRUE(b.success) << label << ": " << b.message;

        // The uninterrupted run's steps after the restart point.
        std::size_t first = 0;
        while (first < a.steps.size() && a.steps[first] <= c.write_at) ++first;
        const std::size_t after = a.steps.size() - first;
        double state_diff = 0.0;
        double rate_diff = 0.0;
        bool same_meta = b.steps.size() == after;
        for (std::size_t s = 0; s < std::min(after, b.steps.size()); ++s) {
            same_meta = same_meta && a.steps[first + s] == b.steps[s] && a.times[first + s] == b.times[s] &&
                        a.dts[first + s] == b.dts[s] && a.orders[first + s] == b.orders[s] &&
                        a.newton[first + s] == b.newton[s];
            state_diff = std::max(state_diff, maxAbsDiff(a.states[first + s], b.states[s]));
            rate_diff = std::max(rate_diff, maxAbsDiff(a.rates[first + s], b.rates[s]));
        }
        // Attempt traces from the restart point on (rejections included).
        std::vector<std::string> a_tail;
        bool past = false;
        for (const auto& line : a.attempts) {
            if (past) a_tail.push_back(line);
            if (line.rfind("accept step=" + std::to_string(c.write_at) + " ", 0) == 0) past = true;
        }
        const bool same_attempts = a_tail == b.attempts;
        int rejections_after = 0;
        for (const auto& line : b.attempts) rejections_after += line.rfind("reject", 0) == 0 ? 1 : 0;
        std::cout << "P1-H-3 " << label << ": write_at=" << c.write_at << " order_at_write=" << a.order_at_write
                  << " steps_after=" << after << " resumed_steps=" << b.steps.size()
                  << " max|state diff|=" << state_diff << " max|rate diff|=" << rate_diff
                  << " same_times_dts_orders_newton=" << same_meta << " same_attempt_trace=" << same_attempts
                  << " rejections_after_restart=" << rejections_after
                  << " first_resumed=" << (b.attempts.empty() ? std::string("-") : b.attempts.front()) << std::endl;
        EXPECT_GT(after, 2u) << label;
        EXPECT_TRUE(same_meta) << label;
        EXPECT_EQ(state_diff, 0.0) << label;
        EXPECT_EQ(rate_diff, 0.0) << label;
        EXPECT_TRUE(same_attempts) << label;
        if (c.scheme == Scheme::VSVO) {
            EXPECT_GE(a.order_at_write, 2) << label << ": the order must have risen before the write";
            EXPECT_GE(rejections_after, 1) << label << ": the forced rejection lies after the restart point";
        }
        if (c.scheme == Scheme::GeneralizedAlpha) {
            EXPECT_FALSE(b.rates.empty() || b.rates.front().empty()) << label;
        }
    }
}

// P1-H-6 (time-integration part): refused reads leave the history untouched.
TEST(TimeHistoryCheckpoint, RefusesAnotherIntegrator)
{
    const auto dir_bdf2 = scratch("refuse_bdf2");
    const auto dir_ga = scratch("refuse_ga");
    RunSpec bdf2;
    bdf2.scheme = Scheme::BDF2;
    bdf2.write_at = 3;
    bdf2.dir = dir_bdf2;
    ASSERT_TRUE(run(bdf2).success);
    RunSpec ga;
    ga.scheme = Scheme::GeneralizedAlpha;
    ga.write_at = 3;
    ga.dir = dir_ga;
    ASSERT_TRUE(run(ga).success);

    struct Refusal {
        std::string label;
        RunSpec spec;
        std::string needle;
    };
    std::vector<Refusal> refusals;
    {
        RunSpec s = ga;
        s.restart = true;
        s.write_at = -1;
        s.dir = dir_bdf2;
        refusals.push_back({"BDF2 checkpoint read with GA", s, "time integration differs"});
    }
    {
        RunSpec s = ga;
        s.restart = true;
        s.write_at = -1;
        s.rho_override = 0.8;
        refusals.push_back({"GA rho 0.5 read with 0.8", s, "rho_inf=0x1.999999999999ap-1"});
    }
    {
        RunSpec s = bdf2;
        s.restart = true;
        s.write_at = -1;
        s.depth_override = 3;
        refusals.push_back({"depth 2 read into depth 3", s, "holds 2 history levels, this history 3"});
    }
    for (const auto& r : refusals) {
        const auto t = run(r.spec);
        std::cout << "P1-H-6 " << r.label << ": " << t.message << std::endl;
        EXPECT_FALSE(t.success) << r.label;
        EXPECT_NE(t.message.find(r.needle), std::string::npos) << r.label << ": " << t.message;
        EXPECT_NE(t.message.find("[history untouched]"), std::string::npos) << r.label;
    }
}

/// Replace manifest entry @p key; with @p fix_checksum the checksum is recomputed (a deliberate edit).
void editManifest(const std::filesystem::path& dir, const std::string& key, const std::string& value, bool fix_checksum)
{
    std::ifstream in(dir / "manifest");
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("meta " + key + " ", 0) == 0) {
            line = "meta " + key + " " + value;
        }
        lines.push_back(line);
    }
    in.close();
    std::string body;
    std::ostringstream out;
    for (auto& l : lines) {
        if (l.rfind("checksum ", 0) == 0) {
            if (fix_checksum) {
                char hex[32];
                std::snprintf(hex, sizeof(hex), "%016llx",
                              static_cast<unsigned long long>(systems::fieldStateManifestChecksum(body)));
                l = std::string("checksum ") + hex;
            }
        } else if (l != "end") {
            body += l + "\n";
        }
        out << l << "\n";
    }
    std::ofstream os(dir / "manifest", std::ios::trunc);
    os << out.str();
}

// P1-H-13: a corrupted or mistyped manifest is refused, names the bad entry and leaves the history untouched.
TEST(TimeHistoryCheckpoint, RefusesACorruptedManifest)
{
    struct Case {
        std::string key;
        std::string value;
        bool fix_checksum;
        std::string needle;
    };
    const std::vector<Case> cases{
        {"dt_prev", "0x1p-3", false, "manifest is corrupted (its checksum differs)"},
        {"step_index", "x3", true, "manifest entry 'step_index' is not an integer: 'x3'"},
        {"time", "garbage", true, "manifest entry 'time' is not a number: 'garbage'"},
        {"next_order", "?", true, "manifest entry 'next_order' is not an integer: '?'"},
        {"dt_history", "0x1p-4 nope", true, "manifest entry 'dt_history' holds 'nope', which is not a number"},
        {"next_dt", "-0x1p-4", true, "manifest entry 'next_dt' is not positive"},
    };
    for (const auto& c : cases) {
        const auto dir = scratch("manifest_" + c.key);
        RunSpec w;
        w.scheme = Scheme::BDF2;
        w.write_at = 3;
        w.dir = dir;
        ASSERT_TRUE(run(w).success);
        editManifest(dir, c.key, c.value, c.fix_checksum);
        RunSpec r = w;
        r.write_at = -1;
        r.restart = true;
        const auto t = run(r);
        std::string message = t.message;
        for (auto& ch : message) {
            if (ch == '\n') ch = ' ';
        }
        std::cout << "P1-H-13 " << c.key << "=" << c.value << (c.fix_checksum ? " (checksum recomputed)" : "") << ": "
                  << message << std::endl;
        EXPECT_FALSE(t.success) << c.key;
        EXPECT_NE(t.message.find(c.needle), std::string::npos) << c.key << ": " << t.message;
        EXPECT_NE(t.message.find("[history untouched]"), std::string::npos) << c.key;
    }
}

/// A step controller with state of its own that does not describe it for checkpoints.
class UndescribedController final : public ts::StepController {
public:
    [[nodiscard]] int maxRetries() const noexcept override { return 3; }
    [[nodiscard]] ts::StepDecision onAccepted(const ts::StepAttemptInfo& info) override
    {
        ++accepted_;
        return ts::StepDecision{.accept = true, .retry = false, .next_dt = info.dt * (accepted_ % 2 ? 1.0 : 1.1)};
    }
    [[nodiscard]] ts::StepDecision onRejected(const ts::StepAttemptInfo& info, ts::StepRejectReason) override
    {
        return ts::StepDecision{.accept = false, .retry = true, .next_dt = 0.5 * info.dt};
    }

private:
    int accepted_{0};
};

// P1-H-6: a custom step controller that does not describe its state is refused at write.
TEST(TimeHistoryCheckpoint, RefusesAnUndescribedStepController)
{
    auto m = buildModel(fst::triMesh(2), false);
    auto factory = ts_test::createTestFactory();
    systems::TransientSystem transient(*m.sys, std::make_shared<systems::BackwardDifferenceIntegrator>());
    auto history = ts::TimeHistory::allocate(*factory, m.n, 2);
    ts::TimeLoopOptions opts;
    opts.dt = kDt;
    opts.t_end = 1.0;
    opts.scheme = ts::SchemeKind::BDF2;
    opts.step_controller = std::make_shared<UndescribedController>();
    std::string message = "(no refusal)";
    try {
        ts::writeTimeHistoryCheckpoint(transient, history, opts, ts::StepResume{.next_dt = kDt},
                                       scratch("refuse_controller"));
    } catch (const std::exception& e) {
        message = e.what();
    }
    std::cout << "P1-H-6 undescribed step controller at write: " << message << std::endl;
    EXPECT_NE(message.find("step controller does not describe its checkpoint state"), std::string::npos) << message;
}

/// A Newton initializer whose consumption a checkpoint does not record.
class UnrecordedInitializer final : public ts::NewtonInitializer {
public:
    [[nodiscard]] std::string_view id() const override { return "unrecorded-initializer"; }
    [[nodiscard]] bool enabled() const override { return true; }
    [[nodiscard]] bool propose(ts::NewtonInitialization&) override { return false; }
    void apply(const systems::FESystem&, svmp::FE::backends::GenericVector&) override {}
    void reportApplied(const systems::FESystem&, ts::NewtonReport&) override {}
    void reportConsumed(const systems::FESystem&, ts::NewtonReport&) override {}
};

// P1-H-6: a Newton solve with enabled initializers is refused at write.
TEST(TimeHistoryCheckpoint, RefusesUnrecordedNewtonInitializers)
{
    auto m = buildModel(fst::triMesh(2), false);
    auto factory = ts_test::createTestFactory();
    systems::TransientSystem transient(*m.sys, std::make_shared<systems::BackwardDifferenceIntegrator>());
    auto history = ts::TimeHistory::allocate(*factory, m.n, 2);
    ts::TimeLoopOptions opts;
    opts.dt = kDt;
    opts.t_end = 1.0;
    opts.scheme = ts::SchemeKind::BDF2;
    opts.newton.extensions.initializers.push_back(std::make_shared<UnrecordedInitializer>());
    std::string message = "(no refusal)";
    try {
        ts::writeTimeHistoryCheckpoint(transient, history, opts, ts::StepResume{.next_dt = kDt}, scratch("refuse_init"));
    } catch (const std::exception& e) {
        message = e.what();
    }
    std::cout << "P1-H-6 Newton initializer at write: " << message << std::endl;
    EXPECT_NE(message.find("enabled initializers"), std::string::npos) << message;
}

// The integrator signature a checkpoint records, byte for byte, for every
// scheme: its keys, their order, the hexadecimal real text, the integer and
// strategy words, and the integrator name of the one-step schemes.  Every
// option the signature can print holds a value other than its default.
TEST(TimeHistoryCheckpoint, IntegratorSignatureTextKeepsItsBytes)
{
    auto m = buildModel(fst::triMesh(2), false);
    ASSERT_EQ(m.sys->temporalOrder(), 1);
    systems::TransientSystem transient(*m.sys, std::make_shared<systems::BackwardDifferenceIntegrator>());
    ts::TimeLoopOptions opts;
    opts.theta = 0.75;
    opts.trbdf2_gamma = 0.25;
    opts.generalized_alpha_rho_inf = 0.5;
    opts.newmark_beta = 0.375;
    opts.newmark_gamma = 0.625;
    opts.dg_degree = 2;
    opts.cg_degree = 3;
    opts.collocation_solve = ts::CollocationSolveStrategy::StageGaussSeidel;
    opts.collocation_max_outer_iterations = 5;
    opts.collocation_outer_tolerance = 0.1;
    const std::string tail = ";temporal_order=1;controller=fixed";
    const std::string collocation =
        ";dg_degree=2;cg_degree=3;collocation=1;outer_iterations=5;outer_tolerance=0x1.999999999999ap-4";
    const std::vector<std::pair<ts::SchemeKind, std::string>> expected{
        {ts::SchemeKind::BackwardEuler, "scheme=BackwardEuler;integrator=BackwardDifference" + tail},
        {ts::SchemeKind::BDF2, "scheme=BDF2" + tail},
        {ts::SchemeKind::ThetaMethod, "scheme=ThetaMethod;theta=0x1.8p-1" + tail},
        {ts::SchemeKind::TRBDF2, "scheme=TRBDF2;gamma=0x1p-2" + tail},
        {ts::SchemeKind::GeneralizedAlpha, "scheme=GeneralizedAlpha;rho_inf=0x1p-1" + tail},
        {ts::SchemeKind::Newmark, "scheme=Newmark;beta=0x1.8p-2;gamma=0x1.4p-1" + tail},
        {ts::SchemeKind::VSVO_BDF, "scheme=VSVO_BDF" + tail},
        {ts::SchemeKind::DG0, "scheme=DG0;integrator=BackwardDifference" + tail},
        {ts::SchemeKind::DG1, "scheme=DG1" + collocation + tail},
        {ts::SchemeKind::DG, "scheme=DG" + collocation + tail},
        {ts::SchemeKind::CG1, "scheme=CG1" + collocation + tail},
        {ts::SchemeKind::CG2, "scheme=CG2" + collocation + tail},
        {ts::SchemeKind::CG, "scheme=CG" + collocation + tail},
    };
    for (const auto& [scheme, text] : expected) {
        opts.scheme = scheme;
        EXPECT_EQ(ts::integratorSignature(transient, opts), text);
    }
}

// integratorWordsMatch compares a record that keeps only the scheme word and
// the spectral radius through the signature's per-scheme switch.  Backward
// Euler, BDF2, VSVO-BDF, DG0 and generalized-alpha decide as the comparison
// they replace (scheme words equal and, for generalized-alpha, the spectral
// radius equal under ==); the schemes whose identity holds another option are
// refused.
TEST(TimeHistoryCheckpoint, IntegratorWordsMatchThroughTheSignatureSwitch)
{
    const auto word = [](ts::SchemeKind scheme) { return static_cast<std::uint64_t>(scheme); };
    // The comparison the words replace: scheme words equal and, for
    // generalized-alpha, the recorded spectral radius equal to the run's.
    const auto replaced = [&](const ts::TimeLoopOptions& opts, std::uint64_t scheme, double radius) {
        return !(scheme != word(opts.scheme) ||
                 (opts.scheme == ts::SchemeKind::GeneralizedAlpha && radius != opts.generalized_alpha_rho_inf));
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    struct Row {
        const char* name;
        ts::SchemeKind scheme;
        double rho_inf;
        std::uint64_t recorded_scheme;
        double recorded_radius;
        bool match;
    };
    const std::vector<Row> rows{
        {"backward Euler, any radius", ts::SchemeKind::BackwardEuler, 1.0, word(ts::SchemeKind::BackwardEuler), 0.25, true},
        {"backward Euler, other scheme", ts::SchemeKind::BackwardEuler, 1.0, word(ts::SchemeKind::GeneralizedAlpha), 1.0, false},
        {"BDF2", ts::SchemeKind::BDF2, 0.5, word(ts::SchemeKind::BDF2), 0.0, true},
        {"VSVO-BDF", ts::SchemeKind::VSVO_BDF, 0.5, word(ts::SchemeKind::VSVO_BDF), nan, true},
        {"DG0", ts::SchemeKind::DG0, 0.5, word(ts::SchemeKind::DG0), 0.75, true},
        {"generalized-alpha, equal radius", ts::SchemeKind::GeneralizedAlpha, 0.5, word(ts::SchemeKind::GeneralizedAlpha), 0.5, true},
        {"generalized-alpha, other radius", ts::SchemeKind::GeneralizedAlpha, 0.5, word(ts::SchemeKind::GeneralizedAlpha), 0.25, false},
        {"generalized-alpha, +0 and -0", ts::SchemeKind::GeneralizedAlpha, 0.0, word(ts::SchemeKind::GeneralizedAlpha), -0.0, true},
        {"generalized-alpha, NaN radius", ts::SchemeKind::GeneralizedAlpha, 0.5, word(ts::SchemeKind::GeneralizedAlpha), nan, false},
        {"generalized-alpha, other scheme", ts::SchemeKind::GeneralizedAlpha, 0.5, word(ts::SchemeKind::BackwardEuler), 0.5, false},
    };
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        ts::TimeLoopOptions opts;
        opts.scheme = row.scheme;
        opts.generalized_alpha_rho_inf = row.rho_inf;
        EXPECT_EQ(ts::integratorWordsMatch(opts, row.recorded_scheme, row.recorded_radius), row.match);
        EXPECT_EQ(replaced(opts, row.recorded_scheme, row.recorded_radius), row.match);
    }
    // Refused although the scheme words are equal: two words cannot identify
    // theta, TRBDF2, Newmark or a collocation scheme.  The replaced comparison
    // accepted them; no run can reach it with these schemes.
    for (const auto scheme : {ts::SchemeKind::ThetaMethod, ts::SchemeKind::TRBDF2, ts::SchemeKind::Newmark,
                              ts::SchemeKind::DG1, ts::SchemeKind::DG, ts::SchemeKind::CG1, ts::SchemeKind::CG2,
                              ts::SchemeKind::CG}) {
        SCOPED_TRACE(std::string(ts::schemeName(scheme)));
        ts::TimeLoopOptions opts;
        opts.scheme = scheme;
        EXPECT_FALSE(ts::integratorWordsMatch(opts, word(scheme), opts.generalized_alpha_rho_inf));
        EXPECT_TRUE(replaced(opts, word(scheme), opts.generalized_alpha_rho_inf));
    }
}

// The options of every identity the signature switch visits, each set to a value other than its default (those of
// IntegratorSignatureTextKeepsItsBytes).
ts::TimeLoopOptions identityTestOptions(ts::SchemeKind scheme)
{
    ts::TimeLoopOptions opts;
    opts.scheme = scheme;
    opts.theta = 0.75;
    opts.trbdf2_gamma = 0.25;
    opts.generalized_alpha_rho_inf = 0.5;
    opts.newmark_beta = 0.375;
    opts.newmark_gamma = 0.625;
    opts.dg_degree = 2;
    opts.cg_degree = 3;
    opts.collocation_solve = ts::CollocationSolveStrategy::StageGaussSeidel;
    opts.collocation_max_outer_iterations = 5;
    opts.collocation_outer_tolerance = 0.1;
    return opts;
}

// The identity words of every scheme, word for word: the SchemeKind value, then one word per option the signature
// prints, in its order (a real by its bits, an integer or strategy sign-extended).  The integrator name of the
// one-step schemes, the temporal order and the controller are not words of the identity.
TEST(TimeHistoryCheckpoint, IntegratorIdentityWordsKeepTheirBytes)
{
    const auto bits = [](double value) { return std::bit_cast<std::uint64_t>(value); };
    const std::vector<std::uint64_t> collocation{2, 3, 1, 5, bits(0.1)};
    const auto with = [&](std::uint64_t scheme, std::vector<std::uint64_t> options) {
        options.insert(options.begin(), scheme);
        return options;
    };
    const std::vector<std::pair<ts::SchemeKind, std::vector<std::uint64_t>>> expected{
        {ts::SchemeKind::BackwardEuler, {0}},
        {ts::SchemeKind::BDF2, {1}},
        {ts::SchemeKind::ThetaMethod, {2, bits(0.75)}},
        {ts::SchemeKind::TRBDF2, {3, bits(0.25)}},
        {ts::SchemeKind::GeneralizedAlpha, {4, bits(0.5)}},
        {ts::SchemeKind::Newmark, {5, bits(0.375), bits(0.625)}},
        {ts::SchemeKind::VSVO_BDF, {6}},
        {ts::SchemeKind::DG0, {7}},
        {ts::SchemeKind::DG1, with(8, collocation)},
        {ts::SchemeKind::DG, with(9, collocation)},
        {ts::SchemeKind::CG1, with(10, collocation)},
        {ts::SchemeKind::CG2, with(11, collocation)},
        {ts::SchemeKind::CG, with(12, collocation)},
    };
    ASSERT_EQ(expected.size(), ts_test::kSchemeKinds.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& [scheme, words] = expected[i];
        SCOPED_TRACE(std::string(ts::schemeName(scheme)));
        EXPECT_EQ(scheme, ts_test::kSchemeKinds[i]);
        EXPECT_EQ(ts::integratorIdentityWords(identityTestOptions(scheme)), words);
    }
    // A negative integer option is its value modulo 2^64.
    auto negative = identityTestOptions(ts::SchemeKind::CG);
    negative.collocation_max_outer_iterations = -1;
    EXPECT_EQ(ts::integratorIdentityWords(negative)[4], ~std::uint64_t{0});
}

// integratorIdentityWordsMatch identifies every scheme by every option of its identity: a record matches the options
// that wrote it, and no other value of any of its options; an option outside the scheme's identity is not compared.
// Real options compare by value, so -0 equals +0 and NaN never matches; the word count and the scheme word must agree.
TEST(TimeHistoryCheckpoint, IntegratorIdentityWordsMatchEveryOptionOfEveryScheme)
{
    using Edit = void (*)(ts::TimeLoopOptions&);
    // Each identity option, by its TimeLoopOptions member, moved off its test value.
    const std::vector<std::pair<const char*, Edit>> edits{
        {"theta", [](ts::TimeLoopOptions& o) { o.theta = 0.875; }},
        {"trbdf2_gamma", [](ts::TimeLoopOptions& o) { o.trbdf2_gamma = 0.125; }},
        {"generalized_alpha_rho_inf", [](ts::TimeLoopOptions& o) { o.generalized_alpha_rho_inf = 0.25; }},
        {"newmark_beta", [](ts::TimeLoopOptions& o) { o.newmark_beta = 0.25; }},
        {"newmark_gamma", [](ts::TimeLoopOptions& o) { o.newmark_gamma = 0.5; }},
        {"dg_degree", [](ts::TimeLoopOptions& o) { o.dg_degree = 1; }},
        {"cg_degree", [](ts::TimeLoopOptions& o) { o.cg_degree = 2; }},
        {"collocation_solve",
         [](ts::TimeLoopOptions& o) { o.collocation_solve = ts::CollocationSolveStrategy::Monolithic; }},
        {"collocation_max_outer_iterations", [](ts::TimeLoopOptions& o) { o.collocation_max_outer_iterations = 4; }},
        {"collocation_outer_tolerance", [](ts::TimeLoopOptions& o) { o.collocation_outer_tolerance = 0.0; }},
    };
    // The members each scheme's identity holds.
    const auto identityOptions = [](ts::SchemeKind scheme) -> std::vector<std::string> {
        switch (scheme) {
            case ts::SchemeKind::ThetaMethod: return {"theta"};
            case ts::SchemeKind::TRBDF2: return {"trbdf2_gamma"};
            case ts::SchemeKind::GeneralizedAlpha: return {"generalized_alpha_rho_inf"};
            case ts::SchemeKind::Newmark: return {"newmark_beta", "newmark_gamma"};
            case ts::SchemeKind::DG1:
            case ts::SchemeKind::DG:
            case ts::SchemeKind::CG1:
            case ts::SchemeKind::CG2:
            case ts::SchemeKind::CG:
                return {"dg_degree", "cg_degree", "collocation_solve", "collocation_max_outer_iterations",
                        "collocation_outer_tolerance"};
            default: return {};
        }
    };
    for (const auto scheme : ts_test::kSchemeKinds) {
        SCOPED_TRACE(std::string(ts::schemeName(scheme)));
        const auto opts = identityTestOptions(scheme);
        const auto recorded = ts::integratorIdentityWords(opts);
        EXPECT_TRUE(ts::integratorIdentityWordsMatch(opts, recorded));
        const auto compared = identityOptions(scheme);
        EXPECT_EQ(recorded.size(), compared.size() + 1);
        for (const auto& [name, edit] : edits) {
            SCOPED_TRACE(name);
            auto other = opts;
            edit(other);
            const bool in_identity = std::find(compared.begin(), compared.end(), name) != compared.end();
            EXPECT_EQ(ts::integratorIdentityWordsMatch(other, recorded), !in_identity);
        }
        // Another scheme's words, and a list one word short or long.
        for (const auto another : ts_test::kSchemeKinds) {
            if (another != scheme) {
                EXPECT_FALSE(ts::integratorIdentityWordsMatch(identityTestOptions(another), recorded));
            }
        }
        auto longer = recorded;
        longer.push_back(0);
        EXPECT_FALSE(ts::integratorIdentityWordsMatch(opts, longer));
        EXPECT_FALSE(ts::integratorIdentityWordsMatch(
            opts, std::span<const std::uint64_t>(recorded).first(recorded.size() - 1)));
    }
    // A real option compares by value.
    const auto bits = [](double value) { return std::bit_cast<std::uint64_t>(value); };
    const auto word = [](ts::SchemeKind scheme) { return static_cast<std::uint64_t>(scheme); };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto alpha = ts_test::schemeOptions(ts::SchemeKind::GeneralizedAlpha, 0.0);
    EXPECT_TRUE(ts::integratorIdentityWordsMatch(alpha, std::vector<std::uint64_t>{word(alpha.scheme), bits(-0.0)}));
    EXPECT_FALSE(ts::integratorIdentityWordsMatch(alpha, std::vector<std::uint64_t>{word(alpha.scheme), bits(nan)}));
    alpha.generalized_alpha_rho_inf = nan;
    EXPECT_FALSE(ts::integratorIdentityWordsMatch(alpha, ts::integratorIdentityWords(alpha)));
    auto tolerance = identityTestOptions(ts::SchemeKind::CG);
    tolerance.collocation_outer_tolerance = 0.0;
    auto negative_zero = ts::integratorIdentityWords(tolerance);
    negative_zero.back() = bits(-0.0);
    EXPECT_TRUE(ts::integratorIdentityWordsMatch(tolerance, negative_zero));
    EXPECT_FALSE(ts::integratorIdentityWordsMatch(alpha, std::span<const std::uint64_t>{}));
}

// ---- Time-history packets ----

/// The text of the exception @p run throws, or "no refusal".
std::string packetRefusal(const std::function<void()>& run)
{
    try {
        run();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "no refusal";
}

// G26: the packet carries every slot and the clock to a system whose field ids, field order and row numbers differ;
// each value reaches the row of its key, and the receiving system writes the same words.
TEST(TimeHistoryPacket, RestoresEverySlotByRowKeyOnAnotherNumbering)
{
    const auto factory = ts_test::createTestFactory();
    ASSERT_NE(factory, nullptr);
    for (const bool hex : {false, true}) {
        const auto md = hex ? fst::hexMesh(2, 1, 1) : fst::triMesh(3);
        const auto source = fst::packetTestSystem(md, false, false);
        const auto target = fst::packetTestSystem(md, true, true);
        ASSERT_NE(source.identity.restricted_fields.front().first, target.identity.restricted_fields.front().first);
        const auto n = source.built.sys->dofHandler().getNumDofs();
        for (const bool rates : {true, false}) {
            SCOPED_TRACE(std::string(hex ? "Hex8" : "Tri3") + (rates ? ", with rates" : ", without rates"));
            auto history = ts::TimeHistory::allocate(*factory, n, rates ? 3 : 1, rates);
            fst::seedPacketHistory(source, history);
            const auto words = source.write(history);
            ASSERT_GT(words.size(), 3u);
            EXPECT_EQ(words[0], 0x5356504d48495331ull); // the version word
            EXPECT_EQ(words[1], 0x5u);                   // the support's identity word
            EXPECT_EQ(words[2], static_cast<std::uint64_t>(n));
            EXPECT_EQ(words.back(), svmp::FE::wordStreamDigest(svmp::FE::kBytesStandardAvalanche,
                                                               std::span(words).first(words.size() - 1)));
            auto restored = target.read(*factory, words);
            EXPECT_EQ(restored.stepIndex(), 7);
            EXPECT_EQ(restored.time(), 0.625);
            EXPECT_EQ(restored.dt(), 0.125);
            EXPECT_EQ(restored.dtPrev(), 0.0625);
            EXPECT_EQ(std::vector<double>(restored.dtHistory().begin(), restored.dtHistory().end()),
                      std::vector<double>(history.dtHistory().begin(), history.dtHistory().end()));
            EXPECT_EQ(restored.historyDepth(), rates ? 3 : 1);
            EXPECT_EQ(restored.hasUDotState(), rates);
            EXPECT_EQ(restored.hasUDDotState(), rates);
            EXPECT_EQ(fst::packetSlotMismatches(target, restored), 0);
            // The words name no field id and no row number.
            EXPECT_EQ(target.write(restored), words);
        }
    }
}

// The providers are collective: each runs once per packet, in the order support, restricted rows, other rows, before
// the packet forms its rows, and a provider's refusal reaches the caller.
TEST(TimeHistoryPacket, CallsItsProvidersOnceEachInOrder)
{
    const auto factory = ts_test::createTestFactory();
    ASSERT_NE(factory, nullptr);
    auto p = fst::packetTestSystem(fst::triMesh(2), false, false);
    std::vector<std::string> calls;
    const auto recorded = [&calls](std::string name, auto provider) {
        return [&calls, name, provider] {
            calls.push_back(name);
            return provider();
        };
    };
    p.identity.support = recorded("support", p.identity.support);
    p.identity.restricted_rows = recorded("restricted", p.identity.restricted_rows);
    p.identity.other_rows = recorded("other", p.identity.other_rows);
    auto history = ts::TimeHistory::allocate(*factory, p.built.sys->dofHandler().getNumDofs(), 1);
    fst::seedPacketHistory(p, history);
    const std::vector<std::string> order{"support", "restricted", "other"};
    const auto words = p.write(history);
    EXPECT_EQ(calls, order);
    calls.clear();
    (void)p.read(*factory, words);
    EXPECT_EQ(calls, order);

    calls.clear();
    p.identity.restricted_rows = [&calls]() -> systems::PersistentRowKeys {
        calls.push_back("refused");
        throw std::invalid_argument("provider refusal");
    };
    EXPECT_EQ(packetRefusal([&] { (void)p.write(history); }), "provider refusal");
    EXPECT_EQ(calls, (std::vector<std::string>{"support", "refused"}));
}

// Every refusal names its check with the owner's text.
TEST(TimeHistoryPacket, RefusesDamageAnotherIdentityIncompleteRowsAndInvalidClocks)
{
    const auto factory = ts_test::createTestFactory();
    ASSERT_NE(factory, nullptr);
    const auto md = fst::triMesh(2);
    const auto p = fst::packetTestSystem(md, false, false);
    const auto n = p.built.sys->dofHandler().getNumDofs();
    auto history = ts::TimeHistory::allocate(*factory, n, 3, true);
    fst::seedPacketHistory(p, history);
    const auto words = p.write(history);
    const auto read = [&](const fst::PacketTestSystem& receiver, const std::vector<std::uint64_t>& received) {
        return packetRefusal([&] { (void)receiver.read(*factory, received); });
    };
    const auto write = [&](const fst::PacketTestSystem& writer, const ts::TimeHistory& h) {
        return packetRefusal([&] { (void)writer.write(h); });
    };
    const auto resealed = [](std::vector<std::uint64_t> w) {
        w.back() = svmp::FE::wordStreamDigest(svmp::FE::kBytesStandardAvalanche, std::span(w).first(w.size() - 1));
        return w;
    };
    // The clock header follows the identity words: depth, rates, step, time, dt, previous step, then the intervals.
    const auto header = words.size() - 1 - 6 * static_cast<std::size_t>(n) - 3 - 6;
    ASSERT_EQ(words[header], 3u);

    auto bad = words;
    bad[bad.size() - 2] ^= 1;
    EXPECT_EQ(read(p, bad), "read_check");
    bad = words;
    bad[0] ^= 1;
    EXPECT_EQ(read(p, resealed(bad)), "read_check");
    bad = words;
    bad[1] ^= 1;
    EXPECT_EQ(read(p, resealed(bad)), "read_identity");
    bad = words;
    bad[header] = 0;
    EXPECT_EQ(read(p, resealed(bad)), "read_clock_header");
    bad = words;
    bad.erase(bad.end() - 2);
    EXPECT_EQ(read(p, resealed(bad)), "read_count");
    bad = words;
    bad[header + 5] = std::bit_cast<std::uint64_t>(0.5); // a previous step that is not the last interval
    EXPECT_EQ(read(p, resealed(bad)), "clock");

    auto other_support = fst::packetTestSystem(md, true, true);
    other_support.identity.support = [] { return std::vector<std::uint64_t>{6u}; };
    EXPECT_EQ(read(other_support, words), "read_identity");
    auto other_mesh = fst::packetTestSystem(fst::triMesh(3), false, false);
    EXPECT_EQ(read(other_mesh, words), "read_identity");
    // The schema marks each restricted field's place in the list: the same fields in the other order are another schema.
    auto swapped = fst::packetTestSystem(md, false, false);
    std::swap(swapped.identity.restricted_fields[0], swapped.identity.restricted_fields[1]);
    EXPECT_EQ(read(swapped, words), "read_identity");

    // The rows: every row identified exactly once, the restricted fields' declarations as stated.
    auto missing = fst::packetTestSystem(md, false, false);
    missing.identity.other_rows = [rows = missing.identity.other_rows()] {
        auto fewer = rows;
        fewer.pop_back();
        return fewer;
    };
    EXPECT_EQ(write(missing, history), "rows_missing");
    EXPECT_EQ(read(missing, words), "rows_missing");
    auto repeated = fst::packetTestSystem(md, false, false);
    repeated.identity.other_rows = [rows = repeated.identity.other_rows()] {
        auto more = rows;
        more.emplace_back(std::vector<std::uint64_t>{std::numeric_limits<std::uint64_t>::max(), 99u},
                          rows.front().second);
        return more;
    };
    EXPECT_EQ(write(repeated, history), "rows_repeated");
    auto declared = fst::packetTestSystem(md, false, false);
    declared.identity.restricted_fields[0].second = true;
    EXPECT_EQ(write(declared, history), "rows_fields");
    auto undeclared = fst::packetTestSystem(md, false, false);
    undeclared.built.sys->attachment<systems::EndpointAlgebraicFields>().algebraic_fields.clear();
    EXPECT_EQ(write(undeclared, history), "rows_fields");

    // The slots and the clock.
    auto short_history = ts::TimeHistory::allocate(*factory, n - 1, 1);
    EXPECT_EQ(write(p, short_history), "write_slot_size");
    auto negative_interval = ts::TimeHistory::allocate(*factory, n, 3, true);
    fst::seedPacketHistory(p, negative_interval);
    negative_interval.setDtHistory(std::vector<double>{0.0625, -0.125, 0.25});
    EXPECT_EQ(write(p, negative_interval), "clock");
}

} // namespace
