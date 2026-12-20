/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_FieldStateRecordsMPI.cpp
 * @brief Field-state records written on one number of ranks and read on another.
 *
 * The writer and the reader each own the same mesh differently and list its
 * vertices and cells in their own local order. The registered test does this
 * at one rank count; the phase tests run as separate mpiexec launches
 * on 1, 2 and 4 ranks (FESystem runs on MPI_COMM_WORLD only, so another rank
 * count needs another launch). Every owned DOF must come back bit for bit with the
 * value of its physical node, component and cell (FieldStateTestSupport.h).
 */

#include <gtest/gtest.h>

#include "Assembly/GlobalSystemView.h"
#include "Backends/FSILS/FsilsFactory.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Backends/Interfaces/LinearSolver.h"
#include "Dofs/DofHandler.h"
#include "Forms/FormExpr.h"
#include "Forms/Vocabulary.h"
#include "Sparsity/DistributedSparsityPattern.h"
#include "Systems/FieldBinding.h"
#include "Systems/FieldStateRecords.h"
#include "Systems/FormsInstaller.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "Tests/Unit/Systems/FieldStateTestSupport.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeHistoryCheckpoint.h"
#include "TimeStepping/TimeLoop.h"

#include <mpi.h>

#include <array>
#include <cstdio>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <iostream>
#include <string>
#include <vector>

namespace svmp::FE::systems {
namespace {

using namespace field_state_test;

int worldRank()
{
    int r = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    return r;
}

int worldSize()
{
    int s = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &s);
    return s;
}

/// The mesh owned by @p ranks ranks (contiguous gid blocks, or round robin by gid) in a local order of its own.
MeshData partitioned(const MeshData& base, int ranks, bool round_robin, unsigned seed)
{
    MeshData m = shuffled(base, seed);
    const auto nc = m.cells.size();
    for (std::size_t c = 0; c < nc; ++c) {
        std::size_t position = 0;
        for (std::size_t d = 0; d < nc; ++d) position += (m.cell_gids[d] < m.cell_gids[c]) ? 1u : 0u;
        m.cell_owner[c] = round_robin ? static_cast<int>(position % static_cast<std::size_t>(ranks))
                                      : static_cast<int>(position * static_cast<std::size_t>(ranks) / nc);
    }
    return m;
}

std::vector<GlobalIndex> ownedRows(const BuiltSystem& b)
{
    return b.sys->dofHandler().getPartition().locallyOwned().toVector();
}

constexpr int kLevels = 2;

std::vector<FieldDef> fieldsFor(bool hex)
{
    if (hex) {
        return {{"q1", spaces::SpaceType::H1, 1, 3},
                {"q2", spaces::SpaceType::H1, 2, 1},
                {"q3", spaces::SpaceType::H1, 3, 1},
                {"zh", spaces::SpaceType::L2, 1, 2}};
    }
    return {{"w", spaces::SpaceType::H1, 1, 2}, {"p2", spaces::SpaceType::H1, 2, 1},
            {"p3", spaces::SpaceType::H1, 3, 1},  {"z0", spaces::SpaceType::L2, 0, 1},
            {"z1", spaces::SpaceType::L2, 1, 2},  {"z2", spaces::SpaceType::L2, 2, 1},
            {"lambda", spaces::SpaceType::H1, 1, 1, true}};
}

MeshData baseMesh(bool hex)
{
    return hex ? hexMesh(3, 2, 2) : triMesh(6);
}

/// Write the identity values of every owned DOF (all ranks of MPI_COMM_WORLD).
void writePhase(const MeshData& mesh, const std::vector<FieldDef>& defs, const std::filesystem::path& dir)
{
    const auto b = buildSystem(mesh, defs, false, true, worldRank(), worldSize(), MPI_COMM_WORLD);
    const auto rows = ownedRows(b);
    std::vector<std::vector<double>> values(kLevels);
    std::vector<FieldStateValues> spans;
    for (int l = 0; l < kLevels; ++l) {
        const auto expected = expectedValues(b, l);
        for (const auto r : rows) values[static_cast<std::size_t>(l)].push_back(expected[static_cast<std::size_t>(r)]);
    }
    for (int l = 0; l < kLevels; ++l) spans.push_back({"level" + std::to_string(l), values[static_cast<std::size_t>(l)]});
    const std::vector<std::pair<std::string, std::string>> meta{{"writers", std::to_string(worldSize())}};
    writeFieldStateRecords(*b.sys, dir, rows, spans, meta);
}

/// Read on all ranks; returns {mismatches, restored values, writer parts} summed over the world.
std::array<long long, 3> readPhase(const MeshData& mesh, const std::vector<FieldDef>& defs,
                                   const std::filesystem::path& dir)
{
    const auto b = buildSystem(mesh, defs, false, true, worldRank(), worldSize(), MPI_COMM_WORLD);
    const auto rows = ownedRows(b);
    const auto manifest = readFieldStateManifest(*b.sys, dir);
    std::vector<std::vector<double>> values(kLevels, std::vector<double>(rows.size(), -1.0));
    std::vector<FieldStateOutput> outs;
    for (int l = 0; l < kLevels; ++l) outs.push_back({"level" + std::to_string(l), values[static_cast<std::size_t>(l)]});
    readFieldStateRecords(*b.sys, dir, manifest, rows, outs);
    long long local[3] = {0, 0, 0};
    for (int l = 0; l < kLevels; ++l) {
        const auto expected = expectedValues(b, l);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            ++local[1];
            if (values[static_cast<std::size_t>(l)][i] != expected[static_cast<std::size_t>(rows[i])]) ++local[0];
        }
    }
    local[2] = worldRank() == 0 ? static_cast<long long>(manifest.parts.size()) : 0;
    long long sum[3] = {0, 0, 0};
    MPI_Allreduce(local, sum, 3, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    return {sum[0], sum[1], sum[2]};
}

std::filesystem::path baseDir()
{
    const char* env = std::getenv("SVMP_FIELD_STATE_DIR");
    const char* tmp = std::getenv("TMPDIR");
    return env != nullptr ? std::filesystem::path(env)
                          : std::filesystem::path(tmp != nullptr ? tmp : "/tmp") / "svfe_field_state_mpi";
}

// Same rank count, another ownership and local order: the reader's owned sets differ from the writer's.
TEST(FieldStateRecordsMPI, ReownedTransferIsExact)
{
    for (const bool hex : {false, true}) {
        const auto base = baseMesh(hex);
        const auto defs = fieldsFor(hex);
        const auto dir = baseDir() / ((hex ? "reown_hex_np" : "reown_tri_np") + std::to_string(worldSize()));
        if (worldRank() == 0) std::filesystem::remove_all(dir);
        MPI_Barrier(MPI_COMM_WORLD);
        writePhase(partitioned(base, worldSize(), false, 101u), defs, dir);
        MPI_Barrier(MPI_COMM_WORLD);
        const auto r = readPhase(partitioned(base, worldSize(), true, 202u), defs, dir);
        if (worldRank() == 0) {
            std::cout << "P1-H-4 " << (hex ? "Hex8" : "Tri3") << " " << worldSize() << " ranks re-owned: mismatches="
                      << r[0] << " restored_values=" << r[1] << std::endl;
        }
        EXPECT_EQ(r[0], 0);
        EXPECT_GT(r[1], 0);
    }
}

// Rank-count change, phase 1 (run as its own mpiexec launch): write on this many ranks.
// Phase tests of rank-count changes: each is one mpiexec launch of a CTest fixture chain (FE/CMakeLists.txt),
// sharing the directory SVMP_FIELD_STATE_DIR; without it they are skipped.
bool phaseDirectoryGiven()
{
    return std::getenv("SVMP_FIELD_STATE_DIR") != nullptr;
}

TEST(FieldStateRecordsMPI, WriteForRankCountChange)
{
    if (!phaseDirectoryGiven()) {
        GTEST_SKIP() << "a phase of the rank-count-change chain (SVMP_FIELD_STATE_DIR unset)";
    }
    for (const bool hex : {false, true}) {
        const auto dir = baseDir() / ((hex ? "hex_w" : "tri_w") + std::to_string(worldSize()));
        if (worldRank() == 0) std::filesystem::remove_all(dir);
        MPI_Barrier(MPI_COMM_WORLD);
        writePhase(partitioned(baseMesh(hex), worldSize(), false, 101u + static_cast<unsigned>(worldSize())),
                   fieldsFor(hex), dir);
    }
}

// Rank-count change, phase 2: read every checkpoint written on another number of ranks.
TEST(FieldStateRecordsMPI, ReadAfterRankCountChange)
{
    if (!phaseDirectoryGiven()) {
        GTEST_SKIP() << "a phase of the rank-count-change chain (SVMP_FIELD_STATE_DIR unset)";
    }
    int read = 0;
    for (const bool hex : {false, true}) {
        for (const int writers : {1, 2, 3, 4, 8}) {
            const auto dir = baseDir() / ((hex ? "hex_w" : "tri_w") + std::to_string(writers));
            if (writers == worldSize() || !std::filesystem::exists(dir / "manifest")) {
                continue;
            }
            const auto r = readPhase(partitioned(baseMesh(hex), worldSize(), true, 303u + static_cast<unsigned>(worldSize())),
                                     fieldsFor(hex), dir);
            ++read;
            if (worldRank() == 0) {
                std::cout << "P1-H-4 " << (hex ? "Hex8" : "Tri3") << " " << writers << " -> " << worldSize()
                          << " ranks: mismatches=" << r[0] << " restored_values=" << r[1]
                          << " writer_parts=" << r[2] << std::endl;
            }
            EXPECT_EQ(r[0], 0) << writers << " -> " << worldSize();
            EXPECT_EQ(r[2], writers);
        }
    }
    EXPECT_GT(read, 0) << "no checkpoint from another rank count under " << baseDir();
}

// ---------------------------------------------------------------------------
// Time stepping across rank counts (run as separate mpiexec launches; see the
// lane's Slurm script). A nodal system (H1 P1 vector u, H1 P1 scalar p),
// nonlinear reaction with loads, FSILS with the gathered direct solve.
// Environment: SVMP_CHAIN_SCHEME (GA or BDF2), SVMP_CHAIN_FROM (checkpoint to
// start from, empty for the initial data), SVMP_CHAIN_STOP (absolute step to
// stop at, writing SVMP_CHAIN_TO there), SVMP_CHAIN_DUMP (path prefix for the
// per-step values of the owned DOFs, keyed by physical node).
// ---------------------------------------------------------------------------

std::string envOr(const char* name, const std::string& fallback)
{
    const char* v = std::getenv(name);
    return v != nullptr ? std::string(v) : fallback;
}

TEST(FieldStateRecordsMPI, TimeSteppingAcrossRankCounts)
{
    namespace ts = timestepping;
    if (std::getenv("SVMP_CHAIN_STOP") == nullptr) {
        GTEST_SKIP() << "a phase of the time-stepping rank-count chain (SVMP_CHAIN_STOP unset)";
    }
    const int me = worldRank();
    const int world = worldSize();
    const auto scheme = envOr("SVMP_CHAIN_SCHEME", "GA");
    const auto from = envOr("SVMP_CHAIN_FROM", "");
    const int stop = std::stoi(envOr("SVMP_CHAIN_STOP", "12"));
    const auto to = envOr("SVMP_CHAIN_TO", "");
    const auto dump = envOr("SVMP_CHAIN_DUMP", "");

    const auto md = partitioned(triMesh(6), world, false, 11u);
    auto mesh = std::make_shared<MeshDataAccess>(md, me);
    FESystem sys(mesh);
    FieldBinding fields(sys, "chain");
    const auto U = fields.unknown("u", spaces::Space(spaces::SpaceType::H1, md.type, 1, 2));
    const auto P = fields.unknown("p", spaces::Space(spaces::SpaceType::H1, md.type, 1, 1));
    sys.addOperator("op");
    const auto c = [](double v) { return forms::FormExpr::constant(v); };
    const auto x = forms::x();
    const auto t = forms::t();
    const auto x0 = forms::component(x, 0);
    const auto x1 = forms::component(x, 1);
    const auto f = forms::as_vector({(c(1.0) + t) * (c(1.0) + c(2.0) * x0 - x1), forms::exp(-t) * (x0 + c(3.0) * x1)});
    const auto g = (c(1.0) + t * t) * (c(2.0) - x0 + x1);
    const auto residual =
        (forms::inner(forms::dt(U.state), U.test) + c(2.0) * forms::inner(U.state, U.test) +
         c(0.05) * (c(1.0) + forms::inner(U.state, U.state)) * forms::inner(U.state, U.test) -
         forms::inner(f, U.test)).dx() +
        (forms::dt(P.state) * P.test + c(1.5) * P.state * P.test - g * P.test).dx();
    FormInstallOptions install;
    install.compiler_options.jit.enable = true;
    install.compiler_options.use_symbolic_tangent = true;
    (void)installFormulation(sys, "op", {U.id, P.id}, residual, install);
    SetupOptions opts;
    opts.dof_options.global_numbering = dofs::GlobalNumberingMode::DenseGlobalIds;
    opts.dof_options.ownership = dofs::OwnershipStrategy::LowestRank;
    opts.dof_options.my_rank = me;
    opts.dof_options.world_size = world;
    opts.dof_options.mpi_comm = MPI_COMM_WORLD;
    SetupInputs inputs;
    inputs.topology_override = topologyOf(md, me, world);
    sys.setup(opts, inputs);
    const auto n = sys.dofHandler().getNumDofs();

    backends::FsilsFactory factory(3, sys.dofPermutation(), MPI_COMM_WORLD);
    const auto* pattern = sys.distributedSparsityIfAvailable("op");
    std::unique_ptr<backends::GenericMatrix> primer;
    if (pattern != nullptr) {
        primer = factory.createMatrix(*pattern); // vectors take the matrix layout
    } else {
        primer = factory.createMatrix(sys.sparsity("op"));
    }
    backends::SolverOptions direct;
    direct.method = backends::SolverMethod::Direct;
    auto linear = factory.createLinearSolver(direct);
    TransientSystem transient(sys, std::make_shared<BackwardDifferenceIntegrator>());

    ts::TimeLoopOptions loop;
    loop.t0 = 0.0;
    loop.t_end = 0.75;
    loop.dt = 1.0 / 16.0;
    loop.scheme = scheme == "BDF2" ? ts::SchemeKind::BDF2 : ts::SchemeKind::GeneralizedAlpha;
    loop.generalized_alpha_rho_inf = 0.5;
    loop.newton.residual_op = "op";
    loop.newton.jacobian_op = "op";
    loop.newton.max_iterations = 12;
    loop.newton.abs_tolerance = 1e-12;
    loop.newton.rel_tolerance = 1e-12;

    auto history = ts::TimeHistory::allocate(factory, n, 2);
    int start = 0;
    if (!from.empty()) {
        const auto resume = ts::readTimeHistoryCheckpoint(transient, factory, history, loop, from);
        loop.t0 = resume.t0;
        loop.dt = resume.dt;
        start = resume.step_index;
    } else {
        const auto rows = history.u().ownedGlobalRows();
        std::vector<double> init(rows.size());
        // Initial data by physical node, so every rank count starts from the same state.
        std::vector<double> by_row(static_cast<std::size_t>(n), 0.0);
        for (const auto& [name, id] : std::vector<std::pair<std::string, FieldId>>{{"u", U.id}, {"p", P.id}}) {
            const auto offset = sys.fieldDofOffset(id);
            for (const auto& [dof, ident] : dofIdentities(sys, md, id)) {
                by_row[static_cast<std::size_t>(offset + dof)] = 0.3 + 0.25 * identityValue(name, ident, 0);
            }
        }
        for (std::size_t i = 0; i < rows.size(); ++i) init[i] = by_row[static_cast<std::size_t>(rows[i])];
        for (int k = 1; k <= history.historyDepth(); ++k) {
            auto view_k = history.uPrevK(k).createAssemblyView();
            view_k->beginAssemblyPhase();
            view_k->setVectorEntries(rows, init);
            view_k->finalizeAssembly();
            history.uPrevK(k).updateGhosts();
        }
        history.resetCurrentToPrevious();
        history.setPrevDt(loop.dt);
    }
    loop.max_steps = stop - start;
    ASSERT_GT(loop.max_steps, 0);

    // Per-step dump of the owned DOFs keyed by (field, component, physical node).
    std::vector<std::pair<GlobalIndex, std::string>> keys; // row -> "field comp x y"
    for (const auto& [name, id] : std::vector<std::pair<std::string, FieldId>>{{"u", U.id}, {"p", P.id}}) {
        const auto offset = sys.fieldDofOffset(id);
        for (const auto& [dof, ident] : dofIdentities(sys, md, id)) {
            keys.emplace_back(offset + dof, name + " " + std::to_string(ident.component) + " " +
                                                std::to_string(ident.node[0]) + " " + std::to_string(ident.node[1]));
        }
    }
    std::sort(keys.begin(), keys.end());
    std::ofstream out;
    if (!dump.empty()) {
        if (me == 0) {
            std::filesystem::create_directories(std::filesystem::path(dump).parent_path());
        }
        MPI_Barrier(MPI_COMM_WORLD);
        // The first phase of a chain starts the dump; later phases append.
        out.open(dump + ".rank" + std::to_string(me), from.empty() ? std::ios::trunc : std::ios::app);
    }
    int newton = 0;
    ts::TimeLoopCallbacks cb;
    cb.on_nonlinear_done = [&](const ts::TimeHistory&, const ts::NewtonReport& nr) { newton = nr.iterations; };
    cb.on_step_completed = [&](const ts::TimeHistory& h, const ts::StepResume& next) {
        if (out.is_open()) {
            auto& u = const_cast<backends::GenericVector&>(h.u());
            const auto rows = u.ownedGlobalRows();
            std::vector<double> values(rows.size());
            u.createGhostedReadView()->getVectorEntries(rows, values);
            char line[160];
            std::snprintf(line, sizeof(line), "meta %d %a %a %d %d\n", h.stepIndex(), h.time(), h.dtPrev(), newton, world);
            if (me == 0) out << line;
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const auto it = std::lower_bound(keys.begin(), keys.end(), std::make_pair(rows[i], std::string()));
                std::snprintf(line, sizeof(line), " %.17g\n", values[i]);
                out << "val " << h.stepIndex() << " " << it->second << line;
            }
        }
        if (h.stepIndex() == stop && !to.empty()) {
            ts::writeTimeHistoryCheckpoint(transient, h, loop, next, to);
        }
    };
    const auto report = ts::TimeLoop(loop).run(transient, factory, *linear, history, cb);
    if (me == 0) {
        std::cout << "P1-H-5 phase ranks=" << world << " scheme=" << scheme << " from_step=" << start << " to_step=" << stop
                  << " steps_taken=" << report.steps_taken << " message=" << report.message << std::endl;
    }
    EXPECT_EQ(report.steps_taken, stop - start);
}

/// Dump of a time-stepping phase chain: per step the meta line (time, dt, Newton iterations) and the
/// values keyed by "field comp x y".
struct ChainDump {
    std::map<int, std::array<std::string, 3>> meta;
    std::map<int, std::map<std::string, double>> values;
};

ChainDump loadChainDump(const std::string& prefix)
{
    ChainDump d;
    const std::filesystem::path p(prefix);
    for (const auto& entry : std::filesystem::directory_iterator(p.parent_path())) {
        const auto name = entry.path().filename().string();
        if (name.rfind(p.filename().string() + ".rank", 0) != 0) continue;
        std::ifstream in(entry.path());
        std::string tag;
        while (in >> tag) {
            if (tag == "meta") {
                int step = 0;
                std::string t, dt, newton, ranks;
                in >> step >> t >> dt >> newton >> ranks;
                d.meta[step] = {t, dt, newton};
            } else if (tag == "val") {
                int step = 0;
                std::string field, comp, x, y;
                double v = 0.0;
                in >> step >> field >> comp >> x >> y >> v;
                d.values[step][field + " " + comp + " " + x + " " + y] = v;
            }
        }
    }
    return d;
}

// The last link of the chain: the chained run against the uninterrupted one (rank 0 compares the dumps).
TEST(FieldStateRecordsMPI, TimeSteppingAcrossRankCountsMatchesTheUninterruptedRun)
{
    const char* ref = std::getenv("SVMP_CHAIN_COMPARE_REF");
    const char* chain = std::getenv("SVMP_CHAIN_COMPARE_CHAIN");
    if (ref == nullptr || chain == nullptr) {
        GTEST_SKIP() << "the comparison of the time-stepping rank-count chain (SVMP_CHAIN_COMPARE_* unset)";
    }
    if (worldRank() != 0) {
        return;
    }
    const auto a = loadChainDump(ref);
    const auto b = loadChainDump(chain);
    ASSERT_FALSE(a.meta.empty());
    EXPECT_EQ(a.meta, b.meta) << "times, step sizes or Newton iterations differ";
    std::map<std::string, double> worst;
    std::map<std::string, double> scale;
    std::size_t missing = 0;
    for (const auto& [step, values] : a.values) {
        const auto it = b.values.find(step);
        for (const auto& [key, v] : values) {
            const auto field = key.substr(0, key.find(' '));
            if (it == b.values.end() || !it->second.count(key)) {
                ++missing;
                continue;
            }
            worst[field] = std::max(worst[field], std::abs(it->second.at(key) - v));
            scale[field] = std::max(scale[field], std::abs(v));
        }
    }
    std::ostringstream os;
    for (const auto& [field, w] : worst) os << " " << field << ":" << w / scale[field];
    std::cout << "P1-H-5 chain " << chain << " vs " << ref << ": steps=" << b.meta.size() << " missing=" << missing
              << " same_times_dts_newton=" << (a.meta == b.meta) << " max_rel_diff" << os.str() << std::endl;
    EXPECT_EQ(missing, 0u);
    for (const auto& [field, w] : worst) {
        EXPECT_LE(w / scale[field], 1e-10) << field;
    }
}

/// A distributed vector factory whose vectors give rank r the contiguous block @p block of the n rows.
std::unique_ptr<backends::BackendFactory> blockRowFactory(GlobalIndex n, int block)
{
    backends::BackendFactory::CreateOptions options;
    options.mpi_comm = MPI_COMM_WORLD;
    const auto world = static_cast<GlobalIndex>(worldSize());
    const GlobalIndex begin = n * block / world;
    const GlobalIndex end = n * (block + 1) / world;
    sparsity::DistributedSparsityPattern diagonal(begin, end - begin, begin, end - begin, n, n);
    diagonal.setDofIndexing(sparsity::DistributedSparsityPattern::DofIndexing::NodalInterleaved);
    for (GlobalIndex row = begin; row < end; ++row) diagonal.addEntry(row, row);
    diagonal.finalize();
    auto factory = backends::BackendFactory::create(backends::BackendKind::FSILS, options);
    (void)factory->createMatrix(diagonal); // vectors take the matrix layout
    return factory;
}

// A time-history packet (TimeHistoryCheckpoint.h) written on every rank and read on another ownership of the cells,
// the DOFs and the backend rows, with another field order and numbering: every slot comes back bit for bit by row
// key, and the receiver writes the same words.
TEST(FieldStateRecordsMPI, TimeHistoryPacketRestoresOnAnotherOwnership)
{
    namespace ts = timestepping;
    for (const bool hex : {false, true}) {
        const auto base = baseMesh(hex);
        const auto source = packetTestSystem(partitioned(base, worldSize(), false, 101u), false, true, worldRank(),
                                             worldSize(), MPI_COMM_WORLD);
        const auto target = packetTestSystem(partitioned(base, worldSize(), true, 202u), true, true, worldRank(),
                                             worldSize(), MPI_COMM_WORLD);
        const auto n = source.built.sys->dofHandler().getNumDofs();
        ASSERT_EQ(target.built.sys->dofHandler().getNumDofs(), n);
        const auto writer = blockRowFactory(n, worldRank());
        const auto reader = blockRowFactory(n, worldSize() - 1 - worldRank());
        for (const bool rates : {true, false}) {
            SCOPED_TRACE(std::string(hex ? "Hex8" : "Tri3") + (rates ? ", with rates" : ", without rates"));
            auto history = ts::TimeHistory::allocate(*writer, n, rates ? 3 : 1, rates);
            seedPacketHistory(source, history);
            const auto words = source.write(history);
            auto restored = target.read(*reader, words);
            EXPECT_EQ(restored.stepIndex(), 7);
            EXPECT_EQ(restored.time(), 0.625);
            EXPECT_EQ(restored.dt(), 0.125);
            EXPECT_EQ(restored.dtPrev(), 0.0625);
            EXPECT_EQ(restored.historyDepth(), rates ? 3 : 1);
            EXPECT_EQ(restored.hasUDotState(), rates);
            if (worldSize() - 1 - worldRank() != worldRank()) {
                EXPECT_NE(restored.u().ownedGlobalRows(), history.u().ownedGlobalRows());
            }
            EXPECT_EQ(packetSlotMismatches(target, restored), 0);
            EXPECT_EQ(target.write(restored), words);
        }
    }
}

} // namespace
} // namespace svmp::FE::systems
