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
 * at one rank count; the DISABLED_ phases are run as separate mpiexec launches
 * on 1, 2 and 4 ranks (FESystem runs on MPI_COMM_WORLD only, so another rank
 * count needs another launch). Every owned DOF must come back bit for bit with the
 * value of its physical node, component and cell (FieldStateTestSupport.h).
 */

#include <gtest/gtest.h>

#include "Dofs/DofHandler.h"
#include "Systems/FieldStateRecords.h"
#include "Tests/Unit/Systems/FieldStateTestSupport.h"

#include <mpi.h>

#include <array>
#include <filesystem>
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
    return {{"vel", spaces::SpaceType::H1, 1, 2}, {"p2", spaces::SpaceType::H1, 2, 1},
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
TEST(FieldStateRecordsMPI, DISABLED_WriteForRankCountChange)
{
    for (const bool hex : {false, true}) {
        const auto dir = baseDir() / ((hex ? "hex_w" : "tri_w") + std::to_string(worldSize()));
        if (worldRank() == 0) std::filesystem::remove_all(dir);
        MPI_Barrier(MPI_COMM_WORLD);
        writePhase(partitioned(baseMesh(hex), worldSize(), false, 101u + static_cast<unsigned>(worldSize())),
                   fieldsFor(hex), dir);
    }
}

// Rank-count change, phase 2: read every checkpoint written on another number of ranks.
TEST(FieldStateRecordsMPI, DISABLED_ReadAfterRankCountChange)
{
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

} // namespace
} // namespace svmp::FE::systems
