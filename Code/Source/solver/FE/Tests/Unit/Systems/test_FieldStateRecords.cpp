/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_FieldStateRecords.cpp
 * @brief Partition-independent field-state records: every field type, renumbered
 *        and re-framed readers, and the refusals.
 *
 * Every DOF is filled with a value determined by its physical node, component
 * and (for cell DOFs) cell (FieldStateTestSupport.h), written, and read into a
 * system whose DOF numbering, field order, local mesh order or cell vertex
 * order differs. A DOF restored from the wrong key, slot or mode shows as a
 * wrong value.
 */

#include <gtest/gtest.h>

#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/BackendKind.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Core/FEException.h"
#include "Systems/FieldStateRecords.h"
#include "Tests/Unit/Systems/FieldStateTestSupport.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace svmp::FE::systems {
namespace {

using namespace field_state_test;

std::filesystem::path scratchDir(const std::string& name)
{
    const char* tmp = std::getenv("TMPDIR");
    auto dir = std::filesystem::path(tmp != nullptr ? tmp : "/tmp") / ("svfe_field_state_" + name);
    std::filesystem::remove_all(dir);
    return dir;
}

std::unique_ptr<backends::BackendFactory> eigenFactory()
{
    return backends::BackendFactory::create(backends::BackendKind::Eigen);
}

/// Vectors of @p b filled with the expected values of @p levels levels.
std::vector<std::unique_ptr<backends::GenericVector>> filledLevels(const BuiltSystem& b,
                                                                   const backends::BackendFactory& factory,
                                                                   int levels)
{
    const auto n = b.sys->dofHandler().getNumDofs();
    std::vector<std::unique_ptr<backends::GenericVector>> out;
    for (int l = 0; l < levels; ++l) {
        auto v = factory.createVector(n);
        const auto expected = expectedValues(b, l);
        auto span = v->localSpan();
        for (GlobalIndex i = 0; i < n; ++i) {
            span[static_cast<std::size_t>(i)] = expected[static_cast<std::size_t>(i)];
        }
        out.push_back(std::move(v));
    }
    return out;
}

void writeLevels(const BuiltSystem& b, const std::filesystem::path& dir,
                 const std::vector<std::unique_ptr<backends::GenericVector>>& vectors)
{
    std::vector<FieldStateLevel> levels;
    for (std::size_t l = 0; l < vectors.size(); ++l) {
        levels.push_back({"level" + std::to_string(l), vectors[l].get()});
    }
    const std::vector<std::pair<std::string, std::string>> meta{{"note", "field state test"}};
    writeFieldStateRecords(*b.sys, dir, levels, meta);
}

/// Read every level into fresh vectors and count DOFs whose value differs from its identity value.
std::size_t readAndCountMismatches(const BuiltSystem& b, const std::filesystem::path& dir,
                                   const backends::BackendFactory& factory, int levels, std::string* first = nullptr)
{
    const auto n = b.sys->dofHandler().getNumDofs();
    const auto manifest = readFieldStateManifest(*b.sys, dir);
    std::vector<std::unique_ptr<backends::GenericVector>> vectors;
    std::vector<FieldStateTarget> targets;
    for (int l = 0; l < levels; ++l) {
        vectors.push_back(factory.createVector(n));
        vectors.back()->zero();
        targets.push_back({"level" + std::to_string(l), vectors.back().get()});
    }
    readFieldStateRecords(*b.sys, dir, manifest, targets);
    std::size_t mismatches = 0;
    for (int l = 0; l < levels; ++l) {
        const auto expected = expectedValues(b, l);
        const auto span = vectors[static_cast<std::size_t>(l)]->localSpan();
        for (GlobalIndex i = 0; i < n; ++i) {
            if (span[static_cast<std::size_t>(i)] != expected[static_cast<std::size_t>(i)]) {
                if (mismatches == 0 && first != nullptr) {
                    *first = "level " + std::to_string(l) + " row " + std::to_string(i);
                }
                ++mismatches;
            }
        }
    }
    return mismatches;
}

std::vector<FieldDef> triFields()
{
    return {{"vel", spaces::SpaceType::H1, 1, 2},  {"p2", spaces::SpaceType::H1, 2, 1},
            {"p3", spaces::SpaceType::H1, 3, 1},   {"z0", spaces::SpaceType::L2, 0, 1},
            {"z1", spaces::SpaceType::L2, 1, 2},   {"z2", spaces::SpaceType::L2, 2, 1},
            {"lambda", spaces::SpaceType::H1, 1, 1, true}};
}

std::vector<FieldDef> hexFields()
{
    return {{"q1", spaces::SpaceType::H1, 1, 3},
            {"q2", spaces::SpaceType::H1, 2, 1},
            {"q3", spaces::SpaceType::H1, 3, 1},
            {"zh", spaces::SpaceType::L2, 1, 2}};
}

std::string entityCounts(const BuiltSystem& b)
{
    std::string out;
    for (const auto& [name, id] : b.ids) {
        const auto& h = b.sys->fieldDofHandler(id);
        const auto* e = h.getEntityDofMap();
        out += name + ":" + std::to_string(h.getNumDofs());
        if (e != nullptr) {
            const auto st = e->getStatistics();
            out += "(v" + std::to_string(st.n_vertex_dofs) + ",e" + std::to_string(st.n_edge_dofs) + ",f" +
                   std::to_string(st.n_face_dofs) + ",c" + std::to_string(st.n_cell_interior_dofs) +
                   ",frame_bytes " + std::to_string(e->entityFrameBytes()) + ")";
        }
        out += " ";
    }
    return out;
}

// P1-H-1: every field type into a reader with another field order, local mesh order and DOF numbering.
TEST(FieldStateRecords, RoundTripEveryFieldType)
{
    auto factory = eigenFactory();
    ASSERT_TRUE(factory);
    for (const bool hex : {false, true}) {
        const auto mesh = hex ? hexMesh(2, 2, 1) : triMesh(4);
        const auto defs = hex ? hexFields() : triFields();
        const auto writer = buildSystem(mesh, defs, /*reverse=*/false, /*spatial_ordering=*/true);
        const auto reader = buildSystem(shuffled(mesh, 17u), defs, /*reverse=*/true, /*spatial_ordering=*/false);
        const auto dir = scratchDir(hex ? "roundtrip_hex" : "roundtrip_tri");
        const int levels = 3;
        const auto written = filledLevels(writer, *factory, levels);
        writeLevels(writer, dir, written);

        // The numberings differ, so a copy by DOF index would fail.
        std::size_t moved = 0;
        const auto we = expectedValues(writer, 0);
        const auto re = expectedValues(reader, 0);
        for (std::size_t i = 0; i < we.size(); ++i) moved += (we[i] != re[i]) ? 1u : 0u;

        std::string first;
        const auto mismatches = readAndCountMismatches(reader, dir, *factory, levels, &first);
        std::cout << "P1-H-1 " << (hex ? "Hex8" : "Tri3") << " dofs=" << writer.sys->dofHandler().getNumDofs()
                  << " rows_renumbered=" << moved << " levels=" << levels << " mismatches=" << mismatches
                  << " fields: " << entityCounts(writer) << std::endl;
        EXPECT_GT(moved, 0u);
        EXPECT_EQ(mismatches, 0u) << "first mismatch at " << first;
    }
}

// P1-H-2: cells that list their vertices in another order (a reference-cell symmetry), with
// faces given in first-cell order so shared faces of a Q3 field change frame too.
TEST(FieldStateRecords, PermutedCellVertexOrderMapsModes)
{
    auto factory = eigenFactory();
    ASSERT_TRUE(factory);
    for (const bool hex : {false, true}) {
        auto mesh = hex ? hexMesh(2, 2, 1) : triMesh(4);
        mesh.explicit_faces = hex;
        const auto defs = hex ? hexFields() : triFields();
        const auto writer = buildSystem(mesh, defs, false, true);
        const auto reader = buildSystem(permutedCellVertices(mesh), defs, false, true);
        const auto dir = scratchDir(hex ? "permuted_hex" : "permuted_tri");
        const auto written = filledLevels(writer, *factory, 2);
        writeLevels(writer, dir, written);
        std::string first;
        const auto mismatches = readAndCountMismatches(reader, dir, *factory, 2, &first);
        std::cout << "P1-H-2 " << (hex ? "Hex8" : "Tri3") << " dofs=" << writer.sys->dofHandler().getNumDofs()
                  << " mismatches=" << mismatches << std::endl;
        EXPECT_EQ(mismatches, 0u) << "first mismatch at " << first;
    }
}

template <typename F>
std::string refusalMessage(F&& f)
{
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "(no refusal)";
}

// P1-H-6 (records part): field set, space, mesh, corrupted part, state outside the vector.
TEST(FieldStateRecords, RefusesMismatchedLayoutsAndMeshes)
{
    auto factory = eigenFactory();
    ASSERT_TRUE(factory);
    const auto mesh = triMesh(3);
    const auto defs = triFields();
    const auto writer = buildSystem(mesh, defs, false, true);
    const auto dir = scratchDir("refusals");
    writeLevels(writer, dir, filledLevels(writer, *factory, 1));

    auto expectRefusal = [&](const std::string& label, const BuiltSystem& reader, const std::string& needle) {
        const auto message = refusalMessage([&] { (void)readAndCountMismatches(reader, dir, *factory, 1); });
        std::cout << "P1-H-6 " << label << ": " << message << std::endl;
        EXPECT_NE(message.find(needle), std::string::npos) << label << ": " << message;
    };

    auto missing = defs;
    missing.pop_back();
    expectRefusal("missing field", buildSystem(mesh, missing, false, true), "only in the checkpoint: 'lambda'");
    auto extra = defs;
    extra.push_back({"extra", spaces::SpaceType::H1, 1, 1});
    expectRefusal("extra field", buildSystem(mesh, extra, false, true), "not in the checkpoint: 'extra'");
    auto renamed = defs;
    renamed[0].name = "velocity";
    expectRefusal("renamed field", buildSystem(mesh, renamed, false, true), "not in the checkpoint: 'velocity'");
    auto reorder = defs;
    reorder[1].order = 3;
    expectRefusal("order P2->P3", buildSystem(mesh, reorder, false, true), "field 'p2' has another space or basis");
    auto l2order = defs;
    l2order[4].order = 2;
    expectRefusal("L2 order 1->2", buildSystem(mesh, l2order, false, true), "field 'z1' has another space or basis");

    auto flipped = mesh;
    // Flip the diagonal of the first square: same vertices, other cells.
    flipped.cells[0] = {mesh.cells[0][0], mesh.cells[0][1], mesh.cells[1][2]};
    flipped.cells[1] = {mesh.cells[0][1], mesh.cells[0][2], mesh.cells[1][2]};
    expectRefusal("flipped diagonal", buildSystem(flipped, defs, false, true), "mesh connectivity differs");
    auto moved = mesh;
    moved.nodes[5][0] += 1e-3;
    expectRefusal("moved vertex", buildSystem(moved, defs, false, true), "mesh coordinates differ");

    // A corrupted part.
    const auto reader = buildSystem(mesh, defs, false, true);
    {
        std::fstream f(dir / "part-0.bin", std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(200);
        const char byte = 0x5a;
        f.write(&byte, 1);
    }
    expectRefusal("corrupted part", reader, "is corrupted");

    // State outside the unknown vector is refused at write.
    auto motion = buildSystem(mesh, defs, false, true);
    motion.sys->bindMeshMotionField(MeshMotionFieldRole::Displacement, motion.ids.at("vel"));
    const auto message = refusalMessage([&] { writeLevels(motion, scratchDir("refusal_motion"), filledLevels(motion, *factory, 1)); });
    std::cout << "P1-H-6 mesh motion at write: " << message << std::endl;
    EXPECT_NE(message.find("bound mesh-motion fields"), std::string::npos) << message;
}

// P1-H-9 (measurement): bytes of the recorded edge/face frames against the DOF map.
TEST(FieldStateRecords, EntityFrameMemory)
{
    const auto mesh = triMesh(64);
    const std::vector<FieldDef> defs{{"p1", spaces::SpaceType::H1, 1, 2},
                                     {"p2", spaces::SpaceType::H1, 2, 2},
                                     {"z", spaces::SpaceType::L2, 1, 2}};
    const auto b = buildSystem(mesh, defs, false, true);
    for (const auto& d : defs) {
        const auto& h = b.sys->fieldDofHandler(b.ids.at(d.name));
        const auto frame = h.getEntityDofMap()->entityFrameBytes();
        const auto map_bytes = h.getDofMap().getNumCells() * h.getDofMap().getMaxDofsPerCell() * sizeof(GlobalIndex);
        std::cout << "P1-H-9 Tri3 64x64 field " << d.name << " frame_bytes=" << frame
                  << " cell_dof_bytes~=" << map_bytes << std::endl;
        if (d.name != "p2") {
            EXPECT_EQ(frame, 0u);
        }
    }
}

} // namespace
} // namespace svmp::FE::systems
