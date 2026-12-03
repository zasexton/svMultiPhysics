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
#include "Assembly/Assembler.h"
#include "Systems/FieldStateRecords.h"
#include "Systems/GlobalKernel.h"
#include "Tests/Unit/Systems/FieldStateTestSupport.h"

#include <chrono>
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
    return {{"w", spaces::SpaceType::H1, 1, 2},  {"p2", spaces::SpaceType::H1, 2, 1},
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
    renamed[0].name = "w_renamed";
    expectRefusal("renamed field", buildSystem(mesh, renamed, false, true), "not in the checkpoint: 'w_renamed'");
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
    {
        // One message, not an exception text nested in another.
        const auto message = refusalMessage([&] { (void)readAndCountMismatches(reader, dir, *factory, 1); });
        std::size_t wrappers = 0;
        for (auto at = message.find("[FE Exception]"); at != std::string::npos; at = message.find("[FE Exception]", at + 1)) {
            ++wrappers;
        }
        EXPECT_EQ(wrappers, 1u) << message;
    }

    // State outside the unknown vector is refused at write.
    auto motion = buildSystem(mesh, defs, false, true);
    motion.sys->bindMeshMotionField(MeshMotionFieldRole::Displacement, motion.ids.at("w"));
    const auto message = refusalMessage([&] { writeLevels(motion, scratchDir("refusal_motion"), filledLevels(motion, *factory, 1)); });
    std::cout << "P1-H-6 mesh motion at write: " << message << std::endl;
    EXPECT_NE(message.find("bound mesh-motion fields"), std::string::npos) << message;
}

// Write every level of @p writer, read into @p reader, return the mismatch count (or throw).
std::size_t transferMismatches(const BuiltSystem& writer, const BuiltSystem& reader, const std::string& tag, int levels,
                               std::string* first = nullptr)
{
    auto factory = eigenFactory();
    const auto dir = scratchDir(tag);
    writeLevels(writer, dir, filledLevels(writer, *factory, levels));
    return readAndCountMismatches(reader, dir, *factory, levels, first);
}

// P1-H-10: H(curl)/H(div) fields (oriented moments, one component block) round trip into a reader with
// another field order, local mesh order and DOF numbering.
TEST(FieldStateRecords, VectorBasisFieldsRoundTrip)
{
    struct Case {
        std::string label;
        MeshData mesh;
        std::vector<FieldDef> defs;
    };
    const std::vector<Case> cases{
        {"Tet4", tetMesh(1),
         {{"e0", spaces::SpaceType::HCurl, 0, 3}, {"e1", spaces::SpaceType::HCurl, 1, 3},
          {"f0", spaces::SpaceType::HDiv, 0, 3}, {"f1", spaces::SpaceType::HDiv, 1, 3}, {"s", spaces::SpaceType::H1, 1, 1}}},
        {"Tri3", triMesh(3),
         {{"e0", spaces::SpaceType::HCurl, 0, 2}, {"e1", spaces::SpaceType::HCurl, 1, 2},
          {"f0", spaces::SpaceType::HDiv, 0, 2}, {"f1", spaces::SpaceType::HDiv, 1, 2}, {"s", spaces::SpaceType::H1, 1, 1}}},
    };
    for (const auto& c : cases) {
        const auto writer = buildSystem(c.mesh, c.defs, false, true);
        const auto reader = buildSystem(shuffled(c.mesh, 23u), c.defs, true, false);
        std::string first;
        const auto mismatches = transferMismatches(writer, reader, "vector_basis_" + c.label, 2, &first);
        std::cout << "P1-H-10 " << c.label << " dofs=" << writer.sys->dofHandler().getNumDofs()
                  << " mismatches=" << mismatches << " fields: " << entityCounts(writer) << std::endl;
        EXPECT_EQ(mismatches, 0u) << c.label << " first mismatch at " << first;
    }
}

// P1-H-11: shared faces listed in another vertex order (faces given in first-cell order, cells permuted):
// a single normal moment changes sign with the face orientation, edge moments keep the canonical
// direction, and face moments that would mix are refused.
TEST(FieldStateRecords, VectorBasisReflectedFaces)
{
    auto mesh = tetMesh(1);
    mesh.explicit_faces = true;
    const auto permuted = permutedBy(mesh, referenceSymmetries(ElementType::Tetra4));
    const std::vector<FieldDef> defs{{"e0", spaces::SpaceType::HCurl, 0, 3}, {"f0", spaces::SpaceType::HDiv, 0, 3}};
    const auto writer = buildSystem(mesh, defs, false, true);
    const auto reader = buildSystem(permuted, defs, false, true);
    // How many shared faces of the H(div) field are listed in the opposite direction by the reader.
    std::size_t reversed = 0;
    {
        const auto* we = writer.sys->fieldDofHandler(writer.ids.at("f0")).getEntityDofMap();
        const auto* re = reader.sys->fieldDofHandler(reader.ids.at("f0")).getEntityDofMap();
        std::map<std::vector<GlobalIndex>, std::vector<GlobalIndex>> frames;
        for (GlobalIndex f = 0; f < we->numFaces(); ++f) {
            const auto fr = we->faceFrame(f);
            std::vector<GlobalIndex> key(fr.begin(), fr.end());
            std::sort(key.begin(), key.end());
            frames[key] = std::vector<GlobalIndex>(fr.begin(), fr.end());
        }
        for (GlobalIndex f = 0; f < re->numFaces(); ++f) {
            const auto fr = re->faceFrame(f);
            std::vector<GlobalIndex> key(fr.begin(), fr.end());
            std::sort(key.begin(), key.end());
            const auto& w = frames.at(key);
            const auto k = static_cast<std::size_t>(std::find(w.begin(), w.end(), fr[0]) - w.begin());
            reversed += (fr[1] == w[(k + 1) % 3]) ? 0u : 1u;
        }
    }
    std::string first;
    const auto mismatches = transferMismatches(writer, reader, "vector_basis_reflected", 2, &first);
    std::cout << "P1-H-11 Tet4 H(curl) o0 + H(div) o0, faces in first-cell order, permuted cells: faces_reversed="
              << reversed << " mismatches=" << mismatches << std::endl;
    EXPECT_GT(reversed, 0u);
    EXPECT_EQ(mismatches, 0u) << "first mismatch at " << first;

    const std::vector<FieldDef> mixing{{"e1", spaces::SpaceType::HCurl, 1, 3}};
    const auto message = refusalMessage([&] {
        (void)transferMismatches(buildSystem(mesh, mixing, false, true), buildSystem(permuted, mixing, false, true),
                                 "vector_basis_mixing", 1);
    });
    std::cout << "P1-H-11 H(curl) o1 face moments on reflected faces: " << message << std::endl;
    EXPECT_NE(message.find("re-framing the moments of an H(curl)/H(div) basis"), std::string::npos) << message;
}

// P1-H-12 (review cases): high-order faces and cells of every family under permuted, reflected and
// shuffled readers.
TEST(FieldStateRecords, HighOrderFacesAndCellsOfEveryFamily)
{
    struct Case {
        std::string label;
        MeshData writer;
        MeshData reader;
        std::vector<FieldDef> defs;
        bool reverse{false};
    };
    auto tet = tetMesh(2);
    auto tet_faces = tet;
    tet_faces.explicit_faces = true;
    auto hex = hexMesh(2, 2, 2);
    auto hex_faces = hex;
    hex_faces.explicit_faces = true;
    const auto quad = quadMesh(4);
    const auto tri = triMesh(3);
    const std::vector<FieldDef> tet_defs{{"t1v", spaces::SpaceType::H1, 1, 3}, {"t2", spaces::SpaceType::H1, 2, 1},
                                         {"t3", spaces::SpaceType::H1, 3, 1},  {"t4", spaces::SpaceType::H1, 4, 1},
                                         {"t4v", spaces::SpaceType::H1, 4, 2}, {"zt2", spaces::SpaceType::L2, 2, 3},
                                         {"zt3", spaces::SpaceType::L2, 3, 1}};
    const std::vector<FieldDef> hex_defs{{"q3", spaces::SpaceType::H1, 3, 1}, {"q3v", spaces::SpaceType::H1, 3, 2},
                                         {"q2", spaces::SpaceType::H1, 2, 1}, {"zq2", spaces::SpaceType::L2, 2, 3},
                                         {"zq3", spaces::SpaceType::L2, 3, 1}};
    const std::vector<FieldDef> quad_defs{{"q4", spaces::SpaceType::H1, 4, 1}, {"zq2", spaces::SpaceType::L2, 2, 2},
                                          {"zq3", spaces::SpaceType::L2, 3, 1}};
    const std::vector<FieldDef> tri_defs{{"p4", spaces::SpaceType::H1, 4, 1}, {"p5v", spaces::SpaceType::H1, 5, 2},
                                         {"zp3", spaces::SpaceType::L2, 3, 2}, {"zp4", spaces::SpaceType::L2, 4, 1}};
    const std::vector<Case> cases{
        {"tet_faces_first_cell_order_permuted", tet_faces, permutedBy(tet_faces, referenceSymmetries(ElementType::Tetra4)),
         tet_defs},
        {"tet_derived_faces_shuffled_permuted", tet,
         shuffled(permutedBy(tet, referenceSymmetries(ElementType::Tetra4)), 5u), tet_defs, true},
        {"hex_faces_first_cell_order_reflected", hex_faces, permutedBy(hex_faces, referenceSymmetries(ElementType::Hex8)),
         hex_defs},
        {"hex_derived_faces_shuffled_reflected", hex,
         shuffled(permutedBy(hex, referenceSymmetries(ElementType::Hex8)), 9u), hex_defs, true},
        {"quad_q4_shuffled_permuted", quad, shuffled(permutedBy(quad, referenceSymmetries(ElementType::Quad4)), 3u),
         quad_defs, true},
        {"tri_p4_p5_shuffled_permuted", tri, shuffled(permutedBy(tri, referenceSymmetries(ElementType::Triangle3)), 4u),
         tri_defs, true},
    };
    for (const auto& c : cases) {
        const auto writer = buildSystem(c.writer, c.defs, false, true);
        const auto reader = buildSystem(c.reader, c.defs, c.reverse, false);
        std::string first;
        const auto mismatches = transferMismatches(writer, reader, "family_" + c.label, 2, &first);
        std::cout << "P1-H-12 " << c.label << " dofs=" << writer.sys->dofHandler().getNumDofs()
                  << " mismatches=" << mismatches << std::endl;
        EXPECT_EQ(mismatches, 0u) << c.label << " first mismatch at " << first;
    }
}

/// A global kernel that keeps one value per cell between steps.
class StatefulGlobalKernel final : public GlobalKernel {
public:
    [[nodiscard]] GlobalStateSpec globalStateSpec() const noexcept override
    {
        GlobalStateSpec spec;
        spec.domain = GlobalStateSpec::Domain::Cell;
        spec.bytes_per_qpt = sizeof(double);
        spec.max_qpts = 1;
        return spec;
    }
    [[nodiscard]] assembly::AssemblyResult assemble(const FESystem&, const AssemblyRequest&, const SystemStateView&,
                                                    assembly::GlobalSystemView*, assembly::GlobalSystemView*) override
    {
        return {};
    }
};

// P1-H-6 (review fixes): global-kernel state and entity ids of another source are refused.
TEST(FieldStateRecords, RefusesGlobalKernelStateAndAnotherIdSource)
{
    auto factory = eigenFactory();
    ASSERT_TRUE(factory);
    const auto mesh = triMesh(2);
    const std::vector<FieldDef> defs{{"a", spaces::SpaceType::H1, 1, 1}};

    BuiltSystem stateful;
    stateful.mesh = std::make_shared<MeshDataAccess>(mesh, 0);
    stateful.sys = std::make_unique<FESystem>(stateful.mesh);
    stateful.ids["a"] = stateful.sys->addField(
        FieldSpec{.name = "a", .space = spaces::Space(spaces::SpaceType::H1, mesh.type, 1, 1), .components = 1});
    stateful.sys->addOperator("op");
    stateful.sys->addGlobalKernel("op", std::make_shared<StatefulGlobalKernel>());
    SetupInputs inputs;
    inputs.topology_override = topologyOf(mesh, 0, 1);
    stateful.sys->setup({}, inputs);
    ASSERT_TRUE(stateful.sys->hasGlobalKernelState());
    const auto state_message = refusalMessage(
        [&] { writeLevels(stateful, scratchDir("refusal_global_state"), filledLevels(stateful, *factory, 1)); });
    std::cout << "P1-H-6 global-kernel state at write: " << state_message << std::endl;
    EXPECT_NE(state_message.find("global-kernel state"), std::string::npos) << state_message;

    // A reader whose entity ids are its local indices (no topology override) against a writer with gids.
    const auto writer = buildSystem(mesh, defs, false, true);
    const auto dir = scratchDir("refusal_id_source");
    writeLevels(writer, dir, filledLevels(writer, *factory, 1));
    BuiltSystem local;
    local.mesh = std::make_shared<MeshDataAccess>(mesh, 0);
    local.sys = std::make_unique<FESystem>(local.mesh);
    local.ids["a"] = local.sys->addField(
        FieldSpec{.name = "a", .space = spaces::Space(spaces::SpaceType::H1, mesh.type, 1, 1), .components = 1});
    local.sys->setup({}, SetupInputs{});
    ASSERT_EQ(local.sys->persistentIdSource(), "local");
    const auto id_message = refusalMessage([&] { (void)readFieldStateManifest(*local.sys, dir); });
    std::cout << "P1-H-6 another id source at read: " << id_message << std::endl;
    EXPECT_NE(id_message.find("entity ids come from 'topology_override', this system's from 'local'"),
              std::string::npos)
        << id_message;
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
    // Write and read time of three levels (measurement only).
    auto factory = eigenFactory();
    ASSERT_TRUE(factory);
    const auto dir = scratchDir("timing");
    const auto levels = filledLevels(b, *factory, 3);
    const auto t0 = std::chrono::steady_clock::now();
    writeLevels(b, dir, levels);
    const auto t1 = std::chrono::steady_clock::now();
    const auto mismatches = readAndCountMismatches(b, dir, *factory, 3);
    const auto t2 = std::chrono::steady_clock::now();
    std::uintmax_t bytes = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) bytes += entry.file_size();
    std::cout << "P1-H-9 Tri3 64x64 dofs=" << b.sys->dofHandler().getNumDofs() << " levels=3 checkpoint_bytes=" << bytes
              << " write_s=" << std::chrono::duration<double>(t1 - t0).count()
              << " read_and_check_s=" << std::chrono::duration<double>(t2 - t1).count()
              << " mismatches=" << mismatches << std::endl;
    EXPECT_EQ(mismatches, 0u);
}

} // namespace
} // namespace svmp::FE::systems
