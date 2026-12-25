/**
 * @file test_SystemAssembly.cpp
 * @brief Unit tests for Systems assembleOperator()
 */

#include <gtest/gtest.h>

#include "Systems/FESystem.h"
#include "Systems/SystemAssembly.h"

#include "Assembly/AssemblyKernel.h"
#include "Assembly/GlobalSystemView.h"

#include "Core/Logger.h"

#include "Spaces/H1Space.h"

#include "Mesh/Core/MeshBase.h"
#include "Mesh/Mesh.h"
#include "Mesh/Topology/CellShape.h"

#include <cmath>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using svmp::CellFamily;
using svmp::CellShape;
using svmp::Mesh;
using svmp::MeshBase;

using svmp::FE::ElementType;
using svmp::FE::GlobalIndex;
using svmp::FE::Real;

using svmp::FE::assembly::DenseMatrixView;
using svmp::FE::assembly::DenseSystemView;
using svmp::FE::assembly::DenseVectorView;
using svmp::FE::assembly::PoissonKernel;
using svmp::FE::assembly::SourceKernel;

using svmp::FE::systems::AssemblyRequest;
using svmp::FE::systems::FESystem;
using svmp::FE::systems::FieldSpec;
using svmp::FE::systems::SystemStateView;

namespace {

std::shared_ptr<Mesh> build_single_quad_mesh()
{
    auto base = std::make_shared<MeshBase>();

    const std::vector<svmp::real_t> X_ref = {
        0.0, 0.0,
        1.0, 0.0,
        1.0, 1.0,
        0.0, 1.0
    };
    const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 4};
    const std::vector<svmp::index_t> cell2vertex = {0, 1, 2, 3};

    CellShape shape{};
    shape.family = CellFamily::Quad;
    shape.num_corners = 4;
    shape.order = 1;
    base->build_from_arrays(/*spatial_dim=*/2, X_ref, cell2vertex_offsets, cell2vertex, {shape});
    base->finalize();

    return svmp::create_mesh(std::move(base));
}

class GlobalVectorKernel final : public svmp::FE::systems::GlobalKernel {
public:
    svmp::FE::assembly::AssemblyResult assemble(const FESystem& system,
                                                const AssemblyRequest& request,
                                                const SystemStateView&,
                                                svmp::FE::assembly::GlobalSystemView*,
                                                svmp::FE::assembly::GlobalSystemView* vector_out) override
    {
        svmp::FE::assembly::AssemblyResult r;
        if (!request.want_vector || vector_out == nullptr) {
            return r;
        }
        const auto n = system.dofHandler().getNumDofs();
        for (GlobalIndex i = 0; i < n; ++i) {
            vector_out->addVectorEntry(i, 1.0);
        }
        return r;
    }
};

} // namespace

TEST(SystemAssembly, SystemAssembly_AssembleOperator_MatrixOnly)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Quad4, 1);

    FESystem sys(mesh);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");
    sys.addCellKernel("op", u, u, std::make_shared<PoissonKernel>(/*constant_source=*/1.0));
    sys.setup();

    DenseMatrixView A(sys.dofHandler().getNumDofs());
    A.zero();

    AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;

    SystemStateView state;
    auto result = svmp::FE::systems::assembleOperator(sys, req, state, &A, nullptr);
    EXPECT_TRUE(result.success);

    // Non-trivial: stiffness matrix is not all zeros.
    Real sum = 0.0;
    for (GlobalIndex i = 0; i < A.numRows(); ++i) {
        for (GlobalIndex j = 0; j < A.numCols(); ++j) {
            sum += std::abs(A.getMatrixEntry(i, j));
        }
    }
    EXPECT_GT(sum, 0.0);
}

TEST(SystemAssembly, SystemAssembly_AssembleOperator_VectorOnly)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Quad4, 1);

    FESystem sys(mesh);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");
    sys.addCellKernel("op", u, u, std::make_shared<SourceKernel>(/*constant_source=*/2.0));
    sys.setup();

    DenseVectorView b(sys.dofHandler().getNumDofs());
    b.zero();

    AssemblyRequest req;
    req.op = "op";
    req.want_vector = true;

    SystemStateView state;
    auto result = svmp::FE::systems::assembleOperator(sys, req, state, nullptr, &b);
    EXPECT_TRUE(result.success);

    Real sum = 0.0;
    for (GlobalIndex i = 0; i < b.numRows(); ++i) {
        sum += std::abs(b.getVectorEntry(i));
    }
    EXPECT_GT(sum, 0.0);
}

TEST(SystemAssembly, SystemAssembly_AssembleOperator_BothMatrixAndVector)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Quad4, 1);

    FESystem sys(mesh);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");
    sys.addCellKernel("op", u, u, std::make_shared<PoissonKernel>(/*constant_source=*/1.0));
    sys.setup();

    const auto n = sys.dofHandler().getNumDofs();
    DenseSystemView out(n);
    out.zero();

    AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;

    SystemStateView state;
    auto result = svmp::FE::systems::assembleOperator(sys, req, state, &out, &out);
    EXPECT_TRUE(result.success);

    Real sum_m = 0.0;
    Real sum_v = 0.0;
    for (GlobalIndex i = 0; i < n; ++i) {
        sum_v += std::abs(out.getVectorEntry(i));
        for (GlobalIndex j = 0; j < n; ++j) {
            sum_m += std::abs(out.getMatrixEntry(i, j));
        }
    }
    EXPECT_GT(sum_m, 0.0);
    EXPECT_GT(sum_v, 0.0);
}

TEST(SystemAssembly, SystemAssembly_AssembleOperator_ZeroOutputsTrue_ClearsOutputs)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Quad4, 1);

    FESystem sys(mesh);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");
    sys.addCellKernel("op", u, u, std::make_shared<PoissonKernel>(/*constant_source=*/1.0));
    sys.setup();

    const auto n = sys.dofHandler().getNumDofs();
    DenseSystemView ref(n);
    ref.zero();

    AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;
    req.zero_outputs = true;

    SystemStateView state;
    (void)svmp::FE::systems::assembleOperator(sys, req, state, &ref, &ref);

    DenseSystemView out(n);
    for (auto& v : out.matrixDataMutable()) v = 123.0;
    for (auto& v : out.vectorDataMutable()) v = 456.0;

    (void)svmp::FE::systems::assembleOperator(sys, req, state, &out, &out);

    for (GlobalIndex i = 0; i < n; ++i) {
        EXPECT_NEAR(out.getVectorEntry(i), ref.getVectorEntry(i), 1e-12);
        for (GlobalIndex j = 0; j < n; ++j) {
            EXPECT_NEAR(out.getMatrixEntry(i, j), ref.getMatrixEntry(i, j), 1e-12);
        }
    }
}

TEST(SystemAssembly, SystemAssembly_AssembleOperator_ZeroOutputsFalse_Accumulates)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Quad4, 1);

    FESystem sys(mesh);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");
    sys.addCellKernel("op", u, u, std::make_shared<PoissonKernel>(/*constant_source=*/1.0));
    sys.setup();

    const auto n = sys.dofHandler().getNumDofs();
    DenseSystemView out(n);
    out.zero();

    AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;
    req.want_vector = true;
    req.zero_outputs = true;

    SystemStateView state;
    (void)svmp::FE::systems::assembleOperator(sys, req, state, &out, &out);

    DenseSystemView once = out;

    req.zero_outputs = false;
    (void)svmp::FE::systems::assembleOperator(sys, req, state, &out, &out);

    for (GlobalIndex i = 0; i < n; ++i) {
        EXPECT_NEAR(out.getVectorEntry(i), 2.0 * once.getVectorEntry(i), 1e-12);
        for (GlobalIndex j = 0; j < n; ++j) {
            EXPECT_NEAR(out.getMatrixEntry(i, j), 2.0 * once.getMatrixEntry(i, j), 1e-12);
        }
    }
}

TEST(SystemAssembly, SystemAssembly_NullMatrixWithWantMatrix_Behavior)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Quad4, 1);

    FESystem sys(mesh);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");
    sys.addCellKernel("op", u, u, std::make_shared<PoissonKernel>(1.0));
    sys.setup();

    AssemblyRequest req;
    req.op = "op";
    req.want_matrix = true;

    SystemStateView state;
    EXPECT_THROW((void)svmp::FE::systems::assembleOperator(sys, req, state, nullptr, nullptr), svmp::FE::InvalidArgumentException);
}

TEST(SystemAssembly, SystemAssembly_NullVectorWithWantVector_Behavior)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Quad4, 1);

    FESystem sys(mesh);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");
    sys.addCellKernel("op", u, u, std::make_shared<SourceKernel>(1.0));
    sys.setup();

    AssemblyRequest req;
    req.op = "op";
    req.want_vector = true;

    SystemStateView state;
    EXPECT_THROW((void)svmp::FE::systems::assembleOperator(sys, req, state, nullptr, nullptr), svmp::FE::InvalidArgumentException);
}

TEST(SystemAssembly, SystemAssembly_EmptyOperator_ReturnsSuccess)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Quad4, 1);

    FESystem sys(mesh);
    (void)sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("empty");
    sys.setup();

    const auto n = sys.dofHandler().getNumDofs();
    DenseVectorView b(n);
    b.zero();

    AssemblyRequest req;
    req.op = "empty";
    req.want_vector = true;

    SystemStateView state;
    auto result = svmp::FE::systems::assembleOperator(sys, req, state, nullptr, &b);
    EXPECT_TRUE(result.success);

    for (GlobalIndex i = 0; i < n; ++i) {
        EXPECT_NEAR(b.getVectorEntry(i), 0.0, 1e-12);
    }
}

TEST(SystemAssembly, SystemAssembly_GlobalKernelsOnly_AssemblesCorrectly)
{
    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Quad4, 1);

    FESystem sys(mesh);
    (void)sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("glob");
    sys.addGlobalKernel("glob", std::make_shared<GlobalVectorKernel>());
    sys.setup();

    const auto n = sys.dofHandler().getNumDofs();
    DenseVectorView b(n);
    b.zero();

    AssemblyRequest req;
    req.op = "glob";
    req.want_vector = true;

    SystemStateView state;
    auto result = svmp::FE::systems::assembleOperator(sys, req, state, nullptr, &b);
    EXPECT_TRUE(result.success);

    for (GlobalIndex i = 0; i < n; ++i) {
        EXPECT_NEAR(b.getVectorEntry(i), 1.0, 1e-12);
    }
}

// The operator-assembly timing block prints under the registered timing gate
// as setup() agreed it, read with the registry's flag rule (0, off, false, no
// and an empty value are off); the process_memory record prints at INFO with
// the gate on or off.
TEST(SystemAssembly, TimingBlockPrintsOnlyUnderTheTimingGateAgreedAtSetup)
{
    constexpr const char* kGate = "SVMP_ASSEMBLY_TIMING";
    const char* prior = std::getenv(kGate);
    const std::optional<std::string> prior_value =
        prior != nullptr ? std::optional<std::string>(prior) : std::nullopt;
    auto& logger = svmp::FE::Logger::instance();
    const auto prior_level = logger.get_level();
    logger.set_level(svmp::FE::LogLevel::INFO);

    auto mesh = build_single_quad_mesh();
    auto space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Quad4, 1);
    FESystem sys(mesh);
    const auto u = sys.addField(FieldSpec{.name = "u", .space = space, .components = 1});
    sys.addOperator("op");
    sys.addCellKernel("op", u, u, std::make_shared<PoissonKernel>(/*constant_source=*/1.0));

    struct Output {
        bool agreed{false};
        std::string out{};
        std::string err{};
    };
    const auto assembled = [&](const char* value) {
        if (value != nullptr) {
            ::setenv(kGate, value, 1);
        } else {
            ::unsetenv(kGate);
        }
        sys.setup();
        DenseMatrixView A(sys.dofHandler().getNumDofs());
        A.zero();
        AssemblyRequest req;
        req.op = "op";
        req.want_matrix = true;
        SystemStateView state;
        ::testing::internal::CaptureStdout();
        ::testing::internal::CaptureStderr();
        const auto result = svmp::FE::systems::assembleOperator(sys, req, state, &A, nullptr);
        Output output;
        output.err = ::testing::internal::GetCapturedStderr();
        output.out = ::testing::internal::GetCapturedStdout();
        output.agreed = sys.timingOutputEnabled();
        EXPECT_TRUE(result.success);
        return output;
    };

    for (const char* value : {static_cast<const char*>(nullptr), "0", "off", "False", "no", ""}) {
        const auto output = assembled(value);
        const std::string name = value != nullptr ? "'" + std::string(value) + "'" : "unset";
        EXPECT_FALSE(output.agreed) << name;
        EXPECT_EQ(output.err.find("assembleOperator TIMING"), std::string::npos) << name << output.err;
        EXPECT_NE(output.out.find("diagnostic=process_memory"), std::string::npos) << name << output.out;
    }
    for (const char* value : {"1", "on", "yes"}) {
        const auto output = assembled(value);
        EXPECT_TRUE(output.agreed) << value;
        EXPECT_NE(output.err.find("=== assembleOperator TIMING (rank 0, op='op') ==="), std::string::npos)
            << value << output.err;
        EXPECT_NE(output.out.find("diagnostic=process_memory"), std::string::npos) << value << output.out;
    }

    if (prior_value.has_value()) {
        ::setenv(kGate, prior_value->c_str(), 1);
    } else {
        ::unsetenv(kGate);
    }
    logger.set_level(prior_level);
}
