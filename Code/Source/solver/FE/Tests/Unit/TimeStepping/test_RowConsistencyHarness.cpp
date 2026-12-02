/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

// The row-wise consistency harness on a transient advection-diffusion-reaction
// model, u_t + b.grad u - k lap u + c u = f, on a warped Q1 grid with the exact
// boundary flux.  The exact solution is affine in space (in the isoparametric
// Q1 space on any bilinear cell) and polynomial in time; inserted through the
// integrator's stencil and stage map, every row vanishes to round-off.

#include <gtest/gtest.h>

#include "Analysis/RowConsistencyHarness.h"
#include "Forms/FormExpr.h"
#include "Forms/Forms.h"
#include "Forms/Vocabulary.h"
#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"
#include "Systems/FormsInstaller.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "Tests/Unit/TimeStepping/QuadGridTestMesh.h"
#include "TimeStepping/GeneralizedAlpha.h"
#include "TimeStepping/StepIntegration.h"
#include "TimeStepping/TimeLoop.h"
#include "TimeStepping/TimeSteppingUtils.h"

#include <array>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace svmp::FE::timestepping::test {

namespace {

namespace forms = svmp::FE::forms;
namespace systems = svmp::FE::systems;
namespace analysis = svmp::FE::analysis;

constexpr Real kDiffusion = 0.4;
constexpr Real kReaction = 1.3;
constexpr std::array<Real, 2> kAdvection{0.9, -0.6};
constexpr int kBoundary = 1;

/// u = a(x) + t b(x) + t^2 c(x) with a, b, c affine in (x, y).
struct SpaceTimePolynomial {
    std::array<Real, 3> a{0.7, -1.1, 0.4};
    std::array<Real, 3> b{0.3, 0.5, -0.8};
    std::array<Real, 3> c{0.0, 0.0, 0.0};

    [[nodiscard]] Real value(Real x, Real y, Real t) const
    {
        return (a[0] + a[1] * x + a[2] * y) + t * (b[0] + b[1] * x + b[2] * y) + t * t * (c[0] + c[1] * x + c[2] * y);
    }
    [[nodiscard]] Real rate(Real x, Real y, Real t) const
    {
        return (b[0] + b[1] * x + b[2] * y) + 2.0 * t * (c[0] + c[1] * x + c[2] * y);
    }
    // Symbolic value, gradient and source of the model problem.
    [[nodiscard]] forms::FormExpr valueExpr() const
    {
        const auto x = forms::component(forms::x(), 0);
        const auto y = forms::component(forms::x(), 1);
        const auto t = forms::t();
        return (a[0] + a[1] * x + a[2] * y) + t * (b[0] + b[1] * x + b[2] * y) + t * t * (c[0] + c[1] * x + c[2] * y);
    }
    [[nodiscard]] forms::FormExpr gradientExpr() const
    {
        const auto t = forms::t();
        return forms::as_vector({a[1] + t * b[1] + t * t * c[1], a[2] + t * b[2] + t * t * c[2]});
    }
    [[nodiscard]] forms::FormExpr rateExpr() const
    {
        const auto x = forms::component(forms::x(), 0);
        const auto y = forms::component(forms::x(), 1);
        return (b[0] + b[1] * x + b[2] * y) + 2.0 * forms::t() * (c[0] + c[1] * x + c[2] * y);
    }
};

struct Model {
    std::shared_ptr<QuadGridMeshAccess> mesh;
    std::shared_ptr<spaces::H1Space> space;
    std::unique_ptr<systems::FESystem> system;
    FieldId u_id{INVALID_FIELD_ID};
    std::vector<systems::OperatorTag> terms;
    std::vector<std::array<Real, 3>> coords;
};

[[nodiscard]] std::unique_ptr<Model> buildModel(const SpaceTimePolynomial& exact)
{
    auto model = std::make_unique<Model>();
    model->mesh = std::make_shared<QuadGridMeshAccess>(4, kBoundary, /*warp=*/0.06);
    model->space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    model->system = std::make_unique<systems::FESystem>(model->mesh);
    auto& sys = *model->system;
    model->u_id = sys.addField(systems::FieldSpec{.name = "u", .space = model->space, .components = 1});
    const auto u = forms::FormExpr::stateField(model->u_id, *model->space, "u");
    const auto v = forms::FormExpr::testFunction(model->u_id, *model->space, "v");
    const auto advection =
        forms::as_vector({forms::FormExpr::constant(kAdvection[0]), forms::FormExpr::constant(kAdvection[1])});
    // f = u_t + b.grad u + c u for the exact u (lap u = 0).
    const auto f = exact.rateExpr() + forms::inner(advection, exact.gradientExpr()) + kReaction * exact.valueExpr();

    const std::vector<forms::FormExpr> terms{
        (forms::dt(u) * v).dx(),
        (forms::inner(advection, forms::grad(u)) * v).dx(),
        (kDiffusion * forms::inner(forms::grad(u), forms::grad(v))).dx(),
        (kReaction * u * v).dx(),
        -(f * v).dx(),
        -(kDiffusion * forms::inner(exact.gradientExpr(), forms::FormExpr::normal()) * v).ds(kBoundary),
    };
    forms::FormExpr residual;
    for (const auto& term : terms) {
        residual = forms::sumOf(residual, term);
    }
    forms::FormExpr wrong_sign;
    for (std::size_t i = 0; i < terms.size(); ++i) {
        wrong_sign = forms::sumOf(wrong_sign, i == 1 ? -terms[i] : terms[i]);
    }
    sys.addOperator("op");
    sys.addOperator("op_wrong_sign");
    (void)systems::installFormulation(sys, "op", {model->u_id}, residual);
    (void)systems::installFormulation(sys, "op_wrong_sign", {model->u_id}, wrong_sign);
    model->terms = analysis::installTermOperators(sys, "term", {model->u_id}, terms);
    systems::SetupInputs inputs;
    inputs.topology_override = model->mesh->topology();
    const systems::SetupOptions setup_options{};
    sys.setup(setup_options, inputs);
    model->coords = q1DofCoordinates(sys, model->u_id, *model->mesh);
    return model;
}

[[nodiscard]] analysis::ExactDiscreteTrajectory trajectory(const Model& model, const SpaceTimePolynomial& exact)
{
    analysis::ExactDiscreteTrajectory out;
    out.state = [&model, exact](double t, std::span<Real> dofs) {
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            dofs[i] = exact.value(model.coords[i][0], model.coords[i][1], static_cast<Real>(t));
        }
    };
    out.rate = [&model, exact](double t, std::span<Real> dofs) {
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            dofs[i] = exact.rate(model.coords[i][0], model.coords[i][1], static_cast<Real>(t));
        }
    };
    return out;
}

[[nodiscard]] analysis::RowConsistencyReport check(Model& model, const SpaceTimePolynomial& exact,
                                                   std::shared_ptr<const systems::TimeIntegrator> integrator,
                                                   const systems::StageEndpointMap& map,
                                                   const char* op = "op", double k = 0.125)
{
    systems::TransientSystem transient(*model.system, std::move(integrator));
    analysis::ConsistencyStep step;
    step.step_start_time = 0.35;
    step.step = k;
    step.previous_steps = {k, k};
    step.stage_map = map;
    analysis::RowConsistencyOptions options;
    options.residual_operator = op;
    options.term_operators = model.terms;
    return analysis::checkRowConsistency(transient, trajectory(model, exact), step, options);
}

/// The integrator and stage map the TimeLoop uses for a later step of @p scheme
/// (generalized-alpha at rho_inf = 0.5): no scheme parameter is read here.
[[nodiscard]] StepIntegration loopStep(SchemeKind scheme, double k)
{
    TimeLoopOptions options;
    options.scheme = scheme;
    options.generalized_alpha_rho_inf = 0.5;
    return stepIntegrationForStep(options, /*step_index=*/1, k, k);
}

void print(const char* label, const analysis::RowConsistencyReport& report)
{
    for (const auto& f : report.fields) {
        std::printf("[rows] %s field %s rows=%lld checked=%lld max|r|/s=%.3e (row %lld r=%.3e s=%.3e) "
                    "term-sum=%.3e t_op=%.6f\n",
                    label, f.name.c_str(), static_cast<long long>(f.rows), static_cast<long long>(f.checked_rows),
                    f.max_scaled_residual, static_cast<long long>(f.worst_row), f.worst_residual, f.worst_scale,
                    report.term_sum_defect, report.operator_time);
    }
}

constexpr Real kRoundOff = 100.0 * std::numeric_limits<Real>::epsilon();

} // namespace

TEST(RowConsistencyHarness, LinearInTimeSolutionSatisfiesEveryRowUnderEachIntegrator)
{
    const SpaceTimePolynomial exact{};
    auto model = buildModel(exact);

    const auto bdf1 = check(*model, exact, std::make_shared<systems::BackwardDifferenceIntegrator>(), {});
    print("bdf1 linear-t", bdf1);
    const auto bdf2 = check(*model, exact, std::make_shared<systems::BDF2Integrator>(), {});
    print("bdf2 linear-t", bdf2);
    const auto ga_step = loopStep(SchemeKind::GeneralizedAlpha, 0.125);
    const auto ga = check(*model, exact, ga_step.integrator, ga_step.stage_map);
    print("ga0.5 linear-t", ga);

    for (const auto* report : {&bdf1, &bdf2, &ga}) {
        ASSERT_EQ(report->fields.size(), 1u);
        EXPECT_EQ(report->fields[0].checked_rows, report->fields[0].rows);
        EXPECT_EQ(report->fields[0].rows_without_scale, 0);
        EXPECT_LE(report->max_scaled_residual, kRoundOff);
        EXPECT_TRUE(report->consistent);
        EXPECT_LE(report->term_sum_defect, kRoundOff);
    }
    // The stencils the harness assembled with are the integrators' own.
    ASSERT_TRUE(bdf2.context.dt1.has_value());
    EXPECT_EQ(bdf2.context.dt1->requiredHistoryStates(), 2);
    EXPECT_NEAR(bdf2.context.dt1->coeff(0), 1.5 / 0.125, 1e-12);
    EXPECT_NEAR(ga.operator_time, 0.35 + 0.125 - ga_step.stage_map.stage_lag * 0.125, 1e-15);
    EXPECT_LT(ga.operator_time, 0.35 + 0.125);
}

TEST(RowConsistencyHarness, QuadraticInTimeSolutionSeparatesBdf2FromBdf1)
{
    SpaceTimePolynomial exact{};
    exact.c = {0.6, -0.2, 0.9};
    auto model = buildModel(exact);

    const auto bdf2 = check(*model, exact, std::make_shared<systems::BDF2Integrator>(), {});
    print("bdf2 quadratic-t", bdf2);
    EXPECT_LE(bdf2.max_scaled_residual, kRoundOff);
    EXPECT_TRUE(bdf2.consistent);

    // BDF1 does not differentiate t^2 exactly: its truncation error is flagged.
    const auto bdf1 = check(*model, exact, std::make_shared<systems::BackwardDifferenceIntegrator>(), {});
    print("bdf1 quadratic-t", bdf1);
    EXPECT_GE(bdf1.max_scaled_residual, 1e-3);
    EXPECT_FALSE(bdf1.consistent);
}

// The stencil weights grow like 1/k while the rows stay bounded: the row
// scale holds the per-level magnitudes, so exact data stay at round-off and a
// wrong-signed term stays far above it at every step length.
TEST(RowConsistencyHarness, ExactDataPassAndWrongTermsFailAtSmallSteps)
{
    const SpaceTimePolynomial exact{};
    auto model = buildModel(exact);
    for (const SchemeKind scheme : {SchemeKind::BDF2, SchemeKind::GeneralizedAlpha}) {
        for (const double k : {1e-2, 1e-4, 1e-6, 1e-8}) {
            const auto step = loopStep(scheme, k);
            const auto exact_rows = check(*model, exact, step.integrator, step.stage_map, "op", k);
            const auto wrong_rows = check(*model, exact, step.integrator, step.stage_map, "op_wrong_sign", k);
            char label[64];
            std::snprintf(label, sizeof(label), "%s k=%g", scheme == SchemeKind::BDF2 ? "bdf2" : "ga0.5", k);
            print(label, exact_rows);
            std::printf("[rows] %s wrong-sign max|r|/s=%.3e\n", label, wrong_rows.max_scaled_residual);
            EXPECT_LE(exact_rows.max_scaled_residual, kRoundOff) << label;
            EXPECT_TRUE(exact_rows.consistent) << label;
            EXPECT_FALSE(wrong_rows.consistent) << label;
            EXPECT_GE(wrong_rows.max_scaled_residual, 1e3 * kRoundOff) << label;
        }
    }
}

TEST(RowConsistencyHarness, WrongSignedTermIsFlagged)
{
    const SpaceTimePolynomial exact{};
    auto model = buildModel(exact);
    for (const bool alpha : {false, true}) {
        const auto step = loopStep(alpha ? SchemeKind::GeneralizedAlpha : SchemeKind::BDF2, 0.125);
        const auto report = check(*model, exact, step.integrator, step.stage_map, "op_wrong_sign");
        print(alpha ? "ga wrong-sign" : "bdf2 wrong-sign", report);
        EXPECT_GE(report.max_scaled_residual, 1e-3);
        EXPECT_FALSE(report.consistent);
        EXPECT_FALSE(report.fields[0].consistent);
    }
}

TEST(RowConsistencyHarness, HistorySlotsHoldingSchemeConstantsAreRefused)
{
    const SpaceTimePolynomial exact{};
    auto model = buildModel(exact);
    const auto structural = std::make_shared<GeneralizedAlphaSecondOrderIntegrator>(
        GeneralizedAlphaSecondOrderIntegratorOptions{.alpha_m = 0.5, .alpha_f = 0.5, .beta = 0.25, .gamma = 0.5});
    EXPECT_THROW((void)check(*model, exact, structural, {}), InvalidArgumentException);
}

namespace {

/// Two coupled rows on the warped grid, each term holding one row's test function:
///   u_t - k lap(u) + c (u - y) = f_u   (exact boundary flux),
///   y_t + c (y - u) = f_y,
/// with u = a_u(x) + t b_u(x), y = a_y(x) + t b_y(x) affine in space.
struct TwoRowModel {
    std::shared_ptr<QuadGridMeshAccess> mesh;
    std::shared_ptr<spaces::H1Space> space;
    std::unique_ptr<systems::FESystem> system;
    FieldId u_id{INVALID_FIELD_ID};
    FieldId y_id{INVALID_FIELD_ID};
    std::vector<systems::OperatorTag> terms;
    std::vector<std::array<Real, 3>> u_coords, y_coords;
    SpaceTimePolynomial u_exact{};
    SpaceTimePolynomial y_exact{{0.2, 0.6, -0.9}, {-0.4, 0.7, 0.25}, {0.0, 0.0, 0.0}};
};

[[nodiscard]] std::unique_ptr<TwoRowModel> buildTwoRowModel()
{
    auto m = std::make_unique<TwoRowModel>();
    m->mesh = std::make_shared<QuadGridMeshAccess>(4, kBoundary, /*warp=*/0.06);
    m->space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    m->system = std::make_unique<systems::FESystem>(m->mesh);
    auto& sys = *m->system;
    m->u_id = sys.addField(systems::FieldSpec{.name = "u", .space = m->space, .components = 1});
    m->y_id = sys.addField(systems::FieldSpec{.name = "y", .space = m->space, .components = 1});
    const auto u = forms::FormExpr::stateField(m->u_id, *m->space, "u");
    const auto v = forms::FormExpr::testFunction(m->u_id, *m->space, "v");
    const auto y = forms::FormExpr::stateField(m->y_id, *m->space, "y");
    const auto r = forms::FormExpr::testFunction(m->y_id, *m->space, "r");
    const auto& eu = m->u_exact;
    const auto& ey = m->y_exact;
    const auto f_u = eu.rateExpr() + kReaction * (eu.valueExpr() - ey.valueExpr());
    const auto f_y = ey.rateExpr() + kReaction * (ey.valueExpr() - eu.valueExpr());
    const std::vector<forms::FormExpr> terms{
        (forms::dt(u) * v).dx(),
        (kDiffusion * forms::inner(forms::grad(u), forms::grad(v))).dx(),
        (kReaction * u * v).dx(),
        -(kReaction * y * v).dx(),
        -(f_u * v).dx(),
        -(kDiffusion * forms::inner(eu.gradientExpr(), forms::FormExpr::normal()) * v).ds(kBoundary),
        (forms::dt(y) * r).dx(),
        (kReaction * y * r).dx(),
        -(kReaction * u * r).dx(),
        -(f_y * r).dx(),
    };
    forms::FormExpr residual;
    for (const auto& term : terms) residual = forms::sumOf(residual, term);
    sys.addOperator("op");
    (void)systems::installFormulation(sys, "op", {m->u_id, m->y_id}, residual);
    m->terms = analysis::installTermOperators(sys, "term", {m->u_id, m->y_id}, terms);
    systems::SetupInputs inputs;
    inputs.topology_override = m->mesh->topology();
    sys.setup(systems::SetupOptions{}, inputs);
    m->u_coords = q1DofCoordinates(sys, m->u_id, *m->mesh);
    m->y_coords = q1DofCoordinates(sys, m->y_id, *m->mesh);
    return m;
}

[[nodiscard]] analysis::ExactDiscreteTrajectory twoRowTrajectory(const TwoRowModel& m)
{
    const auto u0 = static_cast<std::size_t>(m.system->fieldDofOffset(m.u_id));
    const auto y0 = static_cast<std::size_t>(m.system->fieldDofOffset(m.y_id));
    analysis::ExactDiscreteTrajectory out;
    out.state = [&m, u0, y0](double t, std::span<Real> dofs) {
        for (std::size_t i = 0; i < m.u_coords.size(); ++i)
            dofs[u0 + i] = m.u_exact.value(m.u_coords[i][0], m.u_coords[i][1], static_cast<Real>(t));
        for (std::size_t i = 0; i < m.y_coords.size(); ++i)
            dofs[y0 + i] = m.y_exact.value(m.y_coords[i][0], m.y_coords[i][1], static_cast<Real>(t));
    };
    out.rate = [&m, u0, y0](double t, std::span<Real> dofs) {
        for (std::size_t i = 0; i < m.u_coords.size(); ++i)
            dofs[u0 + i] = m.u_exact.rate(m.u_coords[i][0], m.u_coords[i][1], static_cast<Real>(t));
        for (std::size_t i = 0; i < m.y_coords.size(); ++i)
            dofs[y0 + i] = m.y_exact.rate(m.y_coords[i][0], m.y_coords[i][1], static_cast<Real>(t));
    };
    return out;
}

} // namespace

TEST(RowConsistencyHarness, TermsOfASeveralFieldResidualInstallOnTheirOwnRows)
{
    auto m = buildTwoRowModel();
    ASSERT_EQ(m->terms.size(), 10u);
    for (const auto scheme : {SchemeKind::BDF2, SchemeKind::GeneralizedAlpha}) {
        constexpr double k = 0.125;
        const auto integration = loopStep(scheme, k);
        systems::TransientSystem transient(*m->system, integration.integrator);
        analysis::ConsistencyStep step;
        step.step_start_time = 0.35;
        step.step = k;
        step.previous_steps = {k, k};
        step.stage_map = integration.stage_map;
        analysis::RowConsistencyOptions options;
        options.residual_operator = "op";
        options.term_operators = m->terms;
        const auto report = analysis::checkRowConsistency(transient, twoRowTrajectory(*m), step, options);
        print(scheme == SchemeKind::BDF2 ? "two rows bdf2" : "two rows ga0.5", report);
        ASSERT_EQ(report.fields.size(), 2u);
        for (const auto& f : report.fields) {
            EXPECT_EQ(f.checked_rows, f.rows);
            EXPECT_EQ(f.rows_without_scale, 0);
            EXPECT_LE(f.max_scaled_residual, kRoundOff) << f.name;
        }
        EXPECT_LE(report.term_sum_defect, kRoundOff);
        EXPECT_TRUE(report.consistent);
    }

    // A term holding the test function of a field outside the list is refused
    // before the system changes.
    const auto mesh = std::make_shared<QuadGridMeshAccess>(2, kBoundary);
    const auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    systems::FESystem sys(mesh);
    const auto a = sys.addField(systems::FieldSpec{.name = "a", .space = space, .components = 1});
    const auto b = sys.addField(systems::FieldSpec{.name = "b", .space = space, .components = 1});
    const auto ua = forms::FormExpr::stateField(a, *space, "a");
    const auto vb = forms::FormExpr::testFunction(b, *space, "w");
    try {
        (void)analysis::installTermOperators(sys, "term", {a}, {(ua * vb).dx()});
        ADD_FAILURE() << "a term of another field's row was accepted";
    } catch (const InvalidArgumentException& e) {
        std::printf("[rows] refusal: %s\n", e.what());
        EXPECT_NE(std::string(e.what()).find("not in the field list"), std::string::npos) << e.what();
    }
    EXPECT_FALSE(sys.hasOperator("term.0"));
}

} // namespace svmp::FE::timestepping::test
