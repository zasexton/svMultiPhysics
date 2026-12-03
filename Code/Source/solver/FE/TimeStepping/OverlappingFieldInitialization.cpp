/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "TimeStepping/OverlappingFieldInitialization.h"

#include "Assembly/GlobalSystemView.h"
#include "Assembly/TimeIntegrationContext.h"
#include "Core/FEException.h"
#include "Core/Logger.h"
#include "Dofs/EntityDofMap.h"
#include "Forms/FormExpr.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemsExceptions.h"
#include "Systems/TimeIntegrator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#include "Mesh/Mesh.h"
#endif

namespace svmp {
namespace FE {
namespace timestepping {

namespace {

using forms::FormExpr;
using forms::FormExprNode;
using forms::FormExprType;

// ---------------------------------------------------------------------------
// Forms substitution
// ---------------------------------------------------------------------------

/// The first test function of @p field in @p expr.
std::optional<FormExpr> findTestFunction(const FormExpr& expr, FieldId field)
{
    std::optional<FormExpr> found;
    const std::function<void(const std::shared_ptr<FormExprNode>&)> walk =
        [&](const std::shared_ptr<FormExprNode>& node) {
            if (!node || found) {
                return;
            }
            if (node->type() == FormExprType::TestFunction && node->fieldId() && *node->fieldId() == field) {
                found = FormExpr(node);
                return;
            }
            for (const auto& child : node->childrenShared()) {
                walk(child);
            }
        };
    walk(expr.nodeShared());
    return found;
}

/// @p expr with every test function of @p field replaced by @p replacement.
FormExpr replaceTestFunction(const FormExpr& expr, FieldId field, const FormExpr& replacement)
{
    return expr.transformNodes([&](const FormExprNode& node) -> std::optional<FormExpr> {
        if (node.type() == FormExprType::TestFunction && node.fieldId() && *node.fieldId() == field) {
            return replacement;
        }
        return std::nullopt;
    });
}

/// @p expr with the StateFields of @p fields frozen (forms::frozen) outside
/// every dt(): the Jacobian of the result in those fields is zero except
/// through its rate terms, and its residual is unchanged.
FormExpr freezeOutsideRates(const FormExpr& expr, const std::vector<FieldId>& fields)
{
    const auto* node = expr.node();
    if (node == nullptr || node->type() == FormExprType::TimeDerivative) {
        return expr;
    }
    const auto field = node->fieldId();
    const bool listed = field && std::find(fields.begin(), fields.end(), *field) != fields.end();
    if (node->type() == FormExprType::StateField) {
        if (!listed) {
            return expr;
        }
        FE_THROW_IF(node->spaceSignature() == nullptr, InvalidArgumentException,
                    "declareOverlappingFields: a StateField without its space ('" + node->toString() + "')");
        return FormExpr::discreteField(*field, *node->spaceSignature(), node->toString());
    }
    FE_THROW_IF(node->type() == FormExprType::TrialFunction && (listed || !field), InvalidArgumentException,
                "declareOverlappingFields: the rows of the covering field hold a TrialFunction outside dt() that is "
                "unbound or of a differential field ('" + node->toString() + "'); state the unknown as a StateField");
    const auto children = node->childrenShared();
    if (children.empty()) {
        return expr;
    }
    std::vector<FormExpr> rebuilt;
    rebuilt.reserve(children.size());
    bool changed = false;
    for (const auto& child : children) {
        FormExpr original(child);
        auto rewritten = freezeOutsideRates(original, fields);
        changed = changed || rewritten.node() != original.node();
        rebuilt.push_back(std::move(rewritten));
    }
    return changed ? expr.withChildren(std::move(rebuilt)) : expr;
}

/// The first node of @p expr that @p match accepts, or null.
const FormExprNode* findNode(const FormExpr& expr, const std::function<bool(const FormExprNode&)>& match)
{
    const FormExprNode* found = nullptr;
    const std::function<void(const FormExprNode&)> walk = [&](const FormExprNode& node) {
        if (found != nullptr) {
            return;
        }
        if (match(node)) {
            found = &node;
            return;
        }
        for (const auto* child : node.children()) {
            if (child != nullptr) {
                walk(*child);
            }
        }
    };
    if (expr.node() != nullptr) {
        walk(*expr.node());
    }
    return found;
}

std::string fieldName(const systems::FESystem& system, FieldId field)
{
    return system.fieldRecord(field).name;
}

// ---------------------------------------------------------------------------
// Linear algebra on the system's layout
// ---------------------------------------------------------------------------

struct FieldDofs {
    std::vector<GlobalIndex> covered{};
    std::vector<GlobalIndex> covering{};
    std::vector<GlobalIndex> algebraic{};
};

void zeroEntries(backends::GenericVector& vec, std::span<const GlobalIndex> dofs)
{
    auto view = vec.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "initializeOverlappingFields: vector view");
    view->beginAssemblyPhase();
    view->zeroVectorEntries(dofs);
    view->finalizeAssembly();
}

void identityRows(backends::GenericMatrix& matrix, std::span<const GlobalIndex> rows)
{
    auto view = matrix.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "initializeOverlappingFields: matrix view");
    view->beginAssemblyPhase();
    view->zeroRows(rows, /*set_diagonal=*/true);
    view->finalizeAssembly();
}

/// Sorted union of DOF lists.
std::vector<GlobalIndex> unite(std::initializer_list<std::span<const GlobalIndex>> lists)
{
    std::vector<GlobalIndex> out;
    for (const auto& list : lists) {
        out.insert(out.end(), list.begin(), list.end());
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

/// Sorted @p a without @p b.
std::vector<GlobalIndex> without(std::span<const GlobalIndex> a, std::span<const GlobalIndex> b)
{
    std::vector<GlobalIndex> out;
    std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return out;
}

/// A key of @p dof that depends neither on the DOF numbering nor on the
/// partition: the DOF's field, the kind and global identity of the mesh entity
/// that holds it (vertex or cell global id; the sorted vertex global ids of an
/// edge or a face) and its position among that entity's DOFs of the field.  A
/// DOF without an entity record keys on its global index.
std::uint64_t persistentDofKey(const systems::FESystem& system, GlobalIndex dof)
{
    const auto mix = [](std::uint64_t h, std::uint64_t v) {
        v += 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
        v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
        return h ^ (v ^ (v >> 31));
    };
    const auto by_index = mix(0x2545F4914F6CDD1DULL, static_cast<std::uint64_t>(dof));
    const auto located = system.fieldMap().globalToField(dof);
    if (!located) {
        return by_index;
    }
    const auto field_index = static_cast<std::size_t>(located->first);
    const auto field = system.findFieldByName(system.fieldMap().getField(field_index).name);
    if (field == INVALID_FIELD_ID) {
        return by_index;
    }
    const auto* entities = system.fieldDofHandler(field).getEntityDofMap();
    const auto entity = entities != nullptr ? entities->getDofEntity(located->second) : std::nullopt;
    if (!entity) {
        return by_index;
    }
    const auto on_entity = entities->getEntityDofs(entity->kind, entity->id);
    const auto position = std::find(on_entity.begin(), on_entity.end(), located->second) - on_entity.begin();
    std::vector<std::uint64_t> identity;
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    if (const auto* mesh = system.mesh()) {
        const auto& local = mesh->local_mesh();
        const auto& vertex_gids = local.vertex_gids();
        const auto vertex_gid = [&](svmp::index_t v) {
            return static_cast<std::uint64_t>(static_cast<std::size_t>(v) < vertex_gids.size()
                                                  ? vertex_gids[static_cast<std::size_t>(v)]
                                                  : static_cast<svmp::gid_t>(v));
        };
        const auto id = static_cast<svmp::index_t>(entity->id);
        switch (entity->kind) {
            case dofs::EntityKind::Vertex:
                identity.push_back(vertex_gid(id));
                break;
            case dofs::EntityKind::Cell:
                if (static_cast<std::size_t>(id) < local.cell_gids().size()) {
                    identity.push_back(static_cast<std::uint64_t>(local.cell_gids()[static_cast<std::size_t>(id)]));
                }
                break;
            case dofs::EntityKind::Edge: {
                // The entity the DOF handler numbered the edge DOFs on
                // (DofHandler::distributeDofs(Mesh)): on a 2D mesh that stores
                // its codim-1 entities (a finalized mesh does) the edges are
                // those faces, with the faces' ids; otherwise the mesh edges.
                const bool edges_are_faces = local.dim() == 2 &&
                                             local.codim1_storage_mode() == svmp::MeshCodim1StorageMode::Full &&
                                             local.n_faces() > 0 && !local.face2vertex_offsets().empty() &&
                                             !local.face2vertex().empty();
                if (edges_are_faces) {
                    if (static_cast<std::size_t>(id) < local.n_faces()) {
                        for (const auto v : local.face_vertices(id)) identity.push_back(vertex_gid(v));
                    }
                } else if (static_cast<std::size_t>(id) < local.n_edges()) {
                    for (const auto v : local.edge_vertices(id)) identity.push_back(vertex_gid(v));
                }
                break;
            }
            case dofs::EntityKind::Face:
                if (static_cast<std::size_t>(id) < local.n_faces()) {
                    for (const auto v : local.face_vertices(id)) identity.push_back(vertex_gid(v));
                }
                break;
        }
        std::sort(identity.begin(), identity.end());
    }
#endif
    if (identity.empty()) {
        // A mesh without global ids is one rank's whole mesh: its cell ids
        // (and local entity ids) are global.
        identity.push_back(static_cast<std::uint64_t>(entity->kind == dofs::EntityKind::Cell
                                                          ? system.meshAccess().getCellGlobalId(entity->id)
                                                          : entity->id));
    }
    std::uint64_t h = mix(mix(0x2545F4914F6CDD1DULL, field_index), static_cast<std::uint64_t>(entity->kind));
    for (const auto v : identity) {
        h = mix(h, v);
    }
    return mix(h, static_cast<std::uint64_t>(position));
}

/// A deterministic probe on @p dofs: a function of each DOF's persistent key,
/// so its gains, the round-off floors taken from them and the decisions they
/// enter are the same for every numbering and rank count.
void setProbe(backends::GenericVector& vec, const systems::FESystem& system, std::span<const GlobalIndex> dofs,
              double phase)
{
    vec.zero();
    const auto& owned = system.dofHandler().getPartition().locallyOwned();
    auto view = vec.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "initializeOverlappingFields: probe view");
    view->beginAssemblyPhase();
    for (const auto dof : dofs) {
        if (owned.contains(dof)) {
            // The key reduced to a moderate argument for the sines below.
            const double x = static_cast<double>(persistentDofKey(system, dof) % 1000003u);
            const double value = std::sin(1.2345 * x + phase) + 0.3 * std::cos(0.731 * x + 2.0 * phase) + 0.05;
            view->addVectorEntry(dof, static_cast<Real>(value), assembly::AddMode::Insert);
        }
    }
    view->finalizeAssembly();
}

class Workspace {
public:
    Workspace(systems::FESystem& system, const backends::BackendFactory& factory, const OverlappingFields& overlap,
              double time)
        : system_(system)
        , factory_(factory)
        , time_(time)
    {
        n_ = system.dofHandler().getNumDofs();
        const auto& op = overlap.residual_operator;
        const auto* dist = system.distributedSparsityIfAvailable(op);
        if (dist != nullptr && factory.backendKind() != backends::BackendKind::Eigen) {
            matrix_ = factory.createMatrix(*dist);
        } else {
            matrix_ = factory.createMatrix(system.sparsity(op));
        }
    }

    [[nodiscard]] GlobalIndex size() const noexcept { return n_; }
    [[nodiscard]] backends::GenericMatrix& matrix() { return *matrix_; }
    [[nodiscard]] std::unique_ptr<backends::GenericVector> vector() const
    {
        auto v = factory_.createVector(n_);
        v->zero();
        return v;
    }

    /// Assemble the Jacobian of @p op at @p state (rate terms with weight
    /// @p rate_weight and the unit stencil dt(x) = x - x_prev, the others
    /// with @p spatial_weight) into the work matrix.
    void assembleMatrix(const systems::OperatorTag& op, backends::GenericVector& state, Real rate_weight,
                        Real spatial_weight, bool zero_outputs)
    {
        state.updateGhosts();
        auto context = unitContext(state, state, rate_weight, spatial_weight);
        auto view_state = stateView(state, state, &context);
        systems::AssemblyRequest request;
        request.op = op;
        request.want_matrix = true;
        request.zero_outputs = zero_outputs;
        request.suppress_constraint_inhomogeneity = true;
        if (zero_outputs) {
            matrix_->zero();
        }
        auto view = matrix_->createAssemblyView();
        FE_CHECK_NOT_NULL(view.get(), "initializeOverlappingFields: matrix assembly view");
        const auto result = system_.assemble(request, view_state, view.get(), nullptr);
        FE_THROW_IF(!result.success, FEException,
                    "initializeOverlappingFields: assembly of the Jacobian of '" + op + "' failed: " +
                        result.error_message);
    }

    /// Assemble the residual of @p op at @p state, the rate terms reading
    /// dt(x) = x - previous (the given rate when previous = x - rate).
    void assembleResidual(const systems::OperatorTag& op, backends::GenericVector& state,
                          backends::GenericVector& previous, Real rate_weight, Real spatial_weight,
                          backends::GenericVector& out)
    {
        state.updateGhosts();
        previous.updateGhosts();
        auto context = unitContext(state, previous, rate_weight, spatial_weight);
        auto view_state = stateView(state, previous, &context);
        systems::AssemblyRequest request;
        request.op = op;
        request.want_vector = true;
        request.suppress_constraint_inhomogeneity = true;
        out.zero();
        auto view = out.createAssemblyView();
        FE_CHECK_NOT_NULL(view.get(), "initializeOverlappingFields: vector assembly view");
        const auto result = system_.assemble(request, view_state, nullptr, view.get());
        FE_THROW_IF(!result.success, FEException,
                    "initializeOverlappingFields: assembly of the residual of '" + op + "' failed: " +
                        result.error_message);
    }

    /// The spatial residual of @p op at @p state.
    void assembleSpatialResidual(const systems::OperatorTag& op, backends::GenericVector& state,
                                 backends::GenericVector& out)
    {
        assembleResidual(op, state, state, Real{0.0}, Real{1.0}, out);
    }

    /// The spatial residual of @p op at @p state and the time @p time.
    void assembleSpatialResidualAt(double time, const systems::OperatorTag& op, backends::GenericVector& state,
                                   backends::GenericVector& out)
    {
        const double saved = time_;
        time_ = time;
        try {
            assembleSpatialResidual(op, state, out);
        } catch (...) {
            time_ = saved;
            throw;
        }
        time_ = saved;
    }

private:
    assembly::TimeIntegrationContext unitContext(backends::GenericVector& state, backends::GenericVector& previous,
                                                 Real rate_weight, Real spatial_weight)
    {
        const auto probe = stateView(state, previous, nullptr);
        const systems::BackwardDifferenceIntegrator bdf1;
        auto context = bdf1.buildContext(/*max_time_derivative_order=*/1, probe);
        context.time_derivative_term_weight = rate_weight;
        context.non_time_derivative_term_weight = spatial_weight;
        return context;
    }

    systems::SystemStateView stateView(const backends::GenericVector& state, const backends::GenericVector& previous,
                                       const assembly::TimeIntegrationContext* context)
    {
        history_spans_[0] = previous.localSpan();
        history_spans_[1] = previous.localSpan();
        systems::SystemStateView view;
        view.time = time_;
        view.dt = 1.0;
        view.effective_dt = 1.0;
        view.dt_prev = 1.0;
        view.u = state.localSpan();
        view.u_prev = previous.localSpan();
        view.u_prev2 = previous.localSpan();
        view.u_vector = &state;
        view.u_prev_vector = &previous;
        view.u_prev2_vector = &previous;
        view.u_history = std::span<const std::span<const Real>>(history_spans_.data(), history_spans_.size());
        view.dt_history = std::span<const double>(dt_history_.data(), dt_history_.size());
        view.time_integration = context;
        return view;
    }

    systems::FESystem& system_;
    const backends::BackendFactory& factory_;
    double time_{0.0};
    GlobalIndex n_{0};
    std::unique_ptr<backends::GenericMatrix> matrix_{};
    std::array<std::span<const Real>, 2> history_spans_{};
    std::array<double, 2> dt_history_{1.0, 1.0};
};

/// A defect or tolerance in a message.
std::string sci(double value)
{
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(3) << value;
    return oss.str();
}

Real ratio(Real numerator, Real denominator)
{
    return denominator > Real{0.0} ? numerator / denominator : numerator;
}

/// The system's constraints and whether any rank holds a line (agreed, so
/// every rank takes part in the same distributions).
struct Constraints {
    const constraints::AffineConstraints& lines;
    bool any{false};

    /// Constrained entries of an increment or a rate from their masters.
    void homogeneous(backends::GenericVector& x) const
    {
        if (any) {
            x.updateGhosts();
            lines.distributeHomogeneous(x);
        }
    }
    /// Constrained entries of a state: their values and their masters.
    void state(backends::GenericVector& y) const
    {
        if (any) {
            lines.updateGhostsAndDistribute(y);
        }
    }
};

backends::SolverReport solveOrThrow(backends::LinearSolver& linear, const backends::GenericMatrix& matrix,
                                    backends::GenericVector& x, const backends::GenericVector& rhs,
                                    const Constraints& constraints, const char* phase)
{
    x.zero();
    backends::SolverReport report{};
    try {
        report = linear.solve(matrix, x, rhs);
    } catch (const std::exception& e) {
        FE_THROW(FEException, std::string("initializeOverlappingFields: the ") + phase +
                                  " solve failed: " + e.what());
    }
    const Real x_norm = x.norm();
    FE_THROW_IF(!report.converged || report.numerical_breakdown || !std::isfinite(static_cast<double>(x_norm)),
                FEException,
                std::string("initializeOverlappingFields: the ") + phase +
                    " solve did not converge (" + report.message + ")");
    constraints.homogeneous(x);
    return report;
}

systems::CollectiveCommunicator systemCommunicator(const systems::FESystem& system)
{
#if FE_HAS_MPI
    return systems::CollectiveCommunicator(system.activeMpiCommunicator());
#else
    (void)system;
    return systems::CollectiveCommunicator{};
#endif
}

/// The locally owned DOFs of a set of rows.
class OwnedRows {
public:
    OwnedRows(const systems::FESystem& system, std::span<const GlobalIndex> dofs)
    {
        const auto& owned = system.dofHandler().getPartition().locallyOwned();
        for (const auto dof : dofs) {
            if (owned.contains(dof)) {
                dofs_.push_back(dof);
            }
        }
    }
    [[nodiscard]] std::span<const GlobalIndex> dofs() const noexcept { return dofs_; }

private:
    std::vector<GlobalIndex> dofs_{};
};

/// The 2-norm of the entries of @p vec on @p rows (collective).
Real normOn(backends::GenericVector& vec, const OwnedRows& rows, const systems::CollectiveCommunicator& comm)
{
    auto view = vec.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "initializeOverlappingFields: norm view");
    double sum = 0.0;
    for (const auto dof : rows.dofs()) {
        const double value = static_cast<double>(view->getVectorEntry(dof));
        sum += value * value;
    }
    return static_cast<Real>(std::sqrt(systems::collectiveSumDouble(sum, comm)));
}

/// out = src on @p rows, zero elsewhere.
void copyOn(backends::GenericVector& out, backends::GenericVector& src, const OwnedRows& rows)
{
    out.zero();
    auto ov = out.createAssemblyView();
    auto sv = src.createAssemblyView();
    FE_CHECK_NOT_NULL(ov.get(), "initializeOverlappingFields: copy view");
    FE_CHECK_NOT_NULL(sv.get(), "initializeOverlappingFields: copy view");
    ov->beginAssemblyPhase();
    for (const auto dof : rows.dofs()) {
        ov->addVectorEntry(dof, sv->getVectorEntry(dof), assembly::AddMode::Insert);
    }
    ov->finalizeAssembly();
}

/// y += x on @p rows.
void addOn(backends::GenericVector& y, backends::GenericVector& x, const OwnedRows& rows)
{
    auto yv = y.createAssemblyView();
    auto xv = x.createAssemblyView();
    FE_CHECK_NOT_NULL(yv.get(), "initializeOverlappingFields: update view");
    FE_CHECK_NOT_NULL(xv.get(), "initializeOverlappingFields: update view");
    yv->beginAssemblyPhase();
    for (const auto dof : rows.dofs()) {
        yv->addVectorEntry(dof, yv->getVectorEntry(dof) + xv->getVectorEntry(dof), assembly::AddMode::Insert);
    }
    yv->finalizeAssembly();
}

/// out = a - b (local entries; the vectors share one layout).
void difference(backends::GenericVector& out, const backends::GenericVector& a, const backends::GenericVector& b)
{
    out.copyFrom(a);
    auto o = out.localSpan();
    const auto bs = b.localSpan();
    FE_CHECK_ARG(o.size() == bs.size(), "initializeOverlappingFields: vector layout mismatch");
    for (std::size_t i = 0; i < o.size(); ++i) {
        o[i] -= bs[i];
    }
    out.markModified();
}

} // namespace

// ---------------------------------------------------------------------------
// Declaration
// ---------------------------------------------------------------------------

void declareOverlappingFields(systems::FESystem& system,
                              const systems::OperatorTag& residual_operator,
                              FieldId covered,
                              FieldId covering,
                              const systems::FormInstallOptions& options)
{
    FE_THROW_IF(system.isSetup(), systems::InvalidStateException,
                "declareOverlappingFields: declare the overlap before setup");
    FE_THROW_IF(findOverlappingFields(system) != nullptr, NotImplementedException,
                "declareOverlappingFields: one overlapping pair per system is supported");
    FE_THROW_IF(covered == covering || covered == INVALID_FIELD_ID || covering == INVALID_FIELD_ID,
                InvalidArgumentException, "declareOverlappingFields: two distinct fields are required");
    FE_THROW_IF(!system.hasOperator(residual_operator), InvalidArgumentException,
                "declareOverlappingFields: no operator '" + residual_operator + "'");
    const auto& covered_record = system.fieldRecord(covered);
    const auto& covering_record = system.fieldRecord(covering);
    FE_THROW_IF(!covered_record.space || !covering_record.space ||
                    covered_record.space->value_dimension() != covering_record.space->value_dimension(),
                InvalidArgumentException,
                "declareOverlappingFields: fields '" + covered_record.name + "' and '" + covering_record.name +
                    "' must have the same value shape");

    // The installed residuals of the operator, each split by test field (every
    // install on the tag is assembled with it, measurement installs included).
    struct Source {
        std::map<FieldId, FormExpr> rows{};
        std::vector<FieldId> trial_fields{};
        int minimum_cell_quadrature_order{0};
    };
    std::vector<Source> sources;
    for (const auto& record : system.formulationRecords()) {
        if (record.operator_tag != residual_operator) {
            continue;
        }
        FE_THROW_IF(!record.auxiliary_state_dependencies.empty() || !record.auxiliary_input_dependencies.empty() ||
                        !record.auxiliary_output_dependencies.empty() ||
                        !record.boundary_functional_dependencies.empty(),
                    NotImplementedException,
                    "declareOverlappingFields: a residual of '" + residual_operator +
                        "' reads auxiliary or boundary-functional values; not supported");
        Source source;
        for (const auto& [block, node] : record.block_residual_exprs) {
            if (node && block.first == block.second) {
                source.rows.emplace(block.first, FormExpr(std::const_pointer_cast<FormExprNode>(node)));
            }
        }
        FE_THROW_IF(source.rows.empty(), InvalidArgumentException,
                    "declareOverlappingFields: a residual of '" + residual_operator +
                        "' could not be split by test field");
        for (const auto& [field, expr] : source.rows) {
            FE_THROW_IF(findNode(expr,
                                 [](const FormExprNode& n) {
                                     return n.type() == FormExprType::TestFunction && !n.fieldId();
                                 }) != nullptr,
                        InvalidArgumentException,
                        "declareOverlappingFields: a residual of '" + residual_operator +
                            "' holds a test function without its field; bind every test function to its field");
            FE_THROW_IF(field == covering &&
                            findNode(expr,
                                     [](const FormExprNode& n) {
                                         return n.type() == FormExprType::InteriorFaceIntegral ||
                                                n.type() == FormExprType::InterfaceIntegral;
                                     }) != nullptr,
                        NotImplementedException,
                        "declareOverlappingFields: the rows of the covering field '" + covering_record.name +
                            "' hold face or interface integrals; a cell-local copy without face terms is supported");
        }
        source.trial_fields = record.active_fields;
        source.minimum_cell_quadrature_order = record.minimum_cell_quadrature_order;
        sources.push_back(std::move(source));
    }
    FE_THROW_IF(sources.empty(), InvalidArgumentException,
                "declareOverlappingFields: no residual is installed on '" + residual_operator + "'");

    std::optional<FormExpr> covered_test;
    bool covering_rows = false;
    for (const auto& source : sources) {
        if (const auto it = source.rows.find(covered); it != source.rows.end() && !covered_test) {
            covered_test = findTestFunction(it->second, covered);
        }
        covering_rows = covering_rows || source.rows.contains(covering);
    }
    FE_THROW_IF(!covered_test, InvalidArgumentException,
                "declareOverlappingFields: '" + residual_operator + "' has no rows of '" + covered_record.name + "'");
    FE_THROW_IF(!covering_rows, InvalidArgumentException,
                "declareOverlappingFields: '" + residual_operator + "' has no rows of '" + covering_record.name + "'");
    const FormExpr minus_covered_test = FormExpr::constant(-1.0) * *covered_test;

    OverlappingFields overlap;
    overlap.residual_operator = residual_operator;
    overlap.covered = covered;
    overlap.covering = covering;
    overlap.split_operator = residual_operator + ".overlap_split";
    overlap.rows_operator = residual_operator + ".overlap_rows";
    FE_THROW_IF(system.hasOperator(overlap.split_operator) || system.hasOperator(overlap.rows_operator),
                InvalidArgumentException,
                "declareOverlappingFields: the derived operators of '" + residual_operator + "' already exist");
    system.addOperator(overlap.split_operator);
    system.addOperator(overlap.rows_operator);

    const std::vector<FieldId> differential{covered, covering};
    const auto others = [](const std::vector<FieldId>& all, const std::vector<FieldId>& listed) {
        std::vector<FieldId> out;
        for (const auto f : all) {
            if (std::find(listed.begin(), listed.end(), f) == listed.end()) {
                out.push_back(f);
            }
        }
        return out;
    };

    for (const auto& source : sources) {
        // The source's own quadrature floor, so the derived rows integrate as
        // the installed ones do.
        auto install = options;
        install.contributes_to_problem_analysis = false;
        install.minimum_cell_quadrature_order = source.minimum_cell_quadrature_order;

        // Split rows: R_u(v) + R_z(w := -v).
        std::optional<FormExpr> split;
        if (const auto it = source.rows.find(covered); it != source.rows.end()) {
            split = it->second;
        }
        if (const auto it = source.rows.find(covering); it != source.rows.end()) {
            auto moved = replaceTestFunction(it->second, covering, minus_covered_test);
            split = split ? (*split + moved) : moved;
        }
        if (split) {
            const std::vector<FieldId> fields{covered};
            auto split_install = install;
            split_install.extra_trial_fields = others(source.trial_fields, fields);
            (void)systems::installFormulation(system, overlap.split_operator, std::span<const FieldId>(fields),
                                              *split, split_install);
        }

        // Rate/multiplier rows: R_z with the differential fields frozen outside
        // dt(), and the rows of every other field as installed.
        std::optional<FormExpr> rows;
        std::vector<FieldId> row_fields;
        for (const auto& [field, expr] : source.rows) {
            if (field == covered) {
                continue;
            }
            auto term = (field == covering) ? freezeOutsideRates(expr, differential) : expr;
            rows = rows ? (*rows + term) : term;
            row_fields.push_back(field);
        }
        if (rows) {
            auto rows_install = install;
            rows_install.extra_trial_fields = others(source.trial_fields, row_fields);
            (void)systems::installFormulation(system, overlap.rows_operator, std::span<const FieldId>(row_fields),
                                              *rows, rows_install);
        }
    }

    overlap.source_installs = sources.size();
    system.attachment<OverlappingFields>() = overlap;
}

const OverlappingFields* findOverlappingFields(const systems::FESystem& system) noexcept
{
    const auto* overlap = system.findAttachment<OverlappingFields>();
    return (overlap != nullptr && overlap->covered != INVALID_FIELD_ID) ? overlap : nullptr;
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------

OverlapInitializationReport initializeOverlappingFields(systems::FESystem& system,
                                                        const backends::BackendFactory& factory,
                                                        backends::LinearSolver& linear,
                                                        TimeHistory& history,
                                                        const OverlapInitializationOptions& options)
{
    const auto* overlap_ptr = findOverlappingFields(system);
    FE_THROW_IF(overlap_ptr == nullptr, InvalidArgumentException,
                "initializeOverlappingFields: the system declares no overlapping fields (declareOverlappingFields)");
    const OverlappingFields overlap = *overlap_ptr;
    FE_THROW_IF(!system.isSetup(), systems::InvalidStateException,
                "initializeOverlappingFields: the system is not set up");
    FE_THROW_IF(system.hasBorderedGlobalFields(), NotImplementedException,
                "initializeOverlappingFields: bordered global fields are not supported");
    FE_THROW_IF(system.constraintDependencyDeclaration().value.time, NotImplementedException,
                "initializeOverlappingFields: time-dependent strong constraints are not supported yet (the rate "
                "of the constrained values is not set)");

    const auto& op = overlap.residual_operator;
    const auto covered_name = fieldName(system, overlap.covered);
    const auto covering_name = fieldName(system, overlap.covering);
    {
        const auto installs = static_cast<std::size_t>(
            std::count_if(system.formulationRecords().begin(), system.formulationRecords().end(),
                          [&](const auto& record) { return record.operator_tag == op; }));
        FE_THROW_IF(installs != overlap.source_installs, systems::InvalidStateException,
                    "initializeOverlappingFields: '" + op + "' has " + std::to_string(installs) +
                        " installs but had " + std::to_string(overlap.source_installs) +
                        " when the overlap was declared; declare the overlap after the last install");
        const auto dt_fields = system.timeDerivativeFields(op);
        for (const auto f : dt_fields) {
            FE_THROW_IF(f != overlap.covered && f != overlap.covering, NotImplementedException,
                        "initializeOverlappingFields: field '" + fieldName(system, f) +
                            "' has rate terms on '" + op + "' besides the overlapping pair ('" + covered_name +
                            "', '" + covering_name + "'); not supported");
        }
        const auto has = [&](FieldId f) { return std::find(dt_fields.begin(), dt_fields.end(), f) != dt_fields.end(); };
        FE_THROW_IF(!has(overlap.covered) || !has(overlap.covering), InvalidArgumentException,
                    "initializeOverlappingFields: both '" + covered_name + "' and '" + covering_name +
                        "' must have rate terms on '" + op + "'");
    }

    Workspace ws(system, factory, overlap, options.time);
    const GlobalIndex n = ws.size();
    FE_THROW_IF(history.u().size() != n, InvalidArgumentException,
                "initializeOverlappingFields: the history does not match the system's DOFs");
    // The work matrix primed the backend layout: the history vectors take it
    // too (as the time loop does) before they are read and written here.
    history.repack(factory);

    // DOF sets.
    FieldDofs dofs;
    {
        const auto& fmap = system.fieldMap();
        for (std::size_t i = 0; i < fmap.numFields(); ++i) {
            const auto field = system.findFieldByName(fmap.getField(i).name);
            const auto [first, last] = fmap.getFieldDofRange(i);
            auto& target = (field == overlap.covered)    ? dofs.covered
                           : (field == overlap.covering) ? dofs.covering
                                                         : dofs.algebraic;
            for (auto dof = first; dof < last; ++dof) {
                target.push_back(dof);
            }
        }
        std::sort(dofs.algebraic.begin(), dofs.algebraic.end());
    }

    // Constraints at t0.
    const double clock_step = history.dt() > 0.0 ? history.dt() : 1.0;
    system.updateConstraints(options.time, clock_step);
    const auto comm = systemCommunicator(system);
    const Constraints constraints{system.constraints(), systems::collectiveAnyTrue(!system.constraints().empty(), comm)};
    std::vector<GlobalIndex> constrained;
    std::vector<GlobalIndex> dirichlet;
    constraints.lines.forEach([&](const constraints::AffineConstraints::ConstraintView& line) {
        if (line.slave_dof >= 0) {
            constrained.push_back(line.slave_dof);
            if (line.isDirichlet()) {
                dirichlet.push_back(line.slave_dof);
            }
        }
    });
    std::sort(constrained.begin(), constrained.end());
    constrained.erase(std::unique(constrained.begin(), constrained.end()), constrained.end());
    std::sort(dirichlet.begin(), dirichlet.end());
    dirichlet.erase(std::unique(dirichlet.begin(), dirichlet.end()), dirichlet.end());
    linear.setDirichletDofs(dirichlet);

    const auto free_covered_dofs = without(dofs.covered, constrained);
    const auto free_covering_dofs = without(dofs.covering, constrained);
    const auto free_algebraic_dofs = without(dofs.algebraic, constrained);
    // The owned rows of each set, for norms, restrictions and updates.
    const OwnedRows free_covered(system, free_covered_dofs);
    const OwnedRows free_covering(system, free_covering_dofs);
    const OwnedRows free_algebraic(system, free_algebraic_dofs);
    const OwnedRows free_differential(system, unite({free_covered_dofs, free_covering_dofs}));
    const OwnedRows free_rows_of_rows_operator(system, unite({free_covering_dofs, free_algebraic_dofs}));
    const OwnedRows covered_rows(system, dofs.covered);
    const OwnedRows covering_rows(system, dofs.covering);
    const OwnedRows algebraic_rows(system, dofs.algebraic);
    const auto norm_on = [&](backends::GenericVector& vec, const OwnedRows& rows) { return normOn(vec, rows, comm); };

    // The initialization solves are one-time saddle-point solves: a
    // block-Schur preconditioner keyed to the production operator is replaced
    // by a Krylov method, as the time loop's start-up rate solve does.
    const auto saved_options = linear.getOptions();
    struct RestoreOptions {
        backends::LinearSolver& linear;
        backends::SolverOptions options;
        ~RestoreOptions() noexcept
        {
            try {
                linear.setOptions(options);
            } catch (...) {
            }
        }
    } restore_options{linear, saved_options};
    if (saved_options.method == backends::SolverMethod::BlockSchur) {
        auto init_options = saved_options;
        init_options.method = backends::SolverMethod::GMRES;
        init_options.max_iter = std::max(init_options.max_iter, 50);
        linear.setOptions(init_options);
    }

    auto& A = ws.matrix();
    auto y = ws.vector();
    auto y_given = ws.vector();
    auto x = ws.vector();
    auto b = ws.vector();
    auto t1 = ws.vector();
    auto t2 = ws.vector();
    auto scratch = ws.vector();
    auto probe = ws.vector();
    auto rate = ws.vector();
    auto rate_without_multiplier = ws.vector();

    y_given->copyFrom(history.u());
    constraints.state(*y_given);
    y->copyFrom(*y_given);

    OverlapInitializationReport report;
    // The state parts of two structure checks, absolute, for the round-off
    // floor below.
    Real rows_probe_defect = 0.0;
    Real rows_state_defect = 0.0;
    Real rows_state_difference = 0.0;
    Real split_rows_difference = 0.0;

    // ---- Structure checks ------------------------------------------------
    // The mass with the covered and algebraic rows replaced by identity rows:
    // its covering rows M_zu u + M_zz z give E v (as -z for u = v) and
    // M_zz^{-1} r_z.
    const auto mass_solve_matrix = [&]() {
        ws.assembleMatrix(op, *y, Real{1.0}, Real{0.0}, true);
        identityRows(A, unite({dofs.covered, dofs.algebraic}));
    };
    {
        // Kernel vector k = (v, -E v, 0).
        setProbe(*probe, system, free_covered_dofs, 0.3);
        mass_solve_matrix();
        auto kernel = ws.vector();
        (void)solveOrThrow(linear, A, *kernel, *probe, constraints, "kernel probe");
        zeroEntries(*kernel, dofs.algebraic);

        ws.assembleMatrix(op, *y, Real{1.0}, Real{0.0}, true);
        A.mult(*kernel, *t1);
        A.mult(*probe, *t2);
        report.mass_kernel_defect = ratio(norm_on(*t1, free_covered), norm_on(*t2, free_covered));

        ws.assembleMatrix(overlap.rows_operator, *y, Real{0.0}, Real{1.0}, true);
        A.mult(*kernel, *t1);
        A.mult(*probe, *t2);
        report.constraint_kernel_defect = ratio(norm_on(*t1, free_algebraic), norm_on(*t2, free_algebraic));
        setProbe(*probe, system, free_algebraic_dofs, 1.1);
        A.mult(*probe, *t1);
        report.constraint_multiplier_defect = ratio(norm_on(*t1, free_algebraic), norm_on(*t1, free_covering));
        // The multiplier coupling of the derived rows against the installed one.
        A.mult(*probe, *t2);
        ws.assembleMatrix(op, *y, Real{0.0}, Real{1.0}, true);
        A.mult(*probe, *t1);
        difference(*scratch, *t2, *t1);
        rows_probe_defect = ratio(norm_on(*scratch, free_covering), norm_on(*t1, free_covering));

        ws.assembleMatrix(overlap.split_operator, *y, Real{0.0}, Real{1.0}, true);
        A.mult(*probe, *t2);
        ws.assembleMatrix(op, *y, Real{0.0}, Real{1.0}, true);
        A.mult(*probe, *t1);
        report.split_multiplier_defect = ratio(norm_on(*t2, free_covered), norm_on(*t1, free_covered));

        // The derived rows against the installed operator at the given state,
        // off any solution: the multiplier and constraint rows equal the
        // installed ones, the split rows equal R_u - E^T R_z (E^T r_z =
        // M_uz M_zz^{-1} r_z).
        auto installed = ws.vector();
        ws.assembleSpatialResidual(op, *y, *installed);
        ws.assembleSpatialResidual(overlap.rows_operator, *y, *t1);
        difference(*scratch, *t1, *installed);
        rows_state_difference = norm_on(*scratch, free_rows_of_rows_operator);
        rows_state_defect = ratio(rows_state_difference, norm_on(*installed, free_rows_of_rows_operator));
        report.rows_operator_defect = std::max(rows_probe_defect, rows_state_defect);

        copyOn(*b, *installed, free_covering);
        mass_solve_matrix();
        (void)solveOrThrow(linear, A, *x, *b, constraints, "split-row check");
        copyOn(*t2, *x, covering_rows);
        ws.assembleMatrix(op, *y, Real{1.0}, Real{0.0}, true);
        A.mult(*t2, *t1);  // covered rows: E^T r_z
        ws.assembleSpatialResidual(overlap.split_operator, *y, *t2);
        difference(*scratch, *installed, *t1);  // covered rows: R_u - E^T R_z
        difference(*x, *t2, *scratch);
        split_rows_difference = norm_on(*x, free_covered);
        report.split_rows_defect =
            ratio(split_rows_difference, norm_on(*installed, free_covered) + norm_on(*t1, free_covered));
    }

    // ---- Round-off floors --------------------------------------------------
    // A defect is relative to the terms that cancel in it.  At data at rest
    // (zero rates; a zero load, or a load balanced by the algebraic fields)
    // those terms vanish themselves, and the ratio compares round-off with
    // round-off.  The floor of such a defect is the round-off of the operator
    // applied to the data: eps times the gains of the installed spatial
    // Jacobian |J| and mass |M| (at the given state, on a deterministic probe
    // of the free rows) times the sizes of the state and the rate.  A defect
    // whose absolute size is at most kRoundoffFactor floors passes; with a
    // zero floor (zero data) only an exactly zero defect does.
    const auto free_all_dofs = unite({free_covered_dofs, free_covering_dofs, free_algebraic_dofs});
    const OwnedRows free_all(system, free_all_dofs);
    Real jacobian_gain = 0.0;
    Real mass_gain = 0.0;
    {
        setProbe(*probe, system, free_all_dofs, 0.7);
        const Real probe_size = norm_on(*probe, free_all);
        if (probe_size > Real{0.0}) {
            ws.assembleMatrix(op, *y, Real{0.0}, Real{1.0}, true);
            A.mult(*probe, *t1);
            jacobian_gain = norm_on(*t1, free_all) / probe_size;
            ws.assembleMatrix(op, *y, Real{1.0}, Real{0.0}, true);
            A.mult(*probe, *t1);
            mass_gain = norm_on(*t1, free_all) / probe_size;
        }
    }
    constexpr Real kRoundoffFactor = 100.0;
    const Real eps = std::numeric_limits<Real>::epsilon();
    // Rows of a state with a rate: eps (|J| |y| + |M| |psi|).
    const auto residual_floor = [&](backends::GenericVector& state, Real rate_size) {
        return eps * (jacobian_gain * norm_on(state, free_all) + mass_gain * rate_size);
    };
    // Rows differentiated and applied to a rate: eps |J| (|psi| + (|J| / |M|) |y|),
    // the rate that a round-off residual of the state carries included.
    const auto rate_floor = [&](backends::GenericVector& state, Real rate_size) {
        const Real frequency = mass_gain > Real{0.0} ? jacobian_gain / mass_gain : Real{0.0};
        return eps * jacobian_gain * (rate_size + frequency * norm_on(state, free_all));
    };
    const auto at_roundoff = [&](Real absolute, Real floor) { return absolute <= kRoundoffFactor * floor; };
    // The state parts of the derived-rows checks compare residuals at the
    // given data: a difference at round-off there is no difference of the rows.
    const Real given_floor = residual_floor(*y, Real{0.0});
    const Real rows_operator_checked = at_roundoff(rows_state_difference, given_floor)
                                           ? rows_probe_defect
                                           : report.rows_operator_defect;
    const Real split_rows_checked =
        at_roundoff(split_rows_difference, given_floor) ? Real{0.0} : report.split_rows_defect;
    const auto refuse_structure = [&](Real defect, const std::string& what) {
        FE_THROW_IF(!(defect <= options.structure_tolerance), systems::InvalidStateException,
                    "initializeOverlappingFields: " + what + " (relative defect " + sci(defect) +
                        " > " + sci(options.structure_tolerance) + ")");
    };
    refuse_structure(report.mass_kernel_defect,
                     "the combined mass of '" + covered_name + "' and '" + covering_name +
                         "' has no (v, -E v) kernel: '" + covering_name + "' does not cover '" + covered_name +
                         "' on every cell, or the rate rows do not act on the sum");
    refuse_structure(report.constraint_kernel_defect,
                     "the constraint rows see the split of '" + covered_name + "' and '" + covering_name +
                         "', not only their sum (a natural boundary of '" + covered_name +
                         "' leaves boundary traces of (v, -E v) in these rows; strong values and periodic boundaries "
                         "are supported)");
    refuse_structure(report.constraint_multiplier_defect,
                     "the constraint rows hold terms in the algebraic fields; only pure constraint rows are "
                     "supported");
    refuse_structure(report.split_multiplier_defect, "the split rows see the algebraic fields");
    refuse_structure(rows_operator_checked,
                     "the derived rows '" + overlap.rows_operator + "' differ from the rows of '" + op +
                         "' (a kernel outside the declared installs)");
    refuse_structure(split_rows_checked,
                     "the derived split rows '" + overlap.split_operator + "' differ from the rows of '" + op +
                         "' tested with (v, -E v)");

    // ---- Defects of the given data -----------------------------------------
    // Size of a row set's terms: the sum over fields of |J y_field| on it.
    const auto terms_size = [&](const systems::OperatorTag& oper, backends::GenericVector& state,
                                const OwnedRows& rows) {
        ws.assembleMatrix(oper, state, Real{0.0}, Real{1.0}, true);
        Real size = 0.0;
        for (const auto* field_rows : {&covered_rows, &covering_rows, &algebraic_rows}) {
            copyOn(*t2, state, *field_rows);
            A.mult(*t2, *t1);
            size += norm_on(*t1, rows);
        }
        return size;
    };
    // The constraint rows at a state, kept on their free rows.
    const auto constraint_residual = [&](backends::GenericVector& state, backends::GenericVector& out) {
        ws.assembleSpatialResidual(overlap.rows_operator, state, *scratch);
        copyOn(out, *scratch, free_algebraic);
        return norm_on(out, free_algebraic);
    };
    // The split rows at a state, kept on the free rows of the covered field.
    const auto split_residual = [&](backends::GenericVector& state, backends::GenericVector& out) {
        ws.assembleSpatialResidual(overlap.split_operator, state, *scratch);
        copyOn(out, *scratch, free_covered);
        return norm_on(out, free_covered);
    };
    report.constraint_defect_before =
        ratio(constraint_residual(*y, *t1), terms_size(overlap.rows_operator, *y, free_algebraic));
    report.split_defect_before = ratio(split_residual(*y, *t1), terms_size(overlap.split_operator, *y, free_covered));

    // The differentiated constraint below holds no explicit rate of the
    // constraint rows: refuse rows that change with time at a fixed state
    // (probed at two shifts of the clock).
    {
        Real change = 0.0;
        for (const double shift : {0.37, 1.0}) {
            ws.assembleSpatialResidualAt(options.time + shift, overlap.rows_operator, *y, *t1);
            ws.assembleSpatialResidual(overlap.rows_operator, *y, *t2);
            difference(*scratch, *t1, *t2);
            change = std::max(change, norm_on(*scratch, free_algebraic));
        }
        const Real scale = terms_size(overlap.rows_operator, *y, free_algebraic);
        FE_THROW_IF(!(ratio(change, scale) <= options.structure_tolerance), NotImplementedException,
                    "initializeOverlappingFields: the constraint rows of '" + op +
                        "' depend on time explicitly (their rate at a fixed state is not set); not supported");
        // Likewise the split rows, differentiated for the rates of the two fields.
        Real split_change = 0.0;
        for (const double shift : {0.37, 1.0}) {
            ws.assembleSpatialResidualAt(options.time + shift, overlap.split_operator, *y, *t1);
            ws.assembleSpatialResidual(overlap.split_operator, *y, *t2);
            difference(*scratch, *t1, *t2);
            split_change = std::max(split_change, norm_on(*scratch, free_covered));
        }
        const Real split_scale = terms_size(overlap.split_operator, *y, free_covered);
        FE_THROW_IF(!(ratio(split_change, split_scale) <= options.structure_tolerance), NotImplementedException,
                    "initializeOverlappingFields: the split rows of '" + op +
                        "' depend on time explicitly (data that differ between the rows of '" + covered_name +
                        "' and '" + covering_name + "'; their rate at a fixed state is not set); not supported");
    }

    // ---- 1. State: the total onto the constraint set, the covered field held.
    // Newton on M_z (y - y~) + K_za phi = 0, C(y) = 0 (one step for a linear
    // constraint).
    {
        Real scale = -1.0;
        for (int iteration = 0;; ++iteration) {
            const Real r = constraint_residual(*y, *b);
            if (scale < 0.0) {
                scale = terms_size(overlap.rows_operator, *y, free_algebraic);
            }
            if (ratio(r, scale) <= options.newton_tolerance || at_roundoff(r, residual_floor(*y, Real{0.0}))) {
                break;
            }
            FE_THROW_IF(iteration >= options.max_newton_iterations, FEException,
                        "initializeOverlappingFields: the projection onto the constraint set did not converge in " +
                            std::to_string(options.max_newton_iterations) + " Newton iterations (relative residual " +
                            sci(ratio(r, scale)) + ")");
            ws.assembleMatrix(op, *y, Real{1.0}, Real{0.0}, true);
            ws.assembleMatrix(overlap.rows_operator, *y, Real{0.0}, Real{1.0}, false);
            identityRows(A, dofs.covered);
            b->scale(Real{-1.0});
            (void)solveOrThrow(linear, A, *x, *b, constraints, "state projection");
            addOn(*y, *x, free_covering);
            constraints.state(*y);
            ++report.projection_iterations;
        }
    }
    report.split_defect_after_projection =
        ratio(split_residual(*y, *t1), terms_size(overlap.split_operator, *y, free_covered));

    // ---- 2. Split: the split rows with the total held (M_z dy = 0). --------
    {
        constexpr int kMaxSplitStepCuts = 10;
        auto split_start = ws.vector();
        for (int iteration = 0;; ++iteration) {
            // Converged against the terms of the split rows at the current
            // state: the scale of the returned data's check (far data start
            // with a residual far above the terms of the solution).
            const Real scale = terms_size(overlap.split_operator, *y, free_covered);
            const Real r = split_residual(*y, *b);
            if (ratio(r, scale) <= options.newton_tolerance || at_roundoff(r, residual_floor(*y, Real{0.0}))) {
                break;
            }
            FE_THROW_IF(iteration >= options.max_newton_iterations, FEException,
                        "initializeOverlappingFields: the split of '" + covered_name + "' and '" + covering_name +
                            "' did not converge in " + std::to_string(options.max_newton_iterations) +
                            " Newton iterations (relative residual " + sci(ratio(r, scale)) + ")");
            ws.assembleMatrix(overlap.split_operator, *y, Real{0.0}, Real{1.0}, true);
            ws.assembleMatrix(op, *y, Real{1.0}, Real{0.0}, false);
            identityRows(A, dofs.algebraic);
            b->scale(Real{-1.0});
            (void)solveOrThrow(linear, A, *x, *b, constraints, "split");
            // Backtracking: a nonlinear split far from its solution (e.g. a
            // field at rest inside and moving on the boundary) can make the
            // full Newton step grow the residual.  The step is halved until
            // the split residual decreases; when no halving does, the full
            // step is taken.
            split_start->copyFrom(*y);
            bool decreased = false;
            for (int cut = 0; cut <= kMaxSplitStepCuts; ++cut) {
                y->copyFrom(*split_start);
                addOn(*y, *x, free_differential);
                constraints.state(*y);
                if (split_residual(*y, *t1) < r) {
                    decreased = true;
                    break;
                }
                x->scale(Real{0.5});
            }
            if (!decreased) {
                x->scale(std::ldexp(Real{1.0}, kMaxSplitStepCuts + 1));
                y->copyFrom(*split_start);
                addOn(*y, *x, free_differential);
                constraints.state(*y);
            }
            ++report.split_iterations;
        }
    }

    // ---- 3. Rate and multiplier. -------------------------------------------
    // M_zz G + K_za da = -F_z(y, a~), C_y (0, G) = 0; the covered rate is 0.
    {
        ws.assembleMatrix(op, *y, Real{1.0}, Real{0.0}, true);
        ws.assembleMatrix(overlap.rows_operator, *y, Real{0.0}, Real{1.0}, false);
        identityRows(A, dofs.covered);
        ws.assembleSpatialResidual(overlap.rows_operator, *y, *scratch);
        scratch->scale(Real{-1.0});
        copyOn(*b, *scratch, free_covering);
        (void)solveOrThrow(linear, A, *x, *b, constraints, "rate");
        copyOn(*rate, *x, free_covering);
        constraints.homogeneous(*rate);
        addOn(*y, *x, free_algebraic);
        constraints.state(*y);
        report.multiplier_change = norm_on(*x, algebraic_rows);

        // The rate without the multiplier, M_zz G_0 = -F_z(y, 0): the
        // differentiated constraint cancels C_y psi_0 against the multiplier
        // part C_y (psi - psi_0); their sizes scale its defect.
        t2->copyFrom(*y);
        zeroEntries(*t2, dofs.algebraic);
        ws.assembleSpatialResidual(overlap.rows_operator, *t2, *scratch);
        scratch->scale(Real{-1.0});
        copyOn(*b, *scratch, free_covering);
        mass_solve_matrix();
        (void)solveOrThrow(linear, A, *x, *b, constraints, "multiplier-free rate");
        copyOn(*rate_without_multiplier, *x, free_covering);
        constraints.homogeneous(*rate_without_multiplier);
    }

    // ---- 4. Rates of the two fields. -----------------------------------------
    // The split rows differentiated on the solved branch, S_y psi = 0, with the
    // total held, M_z psi = M_z (0, G): the matrix of step 2 (its covered rows
    // carry M_u. too, and M_u. psi = E^T M_z. psi = M_u. (0, G)), the
    // right-hand side M (0, G) on the differential rows.
    {
        ws.assembleMatrix(op, *y, Real{1.0}, Real{0.0}, true);
        A.mult(*rate, *t1);
        copyOn(*b, *t1, free_differential);
        ws.assembleMatrix(overlap.split_operator, *y, Real{0.0}, Real{1.0}, true);
        ws.assembleMatrix(op, *y, Real{1.0}, Real{0.0}, false);
        identityRows(A, dofs.algebraic);
        (void)solveOrThrow(linear, A, *x, *b, constraints, "rate split");
        copyOn(*rate, *x, free_differential);
        constraints.homogeneous(*rate);
    }

    // ---- Verification on the installed operator, of what is written. -------
    Real constraint_absolute = 0.0, split_absolute = 0.0, rate_absolute = 0.0, rate_constraint_absolute = 0.0,
         rate_split_absolute = 0.0;
    report.constraint_defect = [&] {
        ws.assembleSpatialResidual(op, *y, *t1);
        constraint_absolute = norm_on(*t1, free_algebraic);
        return ratio(constraint_absolute, terms_size(op, *y, free_algebraic));
    }();
    split_absolute = split_residual(*y, *t1);
    report.split_defect = ratio(split_absolute, terms_size(overlap.split_operator, *y, free_covered));
    {
        // The differentiated split rows at the rates, against their terms.
        ws.assembleMatrix(overlap.split_operator, *y, Real{0.0}, Real{1.0}, true);
        A.mult(*rate, *t1);
        rate_split_absolute = norm_on(*t1, free_covered);
        Real size = 0.0;
        for (const auto* field_rows : {&covered_rows, &covering_rows}) {
            copyOn(*t2, *rate, *field_rows);
            A.mult(*t2, *t1);
            size += norm_on(*t1, free_covered);
        }
        report.rate_split_defect = ratio(rate_split_absolute, size);
    }
    {
        // R(y, dt y = psi, a) with the unit stencil: previous = y - psi.
        auto previous = ws.vector();
        difference(*previous, *y, *rate);
        auto full = ws.vector();
        auto rate_part = ws.vector();
        auto spatial_part = ws.vector();
        ws.assembleResidual(op, *y, *previous, Real{1.0}, Real{1.0}, *full);
        ws.assembleResidual(op, *y, *previous, Real{1.0}, Real{0.0}, *rate_part);
        ws.assembleSpatialResidual(op, *y, *spatial_part);
        rate_absolute = norm_on(*full, free_differential);
        report.rate_defect = ratio(rate_absolute,
                                   norm_on(*rate_part, free_differential) + norm_on(*spatial_part, free_differential));

        ws.assembleMatrix(op, *y, Real{0.0}, Real{1.0}, true);
        A.mult(*rate, *t1);
        const Real hidden = norm_on(*t1, free_algebraic);
        rate_constraint_absolute = hidden;
        A.mult(*rate_without_multiplier, *t1);
        report.multiplier_free_rate_constraint = norm_on(*t1, free_algebraic);
        difference(*t2, *rate, *rate_without_multiplier);
        A.mult(*t2, *t1);
        report.rate_constraint_defect =
            ratio(hidden, report.multiplier_free_rate_constraint + norm_on(*t1, free_algebraic));
    }
    difference(*t1, *y, *y_given);
    report.state_change = ratio(norm_on(*t1, free_differential), norm_on(*y_given, free_differential));
    const Real rate_size = norm_on(*rate, free_differential);
    report.residual_roundoff = residual_floor(*y, rate_size);
    report.rate_roundoff = rate_floor(*y, rate_size);

    std::ostringstream oss;
    oss << std::setprecision(3) << "initializeOverlappingFields: diagnostic=overlap_initialization"
        << " operator='" << op << "' covered='" << covered_name << "' covering='" << covering_name << "'"
        << " mass_kernel=" << report.mass_kernel_defect << " constraint_kernel=" << report.constraint_kernel_defect
        << " split_multiplier=" << report.split_multiplier_defect << " split_rows=" << report.split_rows_defect
        << " rows_operator=" << report.rows_operator_defect
        << " constraint_before=" << report.constraint_defect_before
        << " split_before=" << report.split_defect_before << " constraint=" << report.constraint_defect
        << " split=" << report.split_defect << " projection_iterations=" << report.projection_iterations
        << " split_iterations=" << report.split_iterations << " rate=" << report.rate_defect
        << " rate_constraint=" << report.rate_constraint_defect << " rate_split=" << report.rate_split_defect
        << " state_change=" << report.state_change << " residual_roundoff=" << report.residual_roundoff
        << " rate_roundoff=" << report.rate_roundoff;
    FE_LOG_INFO(oss.str());

    // ---- Gate: the data are consistent, or nothing is written. ------------
    // A relative defect within the tolerance passes, and so does an absolute
    // defect at round-off of the operator applied to the data.
    const auto gate = [&](Real defect, Real absolute, Real floor, const char* what) {
        FE_THROW_IF(!(defect <= options.verification_tolerance) && !at_roundoff(absolute, floor), FEException,
                    std::string("initializeOverlappingFields: the returned data fail the ") + what +
                        " of '" + op + "' (relative defect " + sci(defect) + " > " +
                        sci(options.verification_tolerance) + ", absolute " + sci(absolute) + " > " +
                        sci(kRoundoffFactor * floor) + " round-off); the history is unchanged");
    };
    gate(report.constraint_defect, constraint_absolute, report.residual_roundoff, "constraint rows");
    gate(report.split_defect, split_absolute, report.residual_roundoff, "split rows");
    gate(report.rate_defect, rate_absolute, report.residual_roundoff, "rate rows");
    gate(report.rate_constraint_defect, rate_constraint_absolute, report.rate_roundoff, "differentiated constraint");
    gate(report.rate_split_defect, rate_split_absolute, report.rate_roundoff, "differentiated split rows");

    // ---- 4. Every history level. -------------------------------------------
    history.u().copyFrom(*y);
    for (int k = 1; k <= history.historyDepth(); ++k) {
        history.uPrevK(k).copyFrom(*y);
    }
    history.ensureSecondOrderState(factory);
    history.uDot().copyFrom(*rate);
    history.uDDot().zero();
    history.updateGhosts();
    return report;
}

} // namespace timestepping
} // namespace FE
} // namespace svmp
