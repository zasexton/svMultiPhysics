# FE/Forms → FE/Systems Integration

How `FE/Forms` weak-form expressions become assembled operators in `FE/Systems`.

## Quick Reference: Which API to Use

| Task | API | Header |
|------|-----|--------|
| One include for a formulation module | the skeleton of section 2 | `Authoring.h` |
| Owned unknown/prescribed symbols | `FieldBinding` | `FieldBinding.h` |
| Terms of a residual-work channel | `FormulationBuilder::tag()` / `tagged()` | `FormulationBuilder.h` |
| Residual physics (single or multi-field) | `FormulationBuilder::install()`; direct `installFormulation()` | `FormulationBuilder.h` / `FormsInstaller.h` |
| Phase-ordered constraints and immediate BC application | `ConstraintPlan` | `ConstraintPlan.h` |
| Measured functionals and residual-work channels | `functional()` / `perBoundaryFunctional()` / `workChannel()` | `FormulationBuilder.h` / `FunctionalForms.h` |
| Mixed bilinear operator | `installMixedBilinear()` | `FormsInstaller.h` |
| Mixed linear operator | `installMixedLinear()` | `FormsInstaller.h` |
| Strong Dirichlet BCs | `installStrongDirichlet()` | `FormsInstaller.h` |
| H(div) normal-trace BCs | `BoundaryConditionManager` + `bc::Dirichlet(b, bc::Trace::Normal, g)` | `StandardBCs.h` |
| Interface trace BCs | `BoundaryConditionManager` + `InterfaceTraceLoadBC` / `InterfaceTraceRobinBC` / `InterfaceTraceJumpPenaltyBC` | `StandardBCs.h` |
| Trace Nitsche BCs | `bc::Dirichlet(b, trace, g, bc::Nitsche{}, flux)` / `InterfaceTraceNitscheBC` | `StandardBCs.h` / `NitscheBC.h` |
| One-sided trace laws | `TraceInequalityBC` | `StandardBCs.h` |
| H(div) periodic/MPC trace helpers | `makeHDivTracePeriodicBC*()` / `makeHDivTracePeriodicMPC*()` | `ConstraintTools.h` |
| Mixed-dimensional interface fields | `FESystem::addInterfaceField()`, coupled by `.dI(marker)` forms | `FESystem.h` |
| Mortar/hybrid facet fields | `MortarSpace`, coupled by `.dI(marker)` forms (`FESystem::addInterfaceFaceKernel()` for hand-written kernels) | `MortarSpace.h` / `FormsInstaller.h` |
| Global multipliers | A `GlobalSpace` field in the form (`(mu * p).dx()`, `.dGlobal()`) | `GlobalSpace.h` / `Vocabulary.h` |
| Trace multipliers | `plan.restrictSupport()` + `bc::Dirichlet(b, g, bc::Multiplier{...})` | `ConstraintPlan.h` / `StandardBCs.h` |
| Auto-detecting compilation | `FormCompiler::compile()` | `FormCompiler.h` |
| Explicit mixed compilation | `FormCompiler::compileMixed()` | `FormCompiler.h` |
| Pre-compiled IR installation | `installMixedFormIR()` | `FormsInstaller.h` |
| Auxiliary model definition | `AuxiliaryModelBuilder("name")` | `AuxiliaryModelBuilder.h` |
| Auxiliary model deployment | `use(model).scope(...).bind(...)` | `AuxiliaryBindings.h` |
| Auxiliary inputs | `AuxiliaryInputRegistry` | `AuxiliaryInputRegistry.h` |
| Generated Nitsche route agreement | `requireGeneratedBoundaryNitscheTraceBindings()` | `FormsInstaller.h` |
| Moving-boundary normal relations and measurements | `MeshNormalKinematicDeclaration`, `declareMeshNormalKinematics()` | `MeshBoundaryKinematics.h` |
| Vertex field targets and comparisons | `requireVertexField()`, `compareVertexValues()` | `VertexFieldInitialization.h` |

### Expert/Manual Paths

| Task | API | Notes |
|------|-----|-------|
| Manual block decomposition | `BlockBilinearForm` / `BlockLinearForm` | For explicit per-block control |
| Complex-valued 2x2 lifting | `ComplexScalar` / `toRealBlock2x2` | Adapter for complex PDEs |
| Direct kernel registration | `FESystem::addCellKernel()` etc. | Framework internals / handwritten kernels |

## 1. The Compilation and Execution Pipeline

`FE/Forms` is a **front-end** that builds a runtime expression tree and compiles it into an `assembly::AssemblyKernel` that `FE/Systems` can register and assemble:

1. **User vocabulary / EDSL**: build a weak form with `forms::FormExpr` (and helpers from `Forms/Vocabulary.h`).
2. **Compile**: `forms::FormCompiler` lowers the expression to `forms::FormIR` (single-field) or `forms::MixedFormIR` (multi-field):
   - splits a sum into individual integral terms,
   - records the integration domain for each term (`dx`, `ds(marker)`, `dS`, `dI`),
   - infers `assembly::RequiredData` flags for each term and the combined form.
3. **Install**: `FormsInstaller` wraps compiled IR in kernels and registers them into `FESystem`:
   - `installFormulation()` handles residual physics (auto-detects single vs mixed)
   - `installMixedBilinear()` / `installMixedLinear()` handle operator installation
   - mixed installation first builds a `MixedKernelPlan`, then selects either
     one `MixedBlockKernelSet` or one `MonolithicCellKernel` for cell-domain work
4. **Assemble**: `FE/Assembly` iterates mesh entities, prepares `AssemblyContext` according to `RequiredData`, calls the kernel, and inserts local contributions into backend-neutral global views.

## 2. Residual Physics (the main path)

Every formulation module follows one skeleton, as the production modules do:
bind its fields, write the residual, add its boundary conditions, register its
constraints through a plan, declare its functionals and outputs, and install.
One include, `FE/Forms/Authoring.h`, declares all of it. The skeleton for
steady heat conduction, which `FE/Tests/Unit/Forms/test_Authoring.cpp`
compiles with that include alone, sets up and assembles:

```cpp
#include "FE/Forms/Authoring.h"

namespace fe = svmp::FE;
using namespace fe::forms;

struct HeatOptions {
    fe::Real conductivity{1.0};
    fe::Real source{0.0};
    int wall{1};                    // T = wall_temperature
    fe::Real wall_temperature{0.0};
    int inlet{2};                   // k grad(T).n = inflow
    fe::Real inflow{0.0};
};

// -div(k grad T) = f in the domain, T = T_w on the wall, k grad(T).n = q on the inlet.
void registerHeat(fe::systems::FESystem& system,
                  std::shared_ptr<const fe::spaces::FunctionSpace> V,
                  const HeatOptions& o)
{
    fe::systems::FieldBinding fields(system, "Heat::registerOn");
    const auto U = fields.unknown("T", V, "temperature");
    const auto& T = U.state;
    const auto& v = U.test;

    const auto k = FormExpr::constant(o.conductivity);
    const auto f = FormExpr::constant(o.source);
    auto R = (k * inner(grad(T), grad(v)) - f * v).dx();

    fe::systems::BoundaryConditionManager bcs;
    bcs.add(std::make_unique<bc::Dirichlet>(o.wall, FormExpr::constant(o.wall_temperature)));
    bcs.add(std::make_unique<bc::NaturalBC>(o.inlet, FormExpr::constant(o.inflow)));

    fe::constraints::ConstraintPlan plan(system);
    plan.essentials(bcs, R, T, v, U.id);
    plan.commit();

    fe::systems::FormulationBuilder F(system, "equations", {});
    F.record(F.quantity("conduction_energy", fe::systems::FunctionalKind::Stored,
                        (0.5 * k * inner(grad(T), grad(T))).dx()));
    F.symbolicTangent();
    (void)F.residual(R);

    system.addDerivedResult(fe::post::DerivedResultBuilder("heat_flux")
                                .scope(fe::post::DerivedResultScope::Cell)
                                .policy(fe::post::DerivedResultPolicy::CellAverage)
                                .shape(fe::systems::FEQuantityShape::vector(V->topological_dimension()))
                                .expression(-k * grad(T))
                                .referencedField(U.id)
                                .build());
}
```

- `FieldBinding::unknown(name, space, role)` registers the unknown (or reuses
  a compatible one) and returns `{id, state, test}`.
- The residual is a sum of integrals. Boundary data enter as forms on `.ds(m)`
  or as condition objects on a `BoundaryConditionManager`.
- `ConstraintPlan::essentials` adds the manager's weak terms to `R` and
  installs its strong constraints, in the plan's phase order.
- `FormulationBuilder` holds the install options; `quantity` declares a
  measured 0-form, `record` makes it a column of the scalar history
  (written with `<Write_scalar_history>`), and `residual` compiles and
  registers the kernels of the fields the residual implies: its test
  functions' fields, with the other unknowns it holds as extra trial fields
  (`inferInstallFields`). `install(fields, R)` states the field list where
  its order matters.
- `addDerivedResult` declares an output. Unknowns are written without output
  code (section 8).

`bcs.applyAll(system, R, T, v, U.id)` is the direct BC route when no constraint
plan is needed. `StateField`, `TestField`, `FESystem::addField`, and direct
`installFormulation()` also remain available. These authoring services do not
choose physical BCs, material laws, observation membership, or compiler policy.

### Owned field symbols

`FieldBinding` returns `BoundUnknown {id, state, test}` or
`BoundPrescribed {id, value}`. Select the registration policy explicitly:

- `unknownSymbols(spec, role, state_name, test_name)` registers a missing
  unknown or reuses a compatible one. Existing source kind, scope (including
  interface marker), component count, and space are checked in that order.
- `addUnknownSymbols(spec, state_name, test_name)` uses strict
  `FESystem::addField` insertion, including duplicate-name rejection.
- `prescribedSymbol(spec, auto_register, role, name)` reuses compatible
  prescribed data; a missing field is added only when `auto_register` is true.

Unknown bundles require `spec.source_kind == FieldSourceKind::Unknown`;
prescribed bundles require `PrescribedData`. Reuse compatibility errors precede
checking the supplied spec's source kind. Set `spec.components` explicitly for
vector fields. Registration follows call order and preserves earlier successful
registrations if a later call fails.

Bundle symbols use the **supplied** space's complete signature even on reuse;
the compatibility check is less restrictive than that signature. Form nodes own
the field IDs, names, and copied signatures, so registry growth and destruction
of the binding, caller strings, or supplied space do not invalidate those nodes.
The binding itself borrows the system. Creating symbols does not sample
coefficient callbacks.

### Tagged terms and work channels

`FormulationBuilder::tag(label, term)` records a residual term under a
work-channel label and returns it unchanged, so `R = sumOf(R, F.tag(label,
term))` builds the residual a plain `sumOf` would. The term must hold the test
function of exactly one field; an empty term, or one with no or several test
fields, is refused. `F.tagged(label, test_field)` is the left fold, with
`sumOf`, of the terms tagged `label` in that field's row, in tag order, or an
empty form: the work channel shares its subtrees with the residual, and both
are what an explicit term-by-term sum gives.

Observations only collect expressions. Declare measured 0-forms with
`FormulationBuilder::functional()` / `perBoundaryFunctional()` (or the corresponding
`FunctionalForms.h` functions), and install exact residual-work groups through
`workChannel()`. Those declarations and operator records remain authoritative;
a sink does not create functionals, work channels, certification, or applicability
metadata. Preserve explicit work formulas and subtractions where splitting a
production tree would change grouping or cancellation.

### Builder creation, options, and row spans

The three-argument `FormulationBuilder(system, tag, base)` uses
`OperatorCreation::Ensure`: it creates the operator only when absent. The
four-argument constructor accepts `OperatorCreation::Add` for unconditional
strict insertion and its original duplicate diagnostics. Construction acts
immediately, so keep it at the intended operator-registration point.

When compiler-option evaluation can fail, construct with `{}` and assign
`options()` at the original later evaluation point. `symbolicTangent(bool)`
changes the current options. Each `install()` uses those options immediately;
`installGroup()` uses a fresh copy with its group overrides, ALE configuration,
and missing extra trial fields appended in order. Group changes do not mutate
base options or earlier installations.

Both methods accept initializer lists or `std::span<const FieldId>` (including
a vector-backed span). The call consumes the view synchronously without
retaining, sorting, or deduplicating it; the caller's storage must remain alive
through the call. The existing installer remains responsible for validation,
row bindings, metadata, and partial progress on failure.

### Typed essential operations

`constraints::ConstraintPlan` retains the phase order
`VertexValues < Essential < InactiveSupport < Aggregation < PointLaw`, with
declaration order within each phase. Its typed `essentials` overloads accept a
manager plus residual/state/test/field/optional operator tag, a strong-only
manager plus field, or `std::span<const forms::bc::StrongDirichlet>`.

Every overload first commits held declarations through Essential and then calls
`applyAll` or `installStrongDirichlet` immediately. The manager route includes
its normal validation, weak terms, descriptors, and strong constraints; the
span route retains per-declaration progress. A failure leaves prior commits,
phase advancement, and any completed underlying side effects in place. There
is no rollback or deferred BC callback. Later calls into a phase already passed
throw; uncommitted held declarations are dropped on plan destruction. The
callback overload and direct BC APIs remain supported.

For `H(div)` fields, strong prescribed normal flux is not lowered through
pointwise `StrongDirichlet`. Use `forms::bc::Dirichlet` with
`bc::Trace::Normal`, which installs an `H(div)` trace constraint through the BC
manager. Weak trace loads and Robin relations are available through
`forms::bc::TraceLoadBC` and `forms::bc::TraceRobinBC`. Trace-consistent weak
imposition uses `forms::bc::Dirichlet` with `bc::Trace::Normal` and
`bc::Nitsche{}` (the operator's flux as a `bc::NaturalFlux`), or
`forms::bc::InterfaceTraceNitscheBC` on an interface. One-sided
boundary behavior uses `forms::bc::TraceInequalityBC`. FE intentionally does
not encode a special "passive outflow" primitive; that is represented by
leaving the normal trace unconstrained or by adding a generic weak trace term.

Example:

```cpp
auto q = StateField(q_field, *Vhdiv, "q");
auto w = TestField(q_field, *Vhdiv, "w");
auto residual = inner(k_inv * q, w).dx();

systems::BoundaryConditionManager bc_manager;
bc_manager.add(std::make_unique<forms::bc::Dirichlet>(4, forms::bc::Trace::Normal, FormExpr::constant(1.0)));
bc_manager.add(forms::bc::makeTraceRobinBC(7, FormExpr::constant(alpha), FormExpr::constant(rhs)));
bc_manager.applyAll(system, residual, q, w, q_field);
```

For an exterior face clipped by an unfitted active domain, pass the typed
selector instead of a bare physical marker:

```cpp
const auto wet_wall =
    forms::ExteriorBoundaryMeasure::generatedActiveSubset(
        physical_wall_marker, generated_wet_wall_marker);
bc_manager.add(forms::bc::makeTraceRobinBC(
    wet_wall, FormExpr::constant(alpha), FormExpr::constant(rhs)));
```

The same selector overload is available for natural and Robin conditions,
trace loads, trace inequalities, generic trace Nitsche forms and the scalar
Nitsche wrappers. The compiled term retains both markers so
system setup can verify generated-domain provenance before assembly.
An integer marker alone remains a legacy, unqualified boundary route; it is
rejected if the current cut context exposes a generated active subset for that
physical marker. A formulation that genuinely needs the complete background
face must say so with
`ExteriorBoundaryMeasure::fullPhysical(physical_marker)`.
Selection alone does not certify a cut-stable numerical penalty. Generated
Nitsche production routes that claim that property must also use the
form-bound trace-certificate workflow and its aggregation prerequisite.

Interface trace conditions use the same manager surface:

```cpp
bc_manager.add(forms::bc::makeInterfaceTraceLoadBC(marker, FormExpr::constant(0.0)));
bc_manager.add(forms::bc::makeInterfaceTraceJumpPenaltyBC(marker,
                                                          FormExpr::constant(beta),
                                                          FormExpr::constant(0.0)));
bc_manager.applyAll(system, residual, q, w, q_field);
```

The canonical public trace-condition names are:

- `Dirichlet` with `Trace::Normal` (strong or weak)
- `TraceLoadBC`
- `TraceRobinBC`
- `TraceInequalityBC`
- `InterfaceTraceLoadBC`
- `InterfaceTraceRobinBC`
- `InterfaceTraceJumpPenaltyBC`
- `InterfaceTraceNitscheBC`

## 2.1 Advanced H(div) Paths

Three advanced `H(div)` capabilities are registered on the expert/system side:

- periodic and MPC trace relations through `Constraints/ConstraintTools.h`
- mortar and hybridized facet unknowns through `spaces::MortarSpace`
- mixed-dimensional codimension-1 unknowns through `FESystem::addInterfaceField()`

The periodic and MPC relations are constraints. The mortar and interface
fields are registered on the `FESystem` and coupled to the volume fields by
`.dI(marker)` terms that `installFormulation` installs (decision D54, LM4),
within the limits listed in `VOCABULARY.md`. The current public usage examples
are collected in `Docs/HDIV_ADVANCED_USAGE_GUIDE.md`.

For a coupled vector/scalar system with a work channel, write each tagged term
in one test row: a term passed to `FormulationBuilder::tag` holds the test
function of one field, and `tagged` sums a label's terms per row.  This applies
to the tag API only; the installer itself splits an integral over several
fields' test functions (see Mixed test-row separation).  Here `V` is
vector-valued and `Q` scalar-valued; this is a separate example using the same
namespace setup and headers:

```cpp
fe::systems::FieldBinding fields(system, "CoupledExample::registerOn");
const auto U = fields.unknownSymbols(
    {.name = "u", .space = V, .components = V->value_dimension()},
    "vector", "u", "v");
const auto P = fields.unknownSymbols(
    {.name = "p", .space = Q, .components = 1}, "scalar", "p", "q");
fe::systems::FormulationBuilder formulation(system, "equations", {});
FormExpr u_row, p_row;
u_row = sumOf(u_row, formulation.tag("observed", inner(grad(U.state), grad(U.test)).dx()));
u_row = sumOf(u_row, formulation.tag("observed", (-P.state * div(U.test)).dx()));
p_row = sumOf(p_row, (div(U.state) * P.test).dx());
const auto observed_u_terms = formulation.tagged("observed", U.id);

const auto residual = sumOf(u_row, p_row);
formulation.symbolicTangent();
(void)formulation.install({U.id, P.id}, residual);
```

`observed_u_terms` is exactly the sum of the two tagged vector-row terms. The
scalar row stays separate until the final measured sum. Supply row IDs from
registered bundles rather than assuming contiguous field numbering.

`installFormulation()` automatically:
- Decomposes the expression by test function
- Detects which fields each test row depends on
- Builds an explicit `MixedKernelPlan`
- Installs Jacobian blocks and residual kernels
- Selects either:
  - one exact `MixedBlockKernelSet`, or
  - one `MonolithicCellKernel` for mixed cell assembly

Optional colocation/text-layout optimization now lives inside
`MixedBlockKernelSet`; there is no separate helper kernel type in the
production semantic path.

### Mixed test-row separation

The canonical residual installer identifies bound test rows by `FieldId`, so
independent fields can share a function space and symbol name. An integral may
hold the test functions of several fields: `installFormulation` splits it into
its part in each field's row, with the other fields' test functions set to zero
and the zero terms dropped from sums, products and linear operators. A part
that is a whole summand keeps its tree. An interface penalty on independently
bound phase fields can therefore be written compactly,

```cpp
auto penalty_terms =
    (penalty * inner(u_negative - u_positive, v_negative - v_positive)).dI(marker);
```

or as the four integrals of its expansion:

```cpp
auto penalty_terms =
    (penalty * inner(u_negative, v_negative)).dI(marker)
  + (-penalty * inner(u_negative, v_positive)).dI(marker)
  + (-penalty * inner(u_positive, v_negative)).dI(marker)
  + (penalty * inner(u_positive, v_positive)).dI(marker);
```

Both install the same Jacobian blocks. The compact spelling is a different
tree, so a production term migrated to it changes its manifest and JIT key.
A product, quotient or other nonlinear function of two fields' test functions
is refused, naming the term ("cannot split the term ... both factors of a
product hold test functions"). These differences concern independently bound
fields; they are not the DG `jump()` of one field. `CanonicalWorkflow` covers
the same-space weighted four-field interface written both ways (its twelve
installed kernel couplings with reversed caller field order), one integral over
two test fields assembling as one integral per field, and the refusal.

`FormulationRecord::block_couplings` pairs each test row with its own field
whatever the caller's field order, and `block_residual_exprs` holds each row's
residual (`TheRecordPairsEachRowWithItsFieldInAnyFieldOrder`). The records feed
the coupling-graph analysis and the trace-multiplier checks.

Automatic linear expansion remains a separate compiler task. Besides retaining
all test rows and nonlinear coefficient dependencies, adoption must preserve
the production trees' scalar placement, signs, term order, measures, and kernel
groups. Algebraic equivalence alone does not preserve the manifest or JIT key.
The expert `FormCompiler::compileMixed` path separately identifies symbols by
space signature and name; use distinct names there. It does not provide the
canonical residual installer's `FieldId` disambiguation.

### Generated Nitsche route agreement

`systems::requireGeneratedBoundaryNitscheTraceBindings(expected_routes,
bindings, mismatch_message)` compares spans of `forms::BoundaryDomain` and
`forms::bc::GeneratedBoundaryNitscheTraceFormBinding`. Counts must match, and
each expected domain must have generated-active-subset intent with the same
physical and generated markers as the corresponding binding. Order and
multiplicity matter: duplicate routes are retained; two empty spans agree.
A mismatch throws `std::logic_error` with the supplied message.

This check reads the supplied values without registering markers, changing
bindings, or constructing replacement forms. The caller owns both spans for
the duration of the call. The formulation builder registers the generated
boundary domains when it installs the residual that integrates over them. Route
agreement does not authenticate a form's origin or certify its penalty:
`certifyGeneratedBoundaryNitscheTraces()` and installation still require the
original form anchors and prepare the live trace policies. Keep the original
production bindings through that workflow; a matching marker pair alone is
insufficient.

### Moving-boundary normal declarations

`systems::MeshNormalKinematicDeclaration` pairs a
`MeshNormalBoundaryConstraintDeclaration` with its
`MeshNormalKinematicBinding` (consumer source strings and optional prescribed
tangential measurement velocity). Pass an ordered vector to
`declareMeshNormalKinematics(system, operator_tag, declarations)`. For each
item the service declares the constraint, binds its consumer, then registers
its operator-stage measurement before advancing. Target expressions retain
their existing form nodes.

The operation does not roll back earlier items if a later item fails. The
callback overload resolves each binding immediately before declaring its
item. When caller-side value evaluation can throw and its timing matters,
evaluate and submit one paired item at a time at the required registration
point; eagerly evaluating the whole vector changes failure ordering. The
service consumes values during the call and stores the resulting declarations
and measurements in the system. It does not select physical boundary policies.

### Vertex initialization and comparison

`systems::requireVertexField()` resolves a named field and then its vertex DOF
map without mutation. Its `VertexFieldTarget` borrows that map: use it while
system numbering remains current and resolve it again after numbering changes.
`VertexValueSamples` likewise borrows its ordered value span.
`compareVertexValues()` samples each local, in-range input once, including
duplicates, and skips nonlocal or out-of-range inputs and their extrema. It
returns local counts, extrema, and maximum absolute error without enforcing
values or performing a collective reduction; empty extrema remain infinite.

For side-restricted vertex writes and admissibility checks, see
[Level-set vertex support and initialization](../Docs/LevelSet.md#vertex-support-admissibility-and-initialization).
The existing `initializeFieldFromMeshVertexField()` projects the same-name mesh
vertex field to all field coefficients. It has different coverage from the
vertex-only side initializer; choose explicitly according to the required DOFs.

## 3. Mixed Operators (bilinear / linear)

For assembling standalone operators (mass matrices, stiffness matrices) rather than residual physics:

```cpp
auto a = (inner(grad(u), grad(v))).dx() + (p * div(v)).dx() + (div(u) * q).dx();
installMixedBilinear(system, "stiffness", test_fields, trial_fields, a);

auto L = (f * v).dx() + (g * q).dx();
installMixedLinear(system, "load", test_fields, L);
```

When JIT cell fusion is enabled and the mixed cell blocks are compatible,
`installMixedBilinear()` / `installMixedFormIR()` register one
`MonolithicCellKernel` for the cell domain. Otherwise they register one
`MixedBlockKernelSet` for exact per-block cell work and keep boundary /
interior-face / interface-face terms as exact per-block kernels.

## 4. Modifiers

These modify the residual or operator expression, not the installation path:

- **Boundary terms**: `(h * u * v).ds(5)` — boundary integrals on marker 5
- **DG terms**: `(jump(u) * avg(grad(v))).dS()` — interior-face integrals
- **Interface terms**: `(u * v).dI(marker)` — interface-face integrals
- **Transient terms**: `(dt(u, 1) * v).dx()` — time derivative (requires `TransientSystem`)
- **Constitutive models**: `inner(constitutive(model, grad(u)), grad(v)).dx()`

## 5. Expert Paths

### Manual block decomposition

For explicit per-block control (heterogeneous compilation options, pre-split
expressions from external tooling). Compile each block individually and
install via `installMixedFormIR()`:

```cpp
FormCompiler compiler;
MixedFormIR mir(2, 2);
mir.setKind(FormKind::Bilinear);
mir.setBlock(0, 0, compiler.compileBilinear(inner(grad(u), grad(v)).dx()));
mir.setBlock(0, 1, compiler.compileBilinear((p * div(v)).dx()));
// PP block left empty (zero block)

installMixedFormIR(system, "op", test_fields, trial_fields, mir);
```

### Complex-valued PDEs

Uses `ComplexBilinearForm` and `toRealBlock2x2()` from `Forms/Complex.h`.
The result is a `BlockBilinearForm` which must be compiled per-block and
installed via `installMixedFormIR()`:

```cpp
ComplexBilinearForm a;
a.re = inner(grad(u), grad(v)).dx();  // real part
a.im = (k * u * v).dx();             // imaginary part
auto blocks = toRealBlock2x2(a);      // → 2×2 BlockBilinearForm

// Compile each block and build a MixedFormIR
FormCompiler compiler;
auto compiled = compiler.compileBilinear(blocks);  // vector<vector<optional<FormIR>>>
MixedFormIR mir(2, 2);
mir.setKind(FormKind::Bilinear);
for (std::size_t i = 0; i < 2; ++i)
    for (std::size_t j = 0; j < 2; ++j)
        if (compiled[i][j]) mir.setBlock(i, j, std::move(*compiled[i][j]));

installMixedFormIR(system, "op", test_fields, trial_fields, mir);
```

### Direct kernel registration

For handwritten `AssemblyKernel` implementations:

```cpp
system.addCellKernel("op", field, my_custom_kernel);
```

## 6. How "Forms Vocabulary" Maps to AssemblyContext Data

- `TrialFunction` / `TestFunction` → basis values at quadrature points
- `grad(·)` → physical gradients
- `dt(·, k)` → k-th time derivative (symbolic; needs transient context)
- `x()` → physical coordinate
- `n` → face normal
- `h()` → cell diameter
- `.dx()` → cell loop
- `.ds(marker)` → boundary-face loop
- `.dS()` → interior-face loop (DG 4-block)
- `.dI(marker)` → interface-face loop

## 6.1 Tracing The Active Kernel Path

Use `SVMP_FE_KERNEL_TRACE` to inspect mixed-kernel selection and execution:

```bash
SVMP_FE_KERNEL_TRACE=selection
SVMP_FE_KERNEL_TRACE=specialization
SVMP_FE_KERNEL_TRACE=assembly,capabilities
SVMP_FE_KERNEL_TRACE=all
```

Legacy trace env vars are still accepted:

- `SVMP_OOP_SOLVER_TRACE`
- `SVMP_JIT_TRACE_SPECIALIZATION`

## 7. Migrating from the Old Pattern

If your formulation module uses the previous pattern:

```cpp
// Old pattern:
auto u = FormExpr::stateField(u_id, *space, "u");        // ← verbose
auto v = FormExpr::testFunction(*space, "v");             // ← no field binding
...
auto strong = bc_manager.getStrongConstraints(u_id);      // ← manual 3-step
bc_manager.apply(system, residual, u, v, u_id);
installStrongDirichlet(system, strong);
```

Migrate to:

```cpp
// New pattern:
auto u = StateField(u_id, *space, "u");                   // ← clean helper
auto v = TestField(u_id, *space, "v");                    // ← field-bound
...
bc_manager.applyAll(system, residual, u, v, u_id);        // ← one call
```

Key changes:
- `FormExpr::stateField(...)` → `StateField(...)` (Vocabulary.h helper)
- `FormExpr::testFunction(...)` → `TestField(field_id, ...)` (field-bound, required for same-space multi-field)
- 3-step BC pattern → `applyAll()` (validate + apply + installStrongDirichlet in one call)
- `#include "Forms/Forms.h"` and the separate service headers → `#include "FE/Forms/Authoring.h"` (the skeleton of section 2)

The old APIs continue to work — this is a style migration, not a breaking change.

## 8. Adding an Equation End to End

A new equation touches these places, in this order. Each step names the file
where the existing equations (Poisson, Ustruct, mesh motion, Navier-Stokes) do
it.

1. **Deck keys.** The XML parser (`Code/Source/solver/Parameters.cpp`) accepts
   `<Add_equation type="...">` only for a type listed in `consts.cpp`
   (`equation_name_to_type`). It accepts a child element only if it is a
   legacy equation or domain parameter or is on the new-solver allow lists
   `is_oop_equation_extension_parameter` and
   `is_oop_boundary_extension_parameter`; anything else fails as an unknown XML
   element. A removed key is deleted, not kept with a retirement message
   (tracker decision D60).
2. **Translation.** `Application/Translators/EquationTranslator.cpp` copies the
   parsed deck into a generic `Physics::EquationModuleInput` (equation
   parameters, domains, boundary conditions as
   `BoundaryConditionInput {name, boundary_marker, params}`, output requests)
   and asks `Physics::EquationModuleRegistry` for the module of the type. No
   equation-specific code goes here.
3. **Options.** `Physics/Formulations/<Name>/<Name>Register.cpp` reads the
   input into the module's options struct. Declare the keys as an
   `FE/Core/OptionSchema.h` schema (typed keys, spellings, defaults, rules and
   messages; `Physics/Options/NavierStokesOptionSchema.cpp` is the example), and
   use `Physics/Options/InputReaders.h` for parameter-map access and parsing,
   rather than parsing by hand.
4. **Registration.** In the same file, a factory
   `create_<name>_from_input(input, system)` builds the spaces and the module,
   calls `module->registerOn(system)` and returns the module;
   `SVMP_REGISTER_EQUATION("<type>", &factory)` registers it, and a
   `forceLink_<Name>Register()` called from
   `Physics/Core/EquationModuleRegistry.cpp` keeps the object file linked.
   `Physics/CMakeLists.txt` globs `Physics/Formulations/*`, so no build file
   changes.
5. **The module.** `<Name>Module::registerOn` is the skeleton of section 2: the
   mathematics and its data, with `#include "FE/Forms/Authoring.h"`. The
   translation of boundary-condition options into condition objects goes in
   `<Name>BCFactories.h`, the derived outputs in `<Name>PostProcessing.h`.
6. **Tests.** A unit test of the forms in `Physics/Tests/Unit` (an assembled
   residual and tangent, the tangent against central finite differences, or a
   manufactured solution and its convergence rate), and a deck under
   `tests/cases` with a reference result for the whole path.
7. **Output.** Nothing to write: the application writes every unknown in DOF
   order and every result declared with `addDerivedResult`; the functionals
   declared with `F.quantity` are evaluated by `FunctionalFormEvaluator.h`.

## References

- Alnæs et al. — "Unified form language." *ACM Trans. Math. Softw.* (2014).
- Logg, Mardal, Wells (eds.) — *Automated Solution of Differential Equations by the FEM* (2012).
- Rathgeber et al. — "Firedrake." *ACM Trans. Math. Softw.* (2016).
