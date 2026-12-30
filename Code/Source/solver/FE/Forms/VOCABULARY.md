# FE/Forms Vocabulary

This is the canonical vocabulary document for `FE/Forms`.

The goal of this file is to keep the public form-authoring surface, expert
hooks, and planned vocabulary in one current place. It is scoped to the FE form
language and the adjacent FE services a formulation calls (`FE/Systems`,
`FE/Constraints`, `FE/LevelSet`, `FE/Interfaces`, `FE/PostProcessing`,
`FE/Auxiliary`); mesh ownership, DOF management, solver configuration, and
time-integration orchestration remain in their owning modules.

Every entry below was checked against the headers and unit tests on
2026-10-23. Line-level details live in the headers; this file says what exists,
what it is for, and who should call it.

## Status Legend

| Status | Meaning |
|--------|---------|
| `implemented/public` | Intended for formulation authors and covered by current headers/tests |
| `implemented/expert` | Supported but meant for specialized, manual, or lower-level workflows |
| `implemented/internal` | Setup, JIT, lowering, or byte/slot based hooks; not an ergonomic public DSL |
| `planned` | Not implemented yet; tracked by a named step of milestone MR in `Documentation/free_surface_program_tracker.md` §5, or left for later by a phase (LM1-LM4) of decision D54 there |
| `out-of-scope-for-now` | Not implemented and not scheduled; deferred until there is a concrete product/module need |

## Design Principles

Forms vocabulary should expose mathematical primitives, not physics recipes or
opaque numerical policies. A formulation file should make the weak form,
interface terms, and local closure choices visible to a reviewer.

Practical rules:

- Keep Forms physics-agnostic: prefer `grad`, `jump`, `normalTrace`,
  `tangentialProjection`, side restrictions, and local pointwise model hooks over
  names tied to one PDE family.
- Prefer explicit expression of flux models in Forms terms. For conservation
  laws, authors should write the central, upwind, penalty, or dissipative flux
  expression directly from `minus`, `plus`, `normal`, `jump`, `avg`, and local
  helper expressions.
- Do not add a generic core `numericalFlux(...)` abstraction just to hide the
  boilerplate. That name is too broad to communicate side conventions,
  orientation, conservation, wave-speed choice, or boundary-state handling.
- Add reusable Forms helpers only when they clarify mathematical structure or
  prevent orientation/trace mistakes. Trace/orientation primitives belong in
  Forms; Roe, HLLC, farfield, wall, or other physics-specific policies belong
  in physics modules built on top of Forms.
- Concise aliases are welcome only when they remain unambiguous and preserve a
  clear canonical spelling.
- The expression tree is the identity of a term. Kernel grouping, JIT cache
  keys, the system manifest, and the floating-point evaluation order all follow
  the tree, so algebraically equal spellings are not interchangeable
  (`test_IntegrationDomainLowering.cpp` checks that `a * p` and `p * a`, or
  `inner(tangentialProjector(n, d), grad(v))` and `surfaceDivergence(v, n)`,
  hash differently). A helper that only renames must return the identical tree;
  typed measures and the `Vocabulary.h` helpers are tested for that.
- `Physics/Formulations` holds the forms-based governing equations; the
  supporting machinery (records, ledgers, certificates, logs, collectives) is
  posed as generic FE services that take forms and data (tracker decisions
  D42, D49, D50).

## Header Map

Form language (`FE/Forms`):

| Header | Role |
|--------|------|
| `Forms/FormExpr.h` | Core symbolic AST, low-level constructors, operators, and measures |
| `Forms/Vocabulary.h` | High-level UFL-style helpers for normal formulation authoring |
| `Forms/DynamicSubscale.h` | The forms of a dynamic (cell-local, time-dependent) subscale closure (`dynamicSubscaleForms`) |
| `Forms/IntegrationDomain.h` | Typed integration domains (`VolumeDomain`, `InterfaceDomain`, `ContactLineDomain`, `BoundaryDomain`, `FacetDomain`) |
| `Forms/BoundaryConditions.h` | Value conversion (`bc::toScalarExpr`, `bc::toVectorExpr`), strong Dirichlet declarations, and weak trace helper functions |
| `Forms/BoundaryCondition.h` | `bc::BoundaryCondition` interface consumed by `BoundaryConditionManager` |
| `Forms/StandardBCs.h` | Standard BC wrapper types and `make*BC` factories |
| `Forms/NitscheBC.h` | Boundary/interface Nitsche BC wrappers |
| `Forms/ConstraintBCs.h` | Periodic and multi-point constraint BC wrappers |
| `Forms/InterfaceConditions.h` | Interface helper terms over `.dI(marker)` |
| `Forms/ConstitutiveModel.h` | Constitutive callback and material-state interface |
| `Forms/BoundaryFunctional.h` | Boundary/domain functional definition and compilation |
| `Forms/FiniteDeformationForms.h` | Finite-deformation kinematic vocabulary (`forms::finite_deformation`) |
| `Forms/MovingFrameForms.h` | Moving-frame helper terminals |
| `Forms/CutCellForms.h` | Cut-cell metadata terminals and cut-adjacent facet helpers |
| `Forms/SymbolicDifferentiation.h` | Expert symbolic differentiation helpers |
| `Forms/PointEvaluator.h`, `Forms/AffineAnalysis.h` | Expert point evaluation and affine residual splitting |
| `Forms/FormCompiler.h`, `Forms/FormKernels.h`, `Forms/FormIR.h`, `Forms/MixedFormIR.h` | Expert compilation, kernel, and IR layers |
| `Forms/BlockForm.h`, `Forms/Complex.h` | Manual block and real-lifted complex workflows |
| `Forms/Index.h`, `Forms/Einsum.h`, `Forms/Tensor/*` | Indexed/tensor-calculus infrastructure |
| `Forms/Authoring.h` | The one include of a formulation module: the form language and the FE services of the canonical workflow |
| `Forms/Forms.h` | Umbrella include of the core form language; a formulation module includes `Forms/Authoring.h` instead |

Adjacent FE services a formulation calls:

| Header | Role |
|--------|------|
| `Systems/FormsInstaller.h` | `installFormulation`, `FormInstallOptions`, strong Dirichlet and mixed-block installation |
| `Systems/FormulationBuilder.h` | Install options of one formulation, composed in call order, plus generated-marker registration |
| `Systems/FieldBinding.h` | Register-or-reuse of a module's fields with compatibility checks |
| `Systems/BoundaryConditionManager.h` | Validate, apply, and install a field's boundary conditions |
| `Systems/DiagnosticRegistry.h` | Opt-in diagnostic operators of a formulation, by set |
| `Systems/FunctionalForms.h`, `Systems/FunctionalFormEvaluator.h` | A formulation's functionals as measured 0-forms, and their rank-independent values |
| `Systems/ALEBinding.h`, `Systems/MeshDisplacementBinding.h` | Mesh-velocity/mesh-displacement field binding for moving-domain forms |
| `Systems/FESystem.h` | Fields, operators, constraints, auxiliary inputs, derived results, functional kernels, and the attachment store |
| `Systems/SystemCollectives.h`, `Systems/ExactAccumulator.h` | Collective reductions, including the exact rank-independent sum |
| `Constraints/ConstraintPlan.h` | Phase-ordered registration of a formulation's system constraints |
| `Constraints/InterfaceMeasureGaugeAnchor.h` | Gauge anchoring by a natural condition on a generated interface |
| `Constraints/ContactPointVelocityConstraint.h` | Strong contact-point velocity law (2D, planar walls) |
| `LevelSet/LevelSetGeometry.h` | Level-set geometry handles that return typed integration domains |
| `Interfaces/ContactLineGeometryCertificate.h` | Planar-wall and contact-rule certificates of a contact line |
| `PostProcessing/DerivedResultBuilder.h` | Derived output fields defined by a `FormExpr` |
| `Auxiliary/AuxiliaryModelDSL.h`, `Auxiliary/AuxiliaryBindings.h` | 0D auxiliary models coupled to forms |

## Canonical Workflow

Every formulation module follows one skeleton: bind its fields with
`FieldBinding`, write the residual, add its boundary conditions, register its
constraints through a `ConstraintPlan`, declare its functionals and outputs,
and install through `FormulationBuilder`. One include, `FE/Forms/Authoring.h`,
declares all of it; `FE/Tests/Unit/Forms/test_Authoring.cpp` compiles this
skeleton with that include alone:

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

`Forms/SYSTEMS_INTEGRATION.md` explains each step (section 2) and the path from
a deck key to a running equation (section 8). A module with several unknowns
binds each, sums their rows and installs them together with `F.residual(R)`,
which reads the fields from the residual, or `F.install({u_id, p_id}, R)` where
the order of the kernel groups matters;
`IncompressibleNavierStokesVMSModule::registerOn` is the multi-field example.

Use unbound `TrialFunction`/`TestFunction` for explicit operator authoring
(`installMixedBilinear`, `installMixedLinear`) and `StateField`/`TestField` for
residual formulations (`installFormulation`). The residual form is
differentiated automatically (forward-mode dual numbers by default, or the
symbolic tangent when `use_symbolic_tangent` is set).

## Module Boundaries

`FE/Forms` owns symbolic expression construction, form IR, symbolic
differentiation, form compilation, AD/JIT evaluation support, and small
formulation vocabulary helpers.

`FE/Systems`, `FE/Assembly`, `FE/Spaces`, `FE/Mesh`, and time-stepping code own
field registration, DOF layout, boundary-condition installation, assembly
loops, quadrature/basis data, mesh topology, and time-state storage. Forms may
expose symbolic terminals for that data, but those modules provide the data.

`FE/Constraints` owns constraint objects and their registration order
(`ConstraintPlan`). `FE/LevelSet` owns level-set geometry, the generated cut
context, and its markers; `FE/Interfaces` owns generated interface domains and
their certificates. A formulation reaches the generated markers only through
`level_set::LevelSetGeometry` handles, which return typed integration domains.

## Implemented Vocabulary

### Fields and Symbols

Status: `implemented/public`, unless noted.

| Vocabulary | Header | Notes |
|------------|--------|-------|
| `StateField(field_id, V, name)` | `Vocabulary.h` | Canonical residual unknown bound to a registered `FieldId` |
| `TestField(field_id, V, name)` | `Vocabulary.h` | Canonical residual test function bound to the same `FieldId` |
| `StateFields(ids, spaces, names)`, `TestFields(ids, spaces, names)` | `Vocabulary.h` | Multi-field residual helpers; sizes must agree |
| `TrialFunction(V, name)`, `TestFunction(V, name)` | `Vocabulary.h` | Operator authoring without `FieldId` binding |
| `TrialFunctions(W, names)`, `TestFunctions(W, names)` | `Vocabulary.h` | One unbound symbol per `MixedSpace` component |
| `FormExpr::trialFunction`, `testFunction`, `discreteField`, `stateField` | `FormExpr.h` | Lower-level factories, including `FieldId` and `SpaceSignature` overloads |
| `FormExpr::coefficient(name, f)` | `FormExpr.h` | Scalar, time-scalar, vector, matrix, rank-3, and rank-4 callbacks; interpreted call boundary, not JIT-inlined |
| `FormExpr::constant(value)` | `FormExpr.h` | Literal scalar expression |
| `FormExpr::parameter(name)` | `FormExpr.h` | Named runtime parameter, resolved to a slot at setup |
| `FormExpr::parameterRef(slot)` | `FormExpr.h` | `implemented/internal`; post-resolution slot reference |
| `FormExpr::typedZero()` | `FormExpr.h` | `implemented/internal`; shape-preserving zero for lowering/simplification |
| `systems::FieldBinding::unknown(spec, role)`, `prescribed(spec, auto_register, role)` | `Systems/FieldBinding.h` | Register a field or reuse a compatible registered one (source kind; scope: volume, interface with its marker, or global, as the registry sets it from the space; components; space); incompatible reuse throws with `"<owner> <role>: "`, naming the first of these that differs (a volume field asked for as a global one: "is a volume field, expected a global field") |
| `systems::FieldBinding::lagged(U, Refresh::GeneratedState[, name])`, `previous(U, k = 1[, name])` | `Systems/FieldBinding.h` | An unknown held at an earlier value: its prescribed shadow field (`<field>_lagged`, `<field>_previous<k>`, or `name`) on the unknown's space, registered or reused, returned as its DiscreteField of the same name, which is data in the Jacobian (`u - lagged(U)` has the residual of `u - u_ref` and the Jacobian of `u`). `lagged` holds u at the last refresh of the generated state, `previous` u at step n - k on every scheme (the accepted history read at the attempt entry, `GeneratedStateSync::attempt_entry`, and kept through the attempt, also where first-order generalized-alpha or a second-order scheme holds a rate in a history slot during the stage solve; D66 item 2). `lagged(U, refresh, name, schedule_requirement)` records the owner's requirement on the schedule that refreshes the copy (`ShadowField::schedule_requirement`: the outer fixed point refreshes it and its source advects every level set a functional declaration pairs with it; the requirement starts each refusal). `shadowFields(system)` lists them; `timestepping::makeShadowFieldParticipant(system)` is the Reference participant of a `GeneratedStateRegistry` that refreshes them by a rank-local DOF copy. A global unknown (`FieldBinding::global`) has them too: the shadow is a global field of prescribed data, which every rank holds, read as data in `.dGlobal()` and `.dx()` terms (design 10, M3). The Navier-Stokes semi-implicit reference is a `lagged` copy |
| `systems::FieldBinding::unknown(name, space[, role])` | `Systems/FieldBinding.h` | The unknown `name` on `space` as `BoundUnknown{id, state, test}`: `unknownSymbols` with the components of the space (`value_dimension()`), the state symbol `name` and the test symbol `v_<name>` |
| `systems::FieldBinding::global(name, role)` | `Systems/FieldBinding.h` | A global multiplier: an unknown on a new `GlobalSpace` with the automatic quadrature, or the registered global field of that name; its space is `fieldRecord(id).space` |
| `systems::FieldBinding::check`, `requireDistinctNames`, `systems::spacesCompatible` | `Systems/FieldBinding.h` | Read-only checks before system mutation |
| `FESystem::addField(FieldSpec)`, `addInterfaceField(name, space, marker)` | `Systems/FESystem.h` | Volume fields and codimension-one interface fields |
| `spaces::GlobalSpace(n = 1, quadrature_order = 0)` | `Spaces/GlobalSpace.h` | One value for the whole domain: basis 1 and gradient 0 on every cell, so `lam * v` and `mu * u` integrate with the usual measures. One scalar per field (declare one global field per scalar). Its rows use the quadrature of the highest-order volume field, bound at setup, unless an order is given |
| `FieldSpec{.space = GlobalSpace, .scope = FieldScope::Global}`, `FESystem::hasGlobalFields()` | `Systems/FieldRegistry.h`, `Systems/FESystem.h` | A global field (an unknown; the scope follows a `GlobalSpace`). Every cell maps to its DOF, which follows the field DOFs in the monolithic numbering; the lowest rank owns it and the other ranks hold it as a ghost. It has no mesh entity, so the entity map and the VTK output leave it out. It is never a gauge candidate. Setup refuses a constraint on its DOF, and a global row (without `.dGlobal()` terms in global fields) whose every coupled DOF is constrained (the multiplier and an essential condition on the same DOFs). Refused with colored or work-stream assembly, with `GhostPolicy::OwnedRowsOnly` at several ranks, and with FSILS |
| `FESystem::traceMultiplierFields()`, `FESystem::unstabilizedTraceMultiplierFields()` | `Systems/FESystem.h` | The fields a `SupportRestrictionConstraint` restricts (trace multipliers, D54 T1), and those whose rows hold no term in themselves (a zero diagonal on the active rows): the Application refuses those under an FSILS solve other than its direct solve (scaling, ILU and the Krylov solvers need the diagonal) |

Known defect (lane P5, out/p2/basischeck.log): the order-0 first-kind Nedelec
basis on `Triangle3` puts the unit tangential moment of DOF i on reference
edge (i+1) mod 3 while `dof_associations()` reports edge i, so the global
order-0 `HCurlSpace` on triangles does not reproduce the rotation field and
does not converge. Order 1 is consistent.

`TestFunction(FieldId, ...)` was removed; `TestField` is the only field-bound
test symbol. Supported FE space concepts live in `FE/Spaces` and are consumable
by Forms: `FunctionSpace`, `H1Space`, `L2Space`, `HDivSpace` (Raviart-Thomas,
BDM), `HCurlSpace` (Nedelec), `MixedSpace`, `ProductSpace`, `TraceSpace`,
`MortarSpace`, `C1Space`, `CompositeSpace`, `EnrichedSpace`, `AdaptiveSpace`,
`GenericBasisSpace`, `GlobalSpace`, and `SpaceFactory`.

A cell-local (discontinuous) vector field, `Space(SpaceType::L2, element, order,
dim)` (a `ProductSpace` of `L2Space`), is an ordinary FESystem field: its DOFs
belong to one cell each (numbered per cell, component-blocked; in parallel the
numbering is derived from the cells' global ids, and is independent of the rank
count only under the `GlobalIds` and `DenseGlobalIds` numbering modes), and
without face terms its operator rows couple only within the cell. A field set
that holds a cell-local field next to a field that is not cell-local
(`FESystem::mixesCellLocalFields()`) shares no node block: its backend layout
takes one row per DOF (`DofPermutation::dof_per_node == 1`, the DOFs of a cell
owned by the cell's owner), so such a system assembles and solves on any number
of ranks with FSILS (`test_CellLocalFieldDistributedLayoutMPI.cpp`: the layout,
a per-cell ODE and a saddle point with a dynamic subscale closure on 1, 2 and 4
ranks against the serial run, keyed by vertex and cell global ids). Only FSILS
reads the layout; with one row per DOF its BlockSchur solve and its AMG right
preconditioner do not apply, so such a system needs a Krylov method or the
gathered direct solve on FSILS (FE README, FSILS). It takes `dt()` like any field: BDF1, BDF2 with its
Crank-Nicolson start, first-order generalized alpha (the start-up rate solve,
the carried rate and the stage-to-endpoint map) and VSVO-BDF advance it as the
schemes' discrete equations prescribe, and a rejected attempt restores its
values and rates (`test_CellLocalFieldTimeIntegration.cpp`, a per-cell ODE on
Tri3, Quad4, Tet4 and Hex8 against closed-form recurrences). Its state lives in
the `TimeHistory` vectors with every other field; FE has no file checkpoint or
repartition transfer of field DOFs yet.

A cell-local field z that copies the space of another differential field u
(the covering field: on every cell its space contains that of u, the covered
field) with rate rows on the sum, `(dt(u + z), v)` and `(dt(u + z), w)` each
its own integral (or the same rates written per field), leaves every (v, -E v) in the
kernel of the combined mass (E: the coefficients of u in the copy); the rate
rows then hold an algebraic split equation, the rows tested with (v, -E v).
`timestepping::declareOverlappingFields(system, op, u, z, options)`
(`TimeStepping/OverlappingFieldInitialization.h`; before setup, after the
residual of `op` is installed) declares the pair (`findOverlappingFields`)
and derives two operators from each installed residual by substitution:
`<op>.overlap_split`, R_u + R_z with the test function of z replaced by minus
that of u (the split rows), and `<op>.overlap_rows`, R_z with the
differential fields frozen outside `dt()` (its Jacobian is the multiplier
coupling) plus the rows of every other field. Before the first step, for every
scheme, `timestepping::initializeOverlappingFields(system, factory, linear,
history, {time})` projects the given sum onto the constraint set with u held
(M_z (y - y~) + K_za phi = 0, C(y) = 0; one step for a constraint linear in
the state), solves the split rows with the sum held, takes the total rate and
the multiplier from the rate rows of z and the differentiated constraint,
splits the total rate between u and z by the split rows differentiated on the
solved branch (individually compatible rates: the stage residuals see only the
total, but the generalized-alpha predictor, the candidate-stage observers and
`uDot` read each field's rate), and writes the state into `history.u()` and
every history slot and the rates into `uDot` only when they meet every row of
the installed operator (`OverlapInitializationReport`: the structure checks,
among them the derived rows against the installed ones at the given state, and
the defects of the given and the returned data; their round-off floors come from
the gains of the installed operators on a probe keyed by each DOF's field,
holding entity and position, the same for every numbering and rank count). Installs on the operator after
the declaration are detected and refused at initialization. The first-order
generalized-alpha start-up rate solve of the time loop refuses, before the step
loop, a pair declared on its residual operator whose rate is not initialized.
Scope: one pair; no other differential field; constraint rows without
multiplier terms; constraint and split rows without explicit time dependence;
no natural (open) boundary of u, whose traces would make the constraint and
split rows see the split (strong values and periodic boundaries are
supported); time-independent strong values (the derivation's boundary rates
are open); field-bound test functions; no face terms in the rows of the copy;
no bordered global fields
(`test_OverlappingFieldInitialization.cpp`: Tri3, Quad4, Tet4 and Hex8
against a dense total-variable reference, a nonlinear model against a
finite-difference reference, the start-up multiplier across steps).

### Geometry and Time

Status: `implemented/public`, unless noted.

| Vocabulary | Notes |
|------------|-------|
| `x()` | Active physical coordinate; preserves legacy active-coordinate behavior |
| `referenceCellCoordinate()` | Reference-cell quadrature coordinate, not a physical material coordinate |
| `currentCoordinate()` | Current physical coordinate |
| `previousCoordinate()` | Previous physical coordinate when bound |
| `referencePosition()` | Position in the reference configuration (x = X + d on a moving domain) |
| `meshDisplacement()` | Mesh displacement at quadrature points |
| `meshVelocity()` | Mesh velocity at quadrature points; `grad` and `div` of it read the assembled mesh-velocity Jacobian (interpreted and JIT kernels) |
| `meshAcceleration()` | Mesh acceleration when bound |
| `previousMeshVelocity()`, `predictedMeshVelocity()` | Time-level mesh velocity terminals |
| `t()`, `deltat()`, `deltat_eff()` | Time, time step, and effective time step (`FormExpr::effectiveTimeStep()`, the step implied by the `dt(.)` stencil: 1/\|a0\|, or `deltat()` without a stencil, in kernels, the JIT, derived results and point evaluation alike; 0.5333 `deltat()` under first-order generalized-alpha with rho_inf = 0.5) |
| `systems::timeFunction(system, name, f)` | `Systems/TimeSeries.h`; declares the parameter `name` with value f(t) and returns `FormExpr::parameter(name)`. In a weak form it is a slot of the parameter registry filled with f(state time), JIT-strict and cacheable, and agrees with a callback returning f(t) g(x) to round-off; in a strong value it is f at the constraint update time, and `Q * g` gives that callback's inhomogeneities bit for bit. The strong unsteady inflows of the Navier-Stokes module use it (`set_strong_unsteady_inflow` in `Physics/Options/BoundaryDataReaders.h`); weak inflows keep their callbacks |
| `systems::TimeSeries`, `readTimeSeries(path, end, components)` | `Systems/TimeSeries.h`; a tabulated function of time, linear between points, clamped or periodic outside them, interpolated as the solver's temporal-values files are (bit for bit); callable, so it is the f of `timeFunction` |
| `J()`, `Jinv()`, `detJ()` | Active geometry Jacobian, inverse, and determinant, shaped dim x dim |
| `currentJacobian()`, `referenceJacobian()` | Frame-explicit geometry Jacobians |
| `currentJacobianDeterminant()`, `referenceJacobianDeterminant()` | Signed determinants of the frame-explicit geometry Jacobians |
| `FormExpr::identity()`, `FormExpr::identity(dim)` | Identity tensors |
| `FormExpr::normal()`, `currentNormal()`, `referenceNormal()` | Active and frame-explicit normals |
| `FormExpr::boundaryNormal()` | Outward normal of the physical boundary under a generated rule (a contact line `dL`, a wetted boundary `ds(generatedActiveSubset(...))`), read from the rule; on a curved wall it follows the wall facet, on a flat wall it equals the configured wall normal; evaluation on any other rule fails; interpreted only (no JIT) |
| `currentMeasure()`, `referenceMeasure()`, `surfaceJacobian()` | Frame-explicit integration measures |
| `currentSurfaceVector()`, `referenceSurfaceVector()` | Measure-scaled normal vectors |
| `currentMeanCurvature()` | `implemented/expert`; assembly-provided mean curvature of a fitted boundary; no formulation uses it since the curvature-traction routes were retired |
| `pullback(expr, from, to)` | Metadata-only frame marker; runtime evaluation fails for non-identity transforms |
| `pushforward(expr, from, to)` | Metadata-only frame marker; runtime evaluation fails for non-identity transforms |
| `nanson(expr)`, `nanson()` | Explicit Nanson surface-vector transform using `cofactor(currentJacobian() * inv(referenceJacobian()))` |
| `h()`, `vol()`, `area()`, `domainId()` | Cell diameter, cell volume, facet area, cell-domain marker |
| `hNormal()` | Facet-normal cell size `2 * vol() / area()` |
| `FormExpr::geometryTrialVectorVariation()`, `meshVelocityVariation()`, `currentMeasureVariation()`, `currentNormalVariation()`, `surfaceJacobianVariation()`, `geometryTrialJacobianVariation()` | `implemented/internal`; produced by symbolic geometry differentiation |
| `FormExpr::cellDiameterVariation()`, `cellVolumeVariation()`, `facetAreaVariation()` | `implemented/internal`; produced by the complete shape derivative: the derivatives of `h()`, `vol()`, `area()` in the mesh-displacement trial function; interpreted only (a kernel with one of them is interpreted with the JIT on) |

The moving-domain terminals are physics-neutral. They expose assembly-provided
mesh/domain motion and frame-explicit geometry; they do not encode a specific
ALE, FSI, solid-mechanics, contact, or free-surface model.
For ALE forms, spell out transport and moving-volume terms directly, such as
`u - meshVelocity()` and `rho * div(meshVelocity()) * inner(u, v)`, so the
mathematics remains visible in formulation modules. `dt(u)` is the time
derivative at a fixed mesh node, `du/dt|_X`. Monolithic derivatives with
respect to a mesh-displacement unknown are an install option
(`GeometrySensitivityMode::MeshMotionUnknowns`, set by `ALEBinding`), not a
different vocabulary, and they are partial. Only the frame-explicit terminals
(`currentCoordinate()`, `meshDisplacement()`, `meshVelocity()`,
`currentJacobian()`, `currentNormal()`, `currentMeasure()`,
`surfaceJacobian()`) are differentiated, and only an integrand that contains
one of them gets mesh columns. `x()`, `J()`, `Jinv()`, `detJ()`, `h()`,
`vol()`, `area()`, `hNormal()`, `FormExpr::normal()` and the change of `grad`
and `div` of every field with the mesh are geometry constants. An integrand
with a frame-explicit terminal also gets the variation of the cell measure;
one without gets none.
The `MovingDomainShapeDerivativeTest` in
`Tests/Unit/Systems/test_JacobianVerification.cpp` records the missing part of
each operator, and `test_FittedFreeSurfaceALE.cpp` that of the production
coupled-ALE Jacobian.

Complete shape derivatives (`implemented/public`, opt-in, C++ only; D61 item 4,
D65): `MovingDomainOptions::shape_derivative = forms::ShapeDerivative::Complete`
(or `ALEBindingOptions::shape_derivative`, the Navier-Stokes option
`moving_mesh_shape_derivative`) makes every install on the moving domain,
the geometry-constant ones included, differentiate every geometric quantity
of x = X + d (`SymbolicDifferentiation.cpp`; dd the mesh-displacement trial
function, G = grad(dd)):

| Quantity | Variation |
|----------|-----------|
| fields (fixed nodal values), earlier time levels | 0 |
| `x()`, `currentCoordinate()`, `meshDisplacement()` | dd |
| `meshVelocity()` | `meshVelocityVariation()` (a0 dd) |
| `grad(f)` | grad(df) - grad(f) G (vector f; G^T grad(f) for scalar f) |
| `div(f)`, `div(T)` | div(df) - tr(grad(f) G); div(dT) - sum_j grad(T e_j) (G e_j) |
| `hessian(f)`, `curl(f)` | grad(grad(df) - G^T grad(f)) - H G (field Hessians carry the mapping curvature, so a derivative of G is the Hessian of dd); curl through grad |
| `J()`, `Jinv()`, `detJ()` and the current-frame Jacobians | G J; -Jinv G; detJ div(dd) |
| `normal()`, `currentNormal()` | -(I - n n) G^T n |
| cell measure; facet measure, `currentMeasure()` | div(dd); div(dd) - n.(G n) (minus side on interior facets and fitted interfaces) |
| `h()`, `vol()`, `area()` | `cellDiameterVariation()` (the realizing node pair), `cellVolumeVariation()`, `facetAreaVariation()`; the mesh displacement must be the geometry's Lagrange space |
| coefficient callbacks | grad(f) . dd |

Every row with a spatial integral gets a mesh block; the tangent is symbolic
(the AD reference path is refused).  With the JIT on, the mesh blocks are
compiled like the other blocks (fused with the cell blocks of the install,
or each on its own where the fused kernel does not take a term); a mesh
block the JIT does not lower (the variations of `h()`, `vol()`, `area()`,
nested spatial derivatives of composite arguments such as
`div(sym(grad(u)))`) is interpreted, and either way equals the
interpreter's to round-off.  Refused by name: moving cut topology (cut
volumes, cut-restricted cells, generated boundary and interface rules,
cut-adjacent facets), a mesh displacement richer than the geometry (the
coordinate update moves the geometry nodes only), mesh acceleration and
predicted mesh velocity,
curvature, functionals of other integrals (boundary integrals, auxiliary
inputs and outputs), and spatial derivatives of cellwise-constant geometry.
`Tests/Unit/Systems/test_ShapeDerivatives.cpp` compares J dd with residual
differences under the coordinate update on representative cells in CTest,
and the JIT's J dd and residual with the interpreter's; its
suite `CompleteShapeDerivativeSweep`, left out of CTest, covers Tri3, Quad4,
Tet4, Hex8, Wedge6 and Pyr5 cells, straight and curved P2, with P1 and P2
fields: `test_fe_systems --gtest_filter='CompleteShapeDerivativeSweep.*'`.

### Trace and Projection Helpers

Status: `implemented/public`.

| Vocabulary | Notes |
|------------|-------|
| `normalTrace(u, n)`, `normalTrace(u)` | The scalar `u.n`, `inner(u, n)`, with explicit `n` or the active facet normal |
| `normalProjection(u, n)`, `normalProjection(u)` | The vector `(u.n) n`, `normalTrace(u, n) * n` |
| `tangentialProjection(u, n)`, `tangentialProjection(u)` | The vector `u - (u.n) n`, `u - normalProjection(u, n)` |
| `tangentialProjector(n, dim)` | Projector matrix `identity(dim) - outer(n, n)`, as in the surface-stress term `gamma (I - n x n) : grad(v)` |
| `conormal(n, wall_normal[, eps])` | Unit conormal of a contact line, `safeNormalize(n - (n.n_w) n_w)` |

The default overloads use `FormExpr::normal()`. Use explicit normals for
interface-side, level-set, or frame-specific laws where the orientation should
be visible in the formulation. These are the only spellings of the three
quantities (`bc::applyScalarTrace(u, ScalarTraceOperator::NormalComponent)` is
the tree of `normalTrace(u)`); the oriented tangential trace `n x E` of an
`H(curl)` field is `cross(n, E)`, and `dot(a, b)` is `inner(a, b)` (the same
tree), the full real inner product, which the reference writes `inner`.

### Measures

Status: `implemented/public`, unless noted.

Untyped measures (`FormExpr.h`):

| Vocabulary | Integral domain |
|------------|-----------------|
| `.dx()` | Cell/domain integral |
| `.ds(marker)` | Boundary integral; `marker = -1` means all boundary faces |
| `.dS()`, `.dS(marker)` | Interior facet integral; with a marker, over a marker-backed facet set |
| `.dS(marker, side)` | Interior facets of a set adjacent to one side of a cut |
| `.dI(marker)` | Registered or generated interface integral; `marker = -1` means all interfaces |
| `.dI(marker).withTwoSidedTerms()` | The interface integral with every term of its integrand two-sided on a generated rule, whatever operators it holds: the measure of a derivative of a two-sided term (D70) |
| `.dCutVolume(interface_marker, side)` | Generated cut-volume integral over the selected interface side |
| `.dExteriorBoundary(measure)` | Explicit `ExteriorBoundaryMeasure`: `fullPhysical(m)` or `generatedActiveSubset(m, g)` |
| `dInterfaceBoundary(expr, marker)` | Generated interface-boundary intersection; shares `.dI(marker)` dispatch, but the generated rule carries geometric dimension d-2 (a point in 2D, a line in 3D) and the codimension-two Jacobian |
| `.dGlobal()` | Unit point mass: a term of a global test function's row with no spatial integral, such as `-(mu * c).dGlobal()`, added once. Its integrand holds only global symbols (the unknowns, and their `previous`/`lagged` values as data without a column) and the unknowns' time derivatives `dt(X, k)`, constants, parameters, time and the time step, and scalar algebra; anything else is refused at install. A `dt(X, k)` of a global field takes the integrator's stencil from the state and its history (under the bordered lowering, from the system's history of the bordered DOFs), adds its leading coefficient to X's column, and marks X time dependent; each term of the point sum then takes the integrator's term weight for its derivative order |

Typed domains (`IntegrationDomain.h`) are sugar over the untyped measures: each
lowers to the tree of the untyped call (tested in
`test_IntegrationDomainLowering.cpp`).

| Vocabulary | Lowers to |
|------------|-----------|
| `.dx(VolumeDomain::full())`, `integrate(expr, VolumeDomain::full())` | `.dx()` |
| `.dx(VolumeDomain::cut(m, side))` | `.dCutVolume(m, side)` |
| `.dx(VolumeDomain::cells(k))` | `(eq(domainId(), k) * expr).dx()`: the cells of domain id (mesh region label) `k`; other cells integrate zero. A multiplicative mask, not a selection of cells: `expr` is evaluated at every quadrature point of every cell and multiplied by 0 off domain `k`, so a coefficient that throws there throws, and one that is infinite or NaN there gives NaN (`0 * Inf`) in those rows (`test_IntegrationDomainLowering.cpp`). Write `expr` finite on every cell |
| `I.trace(expr, VolumeDomain::cells(k))` with `I = systems::interfaceBetween(system, a, b, marker)` | `expr.minus()` or `expr.plus()`, the side of subdomain `k` on the fitted interface `marker` (`InterfaceBetween`; the interface mesh's orientation must put one subdomain on the minus side of every face, on every rank); see Interface Orientation |
| `.dI(InterfaceDomain(m))` | `.dI(m)` |
| `.dL(ContactLineDomain(m, wall))`, `dInterfaceBoundary(expr, ContactLineDomain)` | `.dI(m)` with the codimension-two generated rule |
| `.ds(BoundaryDomain::fullPhysical(b))` | `.dExteriorBoundary(fullPhysical(b))`; not the same tree as `.ds(b)` |
| `.ds(BoundaryDomain::generatedActiveSubset(b, g))` | `.dExteriorBoundary(generatedActiveSubset(b, g))` |
| `.dS(FacetDomain::cutAdjacent(m[, side]))` | `.dS(m[, side])`, as `cutAdjacentFacetIntegral(expr, m[, side])` |

`VolumeDomain` and `BoundaryDomain` are aliases of `VolumeIntegrationDomain`
and `ExteriorBoundaryMeasure`.

Level-set geometry handles (`LevelSet/LevelSetGeometry.h`, namespace
`level_set`) return these domains with the stable generated markers, so a
formulation never computes a marker by hand:

| Vocabulary | Returns |
|------------|---------|
| `LevelSetGeometry::bind(system, {.level_set_field_name, .domain_id, .isovalue, .interface_marker})` | The geometry {phi = c}; throws for an unknown or non-scalar field |
| `cutGeometry(system, mesh, declaration, policy)`, `G.refresh(state)` | A `CutGeometry` (`LevelSet/LevelSetGeometryService.h`) for a program without the Application: the same handles, plus a refresh that cuts the mesh by the level set of a state (a prescribed level set: its coefficients) and installs the cut context; `CutGeometryPolicy` holds the rule orders, the geometry mode and backend, and whether both cut volumes are kept |
| `G.interface()`, `L.interface()` | `InterfaceDomain` of Gamma |
| `G.side(CutVolumeSide::Negative \| Positive)` | `CutSide` L = {phi < c} or {phi > c} |
| `L.volume()` | `VolumeDomain::cut(marker, side)` |
| `L.outwardNormal()`, `outwardInterfaceNormal(side)` | The interface rule normal, negated on the positive side, so it points out of L |
| `L.boundary(b)`, `L.boundary(w)` | `BoundaryDomain::generatedActiveSubset(b, generated marker)` |
| `L.cutFacets()` | `FacetDomain::cutAdjacent(marker, side)` |
| `G.cutFacets()` | `FacetDomain::cutAdjacent(marker)`. Measured at 9eb3d99ea on Triangle3 meshes (lane P5, out/p4/facetdiag.log): the same facet set as `G.side(Negative).cutFacets()`, i.e. the facets between two cut cells plus the facets between a cut cell and an uncut cell of the negative side; `side(Positive).cutFacets()` holds the facets between two cut cells plus those between a cut cell and an uncut cell of the positive side. No handle returns the facets between two cut cells only (the face set of a TraceFEM ghost penalty) |
| `G.contactLine(wall)`, `L.contactLine(wall)` | `ContactLineDomain` of Gamma intersected with a wall |
| `G.contactLineKey(wall)`, `L.boundaryKey(b)` | `implemented/expert`; the generated marker keys |

Binding registers nothing. A formulation that integrates over a generated
contact line registers that marker with `FormulationBuilder::registered(domain)`;
generated boundary subsets are registered by `FormulationBuilder::install` and
`installGroup` from the residual, and cut volumes by the installer. The cut context itself is generated by
`level_set::LevelSetGeometryService` from the Application's
`ActiveCutVolumeRequest`, not by the formulation. A standalone program cuts
with `cutGeometry()` instead: its request follows from what its handles hand
out before the first refresh (the side of `G.side(s)` is the active side;
both sides, or `plan.activeOn` with aggregation, keep both cut volumes).
Linear corners cut simplices and quadrilaterals only; hexahedra need the
implicit geometry and backend, which linearize a curved interface.

The compiler/IR distinguishes `Cell`, `Boundary`, `InteriorFace`,
`InterfaceFace`, and `CutVolume` terms. Contact-line terms are `InterfaceFace`
terms; their dimension is carried by the generated rule. `.dGlobal()` terms
never reach the IR: `installFormulation` lowers them with the rest of their
global row (below), and the compiler refuses them.

### Differential Operators

Status: `implemented/public`.

| Vocabulary | Notes |
|------------|-------|
| `grad(u)` | Scalar-to-vector, vector-to-matrix, and supported intrinsic vector FE gradients |
| `symgrad(u)` | Symmetric gradient of a vector field; exactly the expression tree `sym(grad(u))`. `div(c * symgrad(u))` with a spatially constant `c` is the strong symmetric-gradient divergence (from the field Hessians), compiled for a trial function, a state, a discrete field and a test function (`test_DynamicSubscaleSaddlePoint.cpp` compares the compiled and interpreted kernels) |
| `advect(a, u)` | Vector advection `(a . grad) u`, direction first: exactly `grad(u) * a`, the matrix `grad(u)` of a vector field u (rows its components) times the vector a, preserving all state dependencies in both operands. For a scalar field, whose gradient is a vector, the advection is `inner(grad(u), a)` |
| `div(u)`, `curl(u)` | Vector differential operators. In 2D `curl(u)` of a two-component field is the three-vector (0, 0, d_x u_y - d_y u_x); take `curl(u).component(2)` for the scalar curl |
| `hessian(u)` | Spatial Hessian support for supported scalar/composite expressions and mappings; the Hessian of every field (the active unknown, other fields, earlier time levels) is the physical one, with the mapping curvature on non-affine and curved cells, in interpreted and compiled kernels |
| `laplacian(u)` | `trace(hessian(u))` helper |
| `dt(u, order)` | Symbolic time derivative; the stencil comes from the time integrator of the transient system. Its operand is a field (`StateField`, `TrialFunction` or `DiscreteField`) or a linear combination of fields with constant coefficients, distributed where it is built: `dt(u + z, m)` is `dt(u, m) + dt(z, m)`, and sums, differences, negation, and products with and quotients by a constant (`Constant` terminals and their arithmetic) are kept around the derivatives of the fields, so every time-derivative node holds a field. `dt()` of anything else is refused where it is built, naming the part that blocks it: a term without a field (its rate is zero), a product or nonlinear function of fields (write the product or chain rule), or a coefficient that may change in time, such as a parameter, a coefficient function, `t()` or the geometry (keep it outside: `rho * dt(u)`). The schemes that weight terms (the theta method and the Crank-Nicolson starter of BDF2: theta for the terms without a time derivative, 1 - theta at the old state) and the consistent startup of first-order generalized alpha (the rate solve with the rate terms only) act on the integral terms as written: the compiler splits an integrand at its top-level sums only, and a term that holds `dt()` anywhere is a rate term as a whole. `((dt(y) - g) * v).dx()` is one rate term, so `g` takes the rate weight and leaves the startup's rate-free residual, while `(dt(y) * v).dx() - (g * v).dx()` (or `(dt(y) * v - g * v).dx()`) is a rate term and a rate-free term, as meant. Write rate terms as separate integrals (decision D71). `grad(dt(u))` and `div(dt(u))` of a vector field read the gradient history of the stencil, also for a field of another row, with the inverse Jacobian of the current derivatives, so a field equal at both steps has a rate of exactly zero; compiled, `div(dt(u))` of an H1 vector field is `trace(grad(dt(u)))`, and `curl(dt(u))` and `div(dt(u))` of other fields run interpreted (`test_JacobianVerification.cpp`, `test_VectorBasisConstraints.cpp`) |
| `surfaceGradient(f, n)` | Projected surface gradient helper |
| `surfaceDivergence(u, n)` | Projected surface divergence `div(u) - (grad(u) n).n` |
| `surfaceLaplacian(f, n)` | Surface Laplacian helper |
| `meanCurvatureFromNormal(n)`, `curvatureVectorFromNormal(n)` | Curvature helpers from a supplied unit normal |
| `unitNormalFromLevelSet(phi)`, `meanCurvatureFromLevelSet(phi)` | Level-set geometry helpers |
| `safeNorm(v, eps)`, `safeNormalize(v, eps)` | `sqrt(v.v + eps^2)` and `v / safeNorm(v, eps)`: eps is absolute, in the units of v, default `1e-12` (for a v of order one, such as a normal); pass it where the scale belongs to the model. `unitNormalFromLevelSet`, `meanCurvatureFromLevelSet` and `conormal` take the same eps |

Intrinsic `H(div)` and `H(curl)` vector-basis gradients are matrix-valued with
layout component-by-physical-coordinate derivative. Affine mappings are
evaluated analytically. Supported non-affine 3D curved volume mappings include
the analytic derivative terms for the relevant Piola transforms. Unsupported
element-family, geometry-order, or lower-dimensional curved-frame combinations
fail with diagnostics instead of silently using an affine approximation.

The differential helpers only construct the spelled-out trees. For example,
`inner(advect(u - meshVelocity(), u), v) +
2.0 * mu * inner(symgrad(u), symgrad(v))` has the same ordered tree as
`inner(grad(u) * (u - meshVelocity()), v) +
2.0 * mu * inner(sym(grad(u)), sym(grad(v)))`, including when `mu` or the
advection direction depends on the unknown fields. They introduce no new
terminals or differentiation rules.

### Algebra, Predicates, and Scalar Functions

Status: `implemented/public`.

| Vocabulary | Notes |
|------------|-------|
| `+`, `-`, `*`, `/`, unary `-` | Scalar/vector/matrix expression arithmetic where shape-compatible |
| `a + x`, `x + a`, `a - x`, `x - a`, `a * x`, `x * a`, `a / x`, `x / a` | Mixed `Real`/`FormExpr` arithmetic; the `Real` becomes `FormExpr::constant(a)` on the side it is written, except for `*`: `a * x` and `x * a` both build `constant(a) * x`, so rewriting `x * FormExpr::constant(a)` as `x * a` changes the tree, the kernels and the JIT keys (`FormExpr.h`, `test_FormExprOperators.cpp`) |
| `inner(a, b)`, `dot(a, b)` | Inner product (`dot` is an alias) |
| `outer(a, b)`, `cross(a, b)` | Vector/tensor products |
| `doubleContraction(A, B)` | Rank-2 Frobenius contraction and rank-4/rank-2 contraction |
| `pow(a, b)`, `sqrt(a)`, `exp(a)`, `log(a)` | Scalar math; `pow(x, Real)` builds `pow(x, constant(p))` |
| `acos(a)`, `a.acos()` | Inverse cosine of a scalar, in [0, pi]; NaN outside [-1, 1]. Interpreted and compiled kernels take its value from one function, `svmp_fe_jit_scalar_acos_v1` (`JIT/ExternalCalls.h`; the code generator calls it, as LLVM has no inverse-cosine intrinsic); its derivative -a'/sqrt(1 - a^2) takes `sqrt`'s zero guard, so it is -a' at a = +-1 |
| `abs(a)`, `sign(a)` | Nonsmooth scalar operators |
| `min(a, b)`, `max(a, b)` | Nonsmooth min/max operators; either argument may be a `Real` |
| `lt`, `le`, `gt`, `ge`, `eq`, `ne` | Predicate nodes returning scalar 0/1 values; either argument may be a `Real` |
| `conditional(cond, then_expr, else_expr)` | Branching expression |
| `heaviside(a)`, `indicator(predicate)`, `clamp(a, lo, hi)` | Convenience combinators |
| `regionIndicator(domain_id)` | Domain-id predicate helper |
| `sumOf(a, b)` | `a + b`, or `b` when `a` is empty: the left fold of a form built term by term |

An empty (default-constructed) `FormExpr` means "no term". Unary operations
and measures map it to an empty `FormExpr` (`grad(e)`, `-e`, `e.dx()`), so a
helper may return `{}` for an absent term and the caller tests `isValid()`.
Every operation with two or more `FormExpr` operands (`+ - * /`, `inner`,
`outer`, `cross`, `doubleContraction`, `pow`, `min`, `max`, the predicates,
`conditional`, the smooth and matrix functions) throws `std::invalid_argument`
when an operand is empty, naming the operation and the operand (for example
"the left operand of '+' is empty"); `sumOf` is the explicit way to start a
sum from an empty form. An empty residual is rejected at installation.

The exact nonsmooth operators are implemented. Smooth regularizations are
separate vocabulary:

| Vocabulary | Notes |
|------------|-------|
| `smoothAbs(a, eps)` | Regularized absolute value |
| `smoothSign(a, eps)` | Regularized sign |
| `smoothHeaviside(a, eps)` | Regularized Heaviside |
| `smoothMin(a, b, eps)` | Smooth minimum |
| `smoothMax(a, b, eps)` | Smooth maximum |

Trigonometric, hyperbolic, inverse-trigonometric, and special functions are not
implemented; see `Not Scheduled`.

### Tensor Algebra and Constructors

Status: `implemented/public`.

| Vocabulary | Notes |
|------------|-------|
| `as_vector({ ... })`, `FormExpr::asVector(...)` | Pack components into a vector expression |
| `zeroVector(dim)` | Vector of `dim` scalar zero constants |
| `constantVector(values, dim)` | The first `dim` entries of a `Real` span as a constant vector |
| `as_tensor({ ... })`, `FormExpr::asTensor(...)` | Pack rows into a matrix/tensor expression |
| `component(a, i[, j])`, `a.component(i[, j])` | Component extraction |
| `transpose(A)`, `trace(A)`, `det(A)`, `inv(A)` | Matrix/tensor operations |
| `cofactor(A)`, `dev(A)`, `sym(A)`, `skew(A)` | Tensor decomposition helpers |
| `norm(a)`, `normalize(a)` | Vector/matrix norm helpers |
| `SymmetricTensor(A)`, `SkewTensor(A)` | Semantic aliases around `sym(A)` and `skew(A)` |
| `contraction(a, b)` | Shape-dependent product helper (`a * b`) |
| `FormExpr::coefficient(..., Tensor3Coefficient)` | Rank-3 coefficient data |
| `FormExpr::coefficient(..., Tensor4Coefficient)` | Rank-4 coefficient data |

The public value model covers real scalars, 3D vectors, 3x3 matrices, symmetric
and skew matrix tags, rank-3 coefficients, and rank-4 coefficients with
dedicated contraction support. True tensor-valued unknown fields and broad
higher-rank public tensor calculus are not first-class authoring vocabulary.

### Indexed Notation

Status: `implemented/public` for the listed `Index`/`einsum` path; tensor
variance metadata is `implemented/expert`.

| Vocabulary | Notes |
|------------|-------|
| `Index`, `IndexSet` | Public symbolic index ids/extents |
| `A(i)`, `A(i, j)`, `A(i, j, k)`, `A(i, j, k, l)` | Indexed access nodes |
| `einsum(expr)` | Einstein lowering; required before compilation |
| `einsum(expr, auto_extent)` | Einstein lowering with auto-extent behavior |
| `tensor::TensorIndex`, `MultiIndex` | Expert tensor-calculus metadata path |
| `tensor::special::delta`, `levicivita`, `levicivita2d` | `implemented/internal`; integer special-tensor helpers of the tensor lowering |

Current public lowering supports scalar outputs from fully contracted
expressions and vector/matrix outputs with up to two free indices. Each index id
may appear once as a free index or twice as a bound index in the supported
patterns. Compiling a form that still holds indexed access throws
`FormCompiler: detected indexed access (Einstein notation). Call
forms::einsum(expr) to lower it before compilation.`

An index of extent 0 (`Index("i")`, the default `IndexSet`) takes the
topological dimension of the form's bound spaces, or 3 when no space is bound;
spaces of two topological dimensions are refused. The topological dimension is
used for every index, whether it counts the components of a field (its value
dimension) or the derivatives of a gradient (the ambient dimension): for a
membrane in three-space, a three-component field on triangles, `u(i) * v(i)`
sums two of the three components (`test_FormCompiler.cpp`). State the extent
there, `Index("i", IndexSet(3))`.

### Matrix, Eigen, Spectral, and History Operators

Status: `implemented/public` for authoring; supported dimensions and
differentiability are validated by the relevant evaluators/JIT paths.

| Vocabulary | Notes |
|------------|-------|
| `expm(A)`, `A.matrixExp()` | Matrix exponential |
| `logm(A)`, `A.matrixLog()` | Matrix logarithm |
| `sqrtm(A)`, `A.matrixSqrt()` | Matrix square root |
| `powm(A, p)`, `A.matrixPow(p)` | Matrix power |
| `FormExpr::matrix*DirectionalDerivative(A, dA)` | Directional derivatives for matrix functions |
| `A.symmetricEigenvalue(which)` | Eigenvalue `which` of the symmetric part `(A + A^T)/2` (2x2 and 3x3, sorted descending); `A` itself for a symmetric `A` |
| `eigenvalue(A, which)`, `A.eigenvalue(which)` | The same values as `A.symmetricEigenvalue(which)`, as a node of its own: not the eigenvalues of a nonsymmetric `A` (for `[[1, 4], [0, 2]]` it gives `(3 ± sqrt(17))/2`, not 2 and 1) |
| `eigvec_sym(A, which)`, `A.symmetricEigenvector(which)` | Eigenvector `which` of the symmetric part |
| `spectralDecomp(A)`, `A.spectralDecomposition()` | Spectral decomposition/eigenvectors-as-columns |
| `FormExpr::symmetricEigen*DirectionalDerivative(...)`, `spectralDecompositionDirectionalDerivative(...)` | Directional derivatives for supported eigen operations |
| Eigen index rule | `0 <= which < n` for an `n x n` matrix, in the interpreter and the JIT validator alike; another index is refused when the term is evaluated or validated, never clamped (`test_SymbolicNonlinearFormKernel_MatrixAndEigenOps.cpp`) |
| `FormExpr::previousSolution(k)` | Previous solution value, `k >= 1`, of the trial field of the block being assembled (not field-bound); history slot k, refused at assembly where the integrator puts a rate or a scheme constant there (slot 2 of first-order generalized-alpha, slots 1 and 2 of second-order generalized-alpha and Newmark). In a multi-field install it (and `historyWeightedSum`, `historyConvolution`) may appear only in a row that depends on no unknown but its own field, where it is that field's history; elsewhere the install is refused, naming the term |
| `FormExpr::historyWeightedSum(weights)` | Weighted history sum |
| `FormExpr::historyConvolution(weights)` | History convolution helper |

### DG, Trace, and Interface Primitives

Status: `implemented/public`.

| Vocabulary | Notes |
|------------|-------|
| `u.minus()`, `u.plus()`, `minus(u)`, `plus(u)` | Interior/interface side restrictions |
| `jump(u)`, `avg(u)` | `jump(u) = u(-) - u(+)`, `avg(u) = (u(-) + u(+)) / 2` |
| `harmonicAverage(k)` | `2 k(+) k(-) / (k(+) + k(-))` |
| `upwindValue(u, beta)`, `downwindValue(u, beta)` | Basic DG upwind/downwind selection using `n(-)` |
| `interiorPenaltyCoefficient(eta, p)` | SIPG scaling `eta p^2 avg(1 / hNormal())` |
| `SidePair{neg, pos}` | One quantity held by two fields, one on each side of an interface (`neg` on `phi < c`, the minus side of `jump()`), e.g. `SidePair{u_neg, u_pos}` of StateFields or `SidePair{v_neg, v_pos}` of their TestFields |
| `jump(pair)`, `avg(pair, {.neg = w_neg, .pos = w_pos})`, `avg(pair)` | `neg - pos` (the `jump()` convention), `w_neg neg + w_pos pos` (`SidePairWeights`, the weights named by side), and `0.5 neg + 0.5 pos` |
| `map(f, A)`, `map(f, A, B)` | `{f(A.neg, B.neg), f(A.pos, B.pos)}`; `f` may take the side (`CutVolumeSide`) as its last argument for per-side parameters. `pair * e`, `e * pair`, `pair + pair`, `pair - pair` act side by side |
| `bc::interfaceNormalComponent(u, reduction)` | Interface scalar normal trace helper |
| `bc::applyScalarTrace(u, op)`, `bc::applyInterfaceScalarTrace(u, op, reduction)` | Scalar trace and side reduction |
| `bc::ScalarTraceOperator` | `Identity` or `NormalComponent` scalar trace selection |
| `bc::InterfaceTraceReduction` | `Minus`, `Plus`, `Jump`, or `Average` interface reduction |

`jump()` and `avg()` are only defined in interior-facet and interface
integrals. The form compiler rejects them in a cell, cut-volume or
exterior-boundary integral when the form is compiled (at installation), with
the operator, the integral and the term in the message, e.g. `FormCompiler:
jump() is defined only on interior-facet (dS) and interface (dI) integrals,
but a cell integral (dx) uses it: [[u]] in the integrand '...'`. The normal
of the minus side is `FormExpr::normal().minus()`; the DG helpers above write
fluxes against it. On a generated (level-set) interface the minus side is the
negative side `phi < c` and the plus side the positive one, so `jump(u)` is
`u(negative) - u(positive)`, `normal().minus()` is `n = grad(phi) /
|grad(phi)|` and `normal().plus()` is `-n`, each the outward normal of its
side as on interior facets and fitted interfaces, and `normal()` in a term
without `.plus()`, `jump()` or `avg()` is `n` (`FE/Docs/LevelSet.md`,
Two-Sided Generated Interfaces; D70). The DG helpers are therefore the same
on both: `upwindValue(u, beta)` and `downwindValue` select by
`sign(inner(avg(beta), normal().minus()))`, and an upwind flux of two side
states takes the upstream one (`test_FormsInstaller.cpp`). On a generated
rule a field has one trace, the parent cell's, so `jump(u)` is zero there,
`upwindValue(u, beta)` is `u`, and `interface::applyNitscheInterfacePoisson`
installs nothing; a coupling of two fields (`SidePair`) is written with each
field's trace, `a.minus()` and `b.plus()`. A generated rule is assembled
two-sided on a marker where a `dI` term of the kernel (on that marker or on
every marker) holds `.plus()`, `jump()` or `avg()`; there each such term
fills both rows and all four blocks, and every other term the minus row and
the minus-minus block only, as it would one-sided. A term thus means the same
whatever the other terms of its kernel (`test_FormsInstaller.cpp`). Products, contractions and linear operators distribute over additive terms
when the compiler determines sidedness. For example, `(a - b.plus()) * v`
has the same rows and tangent as `a*v - b.plus()*v`. A nonlinear function
that reads a plus trace is evaluated on both sides as a whole. A derivative
keeps its source summand's sidedness even if the plus operand disappears.
Use `dI(...).withTwoSidedTerms()` to evaluate every summand on both sides. A fitted interface keeps every term
in every block.

The BC trace helpers follow the core convention:
`bc::InterfaceTraceReduction::Jump` is `jump(u) = u(-) - u(+)` for
`ScalarTraceOperator::Identity` and `jump(u).n(-) = u(-).n(-) + u(+).n(+)`
for `NormalComponent`, so consistency fluxes passed to
`applyInterfaceTraceNitsche` or `InterfaceTraceNitscheBC` are written on
`n(-)`, and a prescribed jump `g` means `u(-) - u(+) = g`
(`test_InterfaceTraceConventions.cpp`). `Average` is `avg(u)` for the
Identity trace and the average flux `avg(u).n(-) = (u(-).n(-) - u(+).n(+)) / 2`
for `NormalComponent`.

A coupling of two fields is one integral: the symmetric Nitsche coupling of
two phases is `(-inner(avg(map(sigma, U, P) * n, {.neg = w_neg, .pos = w_pos}), jump(V)) -
inner(avg(map(sigma, V, Q) * n, {.neg = w_neg, .pos = w_pos}), jump(U)) + gamma *
inner(jump(U), jump(V))).dI(m)` with `U`, `P`, `V`, `Q` side pairs, and a
trace multiplier's is `(lam * v + mu * (u - g)).ds(m)`. `installFormulation`
splits an integral that holds the test functions of several fields into one
integral per test field (see Installation and Compilation).

This is enough for current weak trace loads, trace Robin terms, Nitsche terms,
interface exchange, and simple DG terms. First-class normal/tangential jump
families are not implemented.

### Interface Orientation

Status: `implemented/public`. `Forms/IntegrationDomain.h`.

An `InterfaceBetween` names the two sides of an interface by their volumes, so
"from A toward B" is stated once and means the same on a fitted interface and
on a generated one, whichever side the assembler calls minus.

| Vocabulary | Meaning |
|------------|---------|
| `systems::interfaceBetween(system, a, b, marker)` | The fitted interface `marker` between the subdomains `a` and `b` (`VolumeDomain::cells`), with the minus side read from the interface mesh |
| `InterfaceBetween::generated(marker)` | The two-sided generated interface of a level set: the minus side `VolumeDomain::cut(marker, Negative)` (phi < c), the plus side `cut(marker, Positive)`; both sides retained (a one-sided boundary uses `L.outwardNormal()`) |
| `I.minusSide()`, `I.plusSide()`, `I.otherSide(A)`, `I.domain()` | The side volumes, the side that is not `A`, and `InterfaceDomain(marker)` |
| `I.trace(u, A)` | The trace of `u` from `A`: `u.minus()` or `u.plus()` |
| `I.normalFrom(A)` | The unit normal pointing out of `A` toward `I.otherSide(A)`: `normal().minus()` for the minus side and `-normal().minus()` for the plus side, on a fitted interface and on a generated one (where `normal().minus()` is the level-set normal grad(phi)/\|grad(phi)\|, D70). `I.normalFrom(I.otherSide(A))` is exactly `-I.normalFrom(A)` |
| `I.average(u, {A, wA}, {B, wB})` | `wA I.trace(u, A) + wB I.trace(u, B)` (`SideWeight`, a weight named by its side, `FormExpr` or `Real`); the two sides in either order give the same value, the same side twice is refused |

```cpp
const auto I = systems::interfaceBetween(system, VolumeDomain::cells(1), VolumeDomain::cells(2), gamma);
// or: const auto I = InterfaceBetween::generated(G.interfaceMarker());  A = G.side(Negative).volume()
const auto bn = inner(beta, I.normalFrom(A));
const auto cUp = conditional(ge(bn, FormExpr::constant(0.0)), I.trace(c, A), I.trace(c, B));
auto face = (bn * cUp * (I.trace(v, A) - I.trace(v, B))).dI(I.domain());   // the same residual with A, B exchanged
```

`test_InterfaceOrientation.cpp` checks the direction of `normalFrom` and the
upwind side on a fitted interface (with either subdomain on the minus side)
and on a generated one, the residual of the upwind term and of a 1:100
weighted average under the exchange of A and B, and the trees.  The
`upwindValue`/`downwindValue` helpers keep their `n(-)` convention.

### Boundary Conditions and Constraints

Status: `implemented/public`, unless noted. Free functions and BC classes are in
namespace `forms::bc`.

| Vocabulary | Header | Notes |
|------------|--------|-------|
| `bc::ScalarValue` | `BoundaryConditions.h` | `std::variant<Real, ScalarCoefficient, TimeScalarCoefficient, FormExpr>` for option structs |
| `bc::toScalarExpr(value, name)` | `BoundaryConditions.h` | Converts a `ScalarValue` (or any alternative) to a `FormExpr`; callbacks become named coefficients |
| `bc::toVectorExpr(values, dim, prefix[, marker, style])` | `BoundaryConditions.h` | Per-component `std::vector<FormExpr>`; wrap with `FormExpr::asVector` for a vector expression |
| `bc::isConstantScalarValue`, `bc::isZeroConstantScalarValue` | `BoundaryConditions.h` | Literal tests on a `ScalarValue` |
| `bc::validateScalarLiteral(value, predicate, message)` | `BoundaryConditions.h` | Applies the numeric predicate only to a `Real` literal; spatial/time coefficients and form expressions are left untouched, including constant expressions. Does not sample callbacks |
| `bc::requireScalarLiteral(value, message)` | `BoundaryConditions.h` | Returns the `Real` alternative or throws the caller's exact message; imposes no sign or finiteness check |
| `numeric::isFinite`, `numeric::isNonnegative`, `numeric::isPositive`, `numeric::validate(value, predicate, message)` | `Core/NumericValidation.h` | Raw numeric checks in namespace `FE::numeric`; finiteness uses `std::isfinite`, sign comparisons alone accept positive infinity. The caller declares whether both checks are required and their diagnostic order |
| `bc::markerValueName`, `componentValueName`, `indexedComponentValueName` | `BoundaryConditions.h` | Coefficient naming helpers |
| `bc::boundaryMarkerOrThrow(bc, where)` | `BoundaryConditions.h` | The `boundary_marker` of an option struct; throws, naming `where`, when it is negative |
| `bc::hasForbiddenPrescribedValueDependency(node)` | `BoundaryConditions.h` | Whether a prescribed value reads a test/trial function, FE state, coupled or auxiliary data, material state, moving or variational geometry, a constitutive call or an integral |
| `bc::StrongDirichlet`, `strongDirichlet(...)` | `BoundaryConditions.h` | Strong scalar/component value constraints. The value is evaluated at each constrained node (active coordinates) and may read `x`, `t`, `deltat`, time functions (`systems::timeFunction`), prescribed fields that share the constrained field's scalar element, and `FormExpr::normal()`: the marker's facet normals averaged at the node as for `NormalComponentConstraint` (`constraints::boundaryPointNormals`, the same at any rank count), refused at a node where the facets meet at an edge or corner; it may not read an unknown |
| `bc::BoundaryData<Value>`, `bc::ComponentValues`, `bc::RobinValue` | `BoundaryConditions.h` | Typed data of one condition: a marker and a `ScalarValue`, a vector value with the components it prescribes, or a Robin pair (`alpha u - rhs`) |
| `bc::value(data, prefix)`, `bc::values(data, dim, prefix[, style])` | `BoundaryConditions.h` | The data as forms; a callback is named after the prefix and the marker (`markerValueName`, `toVectorExpr`) |
| `traceInequalityViolation(...)`, `applyTraceInequality(...)` | `BoundaryConditions.h` | One-sided scalar trace laws |
| `applyTraceNitsche(...)` | `BoundaryConditions.h` | Boundary Nitsche scalar trace imposition with explicit consistency flux, adjoint flux, and penalty weight |
| `applyInterfaceTraceNitsche(...)` | `BoundaryConditions.h` | Interface Nitsche scalar trace imposition |
| `buildTraceNitschePenalty(...)` | `BoundaryConditions.h` | `gamma p^2 * penalty_weight` |
| `bc::NitscheVariant`, `bc::Nitsche{gamma, variant, scale_with_p}` | `BoundaryConditions.h` | Nitsche's method: an enforcement of `bc::Dirichlet` and the options of the trace helpers |
| `TraceInequalitySense`, `TraceInequalityLinearization`, `TraceInequalityOptions` | `BoundaryConditions.h` | One-sided trace-law options |
| `buildGeneratedBoundaryNitscheTraceTerms(u, v, g, form, ...)`, `symmetricGradientForm(k)`, `GeneratedBoundaryNitscheTraceFormBinding` | `BoundaryConditions.h`, `NitscheTraceBilinearForm.h` | `implemented/expert`; Nitsche terms on a generated boundary consistent with a declared bilinear form (`NitscheTraceBilinearForm::SymmetricGradient`, 2 k eps(u) : eps(v)), with an immutable binding for the installer's trace certificate, which bounds the form's flux by its energy |
| `bc::Dirichlet(target, g, how = Strong{}, flux = {}, symbol)`, `componentDirichlet(...)` | `StandardBCs.h` | u = g, enforced as declared (see Boundary conditions, waves 2 and 3): strong values of a scalar, a dense vector or selected components; Nitsche; penalty; a multiplier restricted to the boundary |
| `bc::naturalBC(data, prefix)`, `robinBC(data, alpha_prefix, rhs_prefix)`, `dirichlet(data, prefix, how, flux, symbol)`, `dirichlet(data, dim, prefix, symbol, source)` | `StandardBCs.h` | The conditions of typed `BoundaryData`; the same objects, trees, manifests and JIT keys as the spelled-out `NaturalBC(m, toScalarExpr(g, markerValueName(prefix, m)))` and its siblings (Poisson builds its conditions so) |
| `NaturalBC(boundary, g)`, `RobinBC(boundary, alpha, rhs)` | `StandardBCs.h` | Weak flux and Robin terms on a `bc::Boundary`: `g` is the prescribed conormal flux (`k grad(u).n`, the flux entering; see Signed Fluxes), Robin sets it to `rhs - alpha u`. A Robin condition anchors the constant mode and the translations in the problem analysis (automatic gauge); with `alpha` the constant zero it is its natural load alone and claims what `NaturalBC` claims, as do `TraceRobinBC` and `InterfaceTraceRobinBC` (`test_GaugeIntegration.cpp`). A spatially varying `alpha` is taken as anchoring |
| `ReservedBC` | `StandardBCs.h` | Reserves a marker for conflict validation; contributes nothing |
| `constraints::NormalComponentConstraint(field, markers, g, {feature_angle_degrees})` | `Constraints/NormalComponentConstraint.h` | `implemented/expert`; the affine lines of u.n = g after deal.II's normal-flux constraints: facet normals averaged (by facet measure) within the feature angle, one slaved component per direction (the largest determinant), every component at a corner; the same lines at any rank count (contributions summed at the DOF owner in global facet order). Points an earlier constraint holds are left to it; walls that meet at an edge belong in one constraint. `constraints::boundaryPointNormals(system, field, markers)` gives the averaged normal of each owned point where the facets have one direction. No deck uses it yet |
| `TraceLoadBC`, `TraceRobinBC`, `TraceInequalityBC` | `StandardBCs.h` | Boundary scalar trace wrappers |
| `InterfaceTraceLoadBC`, `InterfaceTraceRobinBC`, `InterfaceTraceJumpPenaltyBC` | `StandardBCs.h` | Interface scalar trace wrappers |
| `makeTraceLoadBC`, `makeTraceRobinBC`, `makeTraceInequalityBC`, `makeInterfaceTrace*BC` | `StandardBCs.h` | Factory helpers for the trace wrappers |
| `InterfaceTraceNitscheBC` | `NitscheBC.h` | Interface scalar-trace Nitsche wrapper with explicit fluxes; on a boundary, a trace condition is `bc::Dirichlet` with a `bc::Trace` |
| `PeriodicBC`, `MultiPointConstraintBC` | `ConstraintBCs.h` | Affine constraints installed through `BoundaryConditionManager` |
| `bc::BoundaryCondition` | `BoundaryCondition.h` | `implemented/expert`; interface for new BC wrappers. Each wrapper names its kind in `label()` (its class name; a `Dirichlet` its enforcement), which the system manifest prints for the conditions a manager installs as affine constraints |
| `interface::NitscheVariant`, `NitscheInterfaceOptions` | `InterfaceConditions.h` | Interface Poisson Nitsche options |
| `interface::scalarContinuityPenaltyTerms(...)` | `InterfaceConditions.h` | Equal-and-opposite continuity penalty terms of two traced sides |
| `interface::nitschePoissonIntegrand(...)` | `InterfaceConditions.h` | Legacy interface Poisson integrand helper; prefer explicit interface trace terms |
| `interface::applyNitscheInterfacePoisson(...)` | `InterfaceConditions.h` | Legacy interface Poisson helper over `.dI(marker)`; the same terms as `nitschePoissonIntegrand`, both tested for consistency with a linear solution |
| `systems::BoundaryConditionManager::add`, `install(options, factory)` | `Systems/BoundaryConditionManager.h` | Collect BC objects, one factory call per option entry |
| `BoundaryConditionManager::applyAll(system, residual, u, v, field)` | `Systems/BoundaryConditionManager.h` | Validate markers, add weak terms to the residual, install strong and affine constraints |
| `BoundaryConditionManager::applyAll(system, field)` | `Systems/BoundaryConditionManager.h` | Strong/affine-only BCs of a field; throws before any mutation if a BC has weak terms |

Use equality/Robin/Nitsche helpers for equality-style laws such as
`tau(u) = g` or weak continuity. Use `TraceInequalityBC` for one-sided laws
whose active set can change during nonlinear solve. `H(curl)` tangential
essential conditions have no BC wrapper; the homogeneous
`constraints::HCurlTangentialConstraint(field, marker)` is added with
`FESystem::addSystemConstraint`.

Exterior weak-form helpers and wrappers accept
`ExteriorBoundaryMeasure::generatedActiveSubset(physical_marker,
generated_marker)` when a background exterior face is sharply clipped.
This preserves physical-boundary ownership while dispatching assembly through
the provenance-checked generated domain. A bare interface integral is not an
equivalent exterior-boundary selector. The selector establishes routing, not
a cut-stability certificate for a user-supplied Nitsche penalty.
Bare integer-marker overloads remain legacy routes and fail closed when the
same physical marker has generated-active provenance. Use
`ExteriorBoundaryMeasure::fullPhysical(physical_marker)` only for an
intentional complete-background-face operator.
Advanced `H(div)` trace infrastructure also exposes periodic/MPC pairing
helpers and marker-scoped mortar/interface field workflows through the Spaces
and Systems layers. See `Docs/HDIV_ADVANCED_USAGE_GUIDE.md` for those flows.

An interface-owned field (`addInterfaceField(name, space, marker)`, or a
`MortarSpace` field: `FieldScope::InterfaceFace`) may appear in forms on its
interface (D54 T2): `(lam * v.minus()).dI(m) - (lam * w.plus()).dI(m) +
(mu * (u.minus() - w.plus())).dI(m)`.  The installer splits such `dI(m)`
terms by side (`Systems/InterfaceSideSplit.h`): a product holding `u.minus()`
is evaluated on the minus cell of each interface face, one holding `u.plus()`
on the plus cell, one holding only the interface field on the minus cell;
the restrictions are dropped and dI's normal is re-signed on the plus side
(-n), and the interface field's basis is evaluated on the interface face's own
parameterization (also on triangular and quadrilateral faces, whichever way
the side's facet is turned).  The interface field appears in `dI(m)` terms
only, also on an interface built from a boundary label (not in `dx` or `ds`,
and not in the row of a global field); it takes no `.minus()`, `.plus()`,
`jump()` or `avg()` (it has one value); a volume field in such a term needs
its side; a product of the two sides, or of the interface-owned unknown with
another unknown, is refused, as is `dI()` without a marker.  Its derivatives
(`grad`, `div`, `curl`, the Hessian) are refused too: the face basis would be
differentiated with the parent cell's map, not as a surface gradient (on a
tetrahedron's face the P1 stiffness of an interface field picked up a normal
part from the cell's apex; `test_InterfaceMultiplier.cpp`).  The kernels are
interpreted AD kernels, also with the JIT on and with symbolic tangents.

### Boundary Conditions, Wave 2 (D63)

One Dirichlet condition; the enforcement is an argument, not a class.

```cpp
bcs.add(std::make_unique<bc::Dirichlet>(inlet, uD));                                    // Strong{} (default)
bcs.add(std::make_unique<bc::Dirichlet>(wall, g, bc::Nitsche{.gamma = 10}, bc::diffusionFlux(k)));
bcs.add(std::make_unique<bc::Dirichlet>(cap, g, bc::Penalty{beta}));
// A Stokes wall by Nitsche: the flux 2 mu eps(u) n - p n enters the velocity and pressure rows.
const bc::NaturalFlux sigma_n{.parts = {bc::isotropicFlux(P.id, P.state, P.test),
                                        bc::conormalFlux([&](const FormExpr& w) { return 2.0 * mu * symgrad(w); },
                                                         bc::symmetricGradientForm(mu))},
                              .penalty_weight = mu / hNormal()};
bc::ResidualRows rows({{U.id, &M}, {P.id, &C}});
bc::Dirichlet(wall, uD, bc::Nitsche{}, sigma_n).contributeToRows(rows, U.state, U.test, U.id);
```

| Construct | Header | Meaning |
|---|---|---|
| `bc::Dirichlet(target, g, how = Strong{}, flux = {}, symbol = "u")` | `StandardBCs.h` | u = g on a `bc::Boundary` (a marker or an exterior boundary, whole or generated); g is the whole field (a scalar or a vector expression) or a list of every component. `Strong{}`: the strong declarations (`getStrongConstraints`; a whole-field vector value `as_vector({g_0, g_1, ...})` gives the declarations of its component list), refused on a generated active subset. `Nitsche{...}`: the consistency terms of the flux parts in u's row, in part order; the adjoint terms in the row of each part's unknown, the parts in u first; then the penalty `gamma p^2 w (u - g) . v` (w the flux's penalty weight). `Penalty{beta}`: `beta (u - g) . v`. The manifest label names the enforcement: `EssentialBC`, `ComponentEssentialBC`, `NitscheBC`, `PenaltyBC` |
| `bc::Dirichlet(target, {{i, g_i}, ...}, Strong{}, {}, symbol, source)`, `componentDirichlet(values, active, dim, marker, prefix, symbol, source[, style])` | `StandardBCs.h` | Strong values of selected components; the descriptors are named `source` (weak ones: wave 3) |
| `bc::Boundary(marker)`, `Boundary(BoundaryDomain)`, `Boundary(InterfaceDomain)`, `Boundary::of(marker, generated)`, `.integrate(f)` | `BoundaryConditions.h` | The target of a condition, one type for a fitted marker (`ds(m)`), a whole or generated exterior boundary (`dExteriorBoundary`) and an embedded interface (`dI`); `Dirichlet`, `NaturalBC` and `RobinBC` take it (interfaces are refused there: an interface condition names its trace). The generated markers need no registration: the formulation builder registers those its residuals integrate over |
| `Dirichlet::mergeComponents(other)`, `bc::mergeComponents(conditions)` | `StandardBCs.h` | Strong component conditions of one boundary merged into one, components in index order; a component stated twice is refused. `BoundaryConditionManager::add` merges such conditions itself, so the components of a boundary may be stated apart |
| `bc::derivedRateConditions(values, rates, symbol, source)` | `StandardBCs.h` | The strong conditions on a rate r = dt(u) implied by those on u: explicit rate conditions stay (merged); a component with a constant value and no rate condition gets r = 0; a varying value needs its own rate condition, and a constant value refuses a nonzero rate (Ustruct's velocity from its displacement) |
| `bc::Strong`, `bc::Nitsche`, `bc::Penalty`, `bc::Enforcement` | `StandardBCs.h`, `BoundaryConditions.h` | The enforcement of an equality condition, a `std::variant` |
| `bc::Strong{.precedence = p}`, `StrongDirichlet::precedence` | `StandardBCs.h`, `BoundaryConditions.h` | At a degree of freedom two strong conditions of a field share (an inlet–wall corner), the one of higher precedence holds, in any order and at every update; equal precedences must agree (the default 0 everywhere keeps today's check). `installStrongDirichlet` resolves it within one list: a condition leaves alone the points of the higher-precedence conditions on other markers (`StrongDirichletConstraint::Yield`), so the result is the same at any rank count |
| `bc::NaturalFlux{parts, penalty_weight}` | `StandardBCs.h` | An operator's conormal flux on its field, stated once; Nitsche's terms follow the order of the parts |
| `bc::normalFlux(q)`, `conormalFlux(T[, form])`, `isotropicFlux(field, s, s_test)` | `StandardBCs.h` | Flux parts: `q(u)` of a scalar field (or the scalar normal flux paired with the normal trace of a vector field), `T(u) n` of a vector field (with the bilinear form a certified generated-boundary route is built from), `-s n` in another unknown s. `q` and `T` are linear functions of their argument, applied to the state and to the test function |
| `bc::diffusionFlux(k)` | `StandardBCs.h` | `k grad(u).n`, penalty weight `k / h_n` |
| `bc::RowSink`, `bc::ResidualRows({{field, &form}, ...}[, bindings])` | `StandardBCs.h` | The residual rows a multi-row condition adds to (`Dirichlet::contributeToRows`), one borrowed form per field, summed with `sumOf`; with `bindings`, a Nitsche route on a generated boundary is built from the conormal part's bilinear form and its binding collected for the installer's certificate |

### Boundary Conditions, Wave 3 (D64)

A Lagrange multiplier is one more enforcement of `bc::Dirichlet`, and the
trace a condition prescribes is one more argument: the target (where), the
trace (which part of u), the enforcement (how) and the natural flux (the
operator's, for Nitsche and a stabilized multiplier) are chosen apart.

```cpp
const FieldId lam = fields.unknown({.name = "lambda", .space = P1}, "Dirichlet multiplier");
bcs.add(std::make_unique<bc::Dirichlet>(cap, g, bc::Multiplier{.field = lam, .stabilization = 0.1},
                                        bc::diffusionFlux(k)));
bcs.applyAll(system, R, u, v, u_id);
installFormulation(system, "op", {u_id, lam}, R);   // the multiplier is in the field list

bcs.add(std::make_unique<bc::Dirichlet>(slip, bc::Trace::Normal, 0.0));                    // u . n = 0, strong
bcs.add(std::make_unique<bc::Dirichlet>(wall, bc::Trace::Normal, g, bc::Nitsche{}, sigma_n)); // u . n = g, weak
bcs.add(std::make_unique<bc::Dirichlet>(wall, bc::Trace::Tangential, ut, bc::Nitsche{}, sigma_n));
bcs.add(std::make_unique<bc::Dirichlet>(inlet, std::vector<std::pair<int, FormExpr>>{{0, g0}, {2, g2}},
                                        bc::Nitsche{}, sigma_n));                          // u_0 = g0, u_2 = g2
```

| Construct | Header | Meaning |
|---|---|---|
| `bc::Trace::Value`, `bc::Trace::Normal`, `bc::Trace::Tangential`; `bc::Dirichlet(target, trace, g, how = Strong{}, flux = {}, symbol)` | `StandardBCs.h` | tau(u) = g for the trace tau named before the value: u . n = g (g a scalar) or (I - n n) u = (I - n n) g (g a vector). Strong: a normal trace installs the constraint of the field's space, `HDivNormalConstraint` for H(div) and `NormalComponentConstraint` for a vector Lagrange field (any other field is refused at install); a tangential trace has none. Nitsche: each flux part paired with the trace, a vector flux by its normal component (F . n)(v . n) for the normal trace and by F . (I - n n) v for the tangential part, a scalar normal flux q (an H(div) field's) by q(u)(v . n) on the normal trace; the isotropic part -s n gives s (v . n) and q (u . n - g) on the normal trace and nothing on the tangential part; the penalty pairs tau(u) - g with tau(v). The adjoint terms apply each part to the test function: the adjoint of a linear flux; for a coefficient that depends on the state (a viscosity of the shear rate) it is the adjoint with the coefficient frozen, not the derivative of the flux. Penalty: beta (tau(u) - g) . tau(v). Labels `NormalEssentialBC`, `NormalNitscheBC`, `TangentialNitscheBC`, `NormalPenaltyBC`, `TangentialPenaltyBC`; descriptors `TraceKind::NormalComponent`, `TangentialComponent`. No certified generated-boundary route and no multiplier for a trace |
| `bc::Dirichlet(target, {{i, g_i}, ...}, how = Strong{}, flux = {}, symbol = "u", source = {})` | `StandardBCs.h` | Some components, the third trace, stated by indexed values. Strong as before (`ComponentEssentialBC`, merged by target). Nitsche and penalty (new): the trace is the projection P w = (w_i for the listed i, 0 otherwise), paired as above with a conormal flux (a normal flux is refused); one descriptor per component; labels `ComponentNitscheBC`, `ComponentPenaltyBC` |
| `bc::Multiplier{.field, .stabilization = 0}` | `StandardBCs.h` | u = g through the multiplier lambda, a scalar volume field restricted to the boundary (D54 T1; `setup()` checks it and the condition's scalar field, `installSystemConstraints` adds `SupportRestrictionConstraint(lambda, BoundaryDomain::fullPhysical(b))`): `(lambda v).ds(b)` in u's row and `(mu (u - g)).ds(b)` in the multiplier's, so lambda = -q(u). With beta > 0 Barbosa and Hughes's term `-(beta h (lambda + q(u)) mu).ds(b) - (beta h (lambda + q(u)) q(v)).ds(b)` (h the cell diameter, q the normal flux of the condition's `NaturalFlux`, which a stabilized multiplier requires) makes equal-order pairs stable; without it the multiplier's rows have no diagonal and the Application refuses them under an iterative FSILS solve. Exclusive on its boundary, no analysis descriptor (the multiplier's rows anchor the constant of u), label `MultiplierBC`; refused on a generated active subset, for a vector field and for a component list. A multiplier continuous around a corner cannot follow the jump of du/dn there: give each side its own multiplier |

### Signed Fluxes of Natural Conditions

`bc::NaturalBC(b, g)` subtracts `(g v).ds(b)` from the residual, so `g` is the
operator's conormal flux, the boundary term of the integration by parts: for
`-div(k grad T) = f`, written `(k inner(grad(T), grad(v)) - f v).dx()`, the
condition is `k grad(T).n = g` with `n` the outward normal (for a vector law,
the traction `sigma(u) n = g`).  `g` is the flux entering the body.  The
physical heat flux is `-k grad(T)`, and the heat leaving through the boundary,
`q_out = -k grad(T).n`, is `-g`:

```cpp
// A prescribed outward heat flux q_out: the conormal flux is g = -q_out.
bcs.add(std::make_unique<bc::NaturalBC>(wall, -q_out));
// The heat leaving through the wall, recorded as the physical flux: equal to q_out.
const auto heat_flux = -k * grad(T);
F.record(F.quantity("heat_leaving", systems::FunctionalKind::Integral, inner(heat_flux, FormExpr::normal()).ds(wall)));
```

`test_Authoring.cpp` (`TheNaturalConditionPrescribesTheConormalFluxNotTheOutwardHeatFlux`)
solves the canonical skeleton on a slab with an outward heat flux `q_out`
through one side (`inflow = -q_out`) and checks the temperature
`T_w - q_out x / k`, the heat flux `(q_out, 0)`, and the heat leaving through
that side (`q_out`) and through the Dirichlet wall (`-q_out`, its reaction).

### Constraint Plan and Gauge Anchors

Status: `implemented/public` for `ConstraintPlan`; the individual constraint
classes are `implemented/expert`. Namespace `constraints`.

| Vocabulary | Header | Notes |
|------------|--------|-------|
| `ConstraintPlan(system)` | `Constraints/ConstraintPlan.h` | Holds declarations and registers them in the phase order `VertexValues < Essential < InactiveSupport < Aggregation < PointLaw`, then declaration order |
| `plan.vertexValues(field, values, mode)` | `Constraints/ConstraintPlan.h` | `VertexDirichletConstraint` (pressure pins) |
| `plan.essentials(install)` | `Constraints/ConstraintPlan.h` | Runs a callback that registers essential constraints, typically `BoundaryConditionManager::applyAll` or `installStrongDirichlet` |
| `plan.inactiveSide(fields, cut_side, value)` | `Constraints/ConstraintPlan.h` | Pins the inactive side of a cut (`LevelSetActiveSideVertexDirichletConstraint`) |
| `plan.restrictSupport(fields, domain)`, `plan.restrictSupport(fields, geometry)` | `Constraints/ConstraintPlan.h`, `Constraints/SupportRestrictionConstraint.h` | InactiveSupport: a trace multiplier written as a volume field (D54 T1). `SupportRestrictionConstraint` pins every DOF whose basis function vanishes on the domain: off the closure of a physical boundary (`BoundaryDomain::fullPhysical(b)`), of a fitted interface (an `InterfaceDomain` with an InterfaceMesh), or off the cells the generated interface of a `LevelSetGeometry` cuts; that support follows the installed cut integration context, so a new cut epoch re-pins without a new setup. H1 scalar or Product fields; DOFs another constraint fixes keep it. Setup never makes the restricted field a gauge candidate, takes its rows' dependence on a scalar field as that field's anchoring, and refuses a multiplier DOF whose rows couple only to fixed DOFs (an essential condition on the same DOFs) |
| `plan.aggregate(fields, cut_side, guards)` | `Constraints/ConstraintPlan.h` | Small-cut aggregation of the active side (`SmallCutAggregationConstraint`). It refuses, on every rank, an overlap that would make the lines or the Jacobian depend on the partition (a condensing rank without the masters of a slave's preferred root, or a row coupled to a slave without its masters; `InsufficientGhostHaloError` names the `<Ghost_layers>` to set), and a cut that would make every DOF of the active side a slave |
| `plan.activeOn(fields, VolumeDomain::cells(k))` | `Constraints/ConstraintPlan.h` | InactiveSupport: the unknowns live on a fitted subdomain; the DOFs no cell of domain `k` touches (on any rank) are pinned to zero |
| `plan.activeOn(fields, cut_side, {.aggregate, .guards, .inactive_value})` | `Constraints/ConstraintPlan.h` | The unknowns live on one side of a cut: `inactiveSide` and, with `aggregate` (default), `aggregate`, the same declarations in the same phases and order as the two calls; aggregation also requires both cut volumes of a `cutGeometry` |
| `plan.contactPointVelocity(velocity, law)`, `plan.contactPointVelocity(velocity, geometry, wall, wall_normal, speed, name)` | `Constraints/ConstraintPlan.h` | Strong contact-point velocity law (`ContactPointVelocityConstraint`, 2D, axis-aligned planar walls) |
| `plan.declare(phase, constraint)` | `Constraints/ConstraintPlan.h` | Any `ISystemConstraint` in a phase |
| `plan.commitThrough(phase)`, `plan.commit()` | `Constraints/ConstraintPlan.h` | Registers held declarations; declaring into a passed phase throws `std::logic_error` |
| `plan.anchorGauge(operator_tag, anchor)` | `Constraints/ConstraintPlan.h` | Not a phase: records an `InterfaceMeasureGaugeAnchor` in the gauge registry and adds its measure checks |
| `InterfaceMeasureGaugeAnchor`, `InterfaceMeasureGaugeAnchorTexts`, `anchorGaugeOnInterfaceMeasure(...)` | `Constraints/InterfaceMeasureGaugeAnchor.h` | A natural condition on a generated interface anchors a constant mode while the interface has positive measure; the solve is rejected otherwise |
| `ContactPointVelocityLaw`, `ContactPointVelocitySample` | `Constraints/ContactPointVelocityConstraint.h` | Law data (`contact_speed(cos theta)`) and per-point samples |
| `GlobalConstraint::zeroMean(dofs)`, `fixedMean`, `pinDof` | `Constraints/GlobalConstraint.h` | `implemented/expert`; DOF-level global constraints. `GlobalConstraintStrategy` is `PinSingleDof`, `WeightedMean` or `NullspaceProjection`, and `NullspaceProjection` (so also `GlobalConstraint::nullspacePinning`) is a pin today: it pins one DOF like `PinSingleDof`. A constraint enforced by a multiplier is a global field in the form (`GlobalSpace`, `.dGlobal()`; D54), not a strategy or a gauge policy |
| `FESystem::gaugeRegistry()` | `Systems/FESystem.h` | `implemented/expert`; automatic constant-mode detection: a pure-Neumann scalar problem gets a zero-mean constraint without author code. A field that enters another field's equation undifferentiated (the pressure in `p div(v)`) is anchored by a boundary marker on which the other field has an unconstrained DOF, so the pressure of an enclosed flow gets a gauge. A global multiplier's row that a constant shift of a scalar field changes (a mean-value constraint such as `(mu * p).dx()`) anchors that field's constant, so no gauge is added; global fields are never candidates |
| `boundaryDofsByMarker(mesh, dof_handler, marker)`, `boundaryDofsByFaceSet(mesh, dof_handler, set)`, `makeDirichletConstantByMarker`, `makeDirichletConstantByFaceSet` | `Constraints/SystemConstraints.h` | `implemented/expert`; the DOFs of the vertices, edges and faces of a marker's or a face set's faces, with the edges numbered as the DofHandler numbers them (in 2D with every face stored, edge f is face f); the gauge reads natural boundaries from them |

### Installation and Compilation

Status: `implemented/public` for the Systems install API; compiler/IR APIs are
`implemented/expert`.

| Vocabulary | Header | Notes |
|------------|--------|-------|
| `installFormulation(system, op, fields, residual[, options])` | `Systems/FormsInstaller.h` | Canonical residual installation; one or several test fields. A single-field residual affine in the unknown, without `dt()`, `dS` or `dI` terms, coupled terminals or geometry sensitivity, is installed through the linear kernel (`trySplitAffineResidual`). A term of the residual's sum (usually one integral) that holds the test functions of several fields is split into its part in each field's row: the other fields' test functions set to zero, with the zero terms dropped from sums, products and linear operators, and a subtree holding one field's test functions kept as it is (so `(A(v) + B(q)).dx()` installs the kernels of `A(v).dx() + B(q).dx()`). A product, quotient or other function of two fields' test functions is refused, naming the term. Within one field's row the compiler refuses an integrand that is not linear in the test function (a product holding it in both factors, as `(u * v * v).dx()`, a quotient by it, a power, comparison, minimum, maximum or nonlinear function of it, or a condition that reads it; a product with the literal factor 0, such as the installer's geometry-sensitivity probe, is zero and accepted), naming the integrand and the subexpression: `FormCompiler: the integrand '...' is not linear in the test function: ((u * v) * v)` (`test_FormCompiler.cpp`) |
| `installFormulationWithMetadata(...)` | `Systems/FormsInstaller.h` | Same, returning the analysis bridge metadata of the install |
| Global rows: `installFormulation(system, op, {u, lam}, R)` with `mu = TestField(lam, R1, "mu")` | `Systems/FormsInstaller.h`, `Systems/GlobalRowKernel.h` | The row of a global test function is lowered in two parts: its measured terms give the row's Jacobian through element kernels installed matrix-only (one kernel per block, no fused cell kernels), and a `GlobalRowKernel` adds its residual entry, the measured terms with `mu = 1` as a measured 0-form evaluated exactly over each rank's owned cells (`evaluateFunctionalFormsWithQuadratureOf`, the same at any rank count) plus the `.dGlobal()` terms, whose derivatives in the global fields it adds to the matrix. The entry is the residual at the state: assemble with `suppress_constraint_inhomogeneity` (as Newton does) or homogeneous constraints. A global field in the field list needs its row and must enter some row (its column; its own row counts), both checked per `installFormulation` call: a multiplier's `lam * v` and `u * mu` go in one call. The one-field installers refuse a global row |
| `FormInstallOptions` | `Systems/FormsInstaller.h` | `ad_mode` (`Forward`, the forward-mode dual numbers; `Reverse` and `Taylor` are not implemented and refused), `compiler_options` (`SymbolicOptions`), `extra_trial_fields`, `constitutive_laws`, `source_component_tag`, `contributes_to_problem_analysis`, generated-boundary Nitsche trace requests |
| Trial fields of an install | `Systems/FormsInstaller.h` | The fields of the list, the extra trial fields, and the fields of the geometry sensitivity (the mesh displacement, the level-set fields of a cut domain). In an install that contributes to the problem analysis, a `StateField` of an unknown that is none of them is refused, naming the term that holds it: its Jacobian columns would be dropped. A value held fixed during the solve is data (`frozen()`, `FormExpr::discreteField`); a `StateField` of a prescribed field is data too. Measurement installs (`contributes_to_problem_analysis = false`: residual-work channels, diagnostic operators) are assembled for their vectors and are not checked |
| Installer errors | `Systems/FormsInstaller.h` | Name the public entry (`installFormulation: ...`), the term and the fields concerned |
| `FormInstallOptions::recordConstitutiveLaw(law)` | `Systems/FormsInstaller.h` | `implemented/expert`; records a constitutive law (`analysis::ConstitutiveLawMetadata`, e.g. `analysis::dynamicViscosityMetadata(u, mu)`) in the formulation record of the install, beside the laws the form scan finds |
| `installStrongDirichlet(system, bcs)` | `Systems/FormsInstaller.h` | Strong constraint installation |
| `systems::installedRow(system, op, field)`, `InstalledRow::text()` | `Systems/SystemManifest.h` | The row of `field` in operator `op` as installed, for tests and reports (it writes no log line): the integrand of each compiled term of the kernels with that test field, with its slot, trial field, form and measure as the form IR dump prints them (`dx`, `ds(3)`, `dI(7)`, `dCutVolume(7,Negative)`, ` dt^k`), a global row's measured and `dGlobal` terms, the fields of its Jacobian blocks (kernels and formulation records) and the fields it reads as data only (`lagged`, `previous`, prescribed). `text()` prints `row u of operator op`, `jacobian: u, w`, `data: p` and the term lines |
| `installMixedBilinear(...)` | `Systems/FormsInstaller.h` | Explicit bilinear block installation |
| `installMixedLinear(...)` | `Systems/FormsInstaller.h` | Explicit linear block installation |
| `installMixedFormIR(...)` | `Systems/FormsInstaller.h` | Expert precompiled IR installation |
| `FormCompiler::compile*`, `compileMixed(...)` | `Forms/FormCompiler.h` | Expert compile-without-install workflows |
| `FormIR`, `MixedFormIR`, `FormKernels` | `Forms/*IR.h`, `Forms/FormKernels.h` | Expert IR/kernel surfaces |
| `trySplitAffineResidual(...)` | `Forms/AffineAnalysis.h` | `implemented/expert`; splits an affine residual into bilinear and linear parts |

### Formulation Services

Status: `implemented/public` for `FormulationBuilder` and `FieldBinding`;
the rest `implemented/expert`. Namespace `systems`.

| Vocabulary | Header | Notes |
|------------|--------|-------|
| `FormulationBuilder(system, operator_tag, base_options)` | `Systems/FormulationBuilder.h` | One set of install options for a module; adds the operator when missing |
| `F.symbolicTangent()`, `F.configure(ale)`, `F.recordConstitutiveLaw(law)` | `Systems/FormulationBuilder.h` | Option changes, effective in call order |
| `F.multiplierLowering(MultiplierLowering::Auto \| InMatrix \| Bordered)`, `FESystem::requestMultiplierLowering(lowering, requester)`, `SetupOptions::multiplier_lowering`, `FESystem::multiplierLowering()` | `Systems/FormulationBuilder.h`, `Systems/MultiplierLowering.h`, `Systems/FESystem.h` | How global multipliers reach the linear algebra, chosen at setup; a formulation's request overrides `Auto`, and conflicting requests or options throw. `Auto` is `InMatrix` (every global row and column in the matrix). `Bordered` (D54, LM2), the route for backends with a fixed node layout and the one the Application takes with FSILS, keeps the global DOFs out of the matrix: see the bordered lowering row below |
| `MultiplierLowering::Bordered`, `FESystem::hasBorderedGlobalFields()`, `borderedGlobalValues()`, `setBorderedGlobalValues(values)`, `globalFieldValues(field, state)`, `BorderedGlobalSplitView`, `BorderedGlobalReadView`, `makeStateReadView` | `Systems/FESystem.h`, `Systems/BorderedGlobalViews.h` | The bordered lowering: the global fields stay out of `dofHandler()` (numbering, partition, field map, sparsity, backend vectors); their DOFs follow the field DOFs (`fieldDofOffset` of a global field is past `getNumDofs()`) and their values live in the system. Assembly sends the field entries to the backend and the global rows and columns to `borderedCoupling()` (B, Ct, D and g): each entry is the exact sum of its cells' contributions over all ranks, rounded once, and Newton takes the Schur products Ct z exactly too, so neither depends on the partition or the DOF numbering. Newton solves them with the explicit bordered Schur correction for any D, D = 0 or a stabilized multiplier's invertible D (one Krylov solve per global DOF and iteration). The values keep a history beside TimeHistory's (`borderedGlobalHistoryValues(k)`, `borderedGlobalRates()`, `initializeBorderedGlobalState`): `commitTimeStep` shifts it and commits the first-order generalized-alpha rate; `beginTimeStep(reset)`, `rollbackAuxiliaryState` and the rollbacks of a rejected step restore the committed values and drop the step's rates. The time loop moves it with the field history for Backward Euler, BDF2 (with its theta starter), the theta method and first-order generalized alpha (predictor, stage, endpoint, rate, first rates from the PDE or the history) and refuses other schemes with bordered global fields. `SystemStateView::bordered_global_values` names the bordered values of a state other than the iterate (the explicit part of a theta step). The values travel in the auxiliary checkpoint (line search, rollbacks); the external-state outer loop measures their change but its dynamic relaxation is refused with them, and Newton's step-tolerance norm leaves them out, as it does the auxiliary unknowns. `globalFieldValues` reads a global field under either lowering. Setup refuses a gauge-type multiplier (its row the only anchoring of a constant mode, so the field block is singular: a mean-zero pressure, a pure-Neumann mean value) and monolithic auxiliary unknowns, each for now |
| `F.install(fields, residual)` | `Systems/FormulationBuilder.h` | `installFormulation` with `F.options()` |
| `F.residual(R)`, `inferInstallFields(system, R)` | `Systems/FormulationBuilder.h` | Installs `R` with the fields it implies: the fields of its test functions as the field list, and every other unknown whose StateField it holds as an extra trial field (both in registration order); a test function without a field, or a residual without one, is refused |
| `F.installGroup(fields, residual, FormulationGroup{...})` | `Systems/FormulationBuilder.h` | A separate kernel group with a copy of the options changed by `source_component_tag`, `extra_trial_fields`, `ale`, or dropped trace requests |
| `F.registered(ContactLineDomain)` | `Systems/FormulationBuilder.h` | Registers a generated contact-line marker with the system and returns the domain; `F.install`/`F.installGroup` register the generated boundary subsets of their residual |
| `F.certifyGeneratedBoundaryNitscheTraces(bindings, marker, ratio)` | `Systems/FormulationBuilder.h` | `implemented/expert`; trace-certificate requests on a cut volume |
| `F.record(quantity)`, `F.record(field)` | `Systems/FormulationBuilder.h` | A column of the system's scalar history (`post::record`): a named quantity or a scalar global field; installs nothing |
| `F.quantity(name, kind, form[, owner])` | `Systems/FormulationBuilder.h` | Declares a quantity of the formulation, a measured 0-form (a sum of dx, ds, dI, dL or dCutVolume integrals with no test or trial function; dS is rejected), and returns its `Quantity` handle; nothing is installed; the owner defaults to the operator |
| `Quantity`, `quantity(name, kind, measured_form)` | `Systems/FunctionalForms.h` | The one handle of a functional (design 10, M1): name, kind and measured 0-form, checked once. The same handle is declared (`F.quantity`) or drives an auxiliary model (`FESystem::auxiliaryInput`); a quantity that is only an input may be unnamed |
| `declareFunctionalForm(system, FunctionalFormDeclaration)`, `functionalForms(system)`, `FunctionalKind` (`Stored`, `Power`, `DissipationRate`, `Measure`, `Integral`) | `Systems/FunctionalForms.h` | The system's declared functionals, in declaration order; declared before setup, names unique. `Integral` is any other integral of the state, e.g. an outlet's flow rate |
| `F.perBoundaryFunctional(BoundaryFunctionalFormDeclaration)`, `declareBoundaryFunctionalForm(system, ...)`, `boundaryFunctionalForms(system)`, `boundaryFunctionalForm(declaration, boundary, contact_lines, active_boundary_subsets)`, `boundaryFunctionalName(declaration, boundary)`, `BoundaryFunctionalMeasure` (`ContactLines`, `ActiveBoundarySubset`) | `Systems/FunctionalForms.h` | A functional of every boundary an interface meets, stated by its integrand (no measure; one for every boundary and/or one per boundary marker) and integrated by the evaluator over the boundary's contact lines (dL) or its part on the active side (ds) in the geometry snapshot (`systems::declaredBoundaryFunctionalForms`); named `catalogueEntryName(boundary_entry + quantity, prefix, b)`, the declared `boundary_entry` holding `{}` for the boundary marker (for example `"wall.{}."` gives `<prefix>wall.<b>.<quantity>`) |
| `evaluateFunctionalForms(system, forms, state, comm[, cut_context])`, `evaluateDeclaredFunctionalForms(system, state, comm[, cut_context])`, `FunctionalFormValue` | `Systems/FunctionalFormEvaluator.h` | Collective values of measured 0-forms over `dx`, `ds`, `dCutVolume`, `dI`, `dL` and generated `ds` (cut rules from the cut context, for a generated interface its authoritative snapshot; a volume rule marked full-cell equivalent, whose measure is its parent cell's, is integrated with the cell rule of the primary field at no minimum order, `QuadratureFactory::cell_rule`), interpreted; every quadrature term is summed exactly over all ranks, so `value` and `absolute_mass` are the same at any rank count. Over the same points `point_count` counts the points of every integral of the form (a point of two integrals counts once for each), exactly; for a form of one integral (`isSingleIntegral`) `maximum` is the largest value of its integrand, its sign applied: -infinity when there is no point, NaN when the integrand is NaN at any point, +0 for a zero, reduced with one `collectiveMaxDoubles`; empty for a form of more than one integral. For a form of one integral `sign_counts` (`PointSignCounts`) is its sign census: the numbers of its points at which its integrand, its sign applied, is above zero and below zero (threshold counts at zero of `post::ReductionEvaluator::accumulateThreshold`, unweighted; a zero of either sign or NaN counts in neither), reduced exactly with the sums; empty for a form of more than one integral. All are the same at any rank count; `dS` is not evaluated |
| `F.workChannel(suffix, {WorkChannelPart{...}, ...})` | `Systems/FormulationBuilder.h` | Installs a residual-work channel on operator `<operator>_<suffix>`: one install per part with the builder's options, outside the problem analysis, trace requests dropped unless the part keeps them |
| `F.diagnostics()`, `F.diagnostic(set, operator, fields, form[, options])` | `Systems/FormulationBuilder.h` | The system's diagnostic registry; installs an opt-in diagnostic operator with the builder's options, as a measurement outside the problem analysis (`contributes_to_problem_analysis = false`) |
| `LogRecord(owner, message[, level])` with `.text`, `.quoted`, `.integer`, `.fixed`, `.general(key, value)`; `logRecord(record)`, `F.log(record)` | `Core/LogRecord.h`, `Systems/FormulationBuilder.h` | A log line as data: `<owner>: <message> key=value key='value' ...`, the keys in order and each value's format declared; printed by FE at the point that states it |
| `DiagnosticRegistry::declareSet`, `enabled`, `install`, `operators`; `diagnosticRegistry(system)`, `findDiagnosticRegistry(system)` | `Systems/DiagnosticRegistry.h` | Opt-in diagnostic operators, switched on by environment names, installed with the formulation's options; one registry per system, shared by its formulations (a set declared again with the same switches keeps its operators) |
| `resolveALEBinding(system, ALEBindingOptions)`, `ALEBinding::configureInstallOptions` | `Systems/ALEBinding.h` | A coupled mesh displacement and its derived velocity, w = dd/dt (the only mesh motion); sets geometry sensitivity and extra trial fields |
| `movingDomain(system, d[, MovingDomainOptions])`, `movingDomain(system, ALEBindingOptions)`, `findMovingDomain(system)`, `MovingDomain::binding()` | `Systems/ALEBinding.h` | Declares once, before setup, that the domain moves with the vector unknown `d` (x = X + d; the second form takes the displacement the options name, registering it when they ask): the current configuration becomes the assembly frame of a system on a native mesh (`FESystem::setAssemblyConfiguration`; a system on a mesh access keeps the coordinates the access gives), `d` and its derived mesh velocity are bound (`resolveALEBinding`, coupled displacement), and every later `installFormulation` on the system differentiates its geometry in `d` (MeshMotionUnknowns, the declaration's tangent path) with `d` added to its trial fields, as `configure(ale)` does for one builder. An install keeps its geometry constant with `FormInstallOptions::moving_domain_geometry = false` (`F.freezeGeometryInTangent()`: no mesh-displacement columns, the integrals still in the moving assembly frame), e.g. a mesh-motion equation on the reference mesh; an install whose geometry sensitivity is set explicitly is left as it is. Navier-Stokes declares it with ALE and the mesh-motion modules install geometry-constant; the Application builds the system on the reference configuration and reads no deck key for the frame (D64 item 7) |
| `normalRateRelation(d, marker, r_id, r, gamma_N, owner)`, `normalRateRelationRow(d, r, psi, gamma_N, n, Gamma)`, `requireNormalRateRelationsConsumable(system, consumer)`, `addNormalRateRelationConsistency(system, d, R, kappa, grad(q), psi)`, `normalRateRelationMarkers(system[, d])` | `Systems/MeshBoundaryKinematics.h` | One boundary relation (dt d - r).n = 0 on a marker, r any mesh-dimensional vector unknown (target kind `MeshNormalBoundaryTargetKind::RelatedFieldNormal`): the kinematic condition of a fitted free surface, w.n = u.n with u the fluid velocity, or a mesh following the normal velocity of a wall that has an equation of its own (`MeshBoundaryKinematics.NormalRateRelationTiesTheMeshRateToAWallVelocity`). Its owner declares it (`declareMeshNormalKinematics`) and installs its Nitsche row int (gamma_N/h_n)((dt d - r).n)(psi.n) on the rows of d; the operator of d with flux kappa grad(q) checks it can take the relations (q = dt d, literal kappa with gamma_N > 2 kappa, no normal constraint of its own there) and adds R - (kappa (grad(q) n).n (psi.n)).ds(marker) on each relation marker, so the boundary equation reduces to the relation. Each term stays in the kernel of the operator that states it |
| `FESystem::setAssemblyConfiguration(cfg)` | `Systems/FESystem.h` | The constructor's coordinate configuration, chosen before setup on a system with a native mesh |
| `resolveMeshDisplacementBinding(...)` | `Systems/MeshDisplacementBinding.h` | Mesh-displacement unknown of a mesh-motion module |
| `FESystem::attachment<T>()`, `findAttachment<T>()` | `Systems/FESystem.h` | Per-system storage of a component that extends the system, one per type |
| `collectiveExactSum(...)`, `collectiveExactSums(...)`, `ExactAccumulator` | `Systems/SystemCollectives.h`, `Systems/ExactAccumulator.h` | Sums that are bitwise identical at any rank count |
| `CollectiveCommunicator`, `collectiveSumDouble`, `collectiveMin/MaxDouble`, `agreeOnLocalPhase(...)` | `Systems/SystemCollectives.h` | Collective reductions and agreed failure of rank-local phases |

### Level-Set Interface Certificates

Status: `implemented/expert`. Namespace `interfaces`.

| Vocabulary | Header | Notes |
|------------|--------|-------|
| `planarWallEvidence(system, wall, normal)` | `Interfaces/ContactLineGeometryCertificate.h` | Every owned wall face is a first-order plane with the configured normal, reduced over the communicator |
| `certifyContactLineRules(system, context, check)` | `Interfaces/ContactLineGeometryCertificate.h` | Contact rules are codimension-two, aligned with the wall, and transverse to it |
| `certifyContactLineRulesCollectively(...)` | `Interfaces/ContactLineGeometryCertificate.h` | The same with the failure agreed over the ranks |
| `ContactLineGeometryCheck`, `kContactLineAlignmentTolerance`, `kContactLineMinimumTransverseSine` | `Interfaces/ContactLineGeometryCertificate.h` | Check data and tolerances |

### Symbolic Differentiation and AD

Status: `implemented/public` for normal residual-to-Jacobian workflows and
`implemented/expert` for direct symbolic differentiation helpers.

| Vocabulary | Notes |
|------------|-------|
| Residual form to Jacobian | Forward-mode dual evaluation in nonlinear kernels (`ADMode::Forward`), or the symbolic tangent with `use_symbolic_tangent` |
| `derivative(form, u, w)` | `implemented/public` (`Vocabulary.h`); the Gateaux derivative `d/de form(u + e w)` at `e = 0` in the field of the StateField `u`: with a measured 0-form (an energy `Pi`) and `w = v` the residual `dPi/du[v]`, with `w = u` the rate of a dissipation potential (`2 D` for a quadratic one). Every StateField of the field varies; its frozen values (DiscreteField, `frozen()`), test functions, other fields and the geometry are held fixed. Simplified (zero terms dropped); refused for a variable that is not a StateField, a Constitutive call (write the law as a FormExpr) and a form that does not depend on the field |
| `derivative(form, {{u, v}, {lam, mu}})` | The sum over the pairs, the stationarity (KKT) residual of a Lagrangian, with D54 multipliers and `.dGlobal()` terms; fields the form does not depend on drop out |
| `systems::derivative(form, U[, w])`, `systems::derivative(form, {U, Lambda})` | `Systems/FieldBinding.h`; the same for `BoundUnknown`s, `w` defaulting to `U.test` |
| `frozen(e)` | `implemented/public` (`Vocabulary.h`); `e` at the current iterate, held fixed in the Jacobian: every StateField becomes the DiscreteField of the same field, space and name (data to the dual numbers and the symbolic tangent), so `frozen(u)` is the tree `FormExpr::discreteField(u_id, V, "u")` and its kernels. Picard convection `advect(frozen(u), u)`, a frozen stabilization parameter `frozen(tau(u))`, or `(u - frozen(u)) * v` (a residual zero to round-off, the mass matrix as Jacobian). Refused for a TrialFunction, a test function, an integral and a current-configuration geometry terminal |
| `differentiateResidual(...)` | Symbolic residual differentiation helper |
| `directionalDerivativeWrtField(expr, field, w[, discrete_fields_vary])` | Directional derivative helper; field-bound test functions keep their binding |
| `directionalDerivativeWrtNormal(...)`, `directionalDerivativeWrtSpatialCoordinate(...)` | Geometry directional derivatives used by the symbolic geometry tangent |
| `differentiateResidualHessianVector(...)` | Hessian-vector helper |
| `differentiateWrtAuxiliaryOutput(...)` | Auxiliary-output sensitivity helper |
| `simplify(...)`, `extractTermsReferencing(...)` | Symbolic utility helpers |
| `checkSymbolicDifferentiability(...)`, `canDifferentiateSymbolically(...)` | Validation helpers |

What the Jacobian linearizes is stated by the symbols: it differentiates
every StateField of a trial field of the install (the field list, the extra
trial fields and the geometry-sensitivity fields), and treats DiscreteFields
and `frozen()` values as data. In the installed forms of the code base
(audit of 2026-10-30) every DiscreteField reads a prescribed field (the
prescribed level-set velocity, the semi-implicit free-surface reference
velocity) or sits in a functional; the StateFields of unknowns outside an
install's trial fields are in the free-surface residual-work channels and
the Navier-Stokes free-surface diagnostic operators, which are assembled for
their vectors only. `SymbolicOptions::simplify_expressions`,
`exploit_sparsity` and `cache_expressions` are read nowhere.

### Auxiliary Coupling, Functionals, and Derived Results

Status: `implemented/public` for named authoring helpers; slot references are
`implemented/internal`.

| Vocabulary | Notes |
|------------|-------|
| `AuxiliaryInput(name)` | Preferred named auxiliary input reference |
| `AuxiliaryOutput(name)` | Preferred named auxiliary model output reference |
| `AuxiliaryOutput(instance, name)` | Instance-qualified auxiliary model output |
| `AuxiliaryState(name)` | `implemented/expert`; raw auxiliary state access; `BoundaryConditionManager::apply` rejects it in a residual |
| `AuxiliaryInputSlot(slot)`, `AuxiliaryOutputSlot(slot)` | `implemented/internal`; post-resolution slot references |
| `FormExpr::auxiliaryStateRef(slot)` | `implemented/internal`; slot reference |
| `FESystem::auxiliaryInput(quantity, schedule)`, `inputFunctional(quantity)` | Registers a quantity of one integral, `inner(u, n).ds(outlet)`, `integrand.ds(BoundaryDomain)` or `integrand.dx()`, as an auxiliary input, through the record `inputFunctional` lowers it to (`forms::boundaryFunctional(form, name)`, or the cell functional `domainIntegral` registers); dI, dL, dCutVolume and sums are refused by name; the handle converts to a `FormExpr` |
| `FESystem::boundaryIntegral(BoundaryFunctional, schedule)`, `boundaryIntegral(integrand, marker, ...)` | Registers a boundary (or, with `is_domain_functional`, cell) integral as an auxiliary input; the handle converts to a `FormExpr` |
| `systems::aux::model(name, [](ModelFacade& m) { ... })` | 0D model DSL: `m.input`, `m.state`, `m.params`, `m << ddt(X) == rhs`, `m << alg(Z) == g`, `m << out("y") == e` |
| `FESystem::deploy(use(model).name(...).boundary(m).monolithic().params(...).bind(...))` | Deployed model; `handle.output(name)` is a `FormExpr` |
| `BoundaryFunctional`, `boundaryFunctional(measured_form, name)` | Boundary/domain functional definition (integrand plus marker; no measure); `boundaryFunctional` reads it from one exterior-boundary integral and throws for anything else |
| `BoundaryFunctionalResults` | Runtime functional output container |
| `compileBoundaryFunctionalKernel(...)` | `implemented/expert`; compiles a scalar integrand to a cell or boundary-face functional kernel |
| `FunctionalAssembler::assembleCutVolumeScalar(kernel, cut_context, marker, side)`, `assembleGeneratedInterfaceScalar(kernel, cut_context, marker)`, `assembleCutVolumeMultiple(kernels, cut_context, marker, side)`, `assembleGeneratedInterfaceMultiple(kernels, cut_context, marker)` | `implemented/expert`; a functional kernel on the cut context's volume rules, or on its interface, contact-line or active-boundary rules, of one marker, on owned parent cells; the caller reduces. The `Multiple` forms evaluate several kernels in one pass over the same rules, each on the one context prepared for the union of their requirements, one value per kernel (a kernel that reads moving-domain data has a pass of its own; on interface rules the kernels all read one trace or all read both) |
| `FESystem::addFunctionalKernel(tag, kernel)`, `evaluateFunctional(tag, state)` | `implemented/expert`; evaluates a compiled functional on a state |
| `post::record(system, quantity \| field \| input, name)`, `post::recordAuxiliaryState(system, instance, state)`, `post::recordAuxiliaryOutput(system, instance, output)`, `post::ScalarHistoryWriter(system, path, comm)` | The scalar history (design 10, M2; `PostProcessing/ScalarHistory.h`): the columns a formulation records (named quantities summed exactly, scalar global fields read on their owner, auxiliary inputs, committed states and outputs of single-entity instances), written by a step participant as `step,time,<column>,...` with one row per accepted step, each number the shortest decimal that reads back to it; for the same states the file is the same at any rank count. The Navier-Stokes and Poisson outlets record their flow rate, 0D states and outlet pressure (or flux); the Application writes `scalar_history.csv` in the results folder when the deck sets `<Write_scalar_history>` |
| `post::DerivedResultBuilder(name).scope(...).policy(...).shape(...).expression(expr).build()` | Derived output field from a `FormExpr` (cell average, patch average, L2 projection, ...), added with `FESystem::addDerivedResult` |
| `FormExpr::boundaryIntegral(...)` | `implemented/internal`; legacy boundary-functional symbol, rejected by `BoundaryConditionManager::apply` |
| `FormExpr::boundaryIntegralRef(slot)` | `implemented/internal`; legacy slot reference |

Legacy `boundaryIntegralValue`/`boundaryIntegralRef` terminology is superseded
by `AuxiliaryInput`/`AuxiliaryInputSlot`. `BoundaryFunctional` takes an
integrand and a marker; a functional stated as a measured form
(`FunctionalForms.h`), with interface, contact-line, or cut-volume integrals,
is evaluated by `evaluateFunctionalForms` (`FunctionalFormEvaluator.h`).

### Constitutive Vocabulary

Status: `implemented/public` for calls and indexed outputs; state byte-offset
terminals are `implemented/internal`.

| Vocabulary | Notes |
|------------|-------|
| `constitutive(model, input)` | Unary constitutive call |
| `constitutive(model, {inputs...})` | N-ary constitutive call |
| `constitutive(model, a0, a1, ...)` | Variadic n-ary helper |
| `ConstitutiveCall::out(i)`, `output(i)`, `expr()` | Indexed multi-output selection; `expr()` or the implicit conversion gives output 0 |
| `FormExpr::constitutiveOutput(call, i)` | Lower-level multi-output selection |
| `ConstitutiveModel::evaluate*` | Real and dual constitutive evaluation hooks |
| `outputCount()`, `outputSpec(i)`, expected input metadata | Constitutive metadata |
| `stateLayout()`, `stateVariables()`, `stateSpec()` | Constitutive state layout metadata |
| `parameterSpecs()` | Constitutive parameter metadata |
| `inlinable()` | Inlinable models are required by the symbolic tangent |
| `law(name, input_kind, output_kind, body, metadata)`, `law(name, signature, body, metadata)` | `Constitutive/ExpressionLaw.h`; a law written as forms (`constitutive::FormLaw`): `body(inputs, dim)` returns the output expression, a call `mu(gamma)` is a constitutive node that setup expands into the body's tree, so the symbolic tangent and the strict JIT see the law; no pointwise evaluation; `kindId()` hashes `name`. `isochoricNeoHookeanPK1` and `newtonianViscosity` are written this way; `carreauYasudaViscosityLaw` is the opt-in forms twin of the Carreau-Yasuda class |
| `materialStateOldRef(offset_bytes)` | `implemented/internal`; byte-offset state terminal |
| `materialStateWorkRef(offset_bytes)` | `implemented/internal`; byte-offset state terminal |
| Inlined local update | An inlinable model's state update writes its work slot before the integrand is evaluated. An output that reads back a slot its own expansion writes is given the update expression when the model is inlined, so the value is the slot's and the tangent (automatic, symbolic or compiled) carries the update's derivative: for `a_work = a_old + dt u` the P0 row `int a_work v` has the tangent `V dt` (`test_ConstitutiveModel.cpp`). An update that reads a work slot of its own expansion, read back by an output, is refused in a residual, whose tangent would omit that dependence |

Named material-state vocabulary is not implemented. Public form code should not
need to author raw byte offsets.

### Finite Deformation

Status: `implemented/public` helper header, namespace
`forms::finite_deformation`.

`Forms/FiniteDeformationForms.h` provides finite-deformation kinematic helpers:

| Vocabulary | Notes |
|------------|-------|
| `deformationGradient(u[, dim])` | `F = I + grad(u)` |
| `deformationGradientVariation(du)` | Variation of `F` |
| `finiteDeformationDimension(u[, dim])` | `dim` when given (1, 2 or 3), otherwise the topological dimension of `u`'s space; throws for another `dim` and, without one, when `u` is not a field symbol |
| `inverseDeformationGradient(F)` | `F^{-1}` |
| `inverseTransposeDeformationGradient(F)` | `F^{-T}` |
| `rightCauchyGreen(F)`, `leftCauchyGreen(F)` | `C` and `b` |
| `greenLagrangeStrain(F)`, `almansiStrain(F)` | Strain measures |
| `kinematics(u[, dim])` | Bundled `F`, `J`, `Finv`, `FinvT`, `C`, `b`, `green_lagrange`, `almansi` |
| `linearizeKinematics(u, du)` | Bundled variation expressions |
| `jacobianVariation(F, dF)` | Variation of `det(F)` |
| `inverseVariation(F, dF)` | Variation of `F^{-1}` |
| `rightCauchyGreenVariation(F, dF)` | Variation of `C` |
| `leftCauchyGreenVariation(F, dF)` | Variation of `b` |
| `greenLagrangeVariation(F, dF)` | Variation of Green-Lagrange strain |
| `almansiVariation(F, dF)` | Variation of Almansi strain |
| `scalarCurrentGradientFromReferenceGradient(...)`, `scalarReferenceGradientFromCurrentGradient(...)` | Reference/current scalar gradient transforms |
| `vectorCurrentGradientFromReferenceGradient(...)`, `vectorReferenceGradientFromCurrentGradient(...)` | Reference/current vector gradient transforms |
| `pushForwardVector(...)`, `pullBackVector(...)` | Vector frame transforms |
| `contravariantPiolaPushForward(...)`, `covariantPiolaPushForward(...)` | Piola transforms |
| `nansonMeasureVector(...)`, `nansonMeasureVectorVariation(...)` | Surface measure transforms |
| `pk1InternalVirtualWorkDensity(...)` | Legacy mechanics shortcut; prefer writing the density explicitly in physics modules |
| `initialStressGeometricStiffnessDensity(...)` | Legacy mechanics shortcut; prefer writing the density explicitly in physics modules |

### Moving Frame

Status: `implemented/public` helper header.

`Forms/MovingFrameForms.h` builds the terminals of a named, prescribed moving
reference frame from named runtime parameters
`frame.<name>.<quantity>_<x|y|z>`, which the system resolves to their own
slots at setup like any `FormExpr::parameter`, so they never alias another
parameter (the fixed slots 0-14 of the old layout read whatever parameters
held them):

| Vocabulary | Notes |
|------------|-------|
| `movingFrameParameterNames(frame)`, `movingFrameParameterName(frame, quantity, axis)` | The 15 parameter names of a frame: `origin`, `linear_velocity`, `angular_velocity`, `linear_acceleration`, `angular_acceleration`, each `_x`, `_y`, `_z` |
| `frameVectorParameter(frame, quantity)` | The vector of a frame quantity's three parameters |
| `frameOrigin(frame)`, `frameLinearVelocity(frame)` | Translational frame data |
| `frameAngularVelocity(frame)` | Angular velocity |
| `frameLinearAcceleration(frame)`, `frameAngularAcceleration(frame)` | Acceleration data |
| `frameVelocityAtCurrentCoordinate(frame)` | Rigid-frame velocity at `currentCoordinate()` |
| `frameAccelerationAtCurrentCoordinate(frame)` | Rigid-frame acceleration at `currentCoordinate()` |
| `relativeMeshVelocity(frame)` | `meshVelocity() - frameVelocityAtCurrentCoordinate(frame)` |
| `MovingFrameFormTerminals`, `movingFrameTerminals(frame)` | Bundled helper terminals |

### Cut Cell

Status: `implemented/public` helper header, unless noted.

`Forms/CutCellForms.h` provides parameter-slot terminals for cut-cell and
embedded-boundary formulations, and the facet terms of cut-cell stabilization
(ghost penalty):

| Vocabulary | Notes |
|------------|-------|
| `CutCellParameterSlots` | Slot layout constants |
| `cutVolumeFraction()` | Cut-cell volume fraction |
| `cutSideIndicator()` | Side/phase indicator |
| `cutInterfaceNormal()` | Physical unit normal at each cut-interface quadrature point, also available as `cutCellTerminals().interface_normal` |
| `cutRuleNormal()`, `cutEmbeddedNormal()` | Constant normal metadata taken from the first sample, in the rule's coordinate frame |
| `cutStabilizationScale()` | Stabilization scale of the cut cells next to a facet; zero away from cut cells |
| `cutMeasureSensitivity()` | Measure sensitivity |
| `cutNormalSensitivity()` | Normal sensitivity vector |
| `cutQuadratureWeightSensitivity()` | Quadrature-weight sensitivity |
| `CutCellFormTerminals`, `cutCellTerminals()` | Bundled helper terminals |
| `cutAdjacentFacetJump(e)`, `cutAdjacentFacetAverage(e)` | `jump(e)` and `avg(e)` |
| `cutAdjacentFacetGradientJump(e)`, `cutAdjacentFacetNormalGradientJump(e)` | `jump(grad(e))` and its `n(-)` component |
| `cutAdjacentFacetHessianJump(e)`, `cutAdjacentFacetSecondNormalDerivativeJump(e)` | `jump(hessian(e))` and its `n(-) n(-)` component |
| `cutAdjacentFacetIntegral(e, marker[, side])` | `.dS(marker[, side])`; the marker-less overload is deleted |
| `ghostPenalty(p, q, k, coefficient, stiffness, facets)` | Burman's ghost penalty `sum_{j<=k} coefficient h^(2j+1)/stiffness [d^j p][d^j q] dS(facets)`, h = `avg(hNormal())`, `[d^1]` the gradient jump, `[d^2]` the second-normal-derivative jump; k = 1 or 2 (the order of the space of p), one facet integral per order; an invalid `stiffness` leaves the terms undivided. Navier–Stokes writes its cut pressure penalty as `ghostPenalty(p, q, k, 0.01 gamma_p, mu + rho h^2/dt + eps, L.cutFacets())` |
| `cutCellParameterCount(...)`, `cutCellParametersForRule(...)`, `cutSideIndicatorValue(...)` | `implemented/internal`; fill the parameter slots from a cut rule |

### Solver Structure

Status: `implemented/public`.

| Vocabulary | Header | Notes |
|------------|--------|-------|
| `FieldSpec::solver_role` (`SolverRole::Primary`, `SolverRole::Constraint`), `FieldSpec::solver_block` | `Systems/FieldRegistry.h` | The part an unknown plays in a split solve: primary (velocity, displacement, level set, extension) or constraint (pressure); unset is primary. `solver_block` names the merged block a group of fields forms under a split solve, when the field is the first of the group that states one. A reuse through `FieldBinding::unknown` states what the first registration left unset (`FESystem::stateFieldSolverRole`); a contradicting statement throws |
| `FormulationBuilder::tag(label, term)`, `tagged(label, test_field)` | `Systems/FormulationBuilder.h` | A term recorded under a work-channel label and returned unchanged, so a residual summed through `tag()` is the residual without it; `tagged` is the `sumOf` left fold of a label's terms in one test field's row, in tag order. A tagged term holds the test function of one field. The recorded term is the installed one: `install`, `residual` and `installGroup` refuse a residual that holds a tagged term with sign -1 (`R - F.tag(l, a)` installs `-a`; write `R + F.tag(l, -a)`), inside a product or function, or more often than it was tagged, and `workChannel` refuses while a tagged term is installed fewer times than tagged, naming the label and the row; nothing of this enters the trees or the logs (`test_FESystem.cpp`) |
| `systems::deriveBlockLayout(system, BlockLayoutRequest{split_by_role, name_saddle_pair})` | `Systems/SystemSetup.h` | The solver block layout of a set-up system: one block per unknown field of `fieldMap()`, or, with `split_by_role`, the primary run merged into a `PrimaryField` block and the constraint run into a `ConstraintField` block (momentum 0, constraint 1) when the constraint fields follow all primary fields and one run has several fields; a merged block takes the first `solver_block` its fields state, else their names joined by `+`. `name_saddle_pair` names the first primary and the first constraint field of an unmerged layout. The Application asks for the split under FSILS BlockSchur |

### Solver Extensions (D64 item 12)

Status: `implemented/public`.

| Vocabulary | Header | Notes |
|------------|--------|-------|
| `systems::DiagnosticOperatorHandle{set, tag}`, `DiagnosticRegistry::handle(set, tag)`, `installedOn(system)` | `Systems/DiagnosticRegistry.h` | A diagnostic operator held by a consumer instead of its name; a formulation may declare a handle whose operator it installs only on request |
| `DiagnosticRegistry::declare(set, declaration)`, `findDeclaration<D>()`, `systems::findDiagnosticDeclaration<D>(system)` | `Systems/DiagnosticRegistry.h` | A typed view of the operators of a set, recorded by the formulation and found by its type; an equal declaration recorded again (by another formulation of the system) is kept once |
| `analysis::ConstraintRangeDeclaration` | `Analysis/ConstraintRangeCertificate.h` | The fields (primary, scalar constraint) and diagnostic operators of the constraint-range certificate of a saddle-point pair: constraint work, two potential-work parts and their sum, the certified load, the balance, and the pair `[0, G; G^T, 0]` |
| `analysis::RowContributionDeclaration` | `Analysis/RowContributionObserver.h` | The diagnostic operators whose contributions to the rows of one field are sampled, with the names of that field and of the field it couples to |
| `timestepping::NewtonExtensions`, `NewtonOptions::extensions` | `TimeStepping/NewtonSolver.h` | The extensions of a Newton solve, installed by its caller, the same on every rank in the same order (checked before any extension collective) |
| `NewtonExtension` (`id`, `storageOrder`, `allocate`, `refreshStorage`, `beginSolve`), `NewtonExtensionStorage`, `NewtonStorageContext` | `TimeStepping/NewtonSolver.h` | What every extension provides: a stable id, storage created before the production Jacobian in storage order and refreshed before or after it, and the start of each frozen solve |
| `NewtonObserver::observe(NewtonObservation&)` | `TimeStepping/NewtonSolver.h` | Reads the constrained residual at each residual assembly, also on rejected line-search trials; the observation offers a production-layout scratch vector, the constrained DOFs, the observer's storage and an `assemble` that writes the solver's assembly diagnostic line. No authority over the iterate |
| `stateSynchronizationPointName(point)` | `TimeStepping/NewtonSolver.h` | The name of a synchronization point in the solver's log lines |
| `NewtonAcceptanceCheck::assess(NewtonAcceptance&)`, `requiresAcceptedObservation()`, `AcceptanceStage` (`InnerConvergence`, `FreshOuterCandidate`, `FrozenCycleAcceptance`), `CertificateDecision{id, status, reason, value, threshold}`, `CertificateStatus` (`Passed`, `Failed`, `Unavailable`), `NewtonReport::certificates` | `TimeStepping/NewtonSolver.h` | Vetoes a converged candidate. Every check runs before the decisions are combined; inner convergence is assessed by the converging solver unless an outer fixed point owns the acceptance, which then assesses its fresh zero-update candidate and its frozen-epoch candidate at the same points as before. `Unavailable` marks missing evidence |
| `NewtonInitializer` (`enabled`, `propose(NewtonInitialization&)`, `apply`, `reportApplied`, `reportConsumed`), `NewtonInitializerLedger`, `NewtonWorkspace::initializer_ledger` | `TimeStepping/NewtonSolver.h` | Proposes a verified correction of named fields of the synchronized current guess; the solver applies it, synchronizes the corrected guess and records the consumption in the workspace ledger, inside a transaction undone on failure. The ledger is restored by the outer rollback and by TimeLoop's attempt and discarded-solve guards |
| `analysis::ConstraintRangeCertificate(declaration, method)`, `ConstraintRangeMethod{observe, max_range_distance, max_constant_field_kkt_distance, initialize_constraint_field, reassemble_each_sample}`, `constraintRangeMethodFromEnvironment()`, `ConstraintRangeStorage`, `findConstraintRangeStorage` | `Analysis/ConstraintRangeCertificate.h` | The static constraint-range certificate of one declaration (none: it samples nothing and says so) as observer, acceptance check (a threshold makes its gate mandatory) and initializer (the least-squares constraint-field correction of the remaining balance); the `SVMP_FE_CONSTRAINT_RANGE_*` controls select observation, distance thresholds, initialization and the per-sample cache policy; the method accepts a `ConstraintRangeRecordVocabulary` for formulation-specific observation labels and scope. The same numerical formatter handles every schema |
| `analysis::NewtonAnalysisMethod{observe_field_residual, observe_row_contributions, constraint_range, row_options}`, `newtonAnalysisMethodFromEnvironment()`, `buildNewtonAnalysisExtensions(system, method)` → `NewtonAnalysisExtensions{extensions, constraint_range}` | `Analysis/ConstraintRangeCertificate.h` | The one step that installs the analysis extensions of a Newton solve: each requested extension with the declaration of the system's formulations it reads, in installation order (field-residual observer, row-contribution observer, certificate as observer, acceptance check and initializer), and the certificate as the handle of its results. The resolved method comes from the environment for the steady and transient solves and is explicit for a probe |
| `NewtonExtensionRecord`, `NewtonExtensionRecords` (`find(owner)`, `set`), `NewtonReport::extension_records` | `TimeStepping/NewtonSolver.h` | The typed results of the extensions of a solve, one per extension, copied with the report. `NewtonReport` itself holds only status, iteration counts, residual norms, the linear and outer-iteration members and the acceptance decisions |
| `analysis::ConstraintRangeReport` (`sampled`, `range`, `constant_field_kkt`, `range_gate`, `constant_field_kkt_gate`, `initializer`), `ConstraintRangeCertificate::record(report)` | `Analysis/ConstraintRangeCertificate.h` | What the certificate records in a report, reached through the certificate |
| `analysis::constraintRangeProbeOptions(op, analysis)`, `ConstraintRangeCertificate::probeEvidence(report, system, constant_field_is_physical, distinct_field)`, `ConstraintRangeProbeEvidence` | `Analysis/ConstraintRangeCertificate.h` | A probe of the certificate at a supplied state (one iteration, entry residual only unless it initializes), and what its consumer reads: the range certificate, the production residual and the constant-field KKT (required when the constant field is a physical mode, the space represents and the constraints preserve the unit field), each checked finite and rank-uniform, with the first failed check |
| `analysis::FieldResidualObserver`, `RowContributionObserver(declaration)`, `fieldResidualObserverSwitchedOn()`, `rowContributionObserverSwitchedOn()` | `Analysis/RowContributionObserver.h` | The field-residual and row-contribution diagnostics as observers, switched on by their environment switches; their log lines are unchanged |

### Dynamic Subscale Closure

Status: `implemented/public`. Header `Forms/DynamicSubscale.h`.

| Vocabulary | Notes |
|------------|-------|
| `dynamicSubscaleForms(DynamicSubscaleInput)` → `DynamicSubscaleForms` | The forms of a residual-based closure whose subscale z is a cell-local field (e.g. `Space(SpaceType::L2, element, order, dim)`, the cell-wise copy of the resolved space) with its own rate and history (dynamic algebraic subgrid scales). Input: the resolved field u_h and its test v, the subscale z and its test w, the rate weight rho (rho `dt(u_h + z)` in the subscale row; default 1; a scalar or a matrix, which the energy law needs symmetric positive semidefinite and identical to the weight of the formulation's coarse rate term), the strong residual without its rate R_s (load included, R = rho dt(u_h) + R_s), the adjoint-applied coarse test operator L* as one entry per coarse test field (e.g. `{-div(2 mu symgrad(v)), -grad(q)}`), and the damping beta. Output, each one top-level `dx()` integral: the coarse correction (z, L*_c) per entry (the constraint coupling among them) and the subscale row (rho dt(u_h + z), w) + (R_s, w) + (beta z, w); `terms()` lists them, `residual()` sums them for the formulation's Galerkin residual, whose rate term acts on the total, `(rho * inner(dt(u_h + z), v)).dx()` (a coarse rate on u_h alone drops (rho dt(z), v): the combined mass loses its kernel (v, -v), which `declareOverlappingFields` refuses, and the energy law fails). The rate terms hold only rho, the derivative and a test function, so the Crank-Nicolson start of BDF2 and the generalized-alpha start-up classify them correctly (`dt` row). Sign convention (once, in the header): the subscale row carries -R and the correction the plus sign against the formal adjoint L*, so first-order (skew) cross terms and the multiplier work cancel and eliminating z gives positive multiplier work; verify a new formulation's signs with its energy law (`analysis::evaluateEnergyIdentity`). Refuses, naming the input: `dt()`, a test function or an integral in R_s, rho or beta; the subscale in R_s or L*; an L* entry without exactly one coarse field's test function, or with the subscale's; repeated entries; mismatched field symbols. The combined rate mass (u_h + z, v + w) is singular when S_K contains the resolved space (every (v, -v)): compatible initial data are required. Tested on advection-diffusion-reaction and a transient constrained field (`test_DynamicSubscaleAdvectionDiffusion.cpp`, `test_DynamicSubscaleSaddlePoint.cpp`: row consistency, energy law on TimeLoop runs, exact Q1 checkerboard Schur ratios, multiplier spectrum, gradient visibility, compiled kernels) |

### Verification Tools

Status: `implemented/expert`. Generic checks a formulation runs in its tests;
none changes a solve.

| Vocabulary | Header | Notes |
|------------|--------|-------|
| `timestepping::DiscreteEnergyLaw` (`pairing`, `energy`, `remainder` over `EnergyLevel{State or Rate, lag}` combinations), `oneLegEnergyLaw(dt1, k)`, `endpointTrapezoidalEnergyLaw(k)`, `generalizedAlphaEnergyLaw(params, k)`, `energyLawForStep(options, step, k, k_prev)` | `TimeStepping/DiscreteEnergyLaw.h` | The algebraic energy identity sum_t w_t (M L_t, R_t) = E_{n+1} - E_n + D_n of one step as data: the G-norm law of a one-leg stencil derived from the integrator's own `dt1` (BDF1, constant-step BDF2), the endpoint-trapezoidal start of BDF2, and the carried-rate generalized-alpha law (d = alpha_f - 1/2, Y = U + k d g, D = 2 k^2 d^3 \|g^{n+1} - g^n\|^2) at a constant step. The only place these identities read scheme parameters |
| `analysis::evaluateEnergyIdentity(law, sequence, step, mass[, work, magnitude])`, `stageWork`, `combineLevels`, `EnergyStateSequence`, `denseSymmetricOperator` | `Analysis/DiscreteEnergyIdentity.h` | Scheme-neutral evaluation of a law on a recorded sequence: E_n, E_{n+1}, D_n, the pairing from the recorded levels (identity defect) and the caller's work minus dissipation at the law's stages (balance defect), both normalized by the magnitudes of the terms |
| `analysis::checkRowConsistency(transient, exact, step, options)`, `ExactDiscreteTrajectory`, `ConsistencyStep{step_start_time, step, previous_steps, stage_map}`, `RowConsistencyOptions{residual_operator, term_operators}`, `installTermOperators(system, prefix, [fields,] terms)` | `Analysis/RowConsistencyHarness.h` | Inserts an exactly representable space-time solution into the state and every history slot through the integrator (`historySlotStoresRate`, the `StageEndpointMap`, no scheme branches), assembles the residual with the integrator's stencil and reports per field max_i \|r_i\| / s_i, s_i the sum over term operators and cells of the absolute element contributions to row i plus, for each level j of the time stencil, those of the terms' time-derivative parts with only a_j kept (the round-off floor at any step length); serial; the BDF2 Crank-Nicolson start (endpoint-averaged residuals) is not representable. `installTermOperators` installs each term on its own fields (`systems::inferInstallFields`: the fields of its test functions, the other unknowns it holds as extra trial fields), so the terms of a several-field residual may each hold one row's test function; with `fields` given, a term holding another field's test function is refused |
| `timestepping::stepIntegrationForStep(options, step, k, k_prev)` → `StepIntegration{integrator, stage_map}` | `TimeStepping/StepIntegration.h` | The integrator and `StageEndpointMap` of a TimeLoop step, built as the TimeLoop builds them (BackwardEuler, BDF2 from step 1, first-order generalized-alpha), so a caller outside FE/TimeStepping reads no scheme parameter |
| `analysis::saddlePointSchurSpectrum(blocks, reference, options)`, `multiplierSchurComplement`, `multiplierSchurSpectrum`, `multiplierSchurRatio`, `SaddlePointBlocks{H, B, C}`, `MultiplierReferenceNorm{K_p, M_p, lambda_m, nu}`, `SchurSpectrumOptions{gauge, mode_count, near_null_tolerance}` | `Analysis/SaddlePointSchurSpectrum.h` | The spectrum of S = B H^{-1} B^T + C against (lambda_m K_p^{-1} + nu M_p^{-1})^{-1} on the quotient by the caller's gauge only (checked to lie in the kernels of S and K_p, so K_p is required with a gauge, at weight zero for a mass-only reference; M_p by its quotient form): every eigenvalue, the weakest modes as mass-mean-free multiplier vectors, the near-null count. Dense and backend-independent (`math::dense_symmetric_eigendecomposition`, O(n^3)): model systems up to about 2000 multipliers |
| `analysis::certifyGradientVisibility(mapping, continuous_basis, local_space, rule)`, `CellLocalScalarSet` (`fromBasis`, `referenceMonomials(dim, degree)`, or any evaluator), `GradientVisibilityCell` | `Analysis/GradientVisibilityCertificate.h` | Per cell c_G,K = min over non-constant q of \|Pi_S grad q\|_K / \|grad q\|_K for the vector copy S_K of a cell-local scalar set, with physical gradients through J^{-T}, c^2, the rank of the gradient-moment matrix (grad q_j, s_a)_K, the minimizing q, and a quadrature-sampled estimate of the multilinear-map bound (min det J / max det J)(min sigma_min / max sigma_max) for vector Q_r copies |

### Generated-State Schedule

Status: `implemented/internal` (decision D64 item 11, D66): the compiled schedule drives the Application's steady and transient solves and the policy of the static-capillary certificate probe (which declares its one frozen-rows refresh and never selects the outer fixed point; its Newton options are the certificate's).

| Vocabulary | Header | Notes |
|------------|--------|-------|
| `timestepping::perStepOnlyGeneratedState()` | `TimeStepping/GeneratedState.h` | `SVMP_CUT_REFRESH_PER_STEP_ONLY` (default off): a transient solve refreshes its generated state once per step, without the outer fixed point (it changes Newton's fixed point) |
| `timestepping::outerFixedPointPreset(solve, OuterFixedPointOverrides)` | `TimeStepping/GeneratedState.h` | The outer fixed-point options: steady 12 passes, plain; transient (D28) 30 passes, relaxation from pass 12, cycle exit from pass 13, restarts up to the pass limit. The overrides (passes, restarts, relaxation start, cycle exit) are plain integers the owner reads from its input; a steady solve ignores them; `enabled` is left to the schedule |
| `IGeneratedStateParticipant::describe(GeneratedStatePurpose)` → `GeneratedStateDescriptor{reads, writes, enablement, present}` | `TimeStepping/GeneratedState.h` | What a participant reads (`GeneratedRead`: a `GeneratedResource` — field, generated domain of a marker, affine constraints, frozen rows, trial coordinates — at a `StateVersion`: current trial, projected stage, frozen pass, accepted endpoint, accepted history) and writes (`GeneratedWrite`: resource, `WritePhase`, residual-defining, fresh residual required, writes the state vector), per solve purpose. `OuterEnablement`: `Inferred`, `RequiredWhenPresent` (cut geometry, extension, maintenance), `FollowsSchedule` (a lagged or previous shadow is refreshed by whatever schedule is selected — at attempt entry and at each projected refresh — and never selects the outer fixed point), `Never` (a moving domain, the certificate probe). The default declares nothing |
| `maintenanceGeneratedStateDescriptor(fields)`, `movingDomainGeneratedStateDescriptor(displacement)` | `TimeStepping/GeneratedState.h` | Declarations of state generated outside the registry: accepted-step level-set maintenance (writes each field at the accepted commit) and a coupled mesh motion (moves the trial coordinates inside the inner solve) |
| `residualGeneratedStateReads(system)` | `TimeStepping/GeneratedState.h` | The generated-state reads of the contributing residuals, from a walk of `FormulationRecord::residual_expr`: prescribed fields (frozen-pass reads), integrals on generated domains (cut volume, generated active boundary, registered generated interfaces and facets), `previousSolution(k)`. Unknowns, frozen iterates and auxiliary inputs make no read; trees, records and kernels are unchanged |
| `declaredGeneratedState(registry, purpose, extra)`, `checkGeneratedStateDeclarations(purpose, declarations, residual_reads, generated_values)` → `GeneratedStateFinding` | `TimeStepping/GeneratedState.h` | The rank-local checks: missing producer (a generated domain or a declared generated value such as a lagged shadow that a residual reads and nothing writes), conflicting writers (one resource, one phase), incompatible stage requests (a projected read where the purpose has no projection, a frozen read of what nothing writes), order (a reader before the writer of the same pass). `requireGeneratedStateSchedule` refuses every finding before the first collective (D66 item 1) |
| `compileGeneratedStateSchedule(GeneratedStateScheduleInputs, declarations, residual_reads)` → `GeneratedStatePlan{selection, fixed_point, reasons, component, pass orders, fingerprint}`, `generatedStateScheduleMismatches(selection, fixed_point, plan)` | `TimeStepping/GeneratedState.h` | The schedule from the declarations: the Newton block is one node; same-pass edges (a participant reads the block or an earlier write of the refresh) and prior-pass edges (the block reads, frozen, what the refresh writes) form the component that regenerates the block. The loop runs when a present `RequiredWhenPresent` declaration exists or the component regenerates the block through an `Inferred` writer, unless the transient solve is per-step-only; `reasons` records `inferred(...)` and `envelope(...)` (maintenance alone selects it; a shadow never does). `plan.field_criteria` are the declared field criteria. The Application compiles it before registering its participants, from what they will declare, and takes the registry policy, the Newton flags, the fixed-point options and the field criteria from it; `requireGeneratedStateSchedule(system, inputs, declarations, residual_reads, generated_values, plan)` checks the registered participants against it (`sameGeneratedStateSchedule`), refuses the findings and requires every rank to hold the same plan fingerprint |
| `levelSetGeometryDescriptor(system, requests, purpose)`, `levelSetVelocityExtensionDescriptor(system, requests, purpose)`, `shadowFieldDescriptor(system, purpose)` | `LevelSet/LevelSetGeometryService.h`, `LevelSet/Extension/LevelSetVelocityExtensionRefresh.h`, `TimeStepping/GeneratedState.h` | What the cut geometry, the velocity extension and the shadow participant declare, before the participants exist; their `describe()` returns the same |
| `FESystem::declareFieldConvergenceCriterion(FieldConvergenceCriterion{field, abs, rel})`, `fieldConvergenceCriteria()` | `Systems/FESystem.h`, `Systems/FieldRegistry.h` | The nonlinear convergence criterion an install declares for one of its unknowns (the level-set transport: `Tolerance` and its linear `Absolute_tolerance`, 1e-10 when unstated, through `LevelSetTransportOptions::residual_criterion`); declarations of one field merge to the strictest positive tolerances, in order of first declaration |

### Environment Names (D47 P5)

Status: `implemented/internal`.

| Vocabulary | Header | Notes |
|------------|--------|-------|
| `environment::EnvironmentNameRegistry`, `EnvironmentNameRegistry::solver()` | `Core/EnvironmentNames.h` | The one service through which the solver reads environment variables. The base catalogue declares numerical and runtime settings. Formulations may extend it with their own declarations. An undeclared read or duplicate declaration throws `std::logic_error` |
| `environment::NameDeclaration{name, kind, owner, type, default_value, run_status, controls}`, `NameKind` (`Diagnostic`, `Performance`, `TestHook`, `NumericalOverride`), `ValueType` (`Flag`, `Integer`, `Real`, `Text`, `List`), `RunStatus` (`Reference`, `NonReference`) | `Core/EnvironmentNames.h` | One declared name: what setting it changes, its owner, how it is read, what its reader does when it is unset, and whether a run that sets it can still be a reference run |
| `environment::value(name)`, `isSet(name)`, `enabled(name)` | `Core/EnvironmentNames.h` | Stateless reads through the solver registry: the raw value (`nullptr` when unset), presence, and the shared flag rule (set, nonempty, and not 0, false, off or no in any case). The first nonempty setting wins in `firstEnabled` and `firstReal`. A malformed real yields a present NaN so a mandatory gate fails closed |
| `environment::configurationRecord()`, `EnvironmentNameRegistry::setNames()` | `Core/EnvironmentNames.h` | The `environment_names` member of `effective_configuration.json`: the application records the combined catalogue, including formulation aliases, with value, kind, type, owner and reference status for each configured nondiagnostic setting |
| `DiagnosticRegistry::enabled(set, names)` | `Systems/DiagnosticRegistry.h` | Reads a diagnostic set's switches through a supplied catalogue. `enabled(set)` uses the catalogue bound by `declareSet`, which defaults to the base solver catalogue |

### Manual Block and Complex Workflows

Status: `implemented/expert`.

| Vocabulary | Notes |
|------------|-------|
| `BlockBilinearForm`, `BlockLinearForm` | Manual block decomposition |
| `ComplexScalar`, `I()`, `conj(...)` | Real/imaginary complex expression adapter |
| `ComplexBilinearForm`, `ComplexLinearForm` | Complex form containers |
| `toRealBlock2x2(...)`, `toRealBlock2x1(...)` | Real block lifting for complex forms |

The runtime kernel model is real-valued. Complex PDEs are represented by
explicit real/imaginary splitting today.

### Vertex Data (D69 item 2)

Status: `implemented/public`.

| Vocabulary | Header | Notes |
|------------|--------|-------|
| `systems::meshVertexDataField(system, name, MeshVertexData{space, components, values})`, `refreshMeshVertexDataFields(system, time)` | `Systems/TimeSeries.h` | Data given at the mesh vertices in time (`values(t, out)` writes component c of vertex v to `out[v * components + c]`, owned and ghost vertices alike) as the prescribed field `name` on a Lagrange space whose nodes are mesh vertices; the value symbol is returned. The assembly of an operator fills the field at the state time when it differs from the last fill. At a quadrature point the field is the cell's basis expansion of its vertex values: data linear on a cell are reproduced exactly on every element shape, and the value depends on the cell's own vertices only, so it is the same at any rank count. A DOF the data leave without a finite value fails the assembly, naming the field. The momentum-source table of the Navier-Stokes module (`Momentum_source_temporal_and_spatial_values_file_path`, field `Momentum_source_table`) and the level-set inflow table (`<level set>_inflow_<marker>`, zero off the table's nodes) use it |

### Coupled-Model Stage Values (W3-M)

Status: `implemented/public`.

| Vocabulary | Header | Notes |
|------------|--------|-------|
| `FESystem::recordAuxiliaryAcceptedStage(instance)`, `auxiliaryAcceptedStageRecord(instance)`, `auxiliaryAcceptedStageValue(instance, source, name)`, `AuxiliaryAcceptedStageRecord{time, states, outputs, inputs}` | `Systems/FESystem.h` | A monolithic auxiliary block solves its states at the stage of the time integrator (t_n + alpha_f dt under generalized-alpha), where the coupled fields apply its outputs. For a recorded single-entity instance the stage finalization keeps, before the conversion to the step end, the stage time, the stage state, the outputs as the last residual evaluation applied them and the inputs they read; `commitTimeStep()` publishes them, `beginTimeStep()` drops an uncommitted attempt's, and a step committed without a stage (an endpoint scheme) clears them. Live constraint bindings, whatever view they name, never read the record |
| `ScalarHistorySource::AuxiliaryStageTime`, column `<instance>@stage_time` | `PostProcessing/ScalarHistory.h` | The scalar history reads auxiliary states and outputs from the accepted-stage record, else at the committed state with the step time; the first recorded state or output of an instance requests its record and adds its stage-time column |

## Current Capability Notes

- Forms is a real-valued symbolic DSL with scalar, vector, matrix, and selected
  higher-rank coefficient support. Tensor-valued unknowns are not public
  vocabulary.
- Spatial second derivatives are available in supported mappings and expression
  shapes. Non-affine higher-derivative coverage remains mapping- and element
  dependent, with validation preferred over silent approximations.
- Matrix, spectral, history, smooth regularization, interface, cut-volume, and
  generated contact-line measures are implemented and should not be listed as
  future work.
- `FormExpr::parameter(name)` is implemented. `parameterRef(slot)` is an
  internal/lowering hook.
- Slot-indexed auxiliary references and byte-offset material-state references
  are implementation details, not the recommended formulation surface.
- `trace(A)` is tensor trace. Facet/interface trace vocabulary must use names
  such as `normalTrace` or `facetTrace`, not overload tensor `trace`.
- Shapes are checked when a kernel evaluates, not when an expression is built:
  a size or shape mismatch of `+ - *`, `inner` or `doubleContraction` is
  reported at assembly, naming the term and the operand kinds (e.g. `with
  lhs=Vector[3] rhs=Vector[2]`). The form compiler checks earlier that a form
  is a sum of integrals, that it has the test and trial functions its kind
  needs, and that `jump()` and `avg()` appear only in `dS` and `dI` terms.
- The only codimension-two measure is the generated interface-boundary
  intersection (`.dL`, `dInterfaceBoundary`); general embedded-curve, point,
  and quadrature-rule-per-measure vocabulary is not public. Cut quadrature
  orders are inputs of the cut-volume request, not of the form.
- Known compiled-kernel defects (interpreted kernels are right): the JIT
  cache key of a kernel, a word-level hash of its expression, is the same for
  two kernels whose constants differ by an even number of sign flips, so one
  is served the other's code (an upwind DG tangent with -beta took the +beta
  kernel; the key fix is tracker D75); and the compiled
  residual of a symbolic-tangent kernel evaluates the Laplacian of the
  current solution on interior facets to zero (`test_InterfaceTraceConventions.cpp`).
- Interface-owned fields enter forms only linearly with one unknown per
  product on one side (see Mixed-Dimensional Transfer Operators above); their
  single-sided kernels are interpreted (D54 LM4).  Global scalar multipliers
  are forms (`GlobalSpace`, `FieldScope::Global`, `.dGlobal()`).

## Planned Vocabulary

### Planned in Milestone MR

Status: `planned`. These steps of milestone MR
(`Documentation/free_surface_program_tracker.md` §5, decisions D49 and D50)
change the authoring surface:

| Step | Planned vocabulary |
|------|--------------------|
| G4(a) | `FormulationBuilder` declarations of functionals, residual-work channels, diagnostic operators, and the external boundary energy |
| G4(b) | `NavierStokesPostProcessing.h`: residual work, diagnostic operators, and energy declarations stated as forms, as in `PoissonPostProcessing.h` and `UstructPostProcessing.h` |
| G1, G2 | Generic accepted-stage and functional records on the attachment store; an energy-balance ledger with named channels and declared identities |
| G5 | `ALEBinding` declarations, `LevelSetGeometry` markers and the contact-certificate hook, field binding, and vertex-field initialization as FE services |
| E3 | Energies, powers, works, and the logged measures as forms in `NavierStokesPostProcessing.h`, under the D49 tolerance gate |
| L1 | Log lines as FE data (`LogRecord`, above): the Navier-Stokes term and post-processing lines are records printed through `F.log`, and the free-surface observer is removed; the energy, record and maintenance lines of the FE services follow |

### Left for Later by D54 (multipliers as forms)

Status: `planned`. Decision D54
(`Documentation/free_surface_program_tracker.md`;
`agent-status/refactor/forms-multipliers-design.md`) is done through its last
phase: global multipliers as forms (LM1), their bordered lowering for fixed
node layouts such as FSILS (LM2), trace multipliers restricted to a boundary or
interface (LM3), interface-owned multipliers in forms (LM4), and the deletion of
the multiplier gauge policy and global-constraint strategy and the retirement
of `constraints::LagrangeMultiplier` (LM5; a multiplier is a field in the
form). What the phases left for later:

| Phase | Planned vocabulary |
|-------|--------------------|
| LM1 (later) | Several scalars per global field (`GlobalSpace(n)`, n > 1); the anchoring evidence of vector fields (componentwise constants); distributed sparsity graphs of global rows for the distributed matrix backends (PETSc, Trilinos) |
| LM2 (later) | The bordered lowering together with monolithic auxiliary unknowns; for the time schemes other than Backward Euler, BDF2, theta and first-order generalized alpha |
| LM3 (later) | A support restriction to a union of boundaries (one multiplier on several markers), to a generated active boundary subset and to a contact line; the restriction of vector fields' rows (componentwise anchoring) |
| LM4 (later) | The JIT for single-sided interface kernels (not bitwise against the interpreted kernels in LM4: a form over two topological dimensions needs `inferAutoIndexExtent` to take the cells' dimension, and the symbolic residual kernels' JIT results then differ by round-off in a few entries); the state of an interface-owned field gathered by face, so a product of it with another unknown can be installed; an interface-owned field in the row of a global field (e.g. its zero mean as a gauge) |

Open limits, one line each (not scheduled):

- Analysis gives no inf-sup verdict for a trace multiplier pair: it classifies the pair (`TraceMultiplier`), but its Fortin construction needs trace DOF metadata it does not have, and `infSupEstimate` only forwards a supplied summary.
- A multiplier continuous around a corner of its boundary cannot follow the jump of du/dn there: it converges at O(h^1/2) and pollutes u; give each side its own multiplier.
- A mesh of several cell types cannot carry a field of order >= 1: `SpaceFactory` refuses such a mesh, and the DOF numbering of a Mesh refuses the variable-order space it would need (the assembler itself takes a space with an element per cell type).
- The material-state lookup of a kernel on an InterfaceMesh face still takes the face id the InterfaceMesh recorded, which goes stale once setup stores more faces (the facets are found by the face's vertices).

### Not Scheduled

Status: `out-of-scope-for-now`. None of the items below has a step in
milestone MR; they stay deferred until a module needs them. They are ordered by
expected leverage.

#### Trace and Interface Algebra

Current public pieces include side restrictions, `jump`, `avg`,
`InterfaceBetween` (`trace`, `normalFrom`, `average`), the normal/tangential trace-projection
helpers, scalar trace BC helpers, `.dI`, and the level-set handles with
`outwardNormal()`. Missing vocabulary:

| Vocabulary | Purpose |
|------------|---------|
| `facetTrace(expr, side)` | Explicit side/trace restriction distinct from tensor `trace` |
| `normalJump(u)`, `tangentialJump(u)` | Orientation-aware trace jumps |
| Vector trace laws | Robin helpers for vector traces and interface Nitsche on vector traces (boundary Nitsche on the normal, tangential and component traces is `bc::Dirichlet`) |
| `H(curl)` tangential essential BC wrapper | Counterpart of the strong normal trace of an H(div) field, with nonzero data |

Acceptance criteria: common H(div), H(curl), slip, and Nitsche boundary/interface
terms can be written without raw component manipulation against side-specific
normals.  Strong and weak slip of a vector Lagrange field exist
(`bc::Dirichlet(wall, bc::Trace::Normal, g, ...)`, `NormalComponentConstraint`).

#### Named History, Stage, and Material State

Current public pieces include `dt`, `t`, `deltat`, `deltat_eff`,
`previousSolution(k)`, `historyWeightedSum`, `historyConvolution`, `FieldBinding::previous` and `lagged` (above), and named
auxiliary input/output/state terminals. Missing vocabulary:

| Vocabulary | Purpose |
|------------|---------|
| `stage(u, i)` | Time-integrator stage access |
| `stateOld(name)`, `stateWork(name)` | Named material-state access from `StateLayout` |
| Named coupled integral/state aliases where needed | Avoid authoring raw slots in public physics modules |

Acceptance criteria: transient and stateful constitutive forms can be written
with named field/state concepts instead of slot or byte-offset references.

#### Generalized Measures and Quadrature Metadata

Current public measures are listed under `Measures`. Missing vocabulary:

| Vocabulary | Purpose |
|------------|---------|
| Subdomain-set and boundary-set measures | Integrate over marker sets without manual loops |
| Interface-pair/interface-set measures | Nontrivial interface grouping |
| Codimension-2 curve measures beyond generated contact lines | Fractures, fibers, vessel centerlines, embedded curves |
| Point measures / singular source measures | Point sources and probe-style weak terms |
| Embedded manifold measures | Immersed or lower-dimensional physics |
| Per-measure quadrature rule/order metadata | Local quadrature control attached to the measure |

Acceptance criteria: singular sources, embedded sources, and interface-heavy
problems can be expressed without handwritten kernels.

#### Mixed-Dimensional Transfer Operators and Multipliers

Spaces contain `TraceSpace` and `MortarSpace` concepts, and Systems can register
interface fields, but public bulk-to-lower-dimensional transfer vocabulary is
not complete.

| Vocabulary | Purpose |
|------------|---------|
| `restrictTo(manifold, u)` | Restrict a bulk field to a lower-dimensional manifold |
| `traceTo(manifold, u)` | Explicit trace from bulk to a target manifold/interface |
| `extendFrom(manifold, lambda)` | Extend lower-dimensional data back to the bulk |
| `lift(...)` | Lifting/prolongation helper |
| Nonmatching transfer operators | Mortar and embedded coupling |

Suggested sequencing: same-mesh codimension-1 coupling, nonmatching
codimension-1 mortar coupling, then codimension-2 and mixed 0D/1D/3D transfer.

#### Scalar Math Expansion

| Vocabulary | Notes |
|------------|-------|
| `sin`, `cos`, `tan` | Trigonometric functions |
| `sinh`, `cosh`, `tanh` | Hyperbolic functions |
| `atan`, `atan2` | Inverse tangent functions |
| `erf`, `erfc` | Special functions useful for regularized profiles |
| `positivePart`, `negativePart` | Exact or smooth part functions, with clear nonsmooth semantics |
| Complementarity/projector helpers | Contact/inequality formulations if needed |

New scalar functions should ship with AD, symbolic differentiation, interpreter,
JIT/lowering, validation, and tests.

#### Constitutive Ergonomics

Current support already includes n-ary constitutive inputs, multi-output calls,
indexed output selection, output metadata, parameter specs, and state layout
metadata. Missing vocabulary:

| Vocabulary | Purpose |
|------------|---------|
| `call.out("stress")` | Named output selection |
| Public output descriptors for docs/tooling | Discoverable constitutive outputs |
| Public named material state access | Pair `StateLayout` with form vocabulary |
| First-class adapter layer from FE constitutive laws | Reduce custom glue code |

#### Conservation-Law Trace Support

Current DG helpers cover side restrictions, jump/average, weighted/harmonic
averages, upwind/downwind values, and simple interior-penalty scaling.

This is not a core `numericalFlux(...)` wrapper. Flux models should remain
visible in formulation code or in physics-layer helper functions that are
themselves written from Forms expressions. Core Forms should instead make those
explicit flux expressions safer and clearer with better trace/orientation
vocabulary.

| Vocabulary | Purpose |
|------------|---------|
| Side-specific normal helpers | Make the normal used by `minus`/`plus` terms explicit |
| Vector-valued trace helpers | Avoid ad hoc component handling in face fluxes |
| Normal/tangential jump helpers | Make conservation-law and vector trace terms reviewable |
| Reusable penalty-scale primitives | Share element/face scaling without hiding flux policy |

SIPG/NIPG, Lax-Friedrichs/Rusanov, Roe, HLLC, entropy-stable fluxes, farfield
states, wall models, and similar policies should live in the relevant physics
module when needed. They should not become generic Forms vocabulary unless they
can be expressed as domain-neutral mathematical primitives.

#### Richer Tensor and Complex Workflows

| Vocabulary | Purpose |
|------------|---------|
| Tensor-valued trial/test/state fields | Public tensor-valued unknowns |
| Higher-rank component access and indexing | Rank > 2 public tensor calculus |
| More general Einstein contraction patterns | Beyond current implicit sum patterns |
| Complex trial/test handles and conjugation conventions | More ergonomic complex PDE authoring |
| True complex backend, if justified | Avoid real block lifting where needed |

### Planned: reusable boundary laws

Status: `planned` (decision D76). A boundary law is written once in the notation of its weak form and then bound to
each boundary it applies to, with that boundary's own parameters and initial states. Every BC added to a problem is
its own instance: its parameters, states, histories and outputs belong to that application, and sharing between BCs
is explicit. The design notes are in [BOUNDARY_LAW_DESIGN_NOTES.md](BOUNDARY_LAW_DESIGN_NOTES.md):
- instance-qualified states and outputs;
- distinct roles for measured quantities and tested terms;
- trace relations with a selectable enforcement;
- normals, traces and measures from one oriented domain;
- inspectable named contributions.

## Out of Scope for Now

The following should remain deferred until there is a concrete product/module
need and a clear ownership plan:

- FEEC/manifold exterior calculus (`DifferentialForm`, `ExteriorDerivative`,
  `HodgeStar`, `Wedge`, broad manifold pullbacks) beyond existing
  `pullback`/`pushforward` metadata and finite-deformation transforms.
- Broad optimization, inverse-problem, adjoint, stochastic/UQ, and nonlocal PDE
  vocabulary.
- Large PDE-specific helper catalogs that duplicate cross-cutting primitives.
- Generic flux-policy wrappers such as core `numericalFlux(...)`, or
  PDE-specific flux catalogs, when explicit Forms expressions or physics-layer
  helpers make the formulation clearer.
- Solver-interaction vocabulary that belongs in Systems/Solvers rather than
  Forms.

## References

- Alnaes et al., "Unified form language." ACM Transactions on Mathematical
  Software, 2014. DOI: 10.1145/2566630.
- Logg, Mardal, Wells, eds. Automated Solution of Differential Equations by the
  Finite Element Method, 2012.
- Rathgeber et al., "Firedrake." ACM Transactions on Mathematical Software,
  2016. DOI: 10.1145/2998441.
- Anderson et al., "MFEM: a modular finite element methods library." Computers
  & Mathematics with Applications, 2021. DOI: 10.1016/j.camwa.2020.06.009.
- Arndt et al., "The deal.II finite element library: Design, features, and
  insights." Computers & Mathematics with Applications, 2021. DOI:
  10.1016/j.camwa.2020.02.022.
