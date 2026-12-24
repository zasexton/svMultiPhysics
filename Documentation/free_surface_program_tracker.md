# Free-Surface Boundary Condition: Program Tracker

This is the **single authoritative record for free-surface solver progress**. Start with [capability status](#21-capability-status) for what has passed and [remaining work](#5-remaining-work) for the next milestone. Record decisions in [§4](#recorded-decisions) and dated results in [§8](#8-log-of-what-has-been-tried). The [document index](#10-document-index) links the method specifications, case protocols and original qualification records. [§12](#12-how-to-update-this-file) describes how to record a new result.

The initial assessment on 2026-09-29 used `origin/issue-449-modern-mesh-core` at `fc56527` (2026-09-21) and the WP-4 scratch checkpoints in §9. **Assessment** and **Proposal** in the September review identify judgments made at that time. Later decisions and results carry their own dates. Superseded documents can be retrieved from the revisions in [§10.3](#103-removed-h-and-suspended-s-documents).

---

## Contents

1. [Goal](#1-goal)
2. [Where we are](#2-where-we-are)
3. [Re-assessment: why WP-4 has not closed](#3-re-assessment-why-wp-4-has-not-closed)
4. [Decisions requested](#4-decisions-requested)
5. [Remaining work](#5-remaining-work)
6. [Formulation reference (current code)](#6-formulation-reference-current-code)
7. [Legacy tracking IDs and their disposition](#7-legacy-tracking-ids-and-their-disposition)
8. [Log of what has been tried](#8-log-of-what-has-been-tried)
9. [State inventory](#9-state-inventory)
10. [Document index](#10-document-index)
11. [Glossary](#11-glossary)
12. [How to update this file](#12-how-to-update-this-file)

---

## 1. Goal

### 1.1 Physical problem

We need a free-surface boundary condition for incompressible Navier–Stokes in the new OOP solver (FE/Mesh/Physics/Application). The liquid occupies `Ω(t)`, and its free surface `Γ(t)` meets solid walls along contact lines.

- **Bulk:** `ρ(∂t u + u·∇u) − div σ(u,p) = ρ g` and `div u = 0`, with `σ = −p I + 2μ ε(u)`.
- **Kinematic condition on Γ:** the normal velocity of the surface equals `u·n`.
- **Dynamic condition on Γ:** `σ n = −(p_ext + γ κ) n`.
  - `n` is the unit normal pointing out of the liquid, and `κ = div_Γ n`.
  - `γ` is a constant surface tension. Marangoni stresses are out of scope.
- **Walls:**
  - no penetration, `u·n_w = 0`;
  - optional Navier slip, `(μ/ℓ_s) u_t = −(σ n_w)_t`;
  - a contact line with either a static Young angle `θ_e` or a dynamic law (Ren–E: `V_CL = γ M (cos θ_e − cos θ_d)`).
- **Conservation:** liquid volume is conserved.
- **Two-fluid extension (later):** the exterior is a second incompressible fluid, and the dynamic condition becomes a stress jump.

### 1.2 Capability tiers and target cases

The target cases come from the audit’s Q-gates and the [moving free-surface case definitions](moving_free_surface_validation_cases.md).

| Tier | Capability | Target validation cases |
|---|---|---|
| **T1** | Gravity-dominated free surface (`γ = 0`) | Open tank at rest (hydrostatics); small-amplitude 2D sloshing (linear theory); SPHERIC Test 10 lateral sloshing; SPHERIC Test 05 wet-bed dam break (D18/D38); SPHERIC Test 02 dam break with obstacle; long-transient volume conservation |
| **T2** | Capillarity without contact lines | Static drop, 2D circle and 3D sphere (Laplace pressure, spurious currents); capillary wave (Prosperetti); oscillating drop (Lamb/Rayleigh) |
| **T3** | Wetting | Static sessile drop or meniscus at 30–150°; capillary rise (Gründing et al. reference, already prepared); dynamic contact line (Ren–E), advancing and receding |
| **T4** | Two-fluid | Static drop or bubble with both phases; Hysing rising bubble (cases 1 and 2) |
| **T5** | Violent, film and gas flows | D18/D38 to full horizon; films, jets and crowns; gas-sensitive impacts |

### 1.3 Two surface representations

- **Unfitted level set (CutFEM).** A fixed background mesh; a P1 level set; a generated `LinearCorner` interface; equal-order P1/P1 VMS/PSPG with small-cut aggregation. This is the primary path. The qualified sharp-boundary operators and the M4 contact-line benchmarks use this path.
- **Fitted ALE.** A body-fitted free-surface boundary, coupled mesh displacement, and normal kinematics. It is suited to small or moderate deformations and is the classical well-balanced route for surface tension (Bänsch/Dziuk-type Laplace–Beltrami). M5 records the 2D sloshing, static-drop and capillary-wave benchmark passes and the outstanding forced-sloshing and contact-point work.

---

## 2. Where we are

### 2.1 Capability status

The physical benchmark table was reviewed on 2026-10-22. Later entries cite the decisions that changed them. **PASS** means the named benchmark met its acceptance criteria. **Qualified** applies to the envelope and source revision in the [frozen qualification record](#105-frozen-qualification-records). **Implemented** means the route exists in committed source. **Prerequisite evidence** covers a specific operator, algebra or lifecycle check. **Open** means the claim still needs evidence. **Unsupported** marks a configuration outside the method contract. A matrix marked `FROZEN_BEFORE_EXECUTION` specifies a run still to be made.

| Capability | Path | Status | Best evidence | Blocking issue |
|---|---|---|---|---|
| Authoritative cut geometry (snapshot, measures, normals, contact rules) | Unfitted | **Qualified** (WP-2 v4 matrix). Since then: vertex-crossing handling (`cce6a0fd`..`6dd474d0`) and consistent full/cut classification at round-off (D35 item 9, `716b1a00`) | `qualification_logs/free_surface_wp2_geometry_20260722_5cf65650`; §5 M4; D35 | The September recovery/minimizer geometry discrepancy is recorded in §3.2. D48 retired KAG. The discrete static minimizer is an M8 research item. |
| Velocity extension, no dry-side feedback | Unfitted | **Qualified** (WP-1 matrix). Level-set advection in every benchmark protocol uses the D9 PDE extension (`pde_harmonic`, monolithic; `6977c5ac`..`02da73ea`; D9, D15) | `..._wp1_extension_20260720_398a2477`; D9 | Long-horizon D38 not shown |
| Sharp exterior boundary conditions | Unfitted, P1 `LinearCorner` | **Qualified** (WP-3 v6 matrix) | `..._wp3_sharp_boundary_v6_20260826_a73c77f4` | Higher order fails closed; HighOrderImplicit leaves the free-surface schema (D47 item 8) |
| Configuration containment | Both | **Qualified** within the WP-0 matrix. The typed Navier–Stokes and level-set schemas and versioned method profiles landed in P2–P4. | WP-0 record in §10.5, D47, D60, D62, §5 MR | The P5 diagnostics registry has separate follow-up work (D61 item 7, D66 item 3). |
| Hydrostatics, flat interface, `γ` on, 90° walls; tank at rest | Unfitted | **PASS** (round-off gates for exactly representable states, D1). `tank_at_rest` 2D/3D: max\|u\|/√(gH) ≤ 3.4e-13 against the 1e-8 gate (job `46023412`, x86). The 960-case two-rank matrix passes in every integration check (b74ea15c, job 129, arm64). CTest subset `d8fb159f`. | `tank_at_rest/`; §5 M1; audit WP-4 entries 08-25 to 08-27 | None. A perturbed-start variant, which would exercise the solve, is not run. |
| 2D linear sloshing | Unfitted | **PASS** within the D35/D36 tolerances. The separate low-viscosity wave still loses excess energy after correcting vertex-order dependence. | §5 M1 · [Matched damping measurements](#813-simplex-metric-and-wall-wetting-2026-11-25) | Account for the remaining damping at the Lobovský reservoir Reynolds number. |
| SPHERIC 05 dam break | Unfitted | **D18 and D38 both miss the corrected M1 profile criterion.** At the 0.219 s photograph, lifting-gate RMSE is 20.60 mm for D18 and 20.21 mm for D38 against the 20 mm limit. D38 reached 0.300 s. D18 stopped at 0.23485 s. | [Corrected scores and camera timing](#corrected-profile-scores-and-camera-timing-2026-11-24), [SPHysics and experimental comparisons](#independent-dam-break-comparisons-2026-11-24-campaign), D51, D58, D64 item 13 | Address the interface motion introduced by gate transfer and redistancing, and the D18 aggregation stop. |
| Lobovský dry bed and Vosoughi wet bed | Unfitted | **Partial experimental comparisons.** The corrected order-invariant metric sharply reduced the Lobovský pressure spread. P1 stayed dry at every measured stage. Transport first wetted the wall above P1 and reconciliation reversed much of the floor advance. The Vosoughi lifting-gate front gained on both measured fronts in the first pair of matched frames. | [Impact replays and wetting stages](#813-simplex-metric-and-wall-wetting-2026-11-25) · [Fronts and heights](#independent-dam-break-comparisons-2026-11-24-campaign) | Resolve tetrahedral pressure stability and repeat the impact interval with local refinement at the floor–wall corner. [Manufactured tests](#814-manufactured-traction-and-corner-transport-2026-11-25). |
| SPHERIC 10 sloshing and 02 dam break | Unfitted | **Open.** June Test 10 hit a moving-cut failure near 0.9 s. Both November Test 02 meshes stopped on the aggregation path guard before the measured H2 arrival. The coarse pinning diagnostic reached H2 18 ms late and recorded zero P1 impulse during the measured impact window. | [MARIN comparison](#independent-dam-break-comparisons-2026-11-24-campaign), §8.2, D58, D59, D64 item 13 | Carry the production solver through wetting and measured impact, then check the M1/M6 horizons. |
| Static drop / Laplace pressure, 2D and 3D | Unfitted | **PASS** (`static_drop_2d` and `static_sphere_3d` tolerances: error ≤ 1% at the finest level with order ≥ 1, Ca_sp decreasing, no growth, volume ≤ 1e-4, D19 Δt criterion). 2D, D19 (binary `3bc60e4e`, x86): pressure-jump error 3.29e-5 (La 12) and 3.00e-5 (La 120) at R/h = 32, orders 2.18 and 2.08. 3D sphere, D25 (x86): 1.77e-4 at R/h = 16, order 2.09. | D19, D25; §5 M2 | — |
| Capillary wave; oscillating drop | Unfitted | **FAIL → FV5** (owner decision 2026-12-23; back to PASS when FV5 lands). Criteria: the `capillary_wave_2d` tolerances (frequency ≤ 2%, damping ≤ 5% at λ/h = 64 (D20), order ≥ 1, volume ≤ 1e-4, D19 Δt). In the campaign at `fb088bad4` (§8.15, x86), the capillary wave fails the D19 Δt criterion at λ/h = 64: its damping error is 0.32% at dt and 5.47% at dt/2, and from dt to dt/2 the frequency changes by 0.23% (> 0.2%) and the damping by 5.4% (> 1%). The oscillating drop fails its damping order: 0.93 < 1, with errors 0.40% at R/h = 16 and 0.61% at 32. With the kinematic reconciliation off, both pass. Last PASS, D19/D20: capillary wave (job `46704019`, x86), frequency 3.94e-3 at λ/h = 32 (order 1.75), damping 3.95e-3 at 64 (order 2.90); oscillating drop (job `46903541`, x86), frequency −1.37e-4 and damping 9.09e-4 at R/h = 32 (orders 2.15, 2.40). | D19, D20; §5 M3; §8.15 | FV5, merged into the FD6b rewrite of the kinematic reconciliation (owner OD-FD6-1 (b)): the accepted-step correction removes energy from the capillary mode at every step |
| Static contact angle (sessile), 2D and 3D | Unfitted | **PASS** (`sessile_drop_2d` and `sessile_drop_3d` tolerances: angle ≤ 2° and decreasing, base and apex ≤ 2%, D11 volume, Δt criterion). 2D 60°/120° at R/h = 16/32/64, D39 protocol (`62df122c`, x86): angle error 0.003° at 64 for both; rerun at 16/32 on arm64, D44. 3D 90° quarter domain on arm64 (D43, jobs 51 and 74): largest sector error 0.099° at R/h = 16. | D39, D43, D44; §5 M4 | — (3D at 60°/90°/120° PASS, D38/D43/D48; the 3D Young line term is tested at 60° and 120°). 2D 90° is pre-registered but not run. |
| Dynamic contact line (Ren–E) | Unfitted | **PASS** under D39 (strong law), on x86 and arm64: geometric RMS ≤ 2.8%, mean signed within ±1.1% | `ren_e_2d/README.md`; §5 M4 | — |
| Capillary rise | Unfitted | **PASS** on the frozen history envelope (`gruending_2020_omega1_intercode_envelope_v1`, the acceptance): L10/L20/L40 on arm64, 0/691 points outside, RMS 0.043 mm against the 0.214 mm half-width, order 1.93 (D44). Features reported, not gated (D48 item 2): peak 23.20 mm at 0.208 s and h(0.69 s) 19.43 mm, 0.02–0.03 mm above the primary range; log decrement 1.157 against 1.191–1.281. | D44, D48; §5 M4 | — |
| Conservative phase transport | Unfitted | **Not run** (18-point WP-6 matrix frozen, not run). It fails on the sessile drop, where contact-protected nodes block its local reconciliation (§5 M4, 2026-10-05). No benchmark protocol uses it; kinematic reconciliation (D14) does the volume work. The workflow moved to FE/LevelSet (S11, D46). | `level_set_conservative_phase_transport.md`; §5 M4 | — |
| Cut stability (aggregation, pressure facet jump) | Unfitted | **Partial.** Robust in every accepted M1–M4 protocol run since the aggregation fixes (D26 A; D34 fix 2 part 1; halo depth 12, `d61f469d`, D39 item 5; stalled-inversion fix `c705ee79`, D41). No uniform stability bound (WP-7). | `free_surface_wp7_combined_p1_method.md`; D26, D39, D41 | WP-7 bound not shown; sliver cuts in line-search trial states (M6) |
| Discrete energy ledger | Unfitted | **Partial.** The narrow fixed-topology backward-Euler connector passes. With the lagged term, energy does not increase except for two start-up steps (relative 3.5e-7 and 7.6e-7, D13). | WP-8 records; D13 | No physical energy campaign (M8); history not re-anchored after topology changes (D35 item 14) |
| Fitted ALE free surface | Fitted | **PASS in 2D** for sloshing (D10–D12, job `46104905`: frequency −6.6e-6 at L/h = 64, order 3.7), the static drop (job `46109392`: second order, error 1.34e-4 at R/h = 32) and the capillary wave (D35 item 13 / D36). `MeshNitsche` is the qualified default (D35 item 15); `SurfaceStress` becomes the fitted default (D47 item 2). | §5 M5 | Fitted contact models rejected (2D contact point open); the forced fitted SPHERIC 10 stops at 1.514 s of 8.35 s on wall-cell shear (job `46155727`; mesh-quality policy open) |
| Two-fluid core | Unfitted | **Partial.** Four stationary planar prerequisites pass (errors about 1e-16 to 1e-11). Physical static-drop and rising-bubble validation remain open. | WP-10 records in §10.5, §8.4 | The exact-node diagnostic rejected the step (§5 M7). |
| Accepted-step level-set maintenance (added row) | Unfitted | **PASS** as part of the M1–M4 protocols, judged by their D11 volume and angle criteria. Kinematic reconciliation (D14, `39804989`..`8cda8493`), sign-definite patch bounds (D21) and triggered interface-preserving redistancing (D35 item 1, D39 item 4). All opt-in in the solver and on in the generators. | D14, D21, D35, D39 | Solver defaults off until profiles set them (D47 item 1) |
| Parallel (MPI) unfitted runs (added row) | Unfitted | **PASS** on the rank-consistency checks. Serial and 4- or 8-rank runs agree to about 1e-13 with identical Newton, outer and GMRES counts (MPI follow-up, 2026-10-05; end-to-end test `Application_FreeSurfaceRankConsistency_MPI_4`). Fixes D26 A–C. The cost-weighted partition is the default (D46); it changes results at round-off at 2+ ranks, within 0.73–1.52 times the rank-count spread. | §5 M2 (MPI follow-up); D26, D46 | — |

### 2.2 WP-4 as of 2026-09-21

WP-4 is titled "balanced capillary pressure, wall energy, and prescribed angle".

**Selected method.** The method was fixed on 2026-09-02. It has two parts:

- `KinematicAreaGradientTraction` (KAG): the curvature `κ_h` is recovered by solving `M κ = −∂(A_lg − Σ cos θ_w A_sl,w)/∂φ`, where `M_ij = ∫_Γh N_i N_j / |∇φ|` is an unstabilized trace mass.
- A fixed-volume minimizer of the same discrete energy over the nodal `φ`.

**The balance argument is correct in exact arithmetic.** At a constrained stationary point, `κ_h` is constant, so a constant pressure balances the force exactly. The code review on 2026-09-29 checked this algebra.

**Actual blockers.** These are recorded in `goal_wp4_conditioning_to_qualification_20260914.md` (removed; retrieve from commit `5b46da55`) and in the scratch checkpoint:

1. **The static minimizer does not converge.** The preserved 2D cap case, job `42294456`, ran 147 iterations and 2,071 evaluations. It ended with projected gradient `0.0220` and volume error `2.7e-7`; both were required to reach `1e-10`. It had reached the 128 topology-transition allowance and failed in `authoritative_equilibrated_consistent_mass_solve_failed`.
2. **The trace-mass solve is ill-conditioned.** The quotient condition number is about **3.4e14**. The best double-precision published `κ` for captured state "trial 39" reaches a scaled residual of `1.08e-10`, against a `1e-10` gate. The repair attempts were long-double recurrences, 80/120-digit oracles, about 33k "alternate rounding assessments", and finally storing curvature as a double-double pair (commit `fc56527`, 2026-09-21).
3. **Two geometry definitions disagree near vertex-touch configurations.**
   - The recovery and minimizer derivatives come from a strict cut that nudges nodes with `|φ|` below about 512ε to ±ε^(1/4).
   - The objective and the assembly use the snapshot's zero-band and pruned geometry.
   - On a Triangle3 witness the energy action is −0.7071 while the secant is 0.
   - The "authoritative derivative binding" overload is a stub that always returns `unverifiedAuthoritativeGeometry` (`LevelSetCurvatureProjection.cpp` about L5392–5421 at `fc56527`).
4. **The V3 qualification matrix cannot run.** Its status is `AWAITING_SCIENTIFIC_CONTRACTS`, with an empty contracts list. It holds 2,136 physical cases as frozen on 09-03, and 2,304 cases with 13,882 artifacts after the 09-14 edit. At up to 10 GiB and 4 h per case, with at most 4 nodes, that is weeks to months of wall time per campaign. Reruns are not allowed.
5. **Work is paused** at a weekly-usage floor. There are no live jobs. The latest checkpoint is `/scratch/users/zsexton/wp4-continuation-20260921-szBnNq/checkpoint.md`.

### 2.3 Effort metrics (for the re-assessment)

| Measure | Value | Source |
|---|---|---|
| Commits since 2026-07-15 | 406 | `git log` |
| Share of commits changing numerics | 57% (07-15 to 08-24) → 30% (since 08-25) → 19% (since 09-02); about 10 of 107 commits since 09-02 change the free-surface method | commit classification, 2026-09-29 |
| Line churn going to `Documentation/qualification_logs` | 58% (910k lines), versus 13% (197k lines) for production C++ | same |
| WP-4 dated checkpoint entries in the audit | 49 entries, about 164 KB (38% of the audit file) | audit |
| Closed work packages / closed Q-gates | 4 of 11 (WP-0 to WP-3) / 0 of 8 | audit |
| `ApplicationDriver.cpp` | 1,036 → **34,500** lines | refactor plan; tip |
| `NewtonSolver.cpp` | 19,515 lines, 110 environment-variable hooks | tip |
| Free-surface Python harness | 62.7k lines (84 files), plus 95.4k lines under `open_vessel_free_surface/` | tip |
| WP-4 code that defines the discretization vs. everything else | about 3–5k lines of discretization; more than 90% of the WP-4 code surface is diagnostics, certificates, provenance and harness | code review, 2026-09-29 |

---

## 3. Re-assessment: why WP-4 has not closed

The 2026-07-20 audit correctly identified real defects, and much of the infrastructure built since then is sound. The rigor also caught genuine bugs:

- the E ≠ u trace defect;
- the tetrahedral moment cancellation;
- the JIT cache-key bug;
- the sparsity/dropped-writes bug;
- the radius-propagation bug;
- the partition-dependent padding.

WP-4 stalled for the structural reasons below, not for lack of effort.

### 3.1 The acceptance gates require an exact discrete equilibrium that this discretization cannot reach on sampled data

The finest-level V3 gates are:

- parasitic capillary number `Ca = μ max|u|/γ ≤ 1e-6`;
- kinetic-energy proxy `≤ 1e-12`;
- pressure-jump error `≤ 1%` at R/h = 32;
- φ-scale invariance spread `≤ 1e-10`;
- static initializer tolerances `1e-10`.

These apply to *every* study, including sampled-analytic circles and the physical-scale lanes at R/h = 8.

**Assessment.** No published sharp unfitted P1 method reaches these on sampled curved interfaces:

- **Gross & Reusken** (2007; 2011 book, ch. 7): Laplace–Beltrami on piecewise-planar interfaces has an O(h^½)–O(h) force error. Spurious velocities shrink with h but never reach roundoff.
- **Popinet** and **Francois et al.**: machine-zero currents require either exact curvature or relaxation over viscous time scales.

The only way to satisfy the gates is to construct an exact discrete equilibrium. That requirement forced the chain of work in §3.2.

### 3.2 The exact-equilibrium route has three numerical obstacles

1. **The minimization is nonsmooth and degenerate.**
   - Over nodal φ on a fixed mesh, `E(φ)` is only piecewise smooth, with kinks wherever a vertex touches the interface or the topology changes.
   - Only the ratios of φ values near the interface matter, so the minimization also has scale null-directions.
   - The goal document itself concedes "no proof that a fixed-background P1 energy minimum always has a classical zero gradient".
   - Requiring `‖g_proj‖ ≤ 1e-10` on a nonsmooth problem is not a well-posed stopping rule.
2. **The trace mass is ill-conditioned.**
   - `M = ∫_Γh N_i N_j / |∇φ|` without stabilization is ill-conditioned whenever a basis function barely touches Γh. This is standard TraceFEM/CutFEM knowledge.
   - The measured condition number, about 3.4e14, makes a `1e-10` residual on the rounded published vector a finite-precision lottery.
   - The standard remedy is a normal-gradient or ghost-penalty stabilization, or the Helmholtz filter already in the code. It keeps constants in the kernel, so the "KKT ⇔ constant κ ⇔ balanced force" equivalence survives.
   - The static initializer hard-requires filter = 0 (`ApplicationDriver.cpp` about L26956–26976 at `fc56527`), and the method rules forbid "a force filter". The standard fix was therefore ruled out by policy, not by analysis.
3. **Two geometry definitions.** Value and derivative come from different cuts (§2.2, item 3), so line searches fail exactly at the symmetric vertex-touch states that the minimizer visits.

The integer interval arithmetic ("producer arithmetic", "dyadic bounds"), the coefficient pairs, and the binding and provenance work of 09-04 to 09-21 do not change the discretization. By the audit's own text, they certify which floating-point branch was taken.

### 3.3 The planned head-to-head comparison of capillary force routes was never run; a good result was set aside

The audit's AD-2 asked to "evaluate the alternatives on the same static and moving tests". Instead, a single route was fixed on 2026-09-02 because it promised exact balance.

The data that do exist point in different directions:

- **SurfaceStress** (Laplace–Beltrami on the generated interface, the current default) produced a closed drop with pressure-jump error 3.15% → 0.32% → 0.0067% at n = 8/16/32 (07-17). It was not accepted because speed/γ (about 1–2.6e-5) was nonmonotone and above a fixed 1e-5 gate.
  - Correction (2026-09-29): that speed figure was read after only 3 steps of 1 ms, in SI units for water, at R/h ≤ 9.6. It measured the start-up transient, not a relaxed spurious current, so it says little either way about spurious currents. The pressure-jump convergence stands.
- **KAG** on a sampled circle (09-04), measured after *one* step, gave 27% → 13% → 6.2%. This was with the analytic initial pressure; from zero pressure the result was about 114%.
- For **moving contact lines** the order reverses. At resolution 16, KAG gave correct-sign Ren–E speeds (error 0.25–0.44), while SurfaceStress failed advancing cases (errors 128.66, and 17.38 with the wrong sign).

These setups are not identical, so the numbers are indicative only. They still show that no single route is known to be best, and that the choice should be made on physical tests, not on algebraic identities.

### 3.4 The measurement protocol reports one-step transients

Static-drop pressure was read after a single step from sampled geometry, and it depended strongly on the initial pressure (10.7 versus 6.3 at R/h = 8). That is a transient, not an equilibrium.

**Proposal.** Use the standard protocol (Popinet 2009 "spurious currents"; Basilisk `spurious.c`):

- run for several viscous times `ρR²/μ`;
- report `max|u|(t)`;
- measure the pressure jump in the relaxed state;
- sweep the Laplace number and R/h.

### 3.5 The contact angle has two owners, and the P1 repair targets are not representable

For the prescribed angle, the code imposes the angle twice:

- geometrically, by an accepted-endpoint repair that resets each contact cell to an affine φ with the target angle;
- variationally, through the Young term in the momentum equation (SurfaceStress line force `−γ cos θ_e v·m`, or inside `κ_h` for KAG).

These disagree. The discrete stationary angle is not the repair's per-cell angle, so every repair moves the state off equilibrium and injects unaccounted work.

The team derived an irreducible worst-cell error of `atan(1/2)` for continuous-P1 repair targets on a bent contact line (audit about L1720). In addition:

- A no-slip wall with a moving contact line is the classical paradox.
- Weak (Nitsche) wall normal constraints cannot hold the wall-normal component of a static line force against a constant pressure.

**Assessment.** Pick one mechanism. The variational Young term, Navier slip on the wetted wall, a strong no-penetration constraint, and angle-*preserving* wall maintenance are the standard, energy-consistent choice (Gerbeau–Lelièvre 2009; Buscaglia–Ausas 2011).

### 3.6 Possible capillary time-step violation (to verify)

Both SurfaceStress and KAG are explicit in geometry within a Newton solve, with geometry refreshed by outer Picard passes. No semi-implicit Bänsch/Hysing term `γ Δt ∫ ∇_Γ u : ∇_Γ v` is present.

**Assessment (estimate, not verified).** The Brackbill-type limit `Δt ≲ sqrt(ρ h³ / (2π γ))` is about 6.6e-4 at R = 0.45, R/h = 32, ρ = γ = 1. The V3 matrix uses Δt = 1e-3 to 4e-3. Instability or poor outer-loop convergence at the finer levels would then be expected, independent of force balance.

### 3.7 Scope bundling and closure rules make partial progress invisible

WP-4 closes only when all of the following pass together:

- 2D and 3D;
- five angles, every wall rotation, both liquid signs, cut offsets;
- MPI layouts;
- GCI;
- energy adjoint, restoring force, φ-scale invariance;
- prescribed-angle scheduling;
- a frozen immutable campaign with reruns forbidden.

A harness failure forces a new matrix version (WP-3 needed V1–V6 for launcher and environment reasons after the numerics had passed). The flat case was expanded to 960 cases even though it is trivially balanced (zero curvature), while the curved case, the actual question, never passed. Each dated entry ends with "no checklist status changes".

### 3.8 Process overhead dominates

Evidence of the overhead:

- the metrics in §2.3;
- the audit's own remarks: "preparation and review, not the roughly one-second calculation, are the measured current bottleneck" (about L1752), and "provenance checks and wrapper overhead account for most of the 44-second phase despite its 0.08-second test time" (about L1768);
- the September operating rules: reciprocal hashes, source, index and cache guards, hash-only protected test files, 10-field worker packets, three-worker limits, byte-preserved archives.

These rules suit a publication-grade qualification record. They are a poor fit for a method that has not yet been chosen.

### 3.9 Tier-1 (gravity-dominated) work is unfinished, and it is the most application-relevant

- SPHERIC 10 and 02 fail.
- D18 shows false wetting after 0.22 s.
- Fitted-ALE sloshing failed at step 12.
- None of these was re-run after the June aggregation, sparsity and penalty fixes.

For open-vessel applications (large Bond number), T1 robustness matters more than 1e-6 spurious currents.

### 3.10 The parallel architecture refactor

At the September review, R0 had captured a baseline and the first R1 configuration and R2 domain-selector extractions had landed. The driver had shrunk 1.8%. R5–R8 would have moved the files WP-4 was editing, and D7 paused the September plan. D42 resumed the refactor on 2026-10-19 under the October design. The September evidence is in §8.6 and the October implementation is tracked under §5 MR.

---

## 4. Decisions requested

These are proposals. Each lists a recommended option and an alternative. Record the outcome here with a date.

| # | Decision | Recommended | Alternative |
|---|---|---|---|
| **D1** | Acceptance philosophy | **Adopted 2026-09-29.** Tiered capability goals (§1.2). Gates are literature-calibrated convergence and error bounds on physically relaxed states. Algebraic roundoff gates apply only to exactly representable states (flat, hydrostatic). | Keep the V3 gate contract. It needs an exactly-balanced construction and has no demonstrated path. |
| **D2** | Capillary force route (unfitted) | **Adopted 2026-09-29, under principle P1.** Run the missing AD-2 comparison, M2 in §5: SurfaceStress, KAG with filter or stabilized mass, and unfiltered KAG, on the same static-drop, capillary-wave, sessile and Ren–E tests, then select. Allow the filter or stabilization for KAG. | Continue unfiltered KAG with the double-double mass solve (the 09-14 goal, milestones 1–6). |
| **D3** | Static minimizer | **Adopted 2026-09-29.** Make it optional tooling. Reach equilibrium dynamically (viscous relaxation). Never gate physics on `‖g_proj‖ ≤ 1e-10`. If kept, it must use one geometry definition and a nonsmooth-aware stopping rule. | Keep it as the required initializer for all "minimized" lanes. |
| **D4** | Contact angle | **Adopted 2026-09-29 (single mechanism).** Variational Young term, Navier slip, strong no-penetration, and angle-preserving (scale-only) wall maintenance. Retire the repair-to-target as a production path, or keep it as an explicit alternative mode that is never combined with the Young term. | Keep both owners and finish the FSR-04 scheduling, strip and fixed-point work. |
| **D5** | Fitted ALE | **Adopted 2026-09-29.** Unlock fitted SurfaceStress behind a flag, use slip (not Dirichlet-0) wall mesh BCs, and run fitted 2D sloshing, then a static drop and capillary wave. This gives an independent, well-balanced reference. | Leave fitted capillarity rejected and focus on unfitted only. |
| **D6** | Process | **Adopted 2026-09-29.** Lightweight process (§12): a commit hash, a small benchmark script, a tolerance file, and a results row in this tracker. Raw outputs for accepted results go to group storage. Time-box investigations to about 3 working days before a method decision. Keep the author/committer identity rule, the commit-message vocabulary scan, and the job-mail settings. | Keep the frozen/immutable campaign process for every step. |
| **D7** | Architecture refactor | **Adopted 2026-09-29.** Pause R3–R12. Do targeted extractions only when a milestone touches that code. Revisit once T1–T3 are working. | Resume the refactor in parallel now. |
| **D8** | WP-4 September work in progress | **Adopted 2026-09-29.** Stop the conditioning/double-double line. Archive the dirty W worktree diff as a patch in `$GROUP_HOME`; do not integrate it. Keep committed `fc56527` as is. | Integrate the native pair implementation and continue milestones 1–3 of the 09-14 goal. |

### Recorded decisions

- **D1, 2026-09-29: the recommended option is adopted.**
  - Progress is judged against the capability tiers in §1.2.
  - Acceptance uses literature-calibrated convergence rates and error bounds, measured on physically relaxed states.
  - Roundoff-level gates apply only to exactly representable states: flat interfaces and hydrostatics.
  - **Rationale:** the V3 gates require an exact discrete equilibrium on sampled curved interfaces. No comparable published method meets them, and pursuing them stalled WP-4 (§3.1–§3.2).
  - **Consequences:**
    - The WP-4 V3 gate contract is no longer an acceptance standard and remains history only. This covers `tests/cases/fluid/free_surface_wp4_balanced_capillary_matrix_v3.json` and the W-only `wp4_qualification_gate_contract_20260906.md`.
    - The tolerances marked "proposal" in §5 are the working acceptance criteria. Each is confirmed or adjusted once, before its first use.
    - The Q0–Q7 texts remain reference material only (§7).
- **P1, 2026-09-29 (standing principle): prefer methods that need no additional parameter tuning.**
  - When candidates meet the same acceptance criteria, choose the one without a tunable numerical coefficient.
  - If a numerical parameter is unavoidable, fix its value once from analysis or dimensional scaling, document it in §6, and never tune it per case or per mesh.
  - Physical inputs (surface tension, contact angle, slip length, mobility) come from the case definition and are not tuning parameters.
  - Existing fixed constants (for example the 0.01 cut-pressure calibration and the aggregation guards) stay as they are; they are not re-tuned.
- **D2, 2026-09-29: the recommended comparison is adopted, under P1.**
  - The comparison runs the M2 static drop, the M3 capillary wave, and the M4 sessile and Ren–E cases, all with the same protocol.
  - The candidate set follows P1:
    - `SurfaceStress`, which is parameter-free;
    - a new parameter-free KAG variant with a lumped (row-sum) mass;
    - unfiltered consistent-mass KAG, as a reference only.
  - Filtered or stabilized KAG is a fallback only.
  - The unfiltered-KAG double-double line of the 09-14 goal is not continued as the method path. Recording D8 (archiving the W worktree diff) is the follow-up.
- **D3, 2026-09-29: the recommended option is adopted.**
  - Static equilibria are reached dynamically. Each case starts from the sampled analytic shape and runs until the flow has relaxed, typically 5–10 viscous times `ρR²/μ`.
  - Static-equilibrium results are always measured on the relaxed state.
  - No physical result is gated on minimizer convergence (`‖g_proj‖`, volume error, or the minimized-state certificate).
  - The static minimizer (`FE/LevelSet/LevelSetStaticCapillaryEquilibrium.*`, driven by `initializeDiscreteStaticCapillaryEquilibrium` in `ApplicationDriver.cpp`) remains optional tooling in two roles:
    - a best-effort initializer that shortens relaxation;
    - a small verification test that the balance equivalence (KKT ⇔ constant curvature ⇔ zero spurious flow) holds on meshes where the interface avoids mesh nodes.
  - Before either role is used, the minimizer must use one geometry definition for the energy and its derivatives, and a kink-aware stopping rule (M8).
  - The algebraic check of exact balance remains covered by the flat and hydrostatic tests.
  - **Rationale:**
    - D1 retired the minimized-state algebraic criteria as a standard.
    - The minimizer carries algorithm settings that P1 disfavors.
    - On the preserved 2D cap it stalled at `‖g_proj‖ = 0.022`, and the discrete energy may have no classical zero-gradient minimum.
- **D4, 2026-09-29: one contact-angle mechanism is adopted.**
  - The contact angle is imposed only through the variational Young term in the momentum equation:
    - with `SurfaceStress`, the line term `−γ cos θ_e ∫_CL v·m`;
    - with KAG, the wall-area gradient inside `κ_h`.
  - The contact line moves through Navier slip on the wetted wall, with the slip length taken from the case definition (P1). The Ren–E line friction is added for dynamic contact.
  - Contact walls use a strong no-penetration constraint, because weak (Nitsche) wall constraints cannot hold a static line force (§6.4).
  - Level-set wall maintenance preserves the current angle through the existing scale-only wall-aware mode.
  - The accepted-endpoint repair to the target angle is retired as a production path and is never combined with the Young term. Its code is removed once M4 validates the single mechanism.
  - The prescribed-angle completion stream of the 09-03 WP-4 plan (package D) is not pursued. That stream covered wall-repair scheduling, φ-scale invariance of the repair, the curved 3D wall strip, and the stage and fixed-point studies.
  - **Rationale:**
    - The two mechanisms impose different discrete angles, and each repair injects unaccounted work.
    - Continuous-P1 repair targets cannot represent a bent contact line (worst-cell error `atan(1/2)`).
    - The variational route is energy-consistent (Gerbeau–Lelièvre; Buscaglia–Ausas) and adds no numerical parameter (P1).
- **D5, 2026-09-29: the recommended option is adopted.**
  - The fitted ALE path is developed as an independent reference for the unfitted results.
  - Wall mesh boundaries slide along the wall: a normal-only (slip) mesh condition replaces the Dirichlet-0 pinning in the fitted decks.
  - Fitted `SurfaceStress` (Laplace–Beltrami on the moving boundary) is enabled behind an explicit flag. It is currently rejected as `fitted_surface_stress_current_frame_gradient_unqualified`.
  - Fitted `CurvatureTraction` with pointwise curvature is withdrawn from use, because that curvature is identically zero on P1 faces.
  - Order of work, as in M5:
    - fitted 2D gravity sloshing, including the 05-26 step-12 failure;
    - a static drop and a capillary wave;
    - a 2D contact point with the D4 Young term and slip.
  - Under P1, prefer the parameter-free fitted choices: the `Free` tangential policy and harmonic mesh motion. Any mesh-motion or kinematic-enforcement coefficient that remains (Nitsche or penalty) is fixed once from dimensional scaling, never tuned per case.
- **D9, 2026-09-30: level-set transport uses a new PDE velocity extension.**
  - Moving-interface benchmarks (sloshing, static drop, capillary wave, sessile drop) will advect φ with an extension velocity from a new PDE-based extension.
  - The extension lives on a separate auxiliary field and is parameter-free (P1). It never enters the momentum rows; the retired same-field dry-domain diffusion (FSR-01) stays retired.
  - Until it exists, the M2, M3 and M4 benchmark runs wait. The existing algebraic wet extension (`wall_compatible_normal`) is the comparison baseline.
  - Reason: advecting φ with the coupled fluid velocity leaves dry vertices at zero velocity, and the resulting lag failed `linear_sloshing_2d` at L/h = 64.
  - **Implemented and merged 2026-09-30 (`6977c5ac`..`02da73ea`, new `Application/Core/LevelSetPdeVelocityExtension.{h,cpp}`).**
    - The known set K is the wet vertices plus every vertex of the retained interface cells, the same seed as `wall_compatible_normal`, so w = u on the interface.
    - On every other vertex w solves, with Dirichlet data from K, one of two parameter-free symmetric problems:
      - `pde_harmonic`: (∇w, ∇v) = 0;
      - `pde_normal`: ((n·∇)w, (n·∇)v) = 0 with n = ∇φ/|∇φ| per cell.
    - The extension covers all dry vertices (no band). A band edge brought back a velocity jump; a band remains only as a diagnostic option.
    - Wall-normal components are zero on dry wall vertices, using the fluid's strong wall conditions.
    - Each rank contributes its owned dry cells; every rank assembles the same system in global-ID order and solves it by sparse LU, so the result is independent of the partition.
    - Two couplings, selected by `Advection_velocity_extension_coupling`:
      - `prescribed` writes w to the separate prescribed advection field, as D9 specified; the transport sees it one outer pass late.
      - `monolithic` installs the same problem as frozen rows of the existing algebraic extension unknown; it never touches the momentum rows.
    - Both the method and the coupling must be named; there is no default. The run fails closed on a singular solve, a zero ∇φ (normal operator), non-simplex dry cells, or amplification above 16×.
    - Tests: 8 serial unit tests, 2-rank parity to 1e-13, driver selection tests and 48 Python tests. Application CTest 4/4 (job `46108807`).
    - Recommended variant: `pde_harmonic` with `monolithic` coupling. It is always well-posed (each dry value is a convex combination of its neighbours) and keeps the coupled-field outer-pass counts. `prescribed` coupling raises static-drop start-up steps to 9–11 outer passes against the 12-pass cap. The replicated dry-region solve may need a distributed solve for large 3D decks.
- **D10, 2026-09-30: space and time convergence are judged separately.** Spatial convergence is gated with the time-step error removed (a small fixed Δt or a converged-Δt reference), and a separate Δt study is run at a fixed mesh. Refining Δt with h let opposite-sign errors cancel.
- **D11, 2026-09-30: volume criteria gate the maximum deviation over the run**, including any reversible oscillation of the P1 area.
- **D12, 2026-09-30: sloshing damping error ≤ 5% at the finest level** (pass/fail), matching the capillary-wave criterion.
- **D14, 2026-10-05: kinematic reconciliation of the transported level set.**
  - The benchmark generators (sessile drop, static drop, linear sloshing, capillary wave) write `Enable_kinematic_reconciliation=true`; `--kinematic-reconciliation off` reproduces the earlier decks.
  - The solver default stays off until it has been tested on more physics.
  - Its fixed internal constants (halfway limit 0.5, at most 8 fixed-point iterations, the sign and cut-class guards) are accepted for now under P1.
- **D15, 2026-10-05: the sessile-drop protocol uses the PDE velocity extension** (harmonic, monolithic), as the other free-surface benchmarks do.
- **D13 result (2026-10-05; merged `b7d55fad`..`aa811c43`; opt-in `Surface_tension_semi_implicit=NormalIncrement`, default off and bitwise identical; FE 34/34, Physics 7/7, Application 4/4).** Validation is in the design note §9.
  - **M2 static drop:** La = 12 passes every gate at Δt = 0.04, 0.02 and 0.01. At R/h = 32 the pressure-jump error is 3.27e-5 (order 2.18), the same as the 2·Δt_B reference, with 618 instead of 4,000 steps at Δt = 0.02, about 6× fewer outer passes.
  - **First La = 120 pass**, at Δt = 0.01 (3,900 steps instead of 24,900), or at 0.02 with kinematic reconciliation, which removes the R/h = 8 volume failure.
  - **Capillary wave:** runs at 25–100 steps per period. Without the term it fails at step 0 for λ/h ≥ 32 at 100 steps per period. Observed time order is about 2 in frequency and 1.8–1.9 in damping. The damping gate at λ/h = 32 still fails (6–7%, a spatial error).
  - **Sessile drop:** contact-line behaviour is unchanged at 2–4× the protocol step.
  - **Energy:** does not increase, except for two start-up steps accepted on a frozen epoch after a topology cycle (relative 3.5e-7 and 7.6e-7).
  - **Risks:** frozen-epoch acceptance leaves the term non-zero; GMRES iterations rise to about 150 at the largest steps.
- **D19, 2026-10-05: new time-step protocols built on D13.** The lagged-increment term is on by default in the M2 and M3 generators.
  - M2: one fixed physical Δt for all levels, Δt = 0.02 at La = 12 and 0.01 at La = 120.
  - M3: 50 steps per inviscid period at every level.
  - Each protocol is checked against a Δt/2 run.
  - Criterion in `tolerances.json`: every gate passes in both studies, and the gated quantity changes by at most 0.1% when the step is halved (M2: pressure jump at the finest level; M3: frequency ≤ 0.2%, damping ≤ 1% at the finest level).
  - The old protocols stay reproducible through generator options.
  - **Implemented 2026-10-05 (`c5798e96`, `0fbe786c`; benchmark Python tests 114/114):**
    - New generator defaults, with the old protocols reproducible bitwise:
      - M2: `--dt-multiple 2|1 --surface-tension-semi-implicit None`;
      - M3: `--dt-rule capillary-limit --surface-tension-semi-implicit None`.
    - `verify.py` gates the Δt criterion between the Δt and Δt/2 groups at the finest common level, and prints "not evaluated" when only one Δt is given. M2 requires every level at Δt/2; M3 requires only λ/h = 64.
    - `fitted_capillary_wave_2d` is pinned to the capillary-limit rule, so it is unchanged.
    - **New protocol runs:** binary `aa811c43`, PDE transport plus kinematic reconciliation, `surface_stress`, outputs in `/scratch/users/zsexton/free-surface-benchmarks/protocol-2026-10-05/`:
      - job `46704017`: M2 La = 12, R/h = 8/16/32 at Δt and Δt/2, 4 ranks each;
      - job `46704018`: M2 La = 120, same layout;
      - job `46704019`: M3 λ/h = 16/32/64 at 50 steps per period plus λ/h = 64 at 100, serial.
    - **M3 result (job `46704019`, all 4 runs in about 40 min):**
      - frequency passes: 1.58e-2 / 3.94e-3 / 1.39e-3, order 1.75;
      - volume passes: ≤ 2.1e-6 with reconciliation;
      - the Δt criterion passes at λ/h = 64: frequency changes 9.8e-4 and damping 2.7e-3 when the step is halved;
      - **damping fails only at λ/h = 32** (7.1% > 5%). It converges at order 2.9 to 0.39% at λ/h = 64, so it is a spatial error at λ/h = 32.
    - **M2 rerun:** the first M2 jobs (`46704017`, `46704018`) failed at step 1 with the 4-rank maintenance consensus bug, because the binary `aa811c43` predates the MPI follow-up. They were resubmitted on `3bc60e4e` as jobs `46787442` (La = 12) and `46787451` (La = 120).
    - **M2 result under D19 (2026-10-06, binary `3bc60e4e`, 4 ranks per run, verified with `verify.py`): both Laplace numbers PASS every gate at Δt and Δt/2.**

      | La | Δt | pressure-jump error at R/h = 32 (order) | max volume drift | Δt criterion (pressure-jump change) |
      |---:|---:|---:|---:|---:|
      | 12 | 0.02 / 0.01 | 3.29e-5 (2.18) / 3.29e-5 (2.19) | 2.1e-9 | 1.2e-10 ≤ 1e-3 |
      | 120 | 0.01 / 0.005 | 3.00e-5 (2.08) / 3.01e-5 (2.10) | 8.1e-10 | 5.4e-8 ≤ 1e-3 |

      Velocity-growth ratios stay ≤ 0.99 and the parasitic capillary number decreases with R/h at both La. Wall time on 4 ranks: R/h = 32 took 2.7 h (La = 120, Δt) and 5.0 h (Δt/2). The 2D part of M2 is complete; the 3D static drop remains.
- **D20, 2026-10-06: the M3 damping gate applies at the finest level, λ/h = 64** (≤ 5%; it also applied at λ/h = 32 until now). This matches M2, which gates at its finest level, and the sloshing damping criterion (D12). The observed-order requirement over 16/32/64 stays.
  - The change was made after the first D19 protocol run (job `46704019`) had been seen. The damping error converges at observed order 2.9, from 7.1% at λ/h = 32 to 0.39% at 64, so the λ/h = 32 excess is a resolution error, not a method error. This is the one adjustment allowed for this tolerance (§5).
  - `capillary_wave_2d/tolerances.json` (`at_level` 64, the earlier value kept as `at_level_before_D20`), README table and two new synthetic tests.
  - **M3 passes under D19 + D20** (same runs, re-verified): frequency 3.94e-3 at λ/h = 32 (order 1.75), damping 3.95e-3 at λ/h = 64 (order 2.90), volume ≤ 2.1e-6, Δt criterion 9.8e-4 / 2.7e-3. The Δt/2 run at λ/h = 64 also passes (damping 6.6e-3, volume 1.3e-6).
- **D21, 2026-10-06: the sessile-drop protocol enables the sign-definite patch bounds** (`Enable_sign_definite_patch_bounds=true`, written by `sessile_drop_2d/generate_case.py`; `--sign-definite-patch-bounds off` reproduces the earlier decks). The static-drop, capillary-wave and sloshing generators keep them off; the solver default stays off.
  - Why: the P1 Galerkin transport step has no local maximum principle. Next to a contact line a wall vertex whose whole patch is in one phase drifts across the isovalue and creates a spurious wall spot (the "4 wall crossings" that made `verify.py` reject the full R/h = 16 runs, with or without reconciliation). The bound clamps such a node to the range of its previous patch values; nodes of cut cells never change, so the interface, contact line and liquid area are untouched. No parameter; partition-independent reductions.
  - Solver code merged with the MPI follow-up (`cc7cdaee`, `3bc60e4e`); generator default and README (`11c69cd9`, `1508d98f`).
  - **Validation (R/h = 16, `SurfaceStress`, PDE transport, reconciliation on, job `46685007`):** two wall crossings at all 101 outputs at 60° and 120°; final angle errors 1.745° and 0.660°; base and apex errors below 0.6%; area drift 8.7e-6 and 1.5e-5. The bounds act on at most 8 nodes per step (corrections ≤ h/330) and add no measurable time. With the option off the output is bitwise identical.
- **D22, 2026-10-06: faster turnaround for free-surface runs.** Measured cost split (sessile R/h = 16; capillary wave λ/h = 16 and 64):
  - 4.05 outer geometry passes per sessile step (4.8 for the capillary wave at λ/h = 64), with 57–61% of wall time outside the Newton solve (geometry regenerated on every pass, constraints, maintenance). Assembly is 23–28%. The linear solve is 7–10% at the coarse levels but 33% at λ/h = 64, where GMRES needs 378 iterations per Newton iteration (82 at λ/h = 16).
  - Sessile steps grow as h^-1.5 under the capillary limit (2,800 / 7,900 / 22,300 at R/h = 16 / 32 / 64).
  - More compute raises throughput but barely shortens one 2D run (4 ranks give 3.1× at R/h = 32; ghost layers and the replicated dry-region solve limit further gains), so the work goes into the solver and the protocol.
  - Approved work:
    1. A sessile protocol with the lagged term (D13) and one fixed physical Δt for all levels, as D19 did for M2/M3. The Δt criterion is fixed in `tolerances.json` before the decisive runs, and the protocol is adopted only if it passes at Δt and Δt/2 (R/h = 16, 32). Current-protocol runs at R/h = 16/32/64 serve as references.
    2. Fewer and cheaper outer geometry passes per step: bitwise identical where possible, otherwise opt-in and rank-independent.
    3. A rank-independent sparse direct solve option, then inexact Newton forcing terms, both opt-in.
  - Already queued: constraint build, post-merge hot spots, dry-cell records, LTO + PGO (D16), multithreaded assembly. Development checks use R/h = 16 runs and restarts from saved states; R/h = 64 is reserved for acceptance.
- **D23, 2026-10-06 (taken under the user's auto-approval window, 17:34–21:34): linear-solver and predictor options stay opt-in; the benchmark protocols are unchanged.**
  - The gathered sparse direct solve (`<LS type="Direct">` with FSILS) is opt-in. It is recommended for 2D development runs on 1–4 ranks when GMRES needs hundreds of iterations per Newton iteration (capillary wave λ/h = 64: −27% serial, −17% on 4 ranks; static drop R/h = 32 early transient: −40%). It is neutral for full M2 runs on 4 ranks and at 8 ranks, and not viable in 3D (sphere L8: 11× slower per solve, 7.2 GB on rank 0). Across rank counts it agrees to 1e-12, the same size as GMRES's own spread (7e-13). M2 La = 12 and M3 pass with it. The protocols keep GMRES so that gated results stay comparable with earlier runs.
  - Eisenstat–Walker forcing (`<Inexact_Newton_forcing>`) stays off. It raised Newton iterations by 70–90% and slowed every case, because most passes need only one Newton iteration.
  - The generalized-α rate-extrapolation predictor (`Generalized_alpha_predictor=RateExtrapolation`, fields `phi`) stays opt-in. It is 20–24% faster per step and gives the same results on 1, 2 and 4 ranks to 1e-14. It is as far from a 100× tighter-gate reference as the default is, and it moves the M2/M3/M4 gate metrics by at most 1.5e-6 relative. Making it the default would change every result within the nonlinear tolerance, so that waits for an explicit user decision.
  - Measured before the merge: commits that are bitwise identical on the default path cut a further 10–14% per step on top of 119818c3 (check-only passes assemble only the residual, redundant cut-context rebuilds removed).
- **D24, 2026-10-06: the fixed-step sessile protocol is not adopted** (outcome of the pre-registered check approved under D22; generator default unchanged). `sessile_drop_2d/generate_case.py` gains non-default options (`--dt-rule fixed`, `--dt-multiple`, `--dt-divisor`, `--surface-tension-semi-implicit`); default decks are bitwise identical. `verify.py` gates the pre-registered `time_step_criterion`: every M4 gate at dt and dt/2; final angle within 0.1°; base and apex within 0.1%; history angle within 0.5° and history base within 0.1%; two wall contact points at every output. Results (binary `4e604d10`, 4 ranks; README "Fixed-step validation"):
  - **R/h = 16: the contact angle is not time-converged, at any step tested, including the current protocol step.** The final angle moves 0.1–1.5° per halving from 2dt to dt/4 with no trend toward zero (60°: error 1.93 / 1.75 / 1.45 / 1.16°; 120°: 0.64 / 0.65 / 0.51 / 1.84°). Base and apex converge within about 0.15%. At T the contact lines still creep (capillary number 4e-3 to 9e-3), and when a partly pinned contact line crosses each wall vertex depends on dt, which sets the local circle-fit angle.
    - With the lagged term at the protocol step the result changes by at most 0.01° (final angle) and 0.12° (history), and mean outer passes fall from 4.05 to 3.4–3.7.
  - **R/h = 32 and 64: runs fail at every step tried, including the current protocol**, so no dt pair exists there. The failure modes are the same as in the current-protocol study:
    - outer-loop stagnation at the 12-pass cap: R/h = 32 120° at t = 7.9 in the reference run, and at t = 5.9–11.6 at other steps; R/h = 64 60° at t = 0.39;
    - the 4-rank aggregation owner disagreement (R/h = 32 60° at t = 0.267);
    - the rollback failure (R/h = 32 60° in the reference run at the same t = 0.267, and R/h = 64 120° on 8 ranks).
  - **Cost:** at fine levels GMRES iterations grow with the step: R/h = 64 120° needs 1,650 iterations per solve at the fixed step against 360 at the current protocol. A working fixed step would save at most about 3× there.
  - **Consequences for M4:**
    - The solver failures (debugging agent, branch `dev/fix-sessile-mpi-robustness`) block the resolution study under any protocol.
    - The angle criterion needs a protocol decision once the runs complete. Options, not decided: a longer run (for example 10 viscous times) so the end state is closer to rest; or an angle tolerance that allows for the dt and vertex-crossing scatter, since base and apex converge.
- **Reference study status (2026-10-06, binary `4e604d10`, current protocol):** R/h = 16 passes at 60° and 120°. Every R/h = 32 and 64 run failed:
  - R/h = 32 60°: rollback failure at step 172 (4 ranks);
  - R/h = 32 120°: outer cap at step 5096 (t = 7.9) after 7.75 h (4 ranks);
  - R/h = 64 60° and 120°: aggregation owner disagreement (8 ranks; 60° at setup, 120° after step 459).
- **D25, 2026-10-07: protocol for the 3D static sphere (M2, 3D part).** The user approved starting it and a larger memory budget, and left the four open 3D questions to the coordinator's recommendation:
  1. **Gating level R/h = 16**, with the observed order over R/h = 8/16. R/h = 32 is not affordable. Gated at R/h = 16: pressure-jump error ≤ 1% with order ≥ 1; parasitic capillary number decreasing from 8 to 16; no velocity growth; volume drift ≤ 1e-4.
  2. **Memory:** the dry-cell compaction is merged (R/h = 16 peaks at about 19 GB serially, against an estimated 49 GB before). Jobs may use up to a full node (at most 8000 MB per CPU).
  3. **Box:** keep the 3R cube that the benchmark and its tests were built for.
  4. **Wet-extension map output:** already opt-in (Perf 8); transport is the PDE extension.
  - **Time step:** the D19 static-drop protocol, with the lagged normal-increment term on and Δt = 0.02 at La = 12 for both levels. The Δt/2 check runs at R/h = 8 only. In 2D halving the step changed the pressure jump by 1e-10 (La = 12), and a Δt/2 run at R/h = 16 would cost days.
  - **Form:** `SurfaceStress` only, since both KAG forms fail M2 in 2D.
  - **Binary:** `svmultiphysics-39c88f74-ltopgo`, with multi-rank runs (FSILS).
- **D26, 2026-10-07 (user's auto-approval window): the sessile and MPI robustness fixes are accepted** (branch `dev/fix-sessile-mpi-robustness`).
  - **A, aggregation owner disagreement on 4 and 8 ranks.** The finalized-row check exempts a rank that sees a slave only deep in the halo. It recognized such a rank by a closed master being absent, but closure removes an absent Dirichlet wall master, so ranks that correctly carry no line were rejected.
    - The exemption now also covers a non-owning rank that lacks a master of the unclosed line. That is the same rule the installation and `ParallelConstraints::validateConsistency` use. Ranks that hold a line, own the slave, or see all masters are still compared, and every rank that assembles with the slave must still see every master.
  - **B, "rollback failure".** It was A raised in the entry synchronization of the outer fixed point. The rollback re-synchronized the same state and failed again. The failure is now reported as a step failure with both messages, and the TimeLoop restores the accepted state and retries with a smaller step or stops with the cause.
  - **C, FSILS GMRES deadlock.** Shared Dirichlet-face reductions returned early on ranks with an empty face part. Those ranks now take part with zeros.
  - Each fix has a regression test that fails before the fix.
  - **Evidence:** sessile R/h = 64 on 8 ranks ran 300 steps (60°, failed at setup before) and 650 steps (120°, failed at step 459). R/h = 32 60° on 4 ranks ran 400 steps (failed at 172). The capillary wave λ/h = 64 on 8 ranks completed all 200 steps (failed at 86). Reference set bitwise identical, 2- and 4-rank parity bitwise identical, CTest 88/88.
- **D27, 2026-10-07: failure D, outer-loop stagnation, is open.**
  - Seen at R/h = 32 (120° current protocol at t = 7.9; 60° at larger steps) and R/h = 64 (60° at t = 0.39). Steps hit the 12-pass cap while still contracting slowly: about 0.41 per pass, or about 0.8 with an oscillating sliver cut cell.
  - The existing opt-in Aitken relaxation took 7 passes on one such step, where a cap of 20 needed 13.
  - The outer-pass agent is evaluating a higher cap, relaxation, the predictor and a sliver fix. The sessile resolution study waits for it.
- **D28, 2026-10-07 (user's auto-approval window): outer-loop stagnation fixed with a higher pass limit and deferred Aitken relaxation; the default changes, bitwise on every step accepted within 12 passes.**
  - **Diagnosis:** the slow mode alternates sign (contraction λ ≈ −0.43 at R/h = 32 60°; −0.74 to −1.08 at R/h = 32 120°, where plain iteration slowly diverges). The driver is a sliver cut cell at the contact line whose active fraction alternates between passes (about 2e-5 to 4e-4).
  - **Change:** `Outer_fixed_point_max_passes` defaults to 30 (was 12) and `Outer_fixed_point_relaxation_start_pass` to 12 (0 = off, 1 = every update). The cut-topology restart limit follows the pass limit.
  - **Effect on earlier results:** steps that converge within 12 passes never reach a relaxed update, so every run that completed before is bitwise identical. Only steps that previously failed, or that adaptive runs previously retried with a smaller step, now converge at their own step.
  - **Evidence (4 ranks):**
    - every reproducible stall completes: R/h = 32 60° at 2dt, 200 steps, at most 13 passes; R/h = 32 120° restart, 150 steps, at most 19; R/h = 64 60° dt/2 restart, 60 steps;
    - 1, 2 and 4 ranks agree to 2.4e-13;
    - the result differs from plain 30-pass iteration by 4e-7 (velocity), against a tolerance-level spread of 1–5e-5;
    - reference set bitwise identical, CTest 88/88, `test_fe_timestepping` 284/284.
  - **Rejected:**
    - a higher cap alone: R/h = 32 120° still fails at 30 passes;
    - the predictor: R/h = 32 120° still fails;
    - a sliver prune threshold, which would change the discretization;
    - relaxing every update stays opt-in: it is faster (up to 37%) but moves the R/h = 32 120° result 10–50× more.
  - **Caveat:** in the late R/h = 32 120° regime, tolerance-level perturbations grow (phi differences of about 1.5e-3, and local velocity up to 10%). The M4 angle results there must be read with that sensitivity in mind.
- **D29, 2026-10-07 (user's auto-approval window; the M4 protocol question became blocking): the sessile resolution study runs to 10 viscous times.**
  - Settings: 200 outputs, the same cadence as before; the capillary-limit Δt is unchanged; binary `688a625a` (D28) with LTO + PGO.
  - An R/h = 16 Δt/2 pair at the longer run measures whether the contact angle settles once the contact lines have stopped creeping (D24: at 5 viscous times it moved 0.1–1.5° per halving).
  - If it still moves by more than about 0.5°, an angle tolerance that allows for the Δt and vertex-crossing scatter goes to the user.
  - The generator default (5 viscous times) changes only after the results.
  - Jobs `46899877` (R/h = 16 and 32, plus the R/h = 16 Δt/2 pair) and `46899878` (R/h = 64, 8 ranks each).
- **D30, 2026-10-07 (user): a second round of FE-infrastructure speed-ups (physics-agnostic), in three agents.**
  1. MPI scaling: per-rank phase profiles at 1–16 ranks; ghost depth computed instead of fixed at 8; batched collectives; no replicated serial work; cut-weighted partitioning only if it changes round-off alone. This includes the CTest case that is about 13× slower on 2 ranks than serially and sets the 25–45 min test cycle.
  2. Incremental cut, snapshot and constraint regeneration, and an assembler and sparsity pattern kept across passes and steps; bitwise. Then threads for per-cell geometry rebuilds, bitwise for any thread count.
  3. Quieter default logging: the held proposal `e2efc6cc` plus other unparsed per-pass lines, moved to DEBUG; the solution is unchanged. Then an opt-in scalable preconditioner whose results do not depend on the partition: a field split from the generic block layout with partition-independent inner solves.
  - Measured starting point (s/step at 1/2/4/8 ranks): static drop R/h = 32 14.9 / 8.7 / 5.6 / 3.3 (57% at 8); sessile R/h = 32 2.38 / 1.49 / – / 0.86 (35%); capillary wave λ/h = 64 61% at 4 ranks.
- **D32, 2026-10-07 (user): the 3D static-sphere R/h = 16 run (D25) launches only if its measured step time fits within the 7-day job limit.**
  - The PDE velocity extension's replicated dry-region factorization was 41% of a 3D R/h = 16 step. It is now one component per rank with a 3-entry cache, bitwise identical (`f6057e20`).
  - The step time is then measured with a short probe: about 10 steps on 16 ranks with `<Ghost_layers>12</Ghost_layers>` (D31).
  - The full run starts only if setup + 618 × the mean step time, plus 10% margin, fits within 7 days.
- **D29 result (2026-10-07, binary `688a625a`-ltopgo, 4 ranks): running to 10 viscous times does not settle the sessile drop; the M4 sessile gates fail and the trend is wrong.**

  | case | angle error (L/R mean) | base err | apex err | max dA/A | velocity growth | Ca at T |
  |---|---:|---:|---:|---:|---:|---:|
  | 60°, R/h = 16, Δt | 2.25° | 7.8e-3 | 1.1e-3 | 1.0e-5 | 2.11 | 1.3e-2 |
  | 60°, R/h = 16, Δt/2 | 2.92° | 3.7e-3 | 1.7e-3 | 1.3e-5 | 1.15 | 6.3e-3 |
  | 120°, R/h = 16, Δt | 2.55° | 9.3e-3 | 2.7e-3 | 1.4e-4 | 0.41 | 9.4e-3 |
  | 120°, R/h = 16, Δt/2 | 5.78° | 1.2e-2 | 2.7e-3 | 1.3e-4 | 0.89 | 9.0e-3 |
  | 120°, R/h = 32, Δt | 4.08° | 5.3e-2 | 2.0e-2 | 8.7e-4 | 0.47 | 1.2e-1 |

  - **Comparison with 5 viscous times:** at 5 viscous times R/h = 16 had angle errors of 1.75° (60°) and 0.66° (120°), with velocity growth 0.74 and 0.51. Running longer makes the angle error larger and, at 60°, makes the velocity grow.
  - **Δt sensitivity:** halving the step still moves the final angle by 0.66° (60°) and 3.2° (120°).
  - **Refinement:** at 120° the R/h = 32 errors are larger than the R/h = 16 errors, and the area drift (8.7e-4) exceeds the D11 limit.
  - **Failed runs:**
    - R/h = 32 60° stopped at step 12,373 (t = 19.2) with a small-cut aggregation `no_valid_root_proposal` (4 ranks).
    - R/h = 32 120° completed all 15,800 steps but reported "TimeLoop: max_steps exceeded". The accumulated time ends 6.6e-12 short of t_end, which is beyond `TimeLoop`'s fixed 1000·ε tolerance, so the post-loop check fails. This is a physics-agnostic end-time bug.
  - **Conclusion:** the drop does not reach the Young equilibrium, and the contact lines keep moving at Ca of about 1e-2. Together with the Ren–E result (the contact-point balance shares the uncompensated Young force with the viscous/slip stress in the contact element), this points to the D4 contact-line formulation, not to the time step or run length.
  - The R/h = 64 run (job `46899878`) is still running.
- **D33, 2026-10-07 (user): M4 next steps after the sessile and Ren–E results.**
  - **Sessile R/h = 64 cancelled.** Job `46899878` stopped at step 7,204 (60°, t = 3.96) and step 2,399 (120°, t = 1.32), because the R/h = 32 result already shows the wrong trend.
  - **After the weekly reset (2026-10-08), one agent analyses the discrete contact-point force balance:** why the D4 sessile drop does not reach the Young equilibrium, and why Ren–E speeds are below the law by an amount set by μ·M. It proposes a consistent fix.
  - **Three small fixes approved for after the reset:**
    1. The `TimeLoop` end-time tolerance should allow for round-off accumulated over the steps. Every run that ends normally today stays bitwise identical; runs that complete all steps within accumulated round-off of t_end no longer report "max_steps exceeded".
    2. Small-cut aggregation failures near walls (`no_valid_root_proposal` for nearly full cells, and isolated wet wall patches; sessile R/h = 32 60° and capillary rise level 10).
    3. A failed step's rollback must leave the system set up, so that the real cause is reported instead of "setup() has not been called".
  - **Choices the wetting agent took during the approval window (D-W1 to D-W8), confirmed on the coordinator's recommendation:**
    - **Ren–E criteria:** confirmed as pre-registered. The finest-level RMS law error limit is 10%; the run fails it (R/h = 32: 17% advancing, 35% receding).
    - **Capillary rise, accepted:**
      - no level-set inflow condition on the bottom;
      - the capillary step bound dt ≤ 0.7·√(ρh³/2πγ) as candidate-protocol revision 2;
      - the gathered direct solve (D23);
      - comparison over a partial time window until level 10 completes.
    - **Rate initialization off** (`SVMP_GENERALIZED_ALPHA_PDE_UDOT_INIT=0`): accepted, but the setting should become a deck key rather than an environment variable.
    - **Wider aggregation guards in the capillary-rise deck (6 and 12 instead of 4): provisional only.** Results that rely on them are flagged; after fix 2 the deck returns to the default guards and is rerun.
    - **Diagnostic jobs pinned to the protocol node:** accepted.
- **D34, 2026-10-08 (user): contact-point diagnosis and next steps for M4.** Analysis by the contact-point agent (branch `dev/contact-point-balance`):
  1. **The discrete Young equilibrium is steady and attracting.** Caps started at θ_e stay at rest for 5 viscous times, with an angle error of 0.004–0.2° and Ca about 9e-5. This holds for any slip length, and with reconciliation or patch bounds off.
  2. **The sessile failure is level-set degradation near moving contact lines.** Reinitialization is off in the protocol, so nothing regularizes the level set.
     - |∇φ| grows to 10–16 on the wet side.
     - Behind receding lines the dry wall side flattens (φ ≈ +h over several cells), and wall values become non-monotone.
     - This drives spurious currents (Ca ~ 1e-2), creep, and stick-slip at wall-vertex crossings (14° angle jumps at 120°).
     - It is also the source of the wall films and spots: transport errors of order h flip dewetted wall vertices.
  3. **The Ren–E deficit comes from aggregation.** The dry wall node of the contact edge is always an aggregation slave, so the contact point has no velocity DoF. The weak point law is imposed through interior rows, where bulk stiffness takes a share. The deficit decays only like 1/ln(l_s/h).
  - **Decisions:**
    - A diagnostic first: the relaxation with the existing reinitialization, and restarts of the D29 states with φ redistanced while keeping the zero set.
    - Prototype an opt-in contact-point velocity DoF for Ren–E.
    - The level-set regularization near contact lines (or turning reinitialization on in the sessile protocol) is decided after the diagnostic.
  - **Aggregation fix 2:** part 1 (the extrapolation guard is now independent of vertex order) is accepted. Part 2 (the rootless fallback) is opt-in only, because pinning a connected wall film degrades results (capillary-rise apex RMS 0.22 → 1.23 mm after t = 0.416 s). The capillary-rise deck returns to the default guards; the clean comparison window is [0, 0.416] s.
  - **Threaded assembly (opt-in `Assembly_threads` / `SVMP_ASSEMBLY_THREADS`):** the global system receives the same insertion calls as serial assembly for any thread count; one thread team is shared with the geometry threads. 60 of 60 byte-level comparisons are identical across thread and rank combinations, TSan is clean, and CTest passes 90/90. For 3D at R/h = 16 on one node, 8 ranks × 3 threads take 1,223 s per 2 steps, against 1,530 s with 16 ranks × 1 thread (−20%), with 29% less memory; the cut-volume imbalance is the main reason 16 ranks are no faster than 8.
  - **Issue H:** the outer loop now exits on a persistent two-state constraint cycle from refresh 13, finishing on the frozen problem. It changes only steps that previously failed. The source of the cycle is cells whose active fraction rounds to 1.0 without being marked full; that classification is fixed in `716b1a00` (D35 item 9), and the exit stays as a safeguard.
- **D25 result (2026-10-10): the 3D static sphere passes every M2 gate. M2 is complete in 2D and 3D.**

  | R/h | Δt | pressure-jump error | Ca_sp at T | velocity growth | max dV/V | ranks, wall time |
  |---:|---:|---:|---:|---:|---:|---|
  | 8 | 0.02 | 7.54e-4 | 2.9e-3 | 0.53 | 3.2e-6 | 1, 21.8 h |
  | 16 | 0.02 | 1.77e-4 | 1.1e-3 | 0.25 | 6.7e-7 | 16, 27.9 h |
  | 8 | 0.01 | 7.68e-4 | 5.3e-4 | 0.28 | 2.0e-6 | 1, 30.6 h |

  - **Order:** 2.09 over R/h = 8 and 16. Ca_sp decreases from 8 to 16.
  - **Time-step criterion at R/h = 8:** the pressure jump changes by 1.5e-5 when Δt is halved (limit 1e-3).
  - **R/h = 16 halo:** 0 rejected fill columns and `exact_halo=1` over 1,220 aggregation refreshes (12 layers, 16 ranks).
  - **R/h = 8 at Δt/2:** one constraint-cycle exit, at step 72 (D34, issue H).
  - **Binaries:** `688a625a`-ltopgo (R/h = 8 at Δt), `48b28800` (R/h = 8 at Δt/2; serial, identical to `688a625a` except at the cycle-exit step), `28eb7f4a`-ltopgo (R/h = 16).
  - Outputs are in `/scratch/users/zsexton/free-surface-benchmarks/static_sphere_3d/d25/` (verify_d25.txt/json), archived to Oak.
- **D35, 2026-10-10 (user): open decisions resolved.**
  1. **Sessile:** build an opt-in, area-conserving redistancing of the contact band. It restores |∇φ| ≈ 1, including at cut-cell vertices, with bounded and reported interface displacement. The work also includes finding out why the projection reinitialization never converges (560 of 560 calls skipped).
     - **Result (2026-10-11, `06dc7c43`..`a41ee253`, opt-in `Enable_interface_preserving_redistancing`, default off and bitwise):**
       - φ is replaced by the exact signed distance to its own P1 zero set, continued past contact points or lines in its own plane so the discrete angle is kept. A lumped kinematic restoration then puts the interface back node by node, reverting the whole cells around any frozen DOF.
       - It fires once the interface has moved one cell (accumulated max|w|·Δt over cut-cell vertices ≥ the smallest cut-cell edge), so it is independent of Δt and never fires at rest. 2D (Triangle3) and 3D (Tetra4); partition independent.
       - Redistancing every step was itself the source of the residual currents: each call perturbed φ by about 2e-4.
       - **Sessile R/h = 16, T = 10:** angle errors 0.023° (60°) and 0.11° (120°), against 2.25° and 2.55° in D29; base ≤ 3.1e-4; max dA/A ≤ 7.4e-6. The pre-registered Δt criterion passes: final angle changes 0.0035° and 0.011°, history 0.18° and 0.32°. Same call count at Δt and Δt/2 (4 and 7). A half-cell threshold changes the angle by 0.025°.
       - **Capillary rise, level 10** (per-step version): runs past 0.416 s with no wall film; apex RMS 0.024 mm on [0, 0.416] s.
       - **Why the projection reinitialization never converged:** it uses a fixed 0.3 relaxation, and one global bisection factor that goes to 0 whenever a crossing moves. That makes its 1e-6 convergence test unreachable.
  2. **Ren–E:** after (1), build the strong contact-point law as an opt-in constraint: u(x_c)·t_w = Mγ(cos θ_e − cos θ_cell).
     - **Result (2026-10-11, `2adc9768`, opt-in `Contact_line_law_enforcement=Strong`):** `ContactPointVelocityConstraint` imposes the law as an inhomogeneous line on the tangential velocity, substituted for the dry vertex's aggregation line. It is owner-routed and fails closed when a master is missing. It needed the extension-kernel fix `2c4c9cdd`: Newton assembly of the extension rows had counted the inhomogeneity twice.
       - **Ren–E protocol set** (R/h = 8/16/32 × three Δt, advancing and receding; 18/18 complete): geometric contact-speed error 1.4% (advancing) and 2.8% (receding) at R/h = 32, against 17% and 35% with the weak law. Δt change 0.3% and 0.05%; area drift ≤ 3.0e-5.
       - The strict mesh-convergence gate fails: the fluid law error is zero by construction, and the geometric error wobbles by 1–3% at vertex crossings with a mean of at most 1.0%. The contact line moves 7% (advancing) and 25% (receding) further than with the weak law, which removes the μM deficit.
  3. **The contact-edge DoF release trial** (`dev/contact-dof-release-trial`) stays parked; it is not merged.
  4. **M4 sessile protocol:** decided after (1). 10 viscous times for now; if the angle still moves by more than about 0.5° between Δt and Δt/2, an angle tolerance that allows for it will be proposed.
  5. **Aggregation multigrid preconditioner:** opt-in, recommended for development runs and 3D production runs. The benchmark protocols keep GMRES for comparability.
  6. **Generalized-α rate-extrapolation predictor:** used in development runs, not the default until M4 is settled.
  7. **Free-surface partition weighting:** allowed for 3D production runs. It changes the partition and hence the results at round-off, which is recorded with each run.
  8. **3D production configuration:** 8 ranks × 3 assembly threads per node (`SVMP_ASSEMBLY_THREADS=3`, `OMP_NUM_THREADS=1`, `--map-by slot:PE=3 --bind-to core`); results are bitwise independent of the thread count.
  9. **Issue H follow-up:** make the full/cut classification of cells consistent at round-off (active fraction rounding to 1.0). The earlier opt-in cycle exit is not pursued.
     - **Done in `716b1a00`.** A kept active volume rule that is not full-cell equivalent now counts as a cut cell even when its fraction rounds to exactly 1.0, like the same rule one ulp below 1. Before, it was neither cut nor full, so the aggregation roots switched between outer refreshes while the cut topology stayed the same.
     - **Rules with a fraction below 1 or a full-cell flag** are classified as before. Steps without such a rule are bitwise unchanged (9/9 reference cases; 2- and 4-rank sessile parity).
     - **Static sphere, R/h = 8 at Δt/2:** step 72 converges in 3 refreshes with a fresh zero-update certificate and no cycle exit; every step 0–83 needs at most 4 refreshes. Results are identical with the exit disabled. Output 084 differs from the exit-13 run by at most 1.3e-5 (φ), 4.2e-6 (velocity) and 8.7e-6 (pressure), with the same summary metrics.
     - **Capillary rise, level 10:** bitwise identical to `f4e6c1ea` up to its known wall-film stop at t = 0.416 s; its nearly-full wall cell has a real dry corner, so it is not this case.
  10. **Aggregation-ledger localization:** deferred until M4 wetting is settled.
  11. **Distributed direct solver (MUMPS 5.9.1, installed in scratch):** continues as an opt-in.
     - **Done in `621ac379` (opt-in, `FE_ENABLE_MUMPS=ON` builds; default OFF and unchanged).** `SVMP_PDE_EXTENSION_FACTORIZATION=mumps_serial` factorizes each PDE-extension component with sequential MUMPS on the rank that solves it. It is bitwise reproducible and bitwise identical on 2, 3, 4 and 8 ranks. Distributed `mumps` is as fast but not run-to-run reproducible on 3 or more ranks (up to 4.5e-15 relative); MUMPS 5.9.1 has no setting that fixes this.
     - **D25 R/h = 16, 8 ranks, 2 steps:** time loop 1,280 s → 999 s (−22%); PDE-extension share 23.7% → 2.0%; largest-rank peak memory 9.3 → 6.1 GB; same Newton and linear iteration counts; fields equal to round-off. At R/h = 8 the extension is about 1% of a step, so there is no gain.
  12. **M1 sloshing:** the frequency-order check uses the modal fit, and the damping check uses the modal amplitude.
  13. **Fitted M5 capillary wave:** the protocol amplitude is lowered to 0.0025λ for the frequency-order check.
  14. **Vertex crossings:** no fresh zero-update check before accepting a topology cycle; no re-anchoring of the backward-Euler energy history; the `SVMP_GENERATED_STATE_MAX_DISCONTINUITY_RESTARTS` environment variable is removed (the deck key replaces it).
  15. **Fitted ALE:** current-frame assembly for coupled ALE is confirmed. `MeshNitsche` becomes the qualified default for fitted free surfaces; the `Penalty` and `Nitsche` kinematics are kept as legacy options only.
  16. **Overlapping face files fail closed** with a clear message instead of a warning.
  17. **No 2D Coriolis term for now.**
- **D36, 2026-10-10 (user): four follow-ups to D35.**
  1. **Frequency-order error floor (#12, #13).** In `linear_sloshing_2d` and `fitted_capillary_wave_2d`, the frequency criterion's observed-convergence requirements (strict decrease where the criterion has it, and the minimum order) are not applied when the spatial error at every level is below 0.1% of the reference value. The limit at the gating level still applies, and both are reported either way. Justification: both studies are already at the floor set by the measurement and time-step errors. The sloshing modal errors are 0.020/0.051/0.057%. The fitted capillary-wave errors are at most 1.25e-4, the size of the shared-step time error (8.8e-5) and the finite-amplitude shift. At that size the sign changes between levels, so an order cannot be observed.
  2. **`mumps_serial` for 3D production runs from R/h = 16 on (#18).** Production binaries for these runs are built with `FE_ENABLE_MUMPS=ON` (`build_ltopgo.sbatch … mumps=1`, binary suffix `-ltopgo-mumps`) and run with `SVMP_PDE_EXTENSION_FACTORIZATION=mumps_serial`. The result is bitwise independent of the rank count; at R/h = 16 a step takes 22% less time and the largest rank 35% less memory (D35 item 11). The binary needs ScaLAPACK and METIS on `LD_LIBRARY_PATH`.
     - **First production binary:** `svmp-bin/svmultiphysics-2c4c9cdd-ltopgo-mumps` (job `47329658`, profile `39c88f74`). The default path is bitwise identical on the nine reference cases. With `mumps_serial` at 8 ranks × 3 threads, the D25 R/h = 8 two-step run is bitwise identical to the 8 × 1 measurement run of `248129dd` (16 outputs).
  3. **MUMPS build script (#19).** A copy of `build_mumps-5.9.1.sh` is kept in `$HOME/software-build-scripts/`, so the scratch install (MUMPS is linked statically) can be rebuilt after the scratch purge.
  4. **The superseded contact-point job `47293291` is cancelled.**
- **D37, 2026-10-10 (user): the 3D sessile groundwork starts now, in parallel with the 2D wetting work.** One agent and one job at a time. The steps:
  1. check that the D4 contact-angle mechanism, the PDE extension, the reconciliation and the patch bounds work on a 3D contact line;
  2. extend the opt-in interface-preserving redistancing to Tet4, keeping the discrete contact angle;
  3. write the benchmark `sessile_drop_3d` (90° first, R/h = 8 and 16), with tolerances set and approved before the first run;
  4. smoke run at R/h = 8 in the D35 production configuration (8 ranks × 3 threads, `mumps_serial`).
- **D38, 2026-10-10 (user): tolerances and protocol of the 3D sessile benchmark** (`sessile_drop_3d`, branch `dev/sessile-3d`).
  - **Case:** θe = 90°, starting from 120° at the same volume. Quarter domain with free-slip symmetry planes, which are not contact walls. The D4 configuration of `sessile_drop_2d`. R/h = 8 and 16, 10 viscous times.
  - **Criteria at R/h = 16, as in D25:**
    - largest sector contact-angle error over the contact line ≤ 2°, decreasing from 8 to 16;
    - base radius and apex height ≤ 2%;
    - volume drift ≤ 1e-4 in every run;
    - no velocity growth.
  - **Time step:** fixed Δt ≤ 0.02 with the lagged `NormalIncrement` term (Δt = 1.7496e-2, 1,400 steps), as for the 3D sphere. It is validated by the Δt/2 check at R/h = 8, whose limits follow the 2D sessile time-step criterion, including any change under D35 item 4.
  - **Redistancing:** the protocol enables the interface-preserving redistancing once the 2D sessile protocol adopts it; protocol runs wait for its 3D extension.
- **D39, 2026-10-11 (user): M4 protocol decisions after the redistancing and strong-law results.**
  1. **Ren–E criteria for an exactly imposed law (#20).** With `Contact_line_law_enforcement=Strong`, the law error is identically zero. The criteria therefore become:
     - geometric (transported) contact-speed error ≤ 10% at every level;
     - mean signed geometric error within ±2% and RMS geometric error ≤ 10% at every level, in place of strict decrease;
     - the Δt, area, sign and completion gates unchanged;
     - displacement self-convergence reported for both cases but not gated.
     Justification: the geometric error carries a zero-mean wobble of about 1–3% at wall-vertex crossings at every level, so a strict decrease would test that noise; the mean signed error shows whether the contact line lags the law. The Ren–E protocol uses the strong law.
  2. **Mirror-consistent aggregation tie-break (#22).** It is to be built as an opt-in and evaluated: among roots tied at the minimum graph distance, take the nearest centroid, with the cell ID only as a last resort. Making it the default would be a separate decision.
  3. **Velocity-growth gate at rest (#23).** In the sessile benchmarks the growth ratio is not gated when the final capillary number is below 1e-3, and it is reported either way. Justification: at rest both speeds are about 1e-4, so the ratio is noise (R/h = 16 120°: 1.005 at Δt, 0.92 at Δt/2). Unrelaxed runs (D29, Ca ≈ 1e-2) are still gated.
  4. **The sessile (2D and 3D, D38 item 4) and capillary-rise protocols enable the interface-preserving redistancing with the one-cell trigger (#24).** The generators turn it on by default, and an option reproduces the earlier decks.
  - **Sessile 60° protocol verdict (2026-10-12): PASS.** Redistancing with the trigger (binary `62df122c`), T = 10, R/h = 16/32/64; R/h = 16 and 32 also at Δt/2. Verified with `sessile_drop_2d/verify.py`.
    - Angle error 0.023° / 0.005° / 0.003°, decreasing, observed order 1.38.
    - Base 2.6e-4 / 8.4e-5 / 2.2e-5; max dA/A ≤ 7.4e-6.
    - Time-step criterion at R/h = 32: final angle change 0.0017°.
    - `exact_halo=1` in every multi-rank run.
  - **Sessile 120° protocol verdict (2026-10-13): PASS** (same protocol and binary).
    - Angle error 0.110° / 0.015° / 0.003°, decreasing, observed order 2.69.
    - Base 3.1e-4 / 9.9e-5 / 1.5e-5; max dA/A ≤ 7.4e-6.
    - Time-step criterion at R/h = 32: final angle change 0.0015°.
    - Velocity growth is not gated at rest (Ca ≤ 1.2e-4, D39); the R/h = 16 Δt ratio of 1.005 is the case that motivated that rule.
    - `exact_halo=1` in every multi-rank run, including R/h = 64 on 8 ranks. The 120° R/h = 64 run took 58.6 h, with 28 redistancing calls.
  - **The 2D sessile M4 item is complete at 60° and 120°**, the two angles of the D29 resolution study.
  5. **The capillary-rise level-40 failure (#25)** is diagnosed before any rerun: job `47358321`, 8 ranks, t = 0.048 s, `incomplete_distributed_aggregation_halo`, `canonical_master_not_relevant`.
     - **Cause and fix (`d61f469d`):** the derived 2D halo of 8 ghost layers was shallower than the aggregation root-path guard, which admits paths of up to 8 cells. The wall film produced such a path: rank 3 assembled a slave whose only roots, 5 and 8 cells away, both lay on rank 2. The derived 2D depth is now 12 (vertex star 3 + guard 8 + 1, as in 3D).
       - A restart from the last output runs past the failure.
       - The serial reference set is bitwise unchanged; 2- and 4-rank fields are identical at all 200 outputs; the exhaustive matrix passes.
       - Cost: +4–5% step time and memory.
       - The 8-layer R/h = 32 sessile runs had `exact_halo=1` throughout.
       - The redistancing was checked and is parallel-consistent.
       - L40 rerun: job `47419528`.
- **D40, 2026-10-11 (user): two M4 investigations, starting after the weekly usage reset (2026-10-15).**
  1. **3D sessile volume (#26).** The `sessile_drop_3d` protocol runs pass the angle criterion (largest sector error 0.91° at R/h = 8 and 0.11° at R/h = 16, decreasing), base and apex (≤ 8.8e-4 at R/h = 16). They fail D11: max dV/V is 1.2e-4 at R/h = 8, 1.8e-4 at R/h = 16 and 2.2e-4 at R/h = 8 with Δt/2. The whole change happens during the initial 120° → 90° spreading (first ~8 outputs, oscillating sign); at rest the volume is constant to about 1e-9. Redistancing calls change it by at most 1.7e-5. Find where 3D transport or reconciliation loses conservation during fast motion; the 2D drop with the same 30° change stays within 7e-6. Runs: `/scratch/users/zsexton/free-surface-benchmarks/sessile_3d/protocol-6e21160c`.
  2. **Capillary rise level 40 (#27).** With the halo fix (12 layers) the run passes the earlier t = 0.048 s failure. It stops at step 6404 (t ≈ 0.11 s) with `aggregation_no_root_inside_guards` for a velocity DOF on the wall at (5.0, 22.1) mm, about 7 mm above the contact line: a wall-film or sliver failure like level 10 before redistancing. Levels 10 and 20 run to 0.69 s with apex RMS 0.017 and 0.037 mm, within the reference uncertainty. Run: `/scratch/users/zsexton/svmp-dev-outer/runs/47419528-plan_l40long/L40_full`.
- **D41, 2026-10-18 (user): decisions after the move to the arm64 VM** (mbp, Apple M5 Pro, one Slurm node with 16 cores; migration note in agent-status). Results are recorded with their architecture; the Sherlock x86 bitwise baselines do not apply here.
  1. **Mirror-symmetric tie-break (D39 item 2): not adopted.** Analysis of the x86 evaluation runs: on the structured meshes every tied root also ties exactly in centroid distance, so the rule falls back to the cell ID; the 3D outputs are bitwise identical with the key on. In 2D it changes 8 of the 9 reference cases with no gain in symmetry or accuracy. The branch `dev/aggregation-mirror-tiebreak` stays unmerged; the 3D protocol keeps its quarter domain.
  2. **GCC builds compile with `-ffp-contract=off` (`a7570727`).** On arm64, GCC's default contraction fuses multiply-adds, so results depended on inlining and LTO/PGO binaries were not bitwise identical to plain builds. It costs no measurable time on arm64 and changes nothing for the generic x86-64 target.
  3. **arm64 test portability.** 47 unit tests fail on arm64 before and after the WP-4 fixes: producer arithmetic (x86-only directed-rounding paths), coefficient pairs, an interface-builder group, one Saye quadrature test, and one stabilization energy-spectrum test, which contraction-off fixes. An agent ports them or marks them x86-only.
  4. **The 2D sessile protocol is rerun on arm64 at R/h = 16 and 32, Δt and Δt/2**, because the reconciliation fix (`986c5b17`, `c54ddc69`) changes rare frozen-node events and the architecture changed. The x86 R/h = 64 results stand, noted as predating the fix.
  5. **Long runs start now:** capillary rise L10, L20 and L40 with the inversion fix (`c705ee79`), the 3D sessile protocol with the reconciliation fix, and the 2D runs above, all with an arm64 LTO + PGO + MUMPS binary of the main line.
  6. **The serial reference set is regenerated on arm64** from the current generators, as the new baseline for default-path checks.
  - **Results behind these decisions:**
    - Capillary rise L40 (#27): `invertMapping()` dropped roots whose Newton inversion stalled at coordinate round-off far from the origin. The fix `c705ee79` accepts such iterates; parent vs fix is bitwise on L10 and sessile. In the old x86 L40 run, 15 of 5972 candidate states lost their preferred root, from y = 15.9 mm. L20 is possibly affected above 24 mm.
    - 3D sessile volume (#26): the reconciliation cut-class guard measured interface fragments in physical coordinates, while the builder classifies them on the reference element. Fixes `986c5b17` and `c54ddc69`. Full L8 max dV/V: 1.20e-4 → 6.35e-5 (arm64).
- **D42, 2026-10-19 (user): the refactor resumes (D7 lifted), following the October design studies in [§10.1](#101-method-and-contract-references-r).**
  - **Goal:** the Navier–Stokes formulation states the governing equations in about 500 lines or fewer of form language, with the free-surface terms as concise as §6.1. The physics-agnostic machinery moves into FE services that other physics can reuse.
  - **Where the code is today:** the NS VMS module is 11,030 lines, of which about 3% is the governing equations. ApplicationDriver is 37,439 lines, about 19k of them FE capability and 9k free-surface physics. About 8k of NewtonSolver's lines are NS/free-surface specific. There are 491 `SVMP_*` environment names.
  - **Start now with the steps that do not collide with the outer-pass and MPI-scaling branches:**
    - S0: extended reference decks covering reconciliation, redistancing, the strong Ren–E law, NormalIncrement, conservative phase and fitted ALE, plus ordered kernel and constraint manifests and a 2/4-rank parity runner;
    - S1: domain handles;
    - S2: ConstraintPlan;
    - S3: Newton hooks;
    - S4: assembler hooks;
    - S5 / C3g: static capillary to Physics;
    - the pure level-set file moves C1a, C1c, C1d and C2a, C2d, C2e, and C3a (FieldRepairPublication).
    - The cut-geometry, extension and curvature steps wait for the outer-pass branch.
  - **Every step is bitwise identical on the default path,** except one final, separate expression-tree cleanup, validated against tolerances with a cold JIT cache.
  - **Experiments that no accepted benchmark uses are retired, not moved** (about 7,000 lines). These are the Newton active-pressure clamp and graph completion, the assembler's direct-PSPG experiments, the NS probes, and the failed or experimental capillary routes. Anything used by an accepted benchmark, the fitted ALE path or a test of record stays.
  - **Smaller decisions:**
    - Option schemas: the generic `OptionSchema<T>` lives in FE/Core, the physics schemas in Physics/Core, and legacy XML spellings stay an Application-registered alias overlay.
    - Dead code (`LevelSetMaintenanceHistory`, a test-only serializer) is deleted.
    - The free-boundary workflow lives in FE/LevelSet; FE/FreeBoundary is added only if it also composes fitted ALE.
  - **Refactor scoping, 2026-10-19:**
    - The observation-only diagnostics are retired with the experiments (user): the Newton active-pressure support-rank and update-support logs, and the assembler's `SVMP_FE_CUT_VOLUME_LOCAL_MATRIX_*` provenance diagnostics.
    - S5c (the driver's static-capillary initializer) and S3 (Newton hooks) wait for S2 and S7 and land together. Moving them now would need a callback interface over driver functions the outer-pass branch may change, and no reference deck covers static capillary.
- **D43, 2026-10-19 (user): 3D sessile protocol on arm64; the Δt/2 angle check moves to R/h = 16, with a boundary-averaged sector angle.**
  - **Runs:** production binary `e7080344-ltopgo-mumps`, quarter domain, 8 ranks (job 51, `/scratch/users/zsexton/svmp-dev-outer/runs/51-planB1_3d`).
    - The refinement study passes every D38 criterion. Largest sector angle error: 1.016° at R/h = 8, 0.099° at R/h = 16 (decreasing). Base error 1.5e-3 and 3.6e-4, apex 3.1e-3 and 8.4e-4, max dV/V 6.4e-5 and 1.1e-5 (the D40 #26 volume failure is fixed). Velocity growth not gated (final capillary numbers 3.8e-4 and 1.8e-4, D39).
    - **The Δt/2 check at R/h = 8 fails as defined:** the largest final sector angle change is 0.644° (limit 0.1°); base and apex change 5.7e-5 and 9.9e-6 (limit 1e-3). The x86 pair (`6e21160c`) changed 0.103°.
  - **Diagnosis** (analysis of the outputs only; `sessile_3d/dtcheck-e7080344/`):
    - About 0.52° is the measurement. Two wall contact points lie on the 30° and 60° sector boundaries (azimuth within 1e-4°), and a phi change of about 1e-5 moves each into the neighbouring sector. The Δt run flips one at t = 10.3, the Δt/2 run the other at t = 20.0. The solver logs show no event at either time.
    - The remaining difference, about 0.10–0.15°, is set during the spreading phase and does not grow at rest.
    - At R/h = 8 the sector angle varies by 0.07–0.15° under ±5° boundary shifts and cannot resolve 0.1°. At R/h = 16 the spread is 0.03–0.05° and a boundary flip costs about 0.014°.
  - **Decision, pre-registered before any further run:**
    1. The R/h = 8 result is recorded as a FAIL under the D38 definition, with this diagnosis, and stays reported.
    2. The time-step criterion is judged at R/h = 16 (Δt against Δt/2), as in 2D, with the limits unchanged: 0.1° for the angle, 0.1% for base radius and apex height. The R/h = 8 pair is reported, not gated.
    3. The sector contact angle used by every angle criterion, at every level, is the mean over 21 rotations of the 30° sector partition spaced uniformly over ±5°. The single-partition value is reported alongside. `tolerances.json` and `verify.py` change before the R/h = 16 Δt/2 run is submitted; on the existing outputs this measure gives a change of 0.144° at R/h = 8 (still a fail) and a largest error of about 0.106° at R/h = 16.
    4. The R/h = 16 Δt/2 run (about 11 h on 8 CPUs) is submitted when the VM is free again.
  - **Outcome (2026-10-21, job 74): the 3D sessile protocol passes.** Verified with the D43 `verify.py` (`46d6d321`) on the four runs.
    - Time step at R/h = 16: largest sector angle change 0.065° (single partition 0.052°), base 7.8e-6, apex 4.6e-6, all within the limits.
    - The Δt/2 study also passes the refinement criteria: largest sector error 0.902° and 0.092° at R/h = 8 and 16, max dV/V 1.9e-5 and 1.1e-5.
    - The R/h = 8 pair stays reported at 0.144° (single partition 0.644°).
- **D44, 2026-10-21: arm64 campaign results and the first refactor and speed-up integration.** All campaign runs used the production binary `e7080344-ltopgo-mumps` (8 ranks for 3D and capillary rise, 2 and 4 ranks for 2D sessile).
  - **2D sessile rerun (D41 item 4), R/h = 16/32 at Δt and Δt/2, 60° and 120°: every measured criterion passes.**
    - Angle error 0.0225° / 0.0047° (60°) and 0.110° / 0.0154° (120°), orders 2.27 and 2.83. Base ≤ 3.1e-4, max dA/A ≤ 7.5e-6. The Δt criterion at R/h = 32 passes: final angle change 0.0017° and 0.0016°.
    - `verify.py` reports FAIL only because the R/h = 64 outputs are not on the VM (they are on Oak). With the x86 R/h = 64 values, which stand (0.003°), the error decreases at both angles; the 32 → 64 margin at 60° (0.0017°) is within the fit accuracy of 0.05°.
    - The results match the x86 D39 runs to 2–3 digits; the reconciliation fix has no visible effect in 2D.
  - **Capillary rise L10, L20, L40 (8 ranks, with the inversion fix `c705ee79`): all three reach t = 0.69 s.** L40 is the first complete run at that level (32.5 h).
    - Frozen comparison `gruending_2020_omega1_intercode_envelope_v1`, three-level candidate: PASS, 0 of 691 points outside, largest normalized error 0.41, RMS 0.043 mm against the 0.214 mm half-width, observed order 1.93. Evaluated over the full 0–0.69 s grid; the 0–0.416 s window gives the same verdict.
    - Apex RMS against the reference centre 0.017 / 0.037 / 0.043 mm (x86 L10 and L20: 0.017 / 0.037). The levels converge (L20 − L10 0.024 mm, L40 − L20 0.006 mm RMS) to a curve slightly above the inter-code median, well inside twice the reference uncertainty.
    - Contact motion per step passes at every level (0.030 / 0.023 / 0.016 cells). The feature gates (peak, timing, end height, damping) stay open pending a pre-declared feature uncertainty. *(D48 item 2: reported with the intercode spread, not gated.)*
    - Outputs and tables: `/scratch/users/zsexton/campaign-e7080344/verify-2d-cr/`.
  - **Integrated on the main line (cherry-picked, each branch verified on its own first):**
    - The arm64 test port (D41 item 3): FE CTest 58/58, Physics 25/25, Application 12/12, with no arm64-only failures left. Outputs are bitwise unchanged on the reference sets.
    - The refactor moves and retirements (D42), 18 commits.
      - FieldRepairPublication moves to FE/TimeStepping. The generic collectives, ZeroTimeDerivativeIntegrator and the constraint-semantics key move to FE/Systems. The curvature samples and the substage enum move to FE/LevelSet, the nearest-point index to FE/Geometry, and the rank log to FE/Core. The static-capillary minimizer moves to Physics.
      - Retired: the direct-PSPG and active-pressure experiments, the observation-only diagnostics, and their audit scripts and tests.
      - ApplicationDriver.cpp goes from 37,439 to 36,030 lines, NewtonSolver.cpp from 20,473 to 15,780, and StandardAssembler.cpp from 24,099 to 21,369. About 31,700 lines of audit scripts and tests are retired.
    - The outer-pass speed-ups, 7 commits. All are bitwise identical by construction and on the reference sets: a stateless skip of the edge walk for P1 fields, memoized time-derivative fields, ledger merges, a double-precision rejection pre-check of the containment certificate, the monomial table, the facet table and a shared linear basis. Serial time per step: 2D sessile −11.4%, capillary wave −10.9%, 3D sessile R/h = 8 −15.6%.
    - The owner-sourced aggregation refresh (MPI scaling, 4 commits). Bitwise identical at 2 and 4 ranks. Words received per rank fall 11–15× (sphere R/h = 8 at 4 ranks: 204.5M → 14.1M), and aggregation time falls from 13.9 to 10.4 s. `SVMP_AGGREGATION_PROFILE` became a DEBUG-level log.
    - Evidence: integration CTest, the exhaustive two-rank matrix, and the nine-case and extended reference sets at 1, 2 and 4 ranks, all bitwise against `e7080344`.
- **D45, 2026-10-21 (user): scaling and solver-speed follow-ups.**
  - **Scaling run (4/8/16 ranks, 3 steps):** with the owner-sourced refresh, the aggregation time no longer grows with the rank count.
    - Sphere R/h = 8 at 4/8/16 ranks: 13.6/16.3/28.2 → 8.8/8.2/10.8 s. 3D sessile R/h = 16 quarter: 12.9/15.1/23.9 → 8.8/8.7/10.3 s.
    - At 16 ranks the data received per rank falls 16–20×, and peak memory is 2.3–2.5 GiB lower.
    - Wall time at 16 ranks is no better than at 8 (sphere 72 s and 84 s). Three causes:
      - cut-volume assembly imbalance: the partition balances all cells, not liquid cells, and the busiest rank reaches 2.7× the mean;
      - cut-context regeneration over all stored cells, including 12 ghost layers;
      - a per-core slowdown with 16 busy cores.
  - **Decisions:**
    1. The aggregation prolongation report is built lazily, only when a consumer reads it (step L), keeping the eager owner-row agreement check at each closure. Bitwise identical at every rank count. The rank-local report (step R) is not pursued now.
    2. The rooted-line validation gets a double-precision pre-check with a rigorous error bound, falling back to the long-double path near the tolerance, so decisions stay identical (coordinator).
    3. A study of limiting cut-context regeneration and classification to the ghost depth aggregation needs; adopted only if bitwise identical.
    4. An opt-in, cost-weighted mesh partition from the initial level set, off by default. It changes the partition and therefore round-off at a given rank count, so its result differences are measured against the existing spread between rank counts before any default is considered.
    5. A bitwise-only optimization of the FSILS sparse matrix-vector product and dot products, which are now the largest cost (SpMV about 25% of 3D and 45% of 2D instructions on the integrated binary). Every sum keeps its order of operations.
- **D46, 2026-10-21 (user): the cost-weighted startup partition is the default for unfitted free-surface runs; results of the D45 follow-ups.**
  - **Partition:** `<Partition_weighting>` defaults to `auto`. On 2 or more ranks, an unfitted level-set free-surface deck balances cut-volume work (full liquid cell 1, cut cell 2, dry cell 0, a fit of ρ = 1.93 to per-rank timings) next to the cell count. Fitted ALE, two-fluid, decks without a free surface, and serial runs are unchanged; `none` gives the previous partition bitwise; a missing φ falls back to the cell-count partition on every rank with one diagnostic line.
    - Gain (3 steps): sphere R/h = 8 −19% at 8 ranks and −29% at 16; 3D sessile R/h = 16 −26% and −32%. 16 ranks is now faster than 8.
    - Results change at round-off at 2 and 4 ranks: every field differs from the old partition by 0.73–1.52 times the existing spread between rank counts, with identical outer, Newton and inner iteration sequences. Serial results are bitwise unchanged. New 2/4-rank reference baselines: tag `pwd-92f1a2fc`.
    - The earlier reading that ranks assemble ghost-cell volume rules was wrong: the fused cut-volume path assembles owned cells only, and the gain comes from balancing owned liquid work.
  - **FSILS (bitwise):** block products, the Gram-Schmidt dot and update, and the row/column scaling for 5–8 unknowns per node. The FSILS solve is about 2× faster; per step, 2D sessile −12.4%, capillary wave −18.1%, 3D sessile −2.8%. The transposed-matrix variant and the insertion memo were measured and not taken.
  - **Outer-pass round 2 (bitwise):** per step −3.7% (2D), −3.0% (capillary wave), −5.1% (3D) on an exclusive node.
  - **Aggregation:** the prolongation report is built on request (116 → 6 builds per run), each rooted line is validated once; the double-precision pre-check of the validation was measured at 0.25% and dropped.
  - **Ghost-depth audit:** withholding cut data beyond 1, 2 or 4 ghost layers is bitwise identical on every reference deck and rank count, except decks with rank-local curvature recovery. Generated cut data is now kept on the owned cells plus 2 face layers (`<Generated_cut_ghost_layers>`, −1 keeps all), with the full halo for rank-local curvature modes; 4–11% per step and 9–17% less peak memory at 4–16 ranks, bitwise. (In integration.)
  - **Refactor:** the NS-module diagnostics and experiments are retired (D42), together with GeneratedCurvatureTraction, SmoothedIndicator, the velocity-extension option, fitted pointwise curvature and the symmetric-Nitsche energy diagnostic (user). IncompressibleNavierStokesVMSModule.cpp is 8,636 lines (11,030 before); the conservative-phase workflow moved to FE/LevelSet (S11), and ApplicationDriver.cpp is 32,478 lines (37,439 before the refactor).
- **D47, 2026-10-21 (user): reduce the free-surface configuration to a small typed schema.** The inventory and original schema proposal are indexed in §10.1. The P0–P6 implementation record is under §5 MR.
  - **Inventory:** about 208 free-surface XML items under 689 accepted spellings (396 of 721 spellings used nowhere), 46 internal option fields, and 213 environment names on the free-surface path, 68 of which change results with no deck key. Reference decks state 15–43 free-surface keys, because the code defaults differ from the protocols.
  - **Decisions (all as recommended):**
    1. Versioned method profiles (Capillary, Wetting, Gravity_wave, Fitted_ALE; None = today's defaults); a deck names one and explicit keys override it. Deriving the profile from the physics and changing code defaults come later as a separate, result-changing step.
    2. Retire the CurvatureTraction route and its least-squares curvature recovery; SurfaceStress becomes the fitted default, provided the fitted γ = 0 sloshing manifest is unchanged.
    3. `Implementation` becomes required; `Active_domain` defaults to LevelSetNegative.
    4. Ghost penalty, SUPG constants and the two-fluid interface γ are fixed by the profile.
    5. Retire PDE/projection reinitialization, global volume correction, algebraic wet extension and discontinuity capturing; keep the bound-preserving limiter as one advanced switch until SPHERIC is re-run.
       Discontinuity capturing, the global volume correction and the projection reinitialization (with the D4 repair-to-target wall constraint) are retired on `dev/maintenance-extension`. Converted with the retired switches off and **not re-validated**: the unfitted decks `solver.xml`, SPHERIC 02, 05 d18, 05 d38 and 10, `square_tank_tilt_settling`, `linear_sloshing_2d`, `mms_traveling_interface_2d` and its four refinement decks, and the generators that write them (validation meshes, static and rising capillary, `sessile_drop_2d`, the MMS case, sloshing, square tank).
    6. The Wetting profile sets the strong Ren–E law; the code default stays weak.
    7. Profiles set cut quadrature order 2; the 3D code default changes with step 1's later default change.
    8. HighOrderImplicit geometry and the implicit cut backends leave the free-surface schema and stay in FE.
    9. Retire the fitted Penalty and Nitsche kinematic enforcements.
    10. The redistancing trigger is fixed at one cell; its environment override becomes a registry entry that marks the run non-reference.
    11. Keep only `Outer_fixed_point_max_passes` (applied to steady solves too); add `Generalized_alpha_initial_rate`.
    12. No environment variable changes a production result: result-changing names become keys, constants or test hooks; diagnostic and performance switches go behind one registry.
    13. Delete the unused and CamelCase spellings; legacy spellings still in use warn for one release. *(Superseded by D60, 2026-10-30: the legacy spellings are deleted without a warning release.)*
  - **Target:** about 23 user-facing keys, 17 advanced and 10 for two-fluid; 4–10 free-surface keys per reference deck (2D sessile: 8, from 42). Every step is proved by a resolve-only comparison of the effective configuration, the S0 manifests and the reference sets.
  - **Progress 2026-10-22 (`0369fcef`):**
    - Step P0 is done: 448 unused or CamelCase spellings are deleted (721 → 273 accepted), the 11 legacy spellings still in use warn, `--resolve-only` writes the effective configuration without solving, and `Generalized_alpha_initial_rate` replaces the capillary-rise environment variable.
    - The NS module is split: the formulation stays in `IncompressibleNavierStokesVMSModule.cpp` (704 lines), and the free-surface support moved to its own files.
    - Outer-pass round 3 (bitwise): −2.0% / −2.3% / −4.9% per step (2D sessile, capillary wave, 3D sessile), then a further −0.6% / −0.7% / −2.0%.
    - Evidence: CTest FE 58/58, Physics 25/25, Application 13/13; exhaustive two-rank matrix passed; reference sets identical serially (vs `e7080344`) and at 2 and 4 ranks (vs `pwd-92f1a2fc`).
  - **Progress 2026-10-22 (`6f23eb08`):**
    - P0.4: a deck with `Enable_static_capillary_equilibrium_initialization` now installs the conservative-balance operators the startup certificate needs, without the environment switch. The operators are observation-only; runs without static-capillary initialization do not change. The certificate still fails on its evidence deck, because its probe Newton assembles before the extension map is frozen; the fix waits for the S6 extension participant.
    - Step P1 has started: `OptionSchema<T>` (FE/Core) declares each key of an option struct once (spellings, codec, documentation, cross-key rules). Nothing parses through it yet; `describe()` records where each key of an already resolved struct came from.
    - The Navier-Stokes effective-configuration artifact ends with a "resolved" section: every free-surface boundary and contact-line key with its value and source (explicit, deprecated spelling, derived, default). The keys before it are unchanged.
    - Evidence: CTest FE 58/58, Physics 25/25, Application 13/13; exhaustive two-rank matrix passed (job 155); reference sets identical serially (vs `e7080344`) and at 2 and 4 ranks (vs `pwd-92f1a2fc`) (job 156).
- **D48, 2026-10-22 (user): WP-4 closure decisions on the capillary route, the capillary-rise features and the 3D sessile angles.**
  1. **M2 route selection: `SurfaceStress` is the default and only production capillary route, unfitted and fitted.**
     - Evidence. The M2 La = 12 study (2026-10-01): `surface_stress` passes every gate (pressure-jump error 6.8e-4 / 1.5e-4 / 3.3e-5 at R/h = 8/16/32, order 2.18). `kag_lumped` does not converge (order 0.17) and its velocity grows (1.33, 1.26). `kag_consistent` stops on the outer loop at R/h = 16 and 32. `SurfaceStress` then passes D19 and D25 (M2, 2D and 3D), D19/D20 and the oscillating drop (M3), and D39/D43/D44 (M4 sessile, Ren–E, capillary rise). The fitted static drop is second order (job `46109392`).
     - P1: `SurfaceStress` has no numerical parameter. The filtered-KAG fallback of D2 was not needed.
     - Consequences:
       - D2 is complete, and M2 has no open item.
       - No default changes. `SurfaceStress` is already the unfitted default, and D47 item 2 makes it the fitted default.
       - Retired in the refactor (D42 rule; the params agent owns the code work):
         - `KinematicAreaGradientTraction` (lumped and consistent mass);
         - the KAG mode of `LevelSetCurvatureProjection`, with its keys;
         - `--capillary-form kag_lumped|kag_consistent` in the `static_drop_2d` generator;
         - the KAG unit and workflow tests, for example `KinematicAreaGradientTractionDispatchesCollectiveCurvatureRecovery`.
       - Cases to replace in the change that removes KAG:
         - the PGO training cases `drop_kagl_L8` and `drop_kagc_L8` (`FE/Docs/BuildOptimization.md`, `build_ltopgo_arm64.sbatch`), and the x86 sphere proxy deck `sphere_proxy_L8_kagl`;
         - three of the nine reference cases used for the bitwise checks (`drop_L8_kagl`, `drop_L8_kagc`, `drop_L16_kagl`).
         Until then, KAG decks still run (`6f23eb08`, job 156).
       - The static capillary minimizer stays (D3) as optional tooling, keeping its CTest role: the M1 tank at rest (the serial 60-case twin and the two-rank covering design) and the 960-case exhaustive matrix.
         - These tests use `SurfaceStress`, and the minimizer (`StaticCapillaryEquilibrium`) does not call KAG or the curvature projection, so removing KAG leaves them in place.
         - Retiring the minimizer is a separate, later decision.
         - After the KAG removal the kept minimizer has no curved-cap coverage: the 7 serial tests and the 1 two-rank test that minimized circle, sphere and sessile caps used the KAG balance method and are deleted with it (refinement 4 below). Its remaining tests are the `SurfaceStress` flat-interface, rollback, hydrostatic and tank-at-rest cases. To settle with the minimizer decision.
       - M8 drops "an energy-consistent KAG" and keeps "discrete static minimizer with nonsmooth optimization".
       - Default paths stay bitwise, because no accepted benchmark protocol uses KAG.
       - Refinements for the removal (P6b, 2026-10-22; 1–4 user, 5–8 coordinator):
         1. D47 Q2(b)-LS is folded into the removal: `LevelSetCurvatureProjection` (every recovery mode) and the curvature samples are deleted whole.
         2. The three KAG reference cases are replaced, before the removal, by `sessile_L16_120`, `sessile3d_L8_60` and `oscdrop_L8` (`SurfaceStress`, FSILS), with baselines for every tag in use.
         3. Every retired key or value (`Surface_tension_form=KinematicAreaGradientTraction`, the boundary `Curvature_field`, `Enable_curvature_projection`, `Curvature_field_name`, every `Curvature_projection_*`) fails at translation with a D48 message that names `SurfaceStress`. *(Superseded by D60, 2026-10-30: these keys are deleted, and a deck that writes one fails as an unknown element.)*
         4. The 7 + 1 KAG-only curved-cap minimizer tests are deleted.
         5. The minimizer's exact-derivative and topology-epoch options stay (the minimizer decision is deferred).
         6. The incremental PSPG pressure-gradient form, selected only by KAG, is deleted.
         7. The generators keep `--capillary-form surface_stress`; frozen run lines use it.
         8. `run_test05`'s KAG-only metric parsers are dropped.
  2. **Capillary-rise features (M4; WP-5/FSR-05): reported with the intercode spread, not gated.**
     - The frozen history envelope (`gruending_2020_omega1_intercode_envelope_v1`, D44 PASS) stays the acceptance.
     - Reason: no feature tolerance was declared before the runs, and peak and end height are points of the gated history.
     - The `feature_gates` list of `free_surface_wp5_capillary_rise_comparison_v1.json` is reported, not gated. The frozen file stays unchanged as history. Values: §5 M4.
  3. **3D sessile at 60° and 120° (M4).** The extension of `sessile_drop_3d/tolerances.json` (`2e592e76`, drafted as `e48f4964`) is approved as written, before the first run.
     - Angles: equilibrium 60/90/120°, started from 90/120/90°.
     - Criteria and limits unchanged:
       - largest rotation-averaged sector error ≤ 2° at R/h = 16, decreasing from 8;
       - base radius and apex height within 2%;
       - max dV/V ≤ 1e-4 in every run;
       - velocity growth not gated below Ca = 1e-3;
       - Δt check at R/h = 16: 0.1° and 0.1%.
     - Runs per angle: R/h = 8 and 16 at Δt, and R/h = 16 at Δt/2. Quarter domain, 8 ranks × 1 thread, `mumps_serial`, binary `6f23eb08-ltopgo-mumps` after its D16 check.
     - Scheduling: one 8-CPU lane, one run at a time, so that the verify chains keep the other 8 CPUs. Estimate 17–31 h in sequence (137–249 CPU-h).
     - The pre-registered 2D 90° case is not scheduled.
- **D49, 2026-10-22 (user): `Physics/Formulations` holds only the forms-based governing equations.**
  - **Principle:** the supporting machinery is re-posed as generic FE services, and the physics supplies forms and data to them.
  - **Reference:** `agent-status/refactor/ns-folder-target-layout.md` (final version, 2026-10-22), with its per-file table, consumer audit, tolerance proposal and step list.
  - **Relation to D42:** D49 extends D42's FE direction. D42 moves the physics-agnostic machinery into FE services; D49 also re-poses the free-surface machinery generically, so that Physics holds only forms.
    - It replaces D42 step S5 / C3g (static capillary to Physics): the minimizer becomes a generic FE/LevelSet service.
    - It redirects R2's S7 records (phase B): they go to FE services, not to Physics.
  1. **Target: `Physics/Formulations/NavierStokes` has 8 files, about 3,900 lines.** After R1 phase 2 and R2 S7 are integrated it has 84 files and 42,045 lines; at `6f23eb08` it has 50 files and 21,651 lines.
     - `IncompressibleNavierStokesVMSModule.{h,cpp}`: the VMS residual and `registerOn` as the weak form, with the bulk energies stated as forms (kinetic, gravitational, viscous dissipation, body-force power).
     - `NavierStokesBCFactories.{h,cpp}`: the standard boundary conditions and the free-surface boundary condition, each term with its energy or power as a form. The free-surface terms:
       - SurfaceStress traction with p_ext;
       - the Young line term;
       - the weak and strong Ren–E laws;
       - Navier slip;
       - the semi-implicit increment;
       - the cut-facet pressure penalty;
       - the fitted mesh rows and contact pin;
       - the pressure anchor.
     - `NavierStokesOptions.h` (option types only) and a thin `NavierStokesRegister.cpp` (the equation factory).
     - `IncompressibleTwoFluidModule.{h,cpp}`.
  2. **Where the machinery goes.**
     - **FE services:**
       - an energy-balance ledger with named channels and declared identities;
       - accepted-stage and functional records on the FE-system attachment store;
       - step participants;
       - operator-stage capture;
       - contact-line observables;
       - snapshot field and functional evaluators;
       - mesh-normal stage measurements;
       - the level-set maintenance work ledger (with S9/S10);
       - `FormulationBuilder` work channels, diagnostic forms and functional declarations;
       - `ALEBinding` declarations;
       - `LevelSetGeometry` markers and the contact-certificate hook;
       - vertex-field initialization;
       - `LevelSetVolumeConstrainedMinimizer` (FE/LevelSet), with its certificates as data.
     - **`Physics/Core`** (the 2026-10-19 option-schema decision, D47 P2): the Navier–Stokes key schema, the capability rules and the generic input readers.
     - **The non-form residue becomes FE data:**
       - log formats;
       - message and owner texts;
       - the manifest label of the pressure-anchor kernel (the S0 manifest lines stay identical);
       - the one-phase energy identities;
       - the minimizer's KKT and pressure-representability certificates;
       - the two-fluid measures.

       The free-surface observer does logging only, and is removed once the logs are data.
  3. **Energies as forms.**
     - **What changes:** surface, wall and work energies, and the energy identities, are stated as forms by the formulation.
     - **How they are evaluated:** by one FE service on the authoritative snapshot. It is interpreted, not JIT, and its kernels are not operator kernels, so the 0-miss JIT gate and the manifests are unaffected.
     - **One step (E3) makes the change.**
     - **Rule:**
       - refsets, the S0 kernel and constraint manifests, and every solution output stay bitwise;
       - only logged energy values may change;
       - every other token of the energy and record logs stays byte-identical.
     - **Tolerance gate, approved as a framework (decision 1).** It applies to E3 only and replaces R2's byte-identical energy-log gate for energy values.
       - The final limits come back to the user after the E2 calibration (both evaluators on the same states, at 1, 2 and 4 ranks), before the gating run.
       - The limits are 100× the calibrated maxima, within these caps:
         - stored energies and measures: |Δ| ≤ 1e3·ε·M_c + 1e-14·S_E;
         - powers and dissipation rates: |Δ| ≤ 1e4·ε·M_c + 1e-13·S_E/dt;
         - derived works and balance residuals: the sum of the limits of their terms.
       - Definitions:
         - M_c: the channel's absolute quadrature sum Σ|w_q f_q|, logged by the new evaluator;
         - S_E: the largest stored energy in the record;
         - ε = 2.2e-16.
       - Cases: refset9 and refset-ext at 1, 2 and 4 ranks, and the WP-8 energy decks.
  4. **The minimizer exception (decision 2).**
     - **The audit.** It traced every consumer of every energy and work value. It found one solver decision fed by energies: the static-capillary minimizer.
       - It reads surface + Young energy, gravitational energy and volume (`ApplicationDriver.cpp` 17286–17336, target volume 17698).
       - Every other consumer is a log, a record, or a consistency check. Those checks hold when all evaluation sites switch in one commit and totals stay sums of channels.
     - **The minimizer keeps its present evaluator through E3.** It switches in a separate step, E4, with its own gate, declared before the run:
       - the same minimizer outcome and certificate verdict on its tests, the certificate deck, tank at rest and the 960-case matrix;
       - the final level set within the minimizer's tolerances.
  5. **Exact, order-independent reduction (decision 3).**
     - **Today:** energy sums depend on the rank count. They are rank-local sums followed by `MPI_Allreduce`, in both the snapshot evaluators and `FunctionalAssembler`.
     - **After D49:** the energy functionals use `collectiveExactSum` (`FE/Systems/SystemCollectives`), an integer superaccumulator combined by one integer allreduce, so the functional E(state) is bitwise identical at 1, 2 and 4 ranks. Logged energies of a run still differ by the state's own rank-count spread, and nothing more.
     - **Gates:**
       - an FE MPI test;
       - the t = 0 energy tokens of every deck identical at 1, 2 and 4 ranks.
  6. **Measures (decision 3).** The logged measures switch with the energies in E3: liquid volume, areas, contact measure. Only the logged copies switch.
     - **What keeps its current evaluator:** every measure a solver component reads. That means:
       - the minimizer's candidate and target volumes (`ApplicationDriver.cpp` 17302, 17336, 17698);
       - the wall-aware maintenance contact measure (6896–6906);
       - kinematic reconciliation and its volume targets (FE/LevelSet volumes);
       - the other maintenance stages.
     - **E3's gates carry a measure-read audit,** like the energy-consumer audit.
  7. **Sequencing.** R2 S7 and R1 phase 2 integrate first.
     - **Every re-posing is two commits:**
       - (a) an FE service with FE unit tests;
       - (b) a bitwise switch-over.
     - **The order:**
       - the bitwise re-posing comes first;
       - the energy value change (E3) comes last and alone, then E4;
       - the options follow P2, placed in `Physics/Core`.
     - **Owners:**
       - R1: the formulation side, `FormulationBuilder`, logs as data, manifest labels;
       - R2: records, ledger, participants, evaluators, the minimizer and the energy switch;
       - S9/S10: the maintenance work ledger and the wall constraints;
       - params: P6 and P2.
     - **Estimate:** about 135 h of agent time and about 40 jobs. The steps are tracked in §5, milestone MR.
- **D50, 2026-10-22 (user): `Physics/Formulations/NavierStokes` ends with at most five files, following the Poisson/Ustruct pattern.**
  - **Refines** D49 item 1, which had eight files.
  - **Reference:** `agent-status/refactor/ns-folder-target-layout.md` (D50 section; the D49 version is its appendix).
  1. **The five files:**
     - `IncompressibleNavierStokesVMSModule.h` (~900 lines): the module class and all option types, as `PoissonOptions` and `UstructOptions` live in their module headers. That covers the Navier–Stokes options, the free-surface BC options (today's `FreeSurfaceOptions.h`) and the two-fluid options.
     - `IncompressibleNavierStokesVMSModule.cpp` (~700): the weak form, one-phase and two-fluid.
     - `NavierStokesBCFactories.h` (~1,200): header-only, with no `.cpp`, like MeshMotion, Poisson and Ustruct. It holds every boundary condition, including the free-surface terms and the two-fluid interface terms.
     - `NavierStokesPostProcessing.h` (~450): derived results registered as forms, as in `PoissonPostProcessing.h` and `UstructPostProcessing.h`. It also holds the D49 energy, power, dissipation and diagnostic forms, and the work-channel and energy-identity declarations.
     - `NavierStokesRegister.cpp` (≤ ~650): the thin equation factory, at peer size (Poisson 506, MeshMotion 653, Ustruct 737 lines).

     In total about 3,900 lines. `NavierStokesOptions.h` and `NavierStokesSupport.h` are dropped; the residue is FE data (D49).
  2. **Two-fluid is folded into the module as an option (user choice).**
     - `IncompressibleTwoFluidModule.{h,cpp}` and `IncompressibleTwoFluidInterface.{h,cpp}` go.
     - The interface forms join the BC factories.
     - The two-fluid validation goes to `Physics/Core`, and the two-fluid artifact keys and texts become data.
     - The register mapping is unchanged: equation types `fluid` and `stokes`, and `Free_surface_physical_model=IncompressibleTwoFluid` selects the two-fluid mode.
     - **Labels stay identical.** The S0 manifests print operator tags, source-component tags, and FE kernel and constraint types, never the module type. The fold keeps:
       - the tags, including `<operator_tag>_two_fluid_material_interface`;
       - the install sequence (negative phase, positive phase, interface, gauge);
       - the two-fluid artifact (schema version 3);
       - the message texts.
     - **Gate:**
       - `conservative_phase` and `two_fluid_hydrostatic` (refset-ext): manifests, logs and artifacts byte-identical, and np2 parity;
       - the two-fluid CTests;
       - a label audit in the commit message.
  3. **Energy forms in `NavierStokesPostProcessing.h` (user choice).** E3 states the energies, powers, dissipations, works and logged measures there. The D49 tolerance gate, the energy-consumer audit and the measure-read audit are unchanged.
  4. **Header-only BC factories.**
     - The inline free-surface bodies call members of `LevelSetGeometry`/`CutSide`, `ConstraintPlan`, `FormulationBuilder`, `ALEBinding`, `BoundaryConditionManager` and `InterfaceMeasureGaugeAnchor`. Those headers must be complete, so none of them can stay forward-declared.
     - The cost is acceptable: `FESystem.h`, already included, dominates, and about five translation units include the header.
     - X1 comes before B1, so that no anonymous-namespace kernel class sits in a header.
  5. **The register at peer size.** P2 moves to `Physics/Core` (about 7,000 lines before P2's own deletions):
     - the schema, the capability rules and the validation;
     - the option-value name tables;
     - the generic input readers;
     - the two-fluid translation and preflight;
     - the register API (today's `NavierStokesRegister.h`).
  6. **File-count trajectory** for `Physics/Formulations/NavierStokes`:

     | After | Files | Lines |
     |---|---:|---:|
     | main `e9978098` | 84 | 42,045 |
     | M1b `657b6ca4` | 82 | 39,703 |
     | P6 phase 1 | 80 | |
     | M1-r | 76 | |
     | M2 | 74 | |
     | B1 | 66 | |
     | O1 | 65 | |
     | T1 | 61 | |
     | phase 2 | 54 | |
     | G1–G3 | 36 | |
     | G4(b), with `NavierStokesPostProcessing.h` | 31 | |
     | G5 | 19 | |
     | L1 | 17 | |
     | P2 | 6 | |
     | S1 | 5 | about 3,900 |

     Every MR hand-back reports its file and line delta.
  7. **New and changed steps:**
     - **New:**
       - O1: option types into the module header;
       - T1: the two-fluid fold;
       - S1: removal of `NavierStokesSupport.h`.
     - **Changed:**
       - B1 is header-only;
       - G4(b) and E3 state their forms in `NavierStokesPostProcessing.h`;
       - P2 thins the register to peer size.
     - **Estimate:** about 155 h of agent time and about 42 jobs in total (D49: 135 h, 40).
  - **Progress 2026-10-23 (`07b67ee4`):** `Physics/Formulations/NavierStokes` has 52 files and 28,778 lines on main (84 and 42,045 before the train). Integrated with the train: the S9/S10 retirements, M4 and the PDE velocity-extension move to `FE/LevelSet/Extension` (the maintenance plan's step E1, not milestone step E1); P6a and P6b phase 1; R2's E0, M1, M1-r and M3; R1's X1, B1, O1 and S1; P2 batch A. Integration gates: build, CTest with no new failures, the exhaustive matrix, reference sets serial and at 2 and 4 ranks, S0 manifests 16/16 with 0 JIT misses, and the pytest statuses (11 reviewed changes). That move was also checked MUMPS-on (gtests at 1, 2 and 4 ranks; `mumps_serial` outputs and per-rank logs identical).
  - **Progress 2026-10-23, train 2 (`1cbd8a2d`):** 28 files and 14,261 lines on main. Integrated: S8's G1 (accepted-stage and functional records in FE), R1's T1 and G3 (two-fluid formulation folded into the module; its stage records in FE), S9/S10's M5 (contact stages as FE services) and R2's G2 (the FE energy-balance ledger). Same integration gates as the first train; S8's link check now also fails on duplicate strong definitions.
  - **Progress 2026-10-23, train 3 (`9d133dad`):** 26 files and 12,305 lines on main. Integrated: R2's G2d (the energy participant to `FE/LevelSet`), params' P6b phase 2 (the curvature projection and the minimizer's KAG branch retired), outer-pass round 4 (solution quadrature data evaluated when read, the basis-table zero fill skipped where the transpose overwrites it, and a per-thread memo of the resolved vector-entry tables; bitwise, timing run pending) and the D53 form follow-ups. Same integration gates; no pytest status changed.
  - **Progress 2026-10-24, train 4 (`015480fc`):** 17 files and 7,104 lines on main. Integrated: R1's G4(a), G4(a2), G4(b) and L1 (`NavierStokesPostProcessing.h` created; `FreeSurfaceDiagnostics` and the observer deleted), R2's E1 and M2 (the minimizer in `FE/LevelSet`), and params' P2 batches B and C (the Navier–Stokes keys on the option schema). Same integration gates; no pytest status changed. Two verify gates failed on tooling and were accepted on offline re-runs: M2's application-log gate (a stdout split inside a log prefix in the base run; identical once rejoined) and one P2 deck-matrix gate (duplicate-key decks whose error now comes from the schema; declared).
  - **Progress 2026-10-24, train 5 (`4ba2aab4`):** 5 files and 5,979 lines on main, the D50 target. Integrated: S8's G5 (fitted mesh rows, contact certificates, fields, generated Nitsche, geometry and initial state; the generic parts as FE services, the option mapping in the module) and the WP-9 and WP-10 source checks pointed at the code they guard (their validate-only runs pass again). Same integration gates; no pytest status changed in the gate set.
  - **Progress 2026-10-24, train 6 (`f778e6e5`):** 5 files and 5,602 lines on main (the module source 1,993 → 1,638 lines). Integrated: S8's G5c (the side-restricted initial state, the vertex-field reader, the wet-side check and three level-set geometry helpers as FE services; every composed message identical), params' P6b leftovers (the KAG record type and `curvature_field` retired; run_test05's curvature-projection options fail closed) and the maintenance plan's W, E2 and E3 under D55 (`LevelSetVelocityExtensionMap` retired, about 3,500 lines; the extension refresh and its synchronization as FE services). Same integration gates, with 17 reviewed pytest status changes (retired and renamed runner tests). One declared log change, accepted by the user on 2026-10-23: the functional-declaration and accepted-record lines no longer print `curvature_field=` (it printed 65535). Decisions taken in the user's absence are in `agent-status/DECISIONS-2026-10-23.md`.
  - **Progress 2026-10-24, train 7 (`c327543e`):** 5 files on main. Integrated: E3 (R1's declarations of the free-surface energies as measured 0-forms and R2's switch of the logged copies to them, under the D56 limits) and R1's boundary-normal form terminal with the declared contact-line channels (not yet logged). Verify 252 passed the tolerance gate serially and, paired by content, at 2 and 4 ranks; the declared values are bitwise equal at 1, 2 and 4 ranks.
  - **Progress 2026-10-24, train 8 (`9f9a0522`):** milestone MR closed. Integrated: E4 (the static minimizer reads the declared functionals; the pointwise free-surface evaluators are deleted, net −910 lines), the contact-line wall power and wall slip logged from their forms (line friction stays pointwise, D56 item 3), the deletion of the frozen-digest qualification checks and the retirement of the input-unreachable legacy options (D57 items 1 and 2), and the PDE velocity extension on every first-order cell type (D57 item 4), with the fix of the extension kernel's sparsity, which dropped the diagonal couplings of quadrilateral cells. Both Quad4 open-vessel decks run to completion again; `linear_sloshing_2d` (now with free-slip walls, as its README describes) passes its checks, and `square_tank_tilt_settling` misses two interface checks (intercept 0.032 against 0.02, contact-point pressure 708 Pa against 650 Pa) with the PDE and the retired wet extension alike, so both decks stay "not re-validated".
  - **Progress 2026-10-25, train 9 (`206bac0a`):** the `LogRecord` conversion (D57 item 3). Integrated: R1's conventions, the record map with its reader, and the Navier–Stokes and two-fluid records; params' option and input-warning records; S8's G5, cut-context and source-only lines; S9's maintenance, conservative-phase and extension lines. Where a converted line used to set the stdout precision for the unconverted lines after it (TimeLoop, transient solve), the setting is kept as its own statement. Gates: build and CTest with no new failures, the exhaustive matrix, refsets bitwise at 1, 2 and 4 ranks, manifests 16/16, pytest with 7 allowed changes (the new reader tests), and a map gate of the whole train against the pre-train code. Every converted record is equivalent (18,199 records in the nine-case set, 20,177 in the extended set), and the other formulation lines are byte for byte. The map gate's one failure was two lines split around the stderr timing block by stdout buffering, one in each run; with the lines rejoined, the case passes (9,256 records).
- **D51, 2026-10-22 (user): the WP-4 closure decisions held since 2026-10-22 00:00 (c4, c5, c6, c7, Q2).**
  1. **c4: the bound-preserving limiter is retired** (D47 item 5 kept it until the SPHERIC re-run).
     - The rule declared before C2 (job 139, `plan_wp4c2.txt`) retires it unless the limiter-on run completes. Both limiter-on runs failed closed at step 1 (extension-map revision chain), while the limiter-off and patch-bound runs reached step 193 with no spurious liquid and a volume drift of 1.05e-5.
     - The held revision-chain fix that would have kept it running (`dev/refactor-s7-main-held`) is dropped and never integrated.
     - The retirement is S9/S10's commit `611535a7`: decks that set the limiter fail closed with a D51 message. The limiter was off by default, so the default path is bitwise.
  2. **c7: SPHERIC 05 is regenerated as a true 2D deck** (near-isotropic h, disjoint faces, the current protocol; M1). The aggregation guard stays at 8. The step-193 stop (t = 0.0965 s) came from liquid wedges on the free-slip extrusion planes of a two-cell-thick mesh.
  3. **c5: the MMS traveling-interface item leaves M1.** Its deck exercises HighOrderImplicit geometry, Taylor–Hood P2/P1 and projection reinitialization, which D47 retires or moves out of the free-surface schema; the deck stays as history.
  4. **c6: the fitted 2D contact point is deferred past WP-4.** The unfitted angle is validated against exact Young caps, so the fitted reference is not needed for acceptance.
  5. **Q2: the 12 minimally converted legacy decks are kept** (retired switches off, extension `pde_harmonic` monolithic), marked not re-validated, for smoke coverage.
- **D52, 2026-10-22 (user): P2 (the Navier–Stokes option schema and the register at peer size) is approved, in a new `Physics/Options` folder.**
  - **Location:** the schema, rules, registration and generic input readers go to `Physics/Options` (compiled into `svphysics`), not `Physics/Core`, so `Physics/Core` stays below `Physics/Formulations`. This replaces "Physics/Core" in D47 P2, D49 and D50 for these files.
  - **Parse errors:** value and format errors use the schema texts (`<element> <key>: reason`). The retirement messages (D47, D48, D51) and the token `unsupported_free_surface_physical_model` stay byte-identical. *(D60, 2026-10-30: the retirement messages of removed keys are gone with the keys.)*
  - **Duplicate spellings** of one key on a BC: the first defined spelling still wins in P2; revisited with the profiles (P4). *(P4: no Free_surface boundary key has two spellings any more, so nothing is left to decide.)*
  - **D47 item 3** (`Implementation` required on a Free_surface BC; `Active_domain` defaults to `LevelSetNegative`) lands as P2's last commit, B5.
  - **Later, separate commits:** Poisson, Ustruct and MeshMotion switch to the shared input readers; the `Parameters.cpp` acceptance lists are generated from the schema (P4). *(P4, 2026-10-31: kept as hand lists with a test that every schema spelling is on them; generating them needs `Parameters.cpp` to depend on `svphysics` and `svapplication`, which the legacy unit-test build does not link.)*
  - **Option checks the forms use:** the predicates that read only option fields go inline into the module header, and the helpers that return FE types into `NavierStokesBCFactories.h`.
  - P2 corresponds to S13b in the [configuration design, §6.4](free_surface_configuration_20261021/reduction_proposal.md#64-order-relative-to-the-refactor-steps). Its implementation and verification are recorded under §5 MR.
- **D53, 2026-10-23 (user): follow-ups of the review of the form-authoring surface** (`agent-status/refactor/forms-consumer-surface-review.md`; vocabulary `FE/Forms/VOCABULARY.md` brought up to date).
  - **Verdict:** stating one weak form reads close to the mathematics (about 4/5); posing a whole problem with constraints, coupling and outputs is weaker (about 2.5/5).
  - **Quick wins, bitwise** (on main with train 3, `9d133dad`): `Real` ± / ÷ `FormExpr` operators that build the spelled-out trees; an exception for an empty operand in operations that combine operands; one jump convention (u(−) − u(+), as `jump()`); restricted operators checked at compile time, with errors that name the term.
  - **Defects fixed with tests** (no production user, so no reference result changes): the consistency-term sign of `interface::applyNitscheInterfacePoisson`; the `Average` + `NormalComponent` reduction, which returned half the normal jump; and the affine split of `installResidualForm`, which dropped the `dI` terms of a single-field affine residual (such residuals now take the nonlinear kernel; no production form took the split).
  - **Folded into milestone MR:** measured 0-forms are the API of E1 and G4(a) (S1 of the review); the FE services are de-physicalized inside G4(a) and L1 (S2); public replacements for `bc::detail` follow P2 (Q4); field-symbol handles come with G5 (Q5).
  - **Resolved with train 3:** on a two-sided generated rule the minus side is the negative side (φ < c), so `jump(u)` = u(−) − u(+) takes the negative side first. The assembler negates the rule normal on the negative side, so each side's normal points into its own side, the opposite of interior facets and fitted interfaces. `FE/Docs/LevelSet.md` and `VOCABULARY.md` now state this.
- **D54, 2026-10-23 (user): Lagrange multipliers as forms** (`agent-status/refactor/forms-multipliers-design.md`).
  - **Scope: all phases.** LM1 global multipliers (`GlobalSpace`, `FieldScope::Global`, the `.dGlobal()` measure); LM2 the FSILS route; LM3 boundary and interface multipliers with restricted support (T1); LM4 interface-owned multipliers with single-sided interface form kernels (T2); LM5 documentation and cleanups.
  - **Timing:** after milestone MR closes.
  - **FSILS:** the bordered route (`BorderedCouplingData` with the Newton Schur recovery of the outlet terms); multipliers that need a singular field block, such as a mean-zero pressure, are refused there.
  - **Mean-zero pressure as a multiplier:** allowed on matrix solvers only; the automatic gauge stays the default.
  - **Global residual rows** are summed with the exact, order-independent accumulator (D49 item 5), so they do not change with the rank count.
  - **Bitwise:** new space and measure kinds are appended to their enumerations, so existing decks keep their JIT keys and manifests; no existing coupling is migrated as part of D54.
  - **Progress 2026-10-25, train 10 (`2e9a76c1`):** LM1, LM2 and LM3 on main, and the code part of LM5.
    - **LM1:** `GlobalSpace`, `FieldScope::Global`, `.dGlobal()`, the installer of global rows with exact residual sums, the gauge evidence of multiplier rows, `F.multiplierLowering`, and the scope check of `FieldBinding`. G1–G4 pass; the global residual entry is bitwise at 1, 2 and 4 ranks.
    - **LM2:** the bordered lowering for FSILS (`BorderedGlobalViews`, the Newton bordered correction, a committed copy of the bordered values for rejected steps). Gauge-type multipliers, time derivatives and dynamic relaxation are refused under it for now. G5 passes at 1, 2 and 4 ranks, within 1e-10 of the in-matrix solution.
    - **LM3:** `SupportRestrictionConstraint`, `plan.restrictSupport` and `bc::LagrangeDirichletBC` (optional Barbosa–Hughes stabilization); an unstabilized trace multiplier is refused under an iterative FSILS solve. B1 converges at the design rates on triangles and quadrilaterals, B2 matches the strong-Dirichlet reaction to 1e-9, I3 matches the Nitsche errors. Analysis gives no inf-sup verdict for trace pairs (its Fortin construction does not cover them). A multiplier continuous around a corner converges at O(h^1/2), so each side needs its own; an integral holds one test function, so a multiplier term is written as two integrals.
    - **LM5 (code):** the gauge and global-constraint `LagrangeMultiplier` stubs are deleted rather than implemented (coordinator decision: nothing selected them, both pinned one DOF, and the multiplier exists as forms since LM1), and `constraints::LagrangeMultiplier` is retired. LM4 (interface-owned multipliers) follows in train 11, then the LM5 documentation.
    - **Defects found and fixed on the way, none reached by a reference deck (all bitwise):** the basis cache of `StandardAssembler::prepareBasis` keyed by the rule only; `boundaryDofsByMarker` reading wrong edge DOFs of 2D fields of order 2 or more; the FSILS distributed sparsity layout chosen per rank (now collective); native low-rank updates claimed but not applied by scalar FSILS GMRES, CG and BiCGSTAB (scalar GMRES now applies them, CG and BiCGSTAB refuse them); two-sided interface faces built on the interface mesh's face numbering (wrong for tetrahedra); quadrilateral interior and interface faces without plus-side alignment.
    - Gates: build and CTest with no new failures, the exhaustive matrix, refsets bitwise at 1, 2 and 4 ranks, manifests 16/16, pytest with 2 allowed changes (R2's reader tests), and a map gate of the whole train against train 9.
  - **Progress 2026-10-25, train 11 (`51125958`):** LM4 on main.
    - **LM4:** interface-owned multipliers (`FieldScope::InterfaceFace`) in forms. The installer splits each `dI` term of such a field by side and registers single-sided kernels; their rows anchor the gauge like LM3's trace multipliers. I1 (two subdomains glued by a P1 multiplier) matches the single-domain solution to 1e-11, I2 matches the hand-written mortar kernels to 1e-13, and B3 matches LM3's restricted multiplier to 1e-10. The single-sided kernels stay interpreted: their JIT kernels differ in a few entries by up to 5.6e-17. Global rows holding an interface-owned field, and such fields in `dx` or `ds` terms, are refused.
    - **Defects found and fixed, none reached by a deck (all bitwise):** an interface field's basis evaluated at the cell's facet point instead of the face's own point; the interface-face alignment stored as the inverse permutation (wrong for triangle 3-cycles and quadrilateral quarter turns); the single-sided path built on the interface mesh's face numbering and stored face ids, which go stale when setup stores more faces; first-order mortar fields evaluated on [0,1] trace coordinates; and no plus-side alignment for a face between cells of different types, including triangle–quadrilateral line faces.
    - Open, recorded for the LM5 documentation: a mixed mesh cannot carry fields of order 1 or more (one prototype element per space; the DOF numbering refuses variable order), and the material-state lookup on the interface-mesh path still takes the stored face id.
    - Gates: build and CTest with no new failures, the exhaustive matrix, refsets bitwise at 1, 2 and 4 ranks, manifests 16/16, no pytest changes.
  - **Done 2026-10-25 with train 12 (`01683810`):** LM5, the documentation. `Forms/VOCABULARY.md` states D54 as done and keeps what LM1–LM4 left for later and the open limits; the HDIV guide writes mortar and interface-field couplings as `.dI` forms; the FE README and `Forms/SYSTEMS_INTEGRATION.md` list global and trace multipliers. The single-sided and two-sided interface paths share one facet lookup (bitwise). Gates as for train 11.
- **D55, 2026-10-23 (user): the advection velocity-extension method is required once the wall-compatible wet extension is retired** (D47 Q5).
  - Retiring the wall-compatible wet extension removes it as the default `Advection_velocity_extension_method`. With the wet extension on, the method must be given: a missing method, `wall_compatible_normal` or a nearest-* alias fails with a D47 message.
  - Decks that relied on the default (open-vessel `linear_sloshing_2d`, `square_tank_tilt_settling`), the SPHERIC and validation decks and their generators state `pde_harmonic` explicitly and are marked not re-validated, as in Q2.
  - The MMS and wall-advection qualification records stay as history. Changing defaults stays a later, separate step (D47 item 1).
  - **Order (maintenance plan):** W (retire `LevelSetVelocityExtensionMap.{h,cpp}`, about 3,500 lines; `velocityExtensionMapRevision` moves to `FE/LevelSet/Extension`), then E2, then E3.
  - **Quad4 decks (user, 2026-10-23): fail closed, fix later.** The open-vessel `linear_sloshing_2d` and `square_tank_tilt_settling` decks use structured Quad4 meshes, and the PDE extension needs triangle or tetrahedral cells in the dry region. Since W landed with train 6 (`f778e6e5`), both stop at their first extension refresh, on every rank together, with a message that names the cell type; their READMEs say so. A follow-up fixes them.
- **D56, 2026-10-24 (user): E3 limits and log changes, the E4 gate, and the contact-line channels.**
  1. **E3 limits as proposed** (`agent-status/refactor/e2-limits-proposal.md`): |d| ≤ A·ε·M + B·S_E (B·S_E/dt for rates), A = 100 × the calibrated maximum, capped per class; measures have no B. The form values are bitwise equal at 1, 2 and 4 ranks; the pointwise values were not.
  2. **E3 log changes accepted:** the new `functional_absolute_mass` line; the history values move by round-off; the copies of a declared quantity equal it exactly; the backward-Euler inertia work is change + loss, so its identity residual holds by construction.
  3. **Contact-line channels:** the wall-area and Young-energy rates and wall slip are logged from their forms (E2b limits); line friction stays pointwise until a deck with friction calibrates it.
  4. **E4:** the certificate deck's projected-gradient tolerance is tightened before the E4 gate (the deck stopped at 96% of 5e-3); then the gate of `agent-status/refactor/e4-gate-proposal.md` applies.
- **D57, 2026-10-24 (user): clean-ups after the refactor.**
  1. **Frozen-digest qualification checks are deleted** (Q0, WP-3 sharp boundary V3/V4, Nitsche V1–V3, WP-4 V2/V3, WP-7 cut stability V3–V5, WP-7 active cells); the qualification records stay.
  2. **The input-unreachable legacy module options are retired** (`input_configuration_schema_version`, `explicit_legacy_configuration`) with the tests that built them.
  3. **The remaining services' log lines move to `LogRecord` with a format clean-up**; every changed line is listed for the user first (`agent-status/refactor/logrecord-cleanup-proposal.md`). *(User conventions, 2026-10-24: reals in the shortest round-trip text; repeated groups as child lines; lines keep printing on every rank, as before; Application warnings go to stderr; the owner field is the service's type name; the MeshNitsche contract error takes the full wording of the proposal. On main with train 9, `206bac0a`, 2026-10-25, and R2's batch with train 10, `2e9a76c1`, 2026-10-25. `tests/cases/fluid/free_surface_log_record_map.json` pairs every old line with its record, 131 entries.)*
  4. **The PDE velocity extension works on any first-order cell type** (triangles, quadrilaterals, tetrahedra, hexahedra, wedges, pyramids, mixed), given adequate resolution; this replaces D55's "fix later" for the two Quad4 open-vessel decks.
- **D58, 2026-10-26 (user): the SPHERIC validation decks have free-slip walls** (tank walls, the Test 10 lid and the Test 02 obstacle). Only the normal velocity is fixed: a zero Dirichlet value whose `Effective_direction` selects the component along the face normal, so the obstacle is one face file per plane.
  - Reasons: the decks are gravity- and inertia-dominated with γ = 0; the wall boundary layer (1–3 mm) is far below the cells (6 mm in 2D, 45–100 mm in 3D), so wall friction is unresolved either way; no-slip with a sharp interface forbids contact-line motion (the Test 02 floor never wets past the gate; the Test 10 end-wall height stays pinned at 0.0930 m for 7.5 s); Navier slip needs a slip length, physical values act as no-slip and a resolvable one is a tuning parameter (P1). Free-slip adds no parameter; its only bias is the lost wall friction, a few percent.
  - The SPHERIC series (disjoint face files, Test 05 as a 2D section, triggered redistancing, free-slip walls, 18 ghost layers in 3D) is on main since 2026-10-31 (`2764a951..440a25d1`), rebased onto the parameter removal; the original series is kept as `wip/spheric-train-2026-11-04`.
- **D59, 2026-10-26 (user): aggregation guard stops in the SPHERIC campaign: diagnose the rootless fallback first.** Test 02 is run to 1.0 s and Test 10 to 7.5 s with `Small_cut_aggregation_rootless_fallback` as a diagnostic only, measuring how much liquid the fallback freezes or removes; in parallel the second aggregation tier (large-fraction cut roots) is built as an opt-in for the 2D Test 05 horizons. Acceptance is decided with those numbers. *(Not yet on main: the rootless ledger on `dev/rootless-ledger`, `1d4e065c`, and the opt-in tier on `dev/s8-ghost-layers`, `1f45ebd5`.)*
- **D60, 2026-10-30 (user): removed input keys are deleted outright; the second parameter reduction round.** Source: the Navier–Stokes parameter review of 2026-10-29 (348 deck keys and 410 `SVMP_*` environment names, each with a verdict).
  1. **Removal policy.** A key taken out of the input is deleted with the code that only it reached: no retirement message, no accepted no-op value, no old spelling kept for a release. A deck that still writes one fails as an unknown XML element. This supersedes D47 item 13, the D48 retired-key messages and the retirement-message clause of D52. Applied in `0d5b9bec` (126 keys: unused spellings, retired-feature keys, the D47 deprecated spellings, keys with one effective value, dead keys, `Inexact_Newton_forcing`) and `9b9921ef` (decks that no longer ran and are superseded: the two legacy fitted `Nitsche` decks and the June MMS refinement matrix). The reference decks in `perf-reference-arm64` were stripped of the removed keys in place (backup `cases-pre-paramclean-20261030`); every stripped value was the no-op value, and the reference results are bitwise unchanged.
  2. **Frozen evidence that names deleted tests stays unedited.** [§10.5](#105-frozen-qualification-records) identifies the affected records and matrices.
  3. **Second round:**
     - Deck keys: hard-wire the six `AMG_*` tuning keys; derive `Hydrostatic_pressure_field_name`; make `Operator_tag` and `Moving_mesh_tangent_path` constants; fold `Newton_max_iterations` and the `Newton_*_tolerance` keys into the equation's `Max_iterations` and `Tolerance`; remove `Generalized_alpha_predictor` and its fields key, `Preconditioner_reuse`, the `block-ilu0` and `simple` values of `Right_preconditioner` (`amg` stays), the `NS_*` FSILS keys, and the prescribed-jump keys and `Rotating_frame_coriolis` where no qualification runner relies on them.
     - Environment names: delete the 28 twins of deck keys (the key always wins), the 72 FSILS face-only and gauge experiments that nothing sets, and the 15 active-pressure leftovers. The diagnostics registry (D47 P5) follows family by family.
     - Logs: the five module log fields with one fixed value (`active_domain_method`, `surface_tension_form`, `pressure_stabilization_policy`, `use_cut_metadata_scale`, `cut_metadata_scale_cap`) and the FE two-fluid metadata-scale fields are dropped in a separate commit, with the log map and its readers.
  4. **The PDE velocity extension works on higher-order Lagrange cells** as well, extending item 4 of D57; `mms_traveling_interface_2d` (Quad9, P2) runs again once it does.
  5. **D47 P3** (the level-set schema) starts after the second round; P4 (profiles) waits for a check-in with the user.
  6. **Housekeeping:** the gate's pinned Python (3.14.2, NumPy 2.5.4, PyVista 0.49.1) moves to `/scratch/users/zsexton/software/svmp-gate-pyenv`, out of reach of the `/tmp` cleaner. The untracked WP-10 static-drop files stay in the main checkout; their copy on `wip/issue-449-wp10-static-drop-qualification` carries the updated hydrostatic-runner digest.
  7. *(Progress 2026-10-31: the second round is on main, `77f8e547..60da871c`. The `Newton_*` and `Prescribed_*` jump keys stay, because reference decks set them to values of their own; the six static-certificate environment gates stay until the diagnostics registry (D61 item 7). The element-generic PDE extension, `9d5ba82a..a5b795c6`, follows; D47 P3 has started.)*
- **D61, 2026-10-31 (user): the forms-vocabulary program, wave 1, and the decisions of the forms review.** Source: a seven-part review of the FE forms vocabulary (core language, moving meshes, cut cells, boundary conditions, coupling and auxiliary models, time and solver structure, authoring) on 02d978d6, against the review of 2026-10-23. Writing one weak form reads as mathematics (4–4.5/5); composing a problem around it does not (2–3/5): 757 of 5,844 formulation code lines are mathematics.
  1. **Wave 1 in four lanes,** FE only, each bitwise on every deck and merged in gated batches: (1) the form installer and vocabulary: integrals with several test functions, errors for silently dropped Jacobian columns, `derivative()`, `frozen()`, `lagged()`/`previous()`, a `movingDomain()` declaration; (2) boundary conditions: one author include, public helpers for the `bc::detail` uses, unused constraint code deleted, typed boundary data and time series, a strong normal-component (slip) constraint; (3) verification: finite-difference Jacobian and free-stream tests, time-semantics tests and fixes, the FSI coupling forms checked, documentation drift fixed, then constitutive laws written as expressions; (4) domains and geometry: the PDE extension with prescribed wall velocities, a standalone cut geometry with a cut-Poisson acceptance test, subdomain measures, `dt()` of global unknowns. The Navier–Stokes adoption of these (wave 2) waits for P3.
  2. **Disk:** verified runs of merged work are deleted (the P2 verification and E4 certificate runs); campaign outputs whose decisions still need their numbers are kept.
  3. **Code with no production caller:** the prescribed/staggered moving-mesh path (about 1,900 lines) is deleted; `FE/Coupling` is decided after the FSI forms test.
  4. **Complete shape derivatives** of moving-domain forms become an opt-in tangent path once the finite-difference tests confirm the missing terms; switching any deck to it is a separate, result-changing decision.
  5. **One model for "a quantity defined by an equation"** (fields, auxiliary states, global unknowns and quadrature-point variables as fields on spaces) is designed first; level-set transport as a formulation and the physics-named FE services are decided after P3.
  6. **`mms_traveling_interface_2d` runs again:** the PDE extension accepts walls with a prescribed velocity; HighOrderImplicit geometry in time-dependent runs is scoped in a design note first; the deck's expectations are re-recorded once both work (they were recorded for the retired wet extension). Level-set-only decks with a prescribed velocity (the impermeable-wall advection runner), which stop at the extension requirement of D55, are made to run after P3.
  7. **The six static-certificate environment gates** stay until the diagnostics registry of D47 P5, where they become entries that mark a run as non-reference.
- **D62, 2026-10-31 (user): follow-ups of wave 1, and P4.** D47 P3 is on main (`a593c9c4..8ae579d4`).
  1. **The moving-control-volume term** (`ρ div(w) u·v`, on by default with ALE) breaks free-stream preservation: added to the non-conservative convection it leaves an O(div w) consistency error (residual 0.12 under backward Euler, 0.19 under generalized-α, for a uniform flow on a non-uniformly moving mesh). It changes the converged results of every coupled-ALE deck. An opt-in selects the ALE momentum form (today's, non-conservative without the term, or conservative with the term and `div(u − w) u`); the fitted capillary-wave and sloshing benchmarks are run with each under Δt refinement before any default changes.
  2. **The monolithic FSI lowering is refused:** its velocity continuity is an unscaled penalty and its traction balance cannot be assembled. `FE/Coupling` is decided with step M9 of the equation-quantity design.
  3. **Disk:** the old binaries of merged work are deleted.
  4. **HighOrderImplicit geometry in time-dependent runs** (design note 11): a per-cell cut-structure key that certifies the discrete cut structure, and pointwise contact normals with φ restricted to boundary faces, both bitwise for LinearCorner decks. The traveling-interface MMS deck keeps its geometry keys until it is re-recorded with cut quadrature order 4, its pressure penalty and exact inflow fixed beforehand.
  5. **One model for equation-defined quantities** (design 10): authoring first; the result-changing step M10 for the RCR/RCRCR outlet decks is accepted under a tolerance gate set beforehand; outlet flow sums become exact, rank-independent sums now, measured against a reference set of the seven outlet decks recorded first; steps M0–M2 follow wave 1.
  6. **Aggregation refuses** a ghost halo shallower than its root path (a shallow halo changed results by 7% between rank counts without an error) and the case where every degree of freedom becomes a slave (a zero solution); the two-fluid decks with `Ghost_layers=3` are checked at 1 and 2 ranks.
  7. **Boundary conditions:** five constraint classes used only by their own tests are deleted; the constraint manifest gets a stable label instead of the compiler's type name; Navier–Stokes strong inflow data moves to the FE time functions where that is bit for bit (weak inflows later, under a tolerance gate); normals in strong values use the slip constraint's rank-independent averaged normals.
  8. **Dropped Jacobian columns** become an error for installs that feed the problem analysis; diagnostic installs are measurement-only. The installer pairs block metadata with the right fields whatever the caller's field order.
  9. **P4 starts, adjusted to D60:** profiles are named defaults that explicit keys override, with no overlay warnings, no transition cycle and no KAG key; each profile deck resolves identically to its explicit version. The level-set keys used only by C++ tests become C++-only options, and the unreachable `Field_name` and `Basis_type` spellings are deleted.
  10. *(Progress 2026-10-31: wave 1, P3 and P4 are on main, `7fca933c..566f36ee`, each gate bitwise on the reference sets at 1, 2 and 4 ranks. The manifests differ only by the item 7 labels and an analysis-record line; the outlet sums of item 5 changed as declared.)*
- **D63, 2026-10-31 (user): follow-ups of P4, and wave 2.**
  1. **The ALE momentum-form default stays** until the fitted sloshing benchmark is run at L/h = 64, where its frequency and damping limits apply, with today's form and the conservative form under Δt refinement (D62 item 1 measured L/h = 32 only).
  2. **Acceptance lists are not generated from the schemas;** P4's acceptance test keeps each profile deck equal to its explicit version.
  3. **`Level_set_isovalue` and `Field_name` on level-set equations,** accepted and ignored today, are rejected.
  4. **`capillary_rise_2d.py` integrates with `numpy.trapezoid`;** `numpy.trapz` is gone from the gate environment's NumPy.
  5. **Later:** the oscillating-drop log test, which failed before this round, and open-vessel generators that write profile decks.
  6. **A lone level-set equation** (`Coupled=false`) is installed as the monolithic operator, so level-set-only decks with a prescribed velocity, such as the impermeable-wall advection runner, run again (D61 item 6).
  7. **Steps 3–5 of design note 11** for the traveling-interface MMS deck wait for a later wave.
  8. **Wave 2 starts in five lanes,** each bitwise on every deck and merged in gated batches:
     - solver structure: solver roles on fields and the block layout derived from them, pressure certificates out of the Newton solver, `lagged()` in Navier–Stokes in place of the semi-implicit reference fields, `tag()`/work channels in place of `ResidualContributions` (design 10 M11), the outer fixed point inferred from the forms;
     - boundary conditions: one Dirichlet with an enforcement argument, multi-row conditions and vector Nitsche; one boundary target with automatic markers; component merges, corner precedence and derived rate conditions;
     - moving domains: item 1, the kinematic condition as one boundary relation, Navier–Stokes on `movingDomain()`, deletion of the unused prescribed mesh-velocity branch, complete shape derivatives as an opt-in tangent path (D61 item 4), and the contact-line residual and dissipation from one functional;
     - cut cells: item 6, a ghost-penalty helper with Navier–Stokes on the cut facets, cut-side unknowns and automatic markers in Navier–Stokes, and the 2-rank failure of the 2D SPHERIC Test 05 decks ("exactly one backend owner"; it fails on every binary);
     - authoring and outlets: item 3, design 10 steps M1 (one functional handle) and M2 (generic scalar history), physics modules on the shared option readers, and `unknown()`/`residual()` inference with a species tutorial test.
  9. *(Progress 2026-10-31: four wave-2 lanes are on main, `85f9d565..5bdc1bbf`, each gate bitwise on the reference sets at 1, 2 and 4 ranks with identical logs, manifests and resolve corpus. Cut cells: item 6 (the impermeable-wall runner passes every gate at n = 8 and 16; its refinement rate is 2.149, recorded as 2.042 in July), the serial Eigen backend refused on more than one rank (the cause of the 2-rank SPHERIC Test 05 failure), `ghostPenalty` on `L.cutFacets()`, `plan.activeOn` in Navier–Stokes. Boundary conditions: `bc::Dirichlet` with `Strong`/`Nitsche`/`Penalty` replaces three classes, `bc::Boundary` with generated boundaries registered at install, component merges, derived rate conditions and corner precedence. Authoring and outlets: item 3, M1 (`F.quantity`), M2 (scalar history, C++ only), the shared input readers in Poisson, ustruct and mesh motion, `unknown()`/`residual()` inference with a species tutorial test (L2 rate 2.0). Moving domains: the prescribed mesh-velocity branch deleted, the kinematic condition as one normal-rate relation, Navier–Stokes on `movingDomain()`. Item 1 measured: at L/h = 64 both forms meet the limits; ω error at Δt → 0 −7.2e-6 (today's form) and +6.5e-5 (conservative), damping error −1.11% and −2.39%; the default stays. The coupled-outlet RCRCR deck has not converged at step 0 since the M0 record.)*
  10. *(Progress 2026-10-31: the fifth lane, solver structure, is on main, `2e674b91..792a5e40`, with the same gate: fields state a solver role and the block layout is derived from the roles (the two block-layout environment names are deleted); the semi-implicit reference velocity is `lagged()` and `FreeSurfaceSemiImplicitReference.*` are deleted; the static pressure certificates' linear algebra is an FE service (the six environment gates moved with it); `tag()`/`tagged()` replace `ResidualContributions` (design 10 M11). Inferring the outer fixed point from the forms is not bitwise today: decks with a prescribed-data level set iterate the undeclared chain velocity → extension → level set → geometry.)*
- **D64, 2026-11-23 (user): decisions after wave 2, and wave 3.** All twelve recommendations accepted.
  1. **The SPHERIC decks use the parallel FSILS GMRES fluid solver;** the serial Eigen direct solver stays a generator option. Their 1-rank results change (they are outside the reference sets).
  2. **The impermeable-wall runner's numbers are re-recorded:** refinement rate 2.149 (2.042 in July), φ RMS error 1.43e-5 and 3.23e-6 at n = 8 and 16.
  3. **The contact-line terms keep their one manual registration** (`F.registered`); marking `dL` terms in the tree would change JIT keys and manifests.
  4. **Later, under a tolerance gate:** the mesh-motion "Robin" condition written as a penalty Dirichlet.
  5. **One general deck key, `Write_scalar_history`,** writes the scalar history of every recorded quantity (design 10 M2).
  6. **`Mesh_velocity_source` is deleted** (D60): enabling ALE means coupled mesh motion. The resolved configurations lose the field (22 of the 27 corpus files); the fitted decks and generators that write it are edited.
  7. **The simulation builder no longer reads deck keys to choose the ALE frame;** the formulation decides, and the `assembly_frame=` log line moves after module registration (declared log change).
  8. **Later, under a tolerance gate:** the contact-line residual and its dissipation from one functional through `derivative()`.
  9. **Today's ALE momentum form stays the default** (D63 item 1).
  10. **The step-0 failure of the RCRCR outlet deck,** present since the M0 record, is investigated.
  11. **The outer fixed point is inferred from declared dependencies:** each generated-state participant (velocity extension, level set, geometry refresh, `lagged` shadows, maintenance) states what it reads and writes, the constants of the loop (D28) move into an FE preset, and today's iteration order is reproduced bit for bit. A design note comes first. *(Design note, 2026-11-23: on 12 of the 15 reference decks with a level set the extension velocity is an unknown of the Newton block, and each outer pass regenerates its rows together with the cut geometry; the loop is enabled today by the driver's cut, maintenance and extension request lists, and its field criterion comes from a lookup of deck equation types.)*
  12. **The rest of the certificate logic leaves the Newton solver in its own lane:** generic certificate and initializer hooks, and the pressure-named Newton report fields in a certificate report (sized at 1.5–2 weeks).
  13. *(Progress 2026-11-24: three integration batches of wave 3 are on main, `26c0d6fb..7ee05a24`, each gated on the reference sets at 1, 2 and 4 ranks with identical manifests and logs. Item 1: the SPHERIC generators default to FSILS GMRES (`--fluid-solver eigen_direct` writes the old decks); same step sequences, fields within 1e-7 of the Eigen runs, 1 vs 2 ranks within 5e-14, Test 02 47 s instead of 576 s. Item 2: the impermeable-wall numbers re-recorded (rate 2.1491). Item 5: `Write_scalar_history`; the C++ `record_history` option is deleted. Item 6: `Mesh_velocity_source` deleted (24 of 27 resolved configurations lose the field; the shared `fitted_capwave` reference deck copies were edited at the merge, and the lane baseline moved to stage `w3int-v2`). Item 7: the moving domain chooses the assembly frame (the `assembly_frame=` line moved, text unchanged). Item 10: RCRCR stopped because the BlockSchur near-target replay acceptance judged the internal solve against the original right-hand side; it now also accepts a solve that met its target in its own norm, and the deck converges in 3 Newton iterations per step at 1, 2 and 4 ranks, the other outlet decks bit for bit. Item 11: steps S1–S2 (selection in `GeneratedState`, constants as an FE preset). Item 12: the certificate is an FE service behind observer, acceptance and initializer hooks, its results off `NewtonReport`; Newton and the time loop name no physics in code. Also: multiplier enforcement and a trace argument in `bc::Dirichlet`, Navier–Stokes factories on `bc::Boundary`, one free-surface traction path, design 10 M9 (the coupling declaration layer deleted, about 49,500 lines) and M3, the Poisson/ustruct/mesh-motion option schemas. Found: fitted ALE differs between 1 and 2 ranks with forcing (about 0.8%; assembly matches serial to 1e-16, the solver/state path is under investigation).)*
- **D65, 2026-11-23 (user): the exit criteria of the forms program and the waves after wave 3.** Both recommendations of the design review of 2026-11-23 accepted.
  1. **The program is done when both criteria hold:**
     - **Every production model has an auditable declaration.** Each residual row, live off-diagonal dependency, boundary or interface condition, evolving state, acceptance veto and recorded physical quantity traces, in an install or evaluation report, to its author declaration, domain, stage and derivative treatment. The four formulation directories contain no backend selection, XML parsing, DOF iteration, operator-name lookup or hand-built runtime record; assembly, Newton and the time loop take no execution decision keyed to a model, field or deck spelling. The one contact-line registration kept by D64 item 3 stays counted until it is changed by its own decision.
     - **Two independently authored problems run end to end through the ordinary entry points** (a transient transport problem coupled to a global reservoir, and a moving or cut interface problem with a conservative transfer), with field names and declaration order changed where the contract allows, restart, step rejection and MPI ownership exercised, and zero edits to the FE execution services or the application driver. Each migrated path passes the full reference gates, and each claimed element/order combination has a positive test or a named capability refusal.
  2. **The waves after wave 3** (each wave's scope comes back to the owner before it starts):
     - **Wave 4, configured problems use the declarations:** the generated-state schedule takes over after trace parity; level-set transport authored as a formulation; transport velocity, field criteria, activity restrictions, normal-rate relations and accepted-step maintenance as declarations; parsing and logging out of the formulation directories. Exit: a standalone transport deck, cut Poisson, a prescribed-extension free surface, fitted ALE and a two-fluid deck through one builder lifecycle with full reference parity.
     - **Wave 5, global and point states unified:** design 10 M4–M8 and M12 (named quadrature fields, local condensation, partitioned and explicit advancement on one field history); outlet M10 with the resistance decks bitwise and a pre-registered tolerance gate for RCR/RCRCR against a converged RCRCR reference.
     - **Wave 6, the result-changing method changes, each qualified on its own:** a constrained variational extension, contact-line friction from one dissipation potential (D64 item 8), the complete ALE tangent before any deck selects it, transient high-order cut geometry and the traveling-interface MMS (note 11). Exit: element/order capability results on Tri3, Tet4, Quad4, Hex8, Wedge6, Pyr5 and P2 where it applies.
     - **Wave 7, conservative multiphysics composition:** matching and nonmatching interface patch tests with nonzero traction, monolithic against converged partitioned solves, trial mesh motion with generated geometry, outlet state and rollback together; remaining two-fluid and free-surface measurements from the same quantities as the equations; replaced records and paths deleted. Exit: both criteria of item 1.
     - Throughout, bit patterns are compared within each reference rank count and cross-rank agreement is measured separately; every result-changing step pre-registers its decks, observables, tolerances and MPI comparisons.
- **D66, 2026-11-23 (user): choices of the generated-state schedule design** (D64 item 11; note `12-generated-state-schedule-design.md`).
  1. **New refusals before any collective:** a generated value that no participant refreshes (for example a `lagged()` value in a steady solve, silently never refreshed today), two participants writing the same value version, and incompatible stage requests are refused at setup. No reference deck is affected.
  2. **Accepted history returns the true earlier solution.** `previous(u, k)` reads u at step n−k on every scheme, including first-order generalized-α, whose second history slot holds the rate u̇ during the stage solve; the shadow participant no longer copies integrator slots that do not hold solutions.
  3. **Kept as today:** accepted-step maintenance alone keeps enabling the outer loop; a `lagged()` value follows the schedule and never enables it; steady solves keep ignoring the four outer-loop deck keys; extracting the outer loop from the Newton solver is deferred; `SVMP_CUT_REFRESH_PER_STEP_ONLY` stays an override until the environment-name registry (D47 P5).
- **D67, 2026-11-24 (user): two follow-ups of wave 3.**
  1. **The symmetric Nitsche adjoint of a fitted weak wall with a shear-rate dependent viscosity keeps the viscosity frozen** at the current state, as documented in `VOCABULARY.md`; consistency is unaffected. An exact-derivative adjoint becomes an opt-in under a tolerance gate only if a non-Newtonian weak-wall case is qualified.
  2. **The harmonic mesh-motion `Stiffness` key, an old spelling that overrides `Kappa`, is deleted** (D60). The Robin boundary-condition `Stiffness` parameter of struct, ustruct, Poisson and Navier–Stokes is a different key and stays.
- **D68, 2026-11-24 (user): the scope of wave 4, "configured problems use the declarations"** (proposal `agent-status/wave4-scope-proposal.md`, checked against `3cb728e8`). Approved as proposed.
  - **Goal:** every configured problem reaches the solver through one builder lifecycle that consumes declarations; `SimulationBuilder` and `ApplicationDriver` branch on no equation type, boundary type or model.
  - **Four lanes:**
    - level set and generated state: level-set transport as a formulation, its transport velocity and cut domains as declarations, schedule step S7, the semi-implicit check out of the driver, and a configured cut-Poisson deck;
    - maintenance and step participants: accepted-step maintenance, the conservative-phase stage, and the contact, energy, two-fluid and normal-rate participants, each declared by the install that needs it;
    - builder lifecycle: declare-then-install registration (deleting the pre-registration workarounds), solver and mesh policies as declarations, the driver composed from declarations;
    - auditability: parsing, logging, DOF work and name lookups out of the formulation directories; per-term side, stage, derivative treatment and signed tags; shape and test-degree checks; an install report and an audit script for D65 criterion 1.
  - **Bitwise** on the reference sets at 1, 2 and 4 ranks with identical logs, manifests and resolve corpus. The exceptions are the declared install-report file and the new cut-Poisson deck, which has a pre-registered gate.
  - **Exit:** one lifecycle trace for the five problem types (standalone transport, cut Poisson, prescribed-extension free surface, fitted ALE, two-fluid); full reference parity; the audit counts at their targets; an install report with no unexplained entry.
  - **Decisions:**
    1. The level-set formulation goes in `Physics/Formulations/LevelSet`, counted by the audit.
    2. Static-capillary startup stays a named, counted driver exception until a deck that uses it joins the reference sets.
    3. The configured cut-Poisson deck reads its level set as prescribed mesh data, with no new key.
    4. Wave 4 proves parity against the results on the day it starts. Defect fixes found in wave 3 (the fitted-ALE kernel batching) land as separately gated result changes.
    5. Only the hand-built physics records that convert bitwise are converted; the rest are listed for wave 7.
    6. The install report is a new file beside `effective_configuration.json`.
    7. Configured restart, which D65 criterion 2 needs, goes to wave 5.
  - **Start:** after the wave-3 lanes that edit the same files have landed (environment registry, certificate follow-ups, vocabulary probes and clarity, shape derivatives) and the moving-domains lane has reported. The outlet lane's M4 may continue alongside.
- **D69, 2026-11-24 (user): corrections found in wave 3.**
  1. **The compiled cell-batch fix is accepted as a declared correction.** `JITKernelWrapper::computeCellBatch` packed the auxiliary inputs and the whole configuration-frame block (reference and current points, Jacobians, normals, measures, mesh displacement, velocity and acceleration, previous points) of the first cell of each batch of 32 for every cell in it, so fitted-ALE results depended on batch composition, cell order and partition. With the fix, reversed cell order and 1 vs 2 ranks agree to 1.8e-13; `fitted_capwave` (1 rank) moves by 3.2e-4 (velocity), 1.2e-4 (pressure) and 4.4e-5 (displacement) relative at step 50; the forced SPHERIC Test 10 decks move by 9.6e-5 (2D) and 5.6e-6 (3D). Every other deck stays bit for bit. The reference baseline moves with it.
  2. **Spatial data tables are interpolated with the finite-element basis of the cell, independent of the rank count.** Today `TemporalSpatialValues::interpolateSpatial` averages the 8 nearest table nodes by inverse distance, using only the rank's local vertices at reference coordinates, which makes forced decks differ by about 0.8% between 1 and 2 ranks (Ghost_layers 12 recovers 2.7e-13). Declared result change for decks with forcing, weak or Neumann tables; Dirichlet tables (exact node match) are unaffected.
  3. **A kernel-integrity lane** settles, test first, the stale per-entity data paths found by an audit of the batched and reused assembly contexts (representative-cell rule and affine choices, two-sided face rules, boundary-marker reuse on interior faces, native specialization of current-coordinate and mesh-velocity terms, history weights and previous gradients, legacy auxiliary aliases, cut-cell material state, the external-callback argument layout, frame terminals in measured global rows). Bitwise fixes land; result changes come back to the owner.
- **D70, 2026-11-24 (decision window delegated by the owner; coordinator with an independent second review): one orientation for generated two-sided interfaces.** Reverses the convention recorded in D53's last bullet.
  - **Defect:** a generated-interface kernel ran two-sided only when some term held `.plus()`, `jump` or `avg`, and only that path flipped the negative side's normal. So adding such a term to an install silently flipped or zeroed the other generated-interface terms of the same kernel: a decisive test gave +1 → −1 for `n(−)·e u(−) v(−)`, +1 → 0 for an unrestricted normal term, and +1 → +2 for `u v`.
  - **Fix:**
    - On a generated level-set interface, `normal().minus()` is the rule normal ∇φ/|∇φ| and `normal().plus()` is its negation, so each side's normal points out of its own side, as on interior facets and fitted interfaces. `jump(u)` stays u(−) − u(+).
    - Sidedness is decided per term: a `dI` term without `.plus`/`jump`/`avg` belongs to the minus row and the minus–minus block only, also inside a two-sided kernel. This is classified before optimization and carried through symbolic differentiation, forward AD, the interpreter and JIT.
    - Two-sided binding is decided per active marker, so a fitted `dI` and a generated one sharing a kernel are told apart.
    - `I.normalFrom(A)` migrates to `normal().minus()` and its negation.
  - **No shipped form is affected** (the two-fluid, kinematic, contact, wetted and outward-normal terms use no two-sided generated operator; the ghost penalty is on `dS`). The change must be bitwise on every reference deck, with unchanged production trees, JIT keys and manifests; a generated specialization whose code changes gets its own cache identity, not a global schema bump. `VOCABULARY.md` and `FE/Docs/LevelSet.md` are updated.
- **D71, 2026-11-24 (decision window delegated by the owner; coordinator with an independent second review): the generalized-α consistent initial rate is corrected in wave 6, not now.**
  - **Finding (outlet/authoring lane, verified by the review):**
    - Time-scheme term weights and the GA first-rate initialization act on the integral grouping: a term's order is its highest dt order, and the weight multiplies the whole term.
    - So a term that multiplies dt(·) with other parts drops out of the startup right-hand side, while its whole Jacobian enters the rate matrix. Writing (ẏ − g)v gives ẏ₀ = 0, while ẏ v − g v gives ẏ₀ = g.
    - Decks reach only BE and GA, whose stages use unit weights, so only the GA consistent startup (the deck default) is affected.
  - **Effect today:**
    - NS-VMS: the startup is a grouping-dependent estimate, because the stabilization terms enclose R_m.
    - Dynamic ustruct is wrong at leading order: the kinematic row loses v₀, and the body load and div v₀ drop out.
    - Fitted ALE adds the mixed boundary row (ḋ − u)·n.
    - 13 of 16 free-surface references and all 7 outlet references use the GA consistent startup. The size of the difference is unmeasured.
    - At ρ∞ = 0.5 an initial-rate error e gives a first increment error Δt·e/5, which can persist in displacement or wave phase.
  - **Decision:** no behaviour change in wave 3. The behaviour is documented as an estimate that depends on term grouping. The correction becomes a wave-6 method change, gated on its own, whose decks and tolerances the owner approves before it lands:
    - rates as independent symbols, with F = R(U, 0) and H = R(U, r) − F;
    - the startup differentiated with respect to r alone, iterated for rate-nonlinear VMS terms;
    - compatible algebraic and boundary data;
    - proofs: factored and expanded forms agree, rate tangents match finite differences, ustruct recovers rigid translation and uniform acceleration, and a pre-registered gate on startup residual, first-step fields and later wave amplitude and phase.
  - **Alternatives rejected:** a blanket refusal of mixed terms (excludes valid affine forms); fixing ustruct alone (leaves NS-VMS and fitted ALE exposed).
- **D72, 2026-11-24 (owner): compiled kernels read solution and basis Hessians correctly, and every field's Hessian has one definition. A declared correction.**
  - **Defects:**
    - Compiled kernels read the physical-Hessian tables in dof-major order, while the assembly context stores them in quadrature-major order. Every compiled kernel that read basis Hessians from the tables got another function's Hessian at another point (Quad4 Q1, `div(2 sym(grad u))`: |R| 0.61 compiled against 1.58 interpreted).
    - In a symbolic kernel, the compiled residual lowered the Hessian of the current solution to zero, while the compiled tangent kept it (Tri3 P2, `laplacian(p) q + p² q`: |R| 0.0105 against 2.18).
    - A row reads its active field's Hessian with the mapping curvature and every other field's Hessian without it, on every non-simplex or curved cell. The cross blocks disagree with the residual by 0.1–3.3% on non-simplex P1, 14–36% on curved Quad9 and up to 334% in the PSPG (u, p) columns on curved Tri6.
  - **Effect:** VMS strong residuals contain `div(2μ ε(u))`, which is nonzero on Q1, hex and P2 cells. Compiled runs of such decks change. P1 simplex decks do not.
  - **Decision:** fix all three. The two compiled fixes are measured alone, then together with the single Hessian definition, against w3int-v7 under a tolerance gate written before the run. The moved decks and their differences are shown to the owner and recorded here before the change lands, and the result becomes the new baseline.
- **D73, 2026-11-24 (owner): basis baking treats only simplex P1 cells as affine.** Baking used to mark Quad4, Hex8, Wedge6 and Pyr5 P1 cells as affine, so compiled kernels used the first quadrature point's inverse Jacobian everywhere (about 1% residual error on a distorted Quad4 mesh). It now uses the same simplex test as the affine hint. Bitwise on every gated deck.
- **D74, 2026-11-24 (owner): no near-target acceptance for GMRES or BiCGStab.** The BlockSchur 1.5× replay rule is not extended. It would have rescued one of the beam deck's six failures, and the beam deck's own tolerance fix already keeps it out of PTC.
- **D75, 2026-11-24 (owner): JIT cache keys use a strong hash combine, with one planned re-baseline.** The combine `h ^= v; h *= p` lets two sign flips cancel, so different kernels can share a key. This was the root cause of a wrong upwind symbolic tangent with −β. The same weak combine also miscompiles kernels today: when the quadrature loops are rolled, as in large NS-VMS kernels, the code generator reuses one term's values in another term whose subtree differs by an even number of constant sign flips. In a two-term test kernel the residual was off by 0.37 against a scale of 0.82. An exact structural-equality check now runs before every such reuse, and the key hashes use a strong combine. Every JIT key and keyed manifest changes once. Results stay bitwise except where a collision or a reuse had been wrong. Any reference or corpus deck that was affected is reported to the owner with its numbers before the change lands. The change lands as its own batch and becomes the new baseline.
- **D76, 2026-11-24 (owner): every BC added to a problem is its own instance, and boundary laws are written once and bound per application.** The design notes are in `FE/Forms/BOUNDARY_LAW_DESIGN_NOTES.md`.
  - **Defect:** several compliant RCR or RCRCR outlets read one another's states. Each model's differential state keeps its model-local slot after output expansion, and the assembled kernel reads one array holding every instance's states. Reversing two `<Add_BC>` blocks changed the mean fluid pressure from 4.93 to 1.99. No reference deck has two compliant outlets.
  - **Principle:** the parameters that define a BC, and its states, histories and outputs, belong to that application. Several BCs rarely share a parameterization, so sharing must be explicit, for example by reusing one bound handle. It never follows from equal values or model-local slots.
  - **Decision:**
    - A wave-3 lane makes bound states and outputs instance-qualified, resolved to storage once the layout is known. It adds the notes' regression tests: reordered instances, one perturbed state against finite differences, differential and algebraic models, two models with slot 0, and an RCR and RCRCR pair. The fix must be bitwise on every gated deck.
    - A wave-4 lane then takes the notes' suggestions 2–5:
      - an authoring interface for boundary laws;
      - quantities whose integral reaches the Jacobian, with lagged inputs explicit;
      - trace relations with a selectable enforcement;
      - normals, traces and measures from one oriented domain;
      - inspectable named contributions.
- **D77, 2026-11-24 (owner): the new OOP solver is the reference, and coupled conditions share the main equation's time stencil.**
  - **Reference:** the new solver's conventions are kept where it differs from legacy only by convention. Its accuracy is judged against independent references: analytic solutions, exact 0D solutions, time and mesh refinement, flux balance, and the Jacobian against finite differences. Legacy results are a diagnostic, not an acceptance criterion.
  - **Time stencil:** a coupled boundary condition or auxiliary model integrates, applies and records its values with the time stencil of the equation it is coupled to, unless a staggered scheme says otherwise explicitly. For generalized-α, the RCR scalar history now records the stage values X_s, Q_s and P_s = X_s + R_p Q_s with the stage time. Previously it recorded X_{n+1} + R_p Q_{n+α_f}, which mixed time levels.
  - **RCR accuracy on pipe_RCR_3d:**
    - Over one inflow cycle, the stage outlet pressure matches the exact windkessel solution to 1.4e-4 of peak, and the 0D state converges at second order. The RCRCR deck matches to 4.1e-4.
    - The difference from the legacy reference has four sources:
      - legacy's Fourier inflow reconstruction;
      - legacy's endpoint pressure output;
      - legacy imposing the inlet value on an initial state at rest;
      - legacy applying the endpoint RCR pressure at the stage, which is first order.
    - It also came from one new-solver defect, D78.
- **D78, 2026-11-24 (owner): a strong imposed-flux inflow delivers the requested flow.** A parabolic profile with `<Impose_flux>` was normalized by the integral of the continuous weight while the strong constraint imposes nodal values, so the inflow delivered 0.985 of the request on the pipe inlet. It is now normalized by the flux of the nodal interpolant in each face's basis. A declared correction: the seven outlet decks move by +1.5% (pipe) and +2.05% (iliac), and the outlet baseline becomes outlet-w3int-v16. No gated reference deck uses the key.
- **D79, 2026-11-24 (owner): a weak fluid wall reads `<Penalty_parameter>` as the Nitsche γ of the new solver's symmetric form.** When the key is unset, γ stays at 10. The legacy tangential and normal penalty keys are refused. A new-solver weak-wall pipe deck checks convergence. Separately, the continuity term of the symmetric wall is being corrected to −⟨q,(u−g)·n⟩, the sign that matches the module's +(q, div u). That correction is a declared change and is measured first.
- **D80, 2026-11-24 (owner, pending a refinement study): the VMS τ_M time scale.**
  - The module uses the effective time step 1/a₀ = (8/15)Δt at ρ∞ = 0.5. The published generalized-α convention uses Δt.
  - Switching changes every VMS deck: refset9 0/9 bitwise, the outlet decks by up to 40% in pressure.
  - It lands only after a manufactured transient flow study (three meshes and four time steps) confirms it.
- **D81, 2026-11-25. Keep FE tools physics agnostic.** The cell metric is a geometric operation shared by scalar transport and fluid mechanics. The Navier–Stokes formulation owns its pressure and velocity stabilization, so another formulation can use the same geometry with its own operators. [Implementation and qualification](#813-simplex-metric-and-wall-wetting-2026-11-25).
- **D16, 2026-10-05: production binaries will use LTO + PGO** (`SV_ENABLE_LTO=ON`, `SV_PGO=USE`). The outputs are bitwise identical.
  - Adoption waits until the current speed-up branches settle (post-merge hotspots, dry-cell records, constraint build), because they move the hot paths.
  - The profile is then trained on the tip and stored in group storage (not scratch, which is purged), and refreshed after hot-path changes.
  - **Adopted 2026-10-07 at `39c88f74`:** `svmp-bin/svmultiphysics-39c88f74-ltopgo` (job `46853003`, `jobs/build_ltopgo.sbatch`), profile in `/home/groups/amarsden/zsexton/svmp-pgo/39c88f74/`. Bitwise identical on the nine reference cases and on 2 and 4 ranks; CTest 87/87. A step takes 6–18% less time (job `46866398`): sessile R/h = 16 15% serial and 11% on 4 ranks, capillary wave λ/h = 32 and 64 18% and 16%, static drop R/h = 32 12%, 3D tank 6%, sphere proxy 9%. Training set and policy: `FE/Docs/BuildOptimization.md`.
- **D17, 2026-10-05: benchmark runs share one JIT object cache across Skylake and Milan nodes.** They set `SVMP_JIT_CPU=x86-64-v3` and a pinned `SVMP_CACHE_PROFILE` (`run_case.sbatch`, `run_case_mpi.sbatch`).
  - The study found this bitwise identical to the host target, and it saves 10–15 s of kernel compilation per cold run.
  - Speed-up bitwise checks keep the default target, so they stay comparable with the shared baseline.
- **D18, 2026-10-05: no round-off-changing JIT options.** JIT floating-point contraction and optimization level 1 stay off, matching the preference for exact, reproducible results.
- **D13, 2026-10-01: implement the lagged normal-increment surface-tension term** (`Documentation/free_surface_semi_implicit_surface_tension_design.md` §3.3).
  - Opt-in `Surface_tension_semi_implicit=NormalIncrement`, `SurfaceStress` first.
  - Δt_eff comes from the integrator, not a tuned parameter (P1). The term vanishes in every fresh residual, so the accepted solution is unchanged within the outer tolerance.
  - Purpose: remove Δt_B as the step-count driver for the relaxation and capillary benchmarks.
  - Any protocol change to a fixed physical Δt with Δt refinement waits for validation and a user decision.
  - Branch `dev/semi-implicit-surface-tension`.
- **D6, 2026-09-29: the lightweight process is adopted (§12).**
  - Evidence for a result is:
    - the commit hash;
    - a short benchmark script with its tolerance file under `tests/cases/fluid/free_surface_benchmarks/`;
    - one results row in this tracker;
    - raw outputs in group storage for accepted results.
  - Investigations are time-boxed to about 3 working days before a method decision is recorded in §4.
  - Retired: the frozen/immutable campaign process (FROZEN_BEFORE_EXECUTION matrices, reciprocal hashes, no-rerun rules, a new version per harness failure), source, index and cache guards, hash-only protected files, multi-worker packet rules, and checkpoint prose in audit documents.
  - Kept: the author/committer identity (Zachary Sexton), the commit-message vocabulary scan, and the begin/end/fail job-mail settings.
  - Existing frozen matrices, runners and qualification records are left unchanged as history.
- **D7, 2026-09-29: the refactor is paused.** *(Lifted by D42, 2026-10-19.)*
  - Packages R3–R12 of the September refactoring plan (§8.6, archived in §10.3) are not scheduled.
  - Code is extracted only when a milestone already touches it, using that plan's target architecture as guidance.
  - Revisit once tiers T1–T3 are working.
- **D8, 2026-09-29: the September WP-4 conditioning work is stopped.**
  - The WP-4 worktree's uncommitted work is archived, not integrated, in `/home/groups/amarsden/zsexton/svMultiPhysics-archives/wp4-worktree-20260929/`:
    - 51 modified files as `tracked-changes.patch`, including the formerly protected curvature-projection test;
    - 5 untracked files as `untracked-files.tar.gz`;
    - the `.superpowers/` coordination history;
    - `README.txt` and `SHA256SUMS`.
  - Committed `fc565279` is unchanged.
  - The two suspended WP-4 plan documents were removed (§10.3).

---

## 5. Remaining work

The ordering assumes D1–D8 are accepted as recommended. If a decision goes the other way, adjust the affected milestone and note it here.

Tolerances marked "proposal" are the working acceptance criteria under D1. Confirm or adjust each once, before first use, with a one-line justification in this file.

### M0 — Decisions and housekeeping (about 1–2 days)

- [x] Record the D1–D8 outcomes in §4. All eight decisions and principle P1 were recorded on 2026-09-29.
- [x] Reconcile the home checkout (2026-09-29).
  - Its 53 modified files were committed. The Forms/JIT/Assembly/FESystem changes became `b9f59552` ("Add side-selected cut-adjacent facet integrals"). The refactoring-plan edits were already upstream and were dropped during the rebase.
  - The branch was rebased onto `fc56527`. The redundant local commit `09976e2` was skipped because it is patch-identical to `2768303`.
  - Syntax-only compilation of all 36 affected translation units passed with the full FE/Physics/Application configuration.
- [x] Export the W worktree's uncommitted diff to `/home/groups/amarsden/zsexton/svMultiPhysics-archives/wp4-worktree-20260929/` (2026-09-29, D8).
- [x] Retire the W worktree (2026-09-29). The archive checksums were verified, and `git worktree remove --force` removed `/scratch/users/zsexton/wp4-application-regression-fixes-20260902`. Four older WP-4 scratch worktrees remain attached to the same scratch repository; they expire with the scratch purge.
- [x] Archive the scratch evidence (2026-09-29).
  - The results-only set (28,665 JSON, XML, Markdown, log, CSV/TSV and script files, about 1.2 GB) from the free-surface scratch directories of 2026-08-18 to 09-21 is in one tarball on Oak (172 MB): `/oak/stanford/groups/amarsden/zsexton/svMultiPhysics-archives/free-surface-scratch-results-20260929/`, with `README.txt`, `file-list.txt` and `SHA256SUMS`.
  - Builds, binaries, source worktrees, caches and field output were left to the scratch purge (from about 2026-11-16).
  - The July level-set review outputs were no longer in scratch.
- [x] Remove the 26 superseded documents (§10.3) and repoint code comments and remaining documents to this tracker (2026-09-29).
- [x] Fix the stale statements listed in §10.4 (2026-09-29).
  - `NavierStokesFreeSurface.md` and `LevelSet.md` were corrected against the current code.
  - Both now also state that unfitted surface tension requires `Geometry_tangent_policy=RefreshedFrozenQuadrature`, which is not the active-cut default.
- [x] Create `tests/cases/fluid/free_surface_benchmarks/` (2026-09-29). Its README defines the layout (`generate_case.py`, `tolerances.json`, `verify.py`), the tolerance-file format, and the P1, D1 and D3 rules. It also lists the planned benchmarks.

### M1 — Tier-1 baseline on the current tip (unfitted, γ = 0)

- [ ] **Lobovský impact pressure.** The vertex-order regression, matched impact replays and stage traces are complete. P1 still misses the measured 105.43 Pa·s impulse over 0.450–0.470 s. The manufactured tests measured pressure sensitivity to a continuity defect and endpoint sensitivity to the corner mesh. Repeat the 0.450–0.470 s impact interval with local wall/floor refinement and fixed time step, and investigate the fluid divergence stabilization against the existing FS14 limits. [Cut-pressure and corner measurements](#814-manufactured-traction-and-corner-transport-2026-11-25).
- [x] **Baseline build and C++ suites at `fef0d02f`: all passed (2026-09-30).** Submitted 2026-09-29 as Slurm job `45961287`: 8 CPUs, 32 GB, 12 h.
  - Source: a clean worktree at `/scratch/users/zsexton/svmp-baseline-fef0d02f/source`, with all 955 LFS files present.
  - Configuration: the September GCC 12.4.0 / OpenMPI 4.1.2 / LLVM 17.0.6 / VTK 9.4.1 stack, plus Boost 1.90.0 headers.
  - Suites: CTest FE (32 tests), Physics (7) and Application (4).
  - Script and logs: `jobs/` and `logs/` in the same directory; `logs/summary.txt` has the per-suite exit codes.
  - Record the outcome here and in §8.
  - **Outcome, 2026-09-29: FAILED on a filesystem error, not a code error.** Configure passed. At 16:12 PDT (23:12 UTC) on `sh03-08n20`, at 43% of the build, the compiler got `Input/output error` closing `build/Source/solver/FE/CMakeFiles/svfe.dir/LevelSet/LevelSetStaticCapillaryEquilibrium.cpp.o.d`, which was left with 0 bytes.
  - This was the only I/O error in the log. The job was not resubmitted pending a user decision: resubmit, or report to SRCC first.
  - **Resubmitted as `45968323` (user decision).**
    - The build completed in 930 s, and **the FE suite passed 32/32**.
    - The job was then cancelled during the Physics suite because of the MPI launch problem below. Its logs are in `logs/run-45968323/`.
  - **Physics and Application suites:** tests-only job `45975100` (`jobs/tests_only.sbatch`, submitted with `sbatch --export=NONE`). CTest runs with the Slurm/PMI variables removed. **Result: Physics 7/7 (2,129 s) and Application 4/4 (4,520 s) CTest entries passed.** Together with FE 32/32, the whole C++ baseline is green on `fef0d02f`.
    - A `tests` symlink beside `build/` points at the source fixtures. Some Application tests search upward from their working directory for `tests/cases/fluid/open_vessel_free_surface`.
  - **MPI launch rule (found 2026-09-29).** Jobs submitted from inside the interactive `sh_dev` session inherit that session's `srun` PMI contact variables.
    - An MPI binary started without `mpiexec` in such a job contacts the interactive `srun`, which prints `PMK_KVS_Barrier task count inconsistent` in the user's terminal, and then hangs.
    - Verified in test jobs `45973957` and `45974084`: bare launches fail; `mpiexec -n 1`, `srun --mpi=pmix --exact`, and bare launches with the Slurm/PMI variables removed all work.
    - Rule: submit with `--export=NONE` and launch MPI programs through `mpiexec` (benchmarks README).

- [x] **Tank at rest (2D and 3D): PASS (2026-09-30, job `46023412`).** Benchmark `tests/cases/fluid/free_surface_benchmarks/tank_at_rest/` (merged 2026-09-30).
  - Free-slip walls (strong zero normal velocity through `Effective_direction`). The fill height is off vertex rows.
  - max|u|/√(gH) ≤ 3.4e-13; pressure, interface and volume errors 0 to 5e-17. The gate is 1e-8 for this exactly representable state.
  - Newton makes no updates, so this checks balance, not the solve. A perturbed-start variant would exercise the solve.
- [x] **Tank at rest (original plan item).** Take a small subset of the existing hydrostatic matrix into CTest. The full 960-case matrix does not need to run routinely.
  - Closed 2026-10-22: done in `d8fb159f` (2026-10-07). The serial 60-case hydrostatic matrix runs in `Application_Tests`, the two-rank covering design (four `HydrostaticFixedGaugeCoveringMatrix*` tests) in `Application_MPI_2`; the full 960-case test is opt-in and passes in every integration check (e.g. job 129, 543 s).
- [x] **2D linear sloshing: PASS (arm64, job 138, 2026-10-22, binary b74ea15c, current generator with kinematic reconciliation; `verify.py` with the D35/D36 tolerances).**
  - Spatial frequency error (modal fit, time error removed): −0.020% / −0.005% / −0.003% at L/h = 16/32/64. It decreases, with observed order 1.46; this is below the D36 floor, so it is reported, not gated.
  - Damping error 0.63% at L/h = 64 (γ/γ_ref 1.032 / 1.013 / 1.006). Max dA/A ≤ 2.3e-8. The Δt study at L/h = 32 has order 2.10.
  - The x86 runs of job `46089180` (2026-09-30, before D14) also passed under D36: +0.020 / +0.051 / +0.057%, damping 0.10%, dA/A ≤ 3.2e-5.
  - The open questions below are answered by D35 item 12 and D36 item 1.
  - Outputs: `/scratch/users/zsexton/svmp-dev-outer/runs/138-plan_wp4c1/slosh_*`.
  - Setup: free-slip walls; a reference from the exact viscous linear dispersion relation (ω = 1.7006, damping 9.52e-3); Δt = T0/(2L/h).
  - Frequency error −0.32% / +0.28% / +1.43% at L/h = 16/32/64 (limit 1% with convergence). Max area oscillation 5.5e-5 / 5.4e-5 / 6.5e-4 (limit 1e-4). Damping error 1.7% / 2.1% / 7.6%.
  - Diagnosed cause: with φ advected by the coupled fluid velocity and no velocity extension, dry vertices one row above the cut cells keep zero velocity and their φ lags. That lag grows with refinement (8% → 17% at half period) and drives a spurious cos(2kx) mode of 9.5% of the amplitude at L/h = 64.
  - With the existing wet-extension transport (the SPHERIC 05 option): frequency error −0.385% / −0.046% / +0.097%, area ≤ 4e-5. The frequency error is not strictly monotone, and the extension writes about 1 MB of map per step.
  - The Δt error alone is clean second order. Refining Δt with h lets opposite-sign time and space errors cancel, so gate the spatial study with the time error removed.
  - `static_drop_2d` used the same coupled transport, so M2 was exposed too.
  - **PDE extension (D9), job `46089180`.** The spatial study runs 128 steps per period at every level, with the time error removed via the Δt study at L/h = 32 (observed order 2.11) (D10).

    | Transport | Frequency error, L/h = 16 / 32 / 64 | Damping error at 64 (probe) | Max dA/A |
    |---|---|---:|---:|
    | `pde_harmonic` monolithic (protocol) | +0.019% / +0.062% / +0.074% | 3.3% | 3.2e-5 |
    | `pde_normal` monolithic | +0.016% / +0.054% / +0.059% | 3.1% | 2.6e-5 |
    | wet extension | +0.017% / +0.053% / +0.120% | 3.4% | 4.0e-5 |
    | coupled field | +0.081% / +0.383% / +1.455% | 7.6% | 6.5e-4 |

    - Protocol transport: the frequency limit (≤ 1%), damping (≤ 5%, D12) and volume (≤ 1e-4, D11) pass. The frequency error does not decrease (observed order −0.96), so the "observed convergence" part fails.
    - The errors are at the level of the measurement uncertainty: probe and modal fits differ by up to 0.018%, and the viscous frequency shift is 0.020%.
    - The modal-amplitude damping converges to the reference: γ/γ_ref = 1.028, 1.005, 0.999. The probe damping error is 3.3%.
    - The spurious cos(2kx) mode drops from 9.5% to 2.0% of the amplitude. Cost is 3.83 s/step at L/h = 64 with 3.08 outer passes per step.
    - Two-rank runs match serial to 1e-16 but need `Ghost_layers` = 3 (MPI defect 2).
    - **Open questions (for the user):**
      1. Frequency convergence: add an error floor below which the order test is skipped, gate on the modal fit, or accept the failure.
      2. Whether the damping gate should use the modal amplitude instead of the probe.
- [x] **2D linear sloshing (original plan item):** covered by the item above (three meshes; 64/128/256 steps per period at L/h = 32).
- [ ] **SPHERIC 05 D18/D38.** Both depths must reach 0.300 s, achieve profile RMSE ≤ 0.020 m at 0.156, 0.219 and 0.281 s, and have no wet vertex above 0.16 m. With the corrected upper-surface metric, both lifting-gate cases exceed the limit at 0.219 s. D38 completes the horizon. D18 stops before its third frame. The [corrected scores and timing checks](#corrected-profile-scores-and-camera-timing-2026-11-24) follow the original campaign results. The June extrusion is recorded in §8.2 and D51.
- [ ] **SPHERIC 10 and 02.** Compare pressure and elevation histories after the aggregation changes. Record whether the June sliver-cut and pressure-spike failures persist. D58 specifies the wall conditions, D59 the diagnostic horizons and D64 item 13 the solver comparison already run.
- ~~**MMS traveling interface** refinement (the June matrix) as a regression.~~ Dropped from M1 by D51 item 3. The June matrix decks no longer ran (retired wet extension and velocity ghost penalty) and were deleted on 2026-10-30; git history keeps them. The base `mms_traveling_interface_2d` deck stays: the PDE velocity extension does not yet support its Quad9/P2 discretization.
- Reuse: the `open_vessel_free_surface` cases and verifiers; the WP-6 conservative transport (run its frozen 18-point matrix only if volume drift is the failure).

### M2 — Capillary force route comparison and static drop (unfitted, 2D then 3D)

- [x] **Benchmark written (2026-09-29):** `tests/cases/fluid/free_surface_benchmarks/static_drop_2d/`, with `generate_case.py`, `tolerances.json`, `verify.py`, a README and 10 synthetic-data tests.
  - Setup: box `[0,3]²`, R = 1, a fixed off-grid centre to avoid vertex touches, and ρ = γ = 1.
  - Laplace numbers 12 (primary) and 120, over 5 viscous times.
  - Time step `Δt ≤ sqrt(ρh³/(4πγ))`, the capillary limit for a one-sided free surface.
  - A dry run of all 24 cases validates against the parser.
  - A smoke run at R/h = 8 with `SurfaceStress` (Sept 4 binary) accepted 5 of 5 steps, with pressure-jump error 0.14% and area drift 1.5e-7.
  - Level-set transport check (job `46089180`, La = 12, `surface_stress`, 2·Δt_B): the PDE extension does not change the relaxed drop. At R/h = 8 and 16 the pressure-jump error, `Ca_sp` and growth ratio agree with coupled transport to 2–3 digits, and it costs 15–18% more per step. The protocol transport is now `pde_harmonic_monolithic`, with Δt = 2·Δt_B at La = 12 and Δt_B at La = 120.
- [x] **M2 La = 12 study, done 2026-10-01: `surface_stress` PASSES every gate; both KAG forms fail.** Binary `35a81fd3` (`/scratch/users/zsexton/svmp-bin/svmultiphysics-35a81fd3`).
  - Three capillary forms (`surface_stress`, `kag_lumped`, `kag_consistent`) × R/h = 8, 16, 32, each as a serial single-rank job (MPI defects).
  - Jobs `46130396`, `46130397`, `46130399`, `46130400`, `46130403`, `46130406`, `46130407`, `46130408`, `46130409`.
  - Cases and output: `/scratch/users/zsexton/free-surface-benchmarks/static_drop_2d/35a81fd3/La12/<form>/L<level>`, with the job list in `jobs.txt`.
  - Expected: about 5 min at R/h = 8, about 1 h at 16, and about 10–15 h at 32 (longer on SKX nodes).
  - The first submission on `02da73ea` was held and cancelled when the face-sampling fix arrived. Job `46121663` then showed the fix leaves the unfitted static drop (R/h = 8, full run), sloshing (L/h = 16, full run) and capillary wave (100 steps) bitwise identical at the same cost.
  - **Results (complete; `surface_stress` at R/h = 32 took 25.2 h serial).**

    | Form | R/h | dp/(γ/R) − 1 | Ca_sp (final quarter) | growth | max dA/A | wall time |
    |---|---:|---:|---:|---:|---:|---:|
    | `surface_stress` | 8 | 6.76e-4 | 2.49e-4 | 0.741 | 1.1e-5 | 9 min |
    | `surface_stress` | 16 | 1.49e-4 | 1.32e-4 | 0.705 | 3.9e-7 | 1.5 h |
    | `kag_lumped` | 8 | −1.81e-4 | 1.48e-3 | **1.334** | 8.7e-5 | 18 min |
    | `kag_lumped` | 16 | 7.68e-5 | 3.90e-4 | 0.874 | 5.9e-6 | 2.3 h |
    | `kag_consistent` | 8 | 8.65e-4 | 5.52e-3 | 0.415 | 1.1e-4 | 21 min |
    | `kag_consistent` | 16 | **stopped at step 111** (t = 0.97) | | | | |
    | `surface_stress` | 32 | 3.27e-5 | 7.42e-5 | 0.792 | 5.5e-8 | 25.2 h |
    | `kag_lumped` | 32 | −1.42e-4 | 2.41e-4 | **1.264** | 7.7e-7 | 15.1 h |
    | `kag_consistent` | 32 | **stopped at step 1112** (t = 3.40), same outer-loop failure | | | | |

    - **`surface_stress` passes** (`verify.py`, `surface_stress.json` in the case directory):
      - pressure-jump error 6.8e-4 / 1.5e-4 / 3.3e-5, observed order 2.18 (limit 1% at R/h = 32, order ≥ 1);
      - `Ca_sp` strictly decreasing: 2.5e-4, 1.3e-4, 7.4e-5;
      - no velocity growth (0.74, 0.71, 0.79);
      - volume ≤ 1.1e-5.

      It is the only parameter-free form that passes, so the D2 route selection points to `SurfaceStress`. The formal selection in §4 waits for M3 and M4, as planned.
    - **`kag_lumped` fails.** The pressure-jump error is ≤ 1.4e-4, but it does not converge (observed order 0.17, with a sign change), and max|u| grows at R/h = 8 and 32 (growth 1.33 and 1.26). `Ca_sp` does decrease (1.5e-3, 3.9e-4, 2.4e-4) but stays 2–6× above `surface_stress`, and volume passes.
    - `kag_consistent` at R/h = 16: the outer geometry loop reached its 12-pass cap with the state change stalled at 6.8e-10 against a 1e-10 gate. The projected curvature had spikes up to 2.0e4 against a mean of 1.0 (RMS deviation 1.9). Without an adaptive step controller the run then aborted. This is evidence for D2: consistent-mass KAG curvature is oscillatory and its outer loop is not robust. Its R/h = 8 spurious currents are also 22× those of `surface_stress`.
- [x] **Per-step cost must come down before the refinement study (added 2026-09-29; done 2026-09-30).**
  - Merged commits `b5837011`, `09b46072`, `889c75f2` and `67b4395a`:
    - a reference-element metadata cache;
    - snapshot-currency checks once per content change;
    - reuse of the exact trial residual after an accepted line-search step;
    - a scaled outer gate, accepting when the fresh residual is at most max(absolute tolerance, relative tolerance × the step's first fresh residual), with no new parameter.
  - Results (SKX nodes, `surface_stress`, La = 12): R/h = 8 went from 3.41 to 1.08 s/step (7.7 → 4.0 outer passes), and R/h = 16 from 13.62 to 3.91 s/step. `kag_consistent`, which previously failed at step 0 by stalling at 1.1e-10, now completes.
  - The first three changes leave all output fields bitwise identical. The gate changes fields by at most 0.2% of the spurious max|u|, and benchmark metrics agree to 4–5 digits.
  - Integrated build and regression of `67b4395a`: job `46039315`.
  - Follow-up resolved 2026-09-30: JIT object-cache hardening.
    - Cause: temporary names had no host or process ID and files were opened with truncate, so colliding writers could produce a corrupt object that still loaded.
    - Now: host/PID/random temporary names with exclusive create, then rename; a checksummed cache-file format whose mismatches are rejected, deleted and recompiled; objects in an `objects-v2/` subdirectory; an `SVMP_JIT_CACHE_DIR` override.
    - `FE_LOG_LEVEL` and the other `FE_LOG_*` settings now take effect: they are read on first logger use, so the linker can no longer drop them.
    - FE CTest 34/34, including the new logger targets. The failing field-op test passed 20/20 repeats.
  - Integrated build and regression of `45bc5b09` (with the JIT and logger fixes), job `46076509`: FE 32/32, Physics 7/7 and Application 4/4 CTest entries passed. The stable solver binary for benchmark runs is `/scratch/users/zsexton/svmp-bin/svmultiphysics-45bc5b09`.
  - The smoke run took 5.5 s per step on a 625-vertex 2D mesh. Each step needed 9–10 outer geometry passes against a cap of 12, driven by the 1e-10 absolute level-set gate, and wrote about 0.35 MB of log.
  - Extrapolated, R/h = 32 at La = 12 needs about 6 days, and R/h = 64 needs weeks to months. The same cost limits M1, M3 and M4.
  - Profile one R/h = 8 step, then reduce the unnecessary outer passes and per-step output. Any convergence gate must be scaled or derived rather than tuned (P1).
  - Target: the La = 12 study at R/h = 8/16/32 completes within about a day.
- [x] **MPI check (2026-09-30; jobs `46084708`, `46086154`, `46089257`; results in `/scratch/users/zsexton/free-surface-benchmarks/mpi-check/`). Parallel runs are not usable yet: only 4 of 16 multi-rank runs completed.**
  - 2 ranks matched serial to solver tolerance for the static drop at R/h = 32 (speed-up 1.7×) and for sloshing (1.2×).
  - Defects found:
    1. Deadlock on 4+ ranks with a flat interface. `reimposeAcceptedMasterBearingState` (ApplicationDriver) skips the collective `history.updateGhosts()` based on the rank-local `hasMasterBearingLines()`.
    2. The default `<Ghost_layers>` of 0 fails small-cut aggregation (`incomplete_distributed_aggregation_halo`); 8 ranks fail even with 8 layers.
    3. The static-drop assembled system depends on the partition (the initial residual changes with rank count), while sloshing agrees. Capillary or aggregation assembly is suspected.
    4. Parallel Newton converges linearly: the Jacobian and residual are inconsistent in parallel.
    5. Rate initialization regularizes 0 empty rows in serial but thousands in parallel.
  - Consequence: M2 and M3 run serially as concurrent single-rank jobs, preferably on `-C CPU_GEN:MLN` nodes (about 2× faster than SKX).
  - Estimates: M2 La = 12 at R/h = 8/16/32 for three forms is about 24 h wall time (70 core-hours). M3 is about 3 h wall time per (form, transport) combination.
- [x] **MPI correctness fixes: done and merged 2026-10-01 (13 commits, tip `ac273512`).**
  - Static drop at R/h = 16 and 32 and sloshing at L/h = 32 and 64 complete on 1, 2, 4 and 8 ranks and match serial to round-off. Newton iteration counts equal serial (R/h = 32: 3.87 on every rank count, previously 7.47 on 2 ranks), and the rate initialization regularizes 0 rows on every rank count.
  - Fixes:
    1. Collective decisions in place of rank-local early returns around collectives: the master-bearing reimposition, the TimeLoop workspace and ghost exchanges, `FESystem` constraint refresh, wet-volume diagnostics, extension-map revisions and curvature-projection cache reuse.
    2. Ghost layers: 8 derived automatically for multi-rank aggregating decks when `<Ghost_layers>` is unset. This is a fixed geometric constant and is untested in 3D.
    3. Aggregation roots independent of the partition: only ranks that condense a slave must see its masters.
    4. Off-rank constraint fill exchanged into the distributed Jacobian pattern (FSILS had dropped entries), which restores quadratic Newton.
    5. Owned Dirichlet rows get their unit diagonal in `ParallelAssembler::finalize`.
    - No capillary-assembly bug was found.
  - Speed-up per step on a shared node: static drop R/h = 32 1.87× / 3.08× / 3.67× on 2/4/8 ranks; sloshing L/h = 64 1.52× / 2.02× / 2.30×.
  - Open: a few rank-local throws before collectives on error paths (NewtonSolver line search, `LevelSetVolume::build`, FSILS `dot`, PDE extension). No end-to-end multi-rank cut-case CTest yet.
  - Integrated check on `ac273512` (job `46205355`): serial outputs bitwise identical to the shared baseline on all 9 reference cases. FE 34/34, Physics 7/7, Application 4/4. With perf C, the Application suite now takes 1,824 s, down from 3,139 s.
- **Run policy since 2026-10-01:** long runs with FSILS linear algebra use 4 ranks on one node (`run_case_mpi.sbatch`). Bitwise comparisons between builds stay serial, and decks with Eigen linear algebra stay serial (benchmarks README).
- [x] **MPI follow-up (found and fixed 2026-10-05; branch `dev/mpi-followup`, merged locally as `017e397f`..`fd4a03c4`):**
  1. **Startup failure when a rank has no interface.** The capillary wave fails at step 0 on 4 and 8 ranks, and the sessile drop on 8 ranks, with "another communicator rank rejected embedded free-surface measure preflight" (`IncompressibleNavierStokesVMSModule.cpp`). Every failing run has a rank with no cut cells. Until this is fixed, the 4-rank policy does not cover those decks.
  2. **Default serial and parallel solves differ by up to 1.2e-7** (static drop R/h = 32), while 4 and 8 ranks agree to 1e-14. Serial needs 1.25–1.6× more GMRES iterations from the first solve, so the serial and parallel paths solve different systems or use different scaling.
  - **Fixes:**
    1. The interface marker is registered with an empty rule list on ranks without interface rules (`CutIntegrationContext::addGeneratedInterfaceDomain`). Before, those ranks threw in `assemble_on_marker` and desynchronized a collective. Rank-local failures are now logged before the collective that propagates them. Curvature projection also checks snapshot revisions only on ranks that have samples.
    2. FSILS row/column scaling gathered an int "continue" flag as `MPI_CXX_BOOL` (one byte per rank) into an int array, so parallel runs did 1 scaling sweep where serial did 2. The flag is now reduced as an int with `MPI_MAX`. The assembled systems were already identical.
    3. The maintenance consensus words included rank-local vector modification counters (`valueRevision()`). They are dropped; the content-binding algebraic revisions stay.
  - **Result:** serial vs 4 and 8 ranks agree to about 1e-13 with identical Newton, outer and GMRES counts, for the static drop R/h = 16 and 32, the sessile drop and the capillary wave. The capillary wave and sessile drop run on 4 and 8 ranks, and every maintenance transaction commits on 1/2/4/8 ranks.
  - Serial outputs are bitwise identical to the baseline. New end-to-end MPI test `Application_FreeSurfaceRankConsistency_MPI_4`.
  - **Open:**
    - fully dry ranks with small-cut aggregation turned off (the wet-volume diagnostic marker lookup);
    - `verify.py` `shape_rms_radial_deviation` reads partitioned output about 0.6% differently.
- [x] **Protocol.**
  - Closed 2026-10-22: as run in the La = 12 study (2026-10-01) and the D19 studies (2026-10-06): R/h = 8/16/32, La = 12 and 120, 5 viscous times, sampled analytic start; acceptance at R/h = 32 (`tolerances.json`). R/h = 64 and La ≥ 1,200 were not run and are not part of acceptance.
  - Static drop in a box, fluid initially at rest. The Laplace number La = ργD/μ² is swept over 12 and 120; 1,200 and above are deferred until the per-step cost is reduced.
  - Start from the sampled analytic shape. No minimizer is required (D3).
  - R/h = 8, 16, 32, 64 in 2D.
  - Run to at least 5–10 viscous times `ρR²/μ` and report `max|u|(t)`.
  - At the end state report the pressure jump (mean interior minus exterior), volume and shape.
- [x] **Candidates** (all without tunable parameters, per P1):
  - Closed 2026-10-22: compared in the La = 12 study (2026-10-01). Only `surface_stress` passes; `kag_lumped` does not converge (order 0.17) and its velocity grows; `kag_consistent` stops at R/h = 16 and 32 on the outer loop. The default route is recorded under Selection (user decision pending).
  - (a) **`SurfaceStress`** (the current default).
  - (b) **KAG with a lumped trace mass.** Set `κ_i = −g_i / m_i`, where `g` is the φ-gradient of the surface-plus-Young energy and `m_i` is the row sum of `M`.
    - The code already computes `m_i` as `lumped_kinematic_mass`, and it equals ± the discrete liquid-volume derivative (`FE/LevelSet/LevelSetCurvatureProjection.cpp` about L3321–3330).
    - At a discrete constrained stationary point, `g = μ ∂V/∂φ`, so `κ_i` is exactly constant. The exact balance by a constant pressure is therefore kept.
    - The ill-conditioned solve becomes a diagonal division.
    - Implementation: a mass-mode option in the curvature-projection options that bypasses the PCG/LSQR solve.
    - To check: noise in `κ_i` at nodes with very small `m_i`, and its effect on spurious currents.
    - **Implemented and merged 2026-09-30** (commits `cd602301`, `1557d24d`, `41931bf2`).
      - Option `Curvature_projection_kinematic_area_gradient_mass` = `Consistent` | `Lumped`. With `Lumped` the filter coefficient defaults to 0, and an explicit nonzero value is rejected when the input is read.
      - After the rebase and the zero-filter default (job `46020877`): `test_fe_levelset` 371 passed + 1 declared skip; `test_fe_levelset_mpi` 21/21; binding 10/10 + MPI 1/1; `test_application` 379/379.
      - Before the rebase: lumped matched serial bitwise on 2 ranks.
      - Curvature quality on a sampled circle (n = 12/24/48/96):
        - The mass-weighted mean converges at second order, the same as consistent mode.
        - The trace error stays near 5.5% of 1/R and does not converge.
        - Nodal errors at vertices with a sliver of interface in their support grow to 23–347.
        - Filtered consistent mode (`c_l = 1`) does converge, with trace error 0.044 → 0.0022.
      - The M2 static drop will show whether the lumped noise shows up as spurious currents.
  - (c) **Unfiltered consistent-mass KAG**, for reference only.
  - **Fallback only if (a) and (b) both fail the D1 criteria:** KAG with the Helmholtz filter or a normal-gradient-stabilized mass. Its coefficient must be fixed once from dimensional scaling (P1), never tuned.
- [x] **Time step.** Check Δt against the capillary constraint (§3.6). If needed, add a semi-implicit surface-tension term (Bänsch/Hysing) or use Δt below the limit.
  - Closed 2026-10-22: resolved by D13 (lagged normal-increment term) and the D19 fixed-Δt protocols.
  - Design note (2026-09-30): `Documentation/free_surface_semi_implicit_surface_tension_design.md`. It corrects §3.6: the outer geometry fixed point already makes accepted steps implicit in geometry. The capillary limit therefore appears as slow or divergent outer-loop convergence, contracting by about x/(1+b) per pass with x = Δt²ω² and b = 2νk²Δt, not as an unstable step.
  - At La = 12, viscosity may already permit 3–7 × the benchmark Δt.
  - The 2026-09-30 proposal, approved under D13, introduced a default-off lagged normal-increment term, `γ Δt_eff ∫ ∇_Γ((u − u_ref)·n_h)·∇_Γ(v·n_h)`. It is zero at convergence, so the accepted solution and the energy balance are unchanged, and it has no tunable parameter. The literal Bänsch/Hysing term is not recommended here, because it would double-count the step displacement. KAG stays explicit in geometry.
  - **Step-0 measurement done (2026-09-30; jobs `46075447` and `46076505`; results in `/scratch/users/zsexton/free-surface-benchmarks/static_drop_2d/step0/`).**
    - The per-pass contraction ρ fits A·r²/(1 + B·r) with r = Δt/Δt_B, within about 6%. The one-mode model has the right shape but is 4–12 × too pessimistic.
    - Steps accepted with default settings (12-pass cap): up to 2·Δt_B at La = 12, and up to Δt_B at La = 120 and 1,200.
    - The loop diverges (ρ = 1) at about 10–14·Δt_B for La = 12, 4–6·Δt_B for La = 120, and about 3·Δt_B for La = 1,200.
    - With γ = 0, a step takes 1–2 passes, so the extra passes come entirely from capillary geometry feedback.
    - **M2 time step at La = 12: 2·Δt_B**, which halves the step count. Use 4·Δt_B once the pass cap is about 25; the cap is a budget and does not change the converged state. Not beyond 4·Δt_B without the lagged-increment term, which mainly pays off at La ≥ 120.
    - A translating drop with γ = 0 stops at its first vertex crossing, confirming that M2 also depends on the vertex-crossing fix.
- [x] **Acceptance** (working criteria; fixed in `static_drop_2d/tolerances.json` on 2026-09-29):
  - pressure-jump error ≤ 1% at R/h = 32 with observed order ≥ 1;
  - final `Ca_sp` strictly decreasing with h, with absolute values reported. There is no absolute limit (decided 2026-09-29), because the July speed/γ figure was a start-up transient in SI units, not a capillary number;
  - no growth of `max|u|` in time;
  - volume drift ≤ 1e-4.
- [x] **Selection (D48, 2026-10-22): `SurfaceStress` is the default and only production capillary route, unfitted and fitted.** It is the only parameter-free candidate that meets the D1 criteria on:
  - the M2 static drop (2D at La = 12 and 120, D19; 3D sphere, D25);
  - the M3 capillary wave and oscillating drop (D19/D20);
  - the M4 sessile (D39, D43, D44), Ren–E (D39; arm64 job 138) and capillary-rise (D44) studies.
  - Both KAG forms fail M2 (La = 12 study, 2026-10-01), so they were not run on M3 or M4.
  - P1 is satisfied: the one passing candidate has no tunable parameter.
  - The 3D sphere ran at R/h = 8/16 (D25); R/h = 32 is not affordable (D25 item 1).
  - KAG (lumped and consistent) and the KAG mode of the curvature projection are retired in the refactor. The static minimizer stays (D3; D48 item 1).
- [x] **3D readiness (2026-09-30; benchmark merged as `e687c6bd`, `12f30793`, `6350285e`).**
  - Closed 2026-10-22: the four open questions were answered by D25 items 1–4; the sphere passes at R/h = 8/16 (D25, 2026-10-10); R/h = 32 is not affordable (D25 item 1).
  - **Benchmark.** `tests/cases/fluid/free_surface_benchmarks/static_sphere_3d/` (16 Python tests), ready but unrun.
    - A sphere in the cube [0,3R]³, on an affine Tetra4 Kuhn mesh that is conforming and symmetric.
    - An irrational centre offset (min |φ|/h of 1.2e-3, 2.9e-4 and 6.5e-5 at R/h = 8, 16, 32).
    - Reference 2γ/R_eff, with R_eff from the exact P1 volume.
    - 2·Δt_B at La = 12, assumed from 2D (`--dt-multiple` to check).
    - PDE-extension transport by default; tolerances copied from `static_drop_2d`.
  - **Smoke run (job `46097410`, R/h = 8, pre-vertex-fix binary): every capillary form stopped at step 0.**
    1. The functional-consistency check `freeSurfaceFunctionalValueNear` (`FESystem.cpp`) allows 512 ulp. It compares the liquid volume summed per rule with the sum over about 0.3 M quadrature weights, and in 3D the rounding difference is larger. A rounding bound derived from the term count (or compensated sums) would fix it without changing the solution.
    2. The start-up transient moved φ across the nearest vertex, and the old binary aborted ("external-state discontinuity requires an adaptive step controller"). The merged vertex-crossing fix should cover this but is not yet checked in 3D.
  - **Cost (SKX, serial).**
    - R/h = 8 (82,944 cells): about 245 s per outer pass, so 16–25 min per step and 6–9 days per run (KAG several times more); peak RSS 6.1 GB.
    - R/h = 16: needs about 25 GB for snapshots, over the 16 GB allocation.
    - R/h = 32 (5.3 M cells): not feasible on one node.
    - Per pass at R/h = 8: setup cut context 122–153 s; aggregation constraints 30–33 s; Newton 65–69 s (3 iterations, 13.3 s per Jacobian, 9.5 s of it cut volumes); cut rebuild 120–142 s; KAG curvature projection about 400 s each, 2–3 per pass.
  - **Results-neutral speed-ups found by profiling** (raw data in `/scratch/users/zsexton/free-surface-benchmarks/profiling-3d/`):
    1. cache `MeshAccess::globalEntityIdsAvailable()` (scans every cell and face, called per cell, region or fragment; about 60 s per rebuild);
    2. make the KAG finite-difference diagnostic in `LevelSetCurvatureProjection.cpp` opt-in (131,760 strict cuts per projection; about 5 min each);
    3. index fragments by cell in `buildGeneratedActiveBoundaryDomain` (about 56 s per rebuild);
    4. hash the duplicate search in `collectLevelSetCurvatureSupplementalSamples` (about 30% of a KAG projection);
    5. a stable-id map in `buildLevelSetGeometrySnapshot` (about 23 s per rebuild);
    6. stop the DOF-layout revision from invalidating the cut context every step (40% of a 3D tank step);
    7. skip aggregation when the topology is unchanged;
    8. classification-only records for fully dry cells (needed for R/h = 16 memory);
    9. basis tabulation and cache keys (25–35% of assembly).

    Items 1–5 bring a `SurfaceStress` pass to about 2 min, which is still 2–4 days per R/h = 8 run.
  - **FE performance work (started 2026-09-30).**
    - Every change must leave outputs bitwise identical against the shared reference set. The reference is job `46134332`, run with binary `35a81fd3`: plan `/scratch/users/zsexton/free-surface-benchmarks/perf-reference/jobs/reference.txt`, compared with `perf-reference/tools/cmp_runs.py`.
    - Running:

      | Branch | Speed-ups |
      |---|---|
      | `dev/perf-rebuild-path` | items 1, 3 and 5 above. **Merged 2026-10-01 (`14dd83e6`, `704cf54b`, `88b13550`), bitwise identical; FE 34/34, Physics 7/7, Application 4/4.** 3D sphere proxy R/h = 8: cut rebuild plus snapshot 125.9 → 31.1 s per rebuild (−75%), small-cut aggregation 16.4 → 2.3 s per call, step 0 2,509 → 1,867 s (−26%). 2D static drop R/h = 16: 149 → 128 s. Next quadratic hotspot: `LevelSetInterfaceDomain::twoSidedParentCellBindings` (fragments × regions, about 8–10 s of the remaining 34 s per 3D rebuild). |
      | `dev/perf-reuse-unchanged` | items 6 and 7. **Merged 2026-10-05 (`9fd3bd2f`, `1b0f4e1f`), bitwise identical in serial and on 2 and 4 ranks.** Cut-context signatures compare a content key of the level-set DOF layout instead of revision counters, and rollbacks keep a matching context. Small-cut aggregation is reused while its full input key is unchanged; the decision is collective. Steady step 16–22% faster in 2D (for example drop R/h = 16: 2.98 → 2.36 s) and 30–35% in the 3D tank (1/h = 16: 3.99 → 2.58 s). Aggregation full refreshes fall from about 700 to 2 per 2D run. Debug toggles (environment): `SVMP_RETAIN_RESTORED_CUT_CONTEXT=1` (opt-in, +1.8 GB on the sphere) and `SVMP_DISABLE_SMALL_CUT_AGGREGATION_REUSE=1`. |
      | `dev/perf-kernels` | item 2 and the cache-key and full-cell basis part of item 9. **Merged 2026-10-01 (`7cdc8842`, `371f521c`), bitwise identical on the whole reference set; FE 34/34, Physics 7/7, Application 4/4.** The finite-difference check is now opt-in (`Curvature_projection_kinematic_area_gradient_finite_difference_check`). 2D `kag_lumped` drop R/h = 8: 141.9 → 96.6 s (KAG's extra cost over `surface_stress` falls from +51% to +5%). 3D sphere proxy R/h = 8, step 0: 2,288 → 990 s; the check alone was 54% of the step. Per Jacobian: 14.0 → 12.1 s. |
      | `dev/perf-cut-integration-reuse` | reuse of cut-cell quadrature and basis data within a frozen geometry epoch. **Merged 2026-10-05 (`cc3d91f0`, `f38b10c8` as cherry-picked), bitwise identical.** Content-keyed cache in `FE/Assembly/CutVolumeEpochCache.h` with an 83% basis hit rate on the sphere: −13% of 3D cut-volume time, +121 MB peak RSS. Within noise in 2D after perf C. 3D sphere step with all merged speed-ups: about 540–735 s, against 2,000–3,300 s at the baseline. The cache rarely survives a time step, because `setup()` rebuilds the assembler. |
      | `dev/perf-linear-solver` | **Merged 2026-10-01 (13 commits, tip `4d12fa8e`); all options opt-in, defaults bitwise identical on the reference set.** New `<LS>` keys `<Right_preconditioner>` (`block-ilu0`, `simple`) and `<Preconditioner_reuse>`, plus an opt-in system dump and replay harness. Findings and results are listed below the table. |

    - **Linear-solver findings** (`dev/perf-linear-solver`):
      - On the base solver (FSILS GMRES with row/column scaling), linear solves are 11–33% of 2D Newton time and 7% in 3D. SpMV takes 55–68% of that and Gram–Schmidt 20–31%. Solves end only at restart boundaries, and 31% (2D) to 63% (3D) of the unknowns are Dirichlet identity rows.
      - None of the existing options helps: diagonal scaling, BiCGSTAB (frequent failures), NS/BlockSchur (very slow), Eigen ILUT and SparseLU (refactorized every solve).
      - Block ILU(0) as a right preconditioner, with break-even reuse (refresh when extra iterations reach the setup cost in iterations): 2D linear time 2.3–3.1× faster (iterations per solve about 5× fewer, for example 115 → 20), 3D 1.8×.
      - Newton, outer and inner counts are identical on all 7 FSILS 2D cases. Fields differ by ≤ 1.3e-8 of scale, and metrics by ≤ 1.1e-9 absolute.
      - SIMPLE: 1.6–2.2×.
      - An in-cycle unscaled-residual stopping estimate changes Newton counts, because the Newton and linear absolute tolerances are both 1e-10, so it stays opt-in.
      - `petsc/3.18.5` (module) looks usable through `-DFE_ENABLE_PETSC=ON`; `trilinos/12.12.1` is not.
      - **Rank check (2026-10-05; jobs `46633103`, `46634669`; `/scratch/users/zsexton/free-surface-benchmarks/ilu-rank-check/`):** keep block ILU(0) opt-in.
        - With ILU, 4 and 8 ranks differ from each other by up to about 8e-10 of the pressure scale and 5e-9 of the velocity scale, which is linear-solver tolerance. With the default, 4 and 8 ranks agree to about 1e-14.
        - ILU never changed Newton or outer counts across rank counts. In serial it changed Newton counts on the capillary wave (3–4 of 150 steps).
        - The per-step speed-up is only 1.03–1.18× (linear solve 2.0–3.5×), and it shrinks with ranks: iterations per solve grow 7–72% at 4–8 ranks.
        - Given the user's preference for rank-independent results, the default stays unchanged.
    - Started 2026-10-01 (base `904c65a5`, same bitwise gate):

      | Branch | Work |
      |---|---|
      | `dev/perf-pdeext-factorization` | keep the PDE extension's dry-region factorization and monolithic rows while the known set, walls and mesh are unchanged. **Done (`e4a08ec2`, `22c9485d`); merge held, see below.** Bitwise identical with a 99.4–99.8% hit rate; the extension's own cost falls about 89%. But the extension is only 1.6–1.9% of runtime, so the end-to-end gain is about 1–2%. The earlier "15–18% per step" figure compared whole steps with and without PDE transport, which includes the monolithic coupling's extra Newton work, not the extension solve itself. |
      | `dev/perf-functional-diagnostics` | **Merged 2026-10-05 (`84207885`, `d23e41e0`, `505e0cab`); bitwise identical; FE 34/34, Physics 7/7, Application 4/4.** Functional-record cost per step: 459 → 79 ms (3D tank 1/h = 16), 23.9 → 9.7 ms (2D drop R/h = 16); 60% of it was per-point allocation in the velocity evaluator, plus history regrowth every step. **Consistency checks** comparing sums of the same terms now use a derived rounding bound (γ_{n_a−1} + γ_{n_b−1})·Σ\|x\| from the term counts (`FE/Systems/FreeSurfaceFunctionalRounding.h`); checks without counts keep 512 ulp. **3D sphere R/h = 8 now runs:** step 0's mismatch is 1.89e-12, 4× the old bound and 0.5% of the derived one; 2 steps accepted at about 22 min each, vertex crossings handled. |
      | `dev/perf-log-output` | **Merged 2026-10-05, bitwise identical.** (1) Diagnostic lines are built only when `FE_LOG_LEVEL` prints them; the default output is unchanged, and at WARNING a step writes 16–26 kB instead of 94–115 kB. (2) `Write_velocity_extension_maps` (default false) makes the 1–5 MB per step wet-extension map files opt-in. (3) Hashed KAG duplicate-sample search, which was 50% of 3D projection time and is now about 0.1 s; a one-step sphere uses 28% less CPU time. A quieter default verbosity is proposed on `dev/perf-log-output-quiet-proposal` (`e2efc6cc`), pending user approval. Next 3D hotspot: `collectLevelSetCurvatureCutVolumeSupplementalSamples`, about 80% of projection time. |

    - Started 2026-10-05, after the merges: `dev/perf-hotspots-postmerge` and `dev/perf-dry-cell-records`.
      - `dev/perf-hotspots-postmerge` is the post-merge profiling pass. It takes in the perf C follow-ups, the remaining 3D KAG sample collection, `twoSidedParentCellBindings`, the duplicated boundary-partition validation and the formatting costs.
      - `dev/perf-dry-cell-records` stores classification-only records for fully dry cells, plus other lossless compaction, so that the 3D R/h = 16 case fits in memory.
    - Queued:
      - multithreaded assembly in `StandardAssembler`, after `dev/perf-hotspots-postmerge` merges (both edit the assembler broadly);
      - constraint-build cost (about 3 s per 3D tank step at 1/h = 16): started 2026-10-01 after the MPI merge, branch `dev/perf-constraint-build`.
    - **Build/JIT study: merged 2026-10-05 (`88a02419`, `f81bf270`, `0fea3646`). Everything is opt-in, and default builds and JIT cache keys are unchanged.**
      - **LTO+PGO** (`SV_ENABLE_LTO=ON`, `SV_PGO=GENERATE|USE`): bitwise identical; 8.5–11% faster on the 2D reference set (assembly −18%, cut volumes −19%), 3–4% on held-out cases, 1.6% on a sphere step (74% of it is geometry work that barely changes).
      - **Gains nothing:** LTO alone.
      - **Slower, and not bitwise:** `-march=x86-64-v3`, which also loses up to 4e-9 of field scale.
      - **JIT settings:** none worth changing. Opt-in overrides are `SVMP_JIT_CPU`, `SVMP_JIT_FP_CONTRACT` and `SVMP_JIT_OPT_LEVEL`.
      - **JIT cache:** keyed by CPU name and features, so there is no SKX/MLN mix-up. With `SVMP_JIT_CPU=x86-64-v3` plus a common `SVMP_CACHE_PROFILE`, one cache serves both node types and stays bitwise identical.
      - Documentation: `Code/Source/solver/FE/Docs/BuildOptimization.md`.
      - **Decided 2026-10-05 (D16–D18):** LTO+PGO once the speed-up branches settle; a shared JIT cache for benchmark runs; no round-off-changing JIT options.
    - Queued after the current merges: a fresh 2D/3D profiling pass of the post-merge step, attacking the next hotspots (results-neutral).
    - **Integrated check of the 2026-10-05 merges** (volume conservation, functional diagnostics, perf B, perf D, perf 8; tip `a4fb2de2`, jobs `46647477`/`46647480`/`46647482`): serial outputs bitwise identical on all 9 reference cases; FE 34/34, Physics 7/7, Application 4/4.
    - **Latent uninitialized-memory bug found (2026-10-01).** `activeCutContextMatchesRefreshCache`, the cut-context reuse decision, branches on a value from an uninitialized stack allocation in `buildLevelSetGeometrySnapshot`. `validateLevelSetGeometrySnapshotCurrentForMarker` reads uninitialized heap memory from `makeCutCellGeometryMapping`. Memcheck reports about 45k uninitialized reads on the tip.
      - It depends on code generation: with the PDE-cache branch, `MinimizedCircleSphereAndSessileCapsMeetProductionCertificates` fails when the Workflows suite runs in one process, apparently through stale cut-context reuse (residual 0.108 instead of 4.5e-17).
      - Fix in progress on `dev/fix-uninitialized-snapshot`, including a production-impact assessment.
      - The PDE-cache merge waits for the fix.
    - **Job efficiency (2026-10-01).** `seff` showed four causes of low CPU efficiency:
      - every serial benchmark job ran at exactly 50%, because `--mem=8G` exceeds amarsden's `MaxMemPerCPU=8000` MB and Slurm added a second, idle CPU;
      - build-and-test jobs at 11–12%, because CTest runs one entry at a time on 16 cores;
      - packed jobs at 18–30%, because their lanes are unbalanced;
      - agent build-then-run jobs at 21–44%, from the same two effects.

      Fixes: memory requests now stay at or below 8000 MB per CPU, and long runs use 4 ranks. Started `dev/test-suite-parallel`: finer CTest registration and `ctest -j` with MPI-aware `PROCESSORS`, plus separate build and test jobs.
    - Need user approval, because results change within solver tolerance: fewer outer passes (a better geometry predictor, or Jacobian reuse across passes). The lagged-increment term was approved as D13.
  - **Open questions (for the user):**
    1. 3D gating: R/h = 32 is not affordable, so gate at R/h = 16 with the order over 8/16, or report 3D without gating.
    2. For R/h = 16 memory: implement item 8, or allow a job larger than 16 GB.
    3. Keep the 3R box or move to 2.75R (23% fewer cells).
    4. Make the wet-extension map output opt-in; it is about 37 MB per step at R/h = 8.
- Optional accuracy improvement if spurious currents dominate: the Gross–Reusken improved Laplace–Beltrami (the projection uses a recovered, smoother normal).

### M3 — Dynamic capillarity

- [x] **Capillary-wave benchmark written (2026-09-30):** `tests/cases/fluid/free_surface_benchmarks/capillary_wave_2d/`.
  - Setup: half-wavelength domain with mirror side walls, a0 = 0.01λ, La = 3000 (ε = νk²/ω0 = 0.046).
  - Reference: Prosperetti's viscous initial-value solution (`prosperetti_reference.py`), checked against a Laplace-transform derivation to 1e-10 and against the inviscid and weak-damping limits. At this La, ω0 and 2νk² are off by 1.4% and 18%, so the comparison always uses the full viscous solution.
  - Metrics: amplitude from the exact cos(kx) coefficient of the P1 surface; frequency and damping from a damped-cosine fit; area as the maximum over the run (D11).
  - Protocol (D9, D10): `--transport` coupled / wet_extension / PDE extension, where the PDE extension becomes the default once it exists. One shared Δt at the λ/h = 64 capillary limit (2,900 steps) for the spatial study, plus a separate Δt/2, Δt/4 study at λ/h = 32.
  - Smoke run `46075460` (λ/h = 16, 0.1 period): amplitude within 7.5e-4 of the reference, area drift 4.9e-7 and growing.
- [x] **Capillary wave runs** (Prosperetti) at λ/h = 16, 32, 64 and three time steps. **Passed 2026-10-06 under the D19 protocol and D20** (`surface_stress`, PDE transport, reconciliation; job `46704019`; see D20 in §4). The earlier results below predate D13/D19. The PDE extension (D9) has merged, and `capillary_wave_2d/generate_case.py` now defaults to it (`3a9e3ba5`). Note: the wet extension writes about 1 MB of JSON map per step; make that output opt-in before long runs. Proposal: frequency error ≤ 2% and damping error ≤ 5% at λ/h = 32 (the 07-17 n = 16 run already had 1.2% frequency error).
  - **Submitted 2026-09-30 on binary `35a81fd3`:** `surface_stress` with `pde_extension` transport at λ/h = 16, 32 and 64 (shared Δt), plus Δt/2 and Δt/4 at λ/h = 32 (D10).
    - Jobs `46130411`, `46130412`, `46130432`, `46130438`, `46130568`.
    - Output in `/scratch/users/zsexton/free-surface-benchmarks/capillary_wave_2d/35a81fd3/pde_extension/surface_stress/`.
    - The KAG forms follow once M2 has compared the capillary routes.
  - **Result: all three gates fail** (verified with `verify.py`):

    | λ/h | frequency error | damping error | max dA/A |
    |---:|---:|---:|---:|
    | 16 | 0.80% | 26% | 1.1e-5 |
    | 32 | 0.66% | 7.8% | 1.3e-4 |
    | 64 | 0.23% | 0.06% | 7.3e-5 |

    - The frequency limit is met, but its observed order is 0.91 < 1.
    - Damping exceeds 5% at λ/h = 32.
    - The area deviation exceeds 1e-4 at λ/h = 32.
    - The Δt study at λ/h = 32 is not clean: damping error 7.8% / 9.3% / 12.1% at Δt, Δt/2, Δt/4, which grows as Δt shrinks.
    - The fitted capillary wave (M5) has 7–25× smaller frequency errors and 2–200× smaller area deviations.
    - Part of the frequency plateau at a0 = 0.01λ is a finite-amplitude effect that the linear reference does not contain. The fitted runs at a0 = 0.0025λ converge, with the amplitude dependence matching −0.10 to −0.16 (a0k)².
- [x] **Oscillating 2D drop**: Lamb frequency and viscous damping. **Passed 2026-10-07** (`tests/cases/fluid/free_surface_benchmarks/oscillating_drop_2d/`, approved 2026-10-07; no contact line).
  - Setup: mode n = 2 released from rest, r = R0(1 + ε cos 2θ) with ε = 0.01 (area-preserving), zero gravity, p_ext = 0, La = ργD/μ² = 800 (μ = 0.05, β/ω = 0.073, 4 periods damp the mode to 0.16), static-drop box mesh, R/h = 8, 16, 32.
  - Reference (`drop_reference.py`): exact linear viscous initial-value solution of the 2D drop (closed-form Laplace transform with the I_n Bessel ratio; residue sum over the complex pair and the real viscous modes). Checked against ω0² = n(n²−1)γ/(ρR³), the weak-viscosity expansion β = 2n(n−1)ν/R² (1 − (n−1)√(ε_ν/2)), ω = ω0(1 − √2 n(n−1)² ε_ν^1.5), the Stokes limit nγ/(2μR), Lamb's planar relation for large n, and an independent Chebyshev collocation of the stream-function equations (1e-9). At La = 800, ω0 and 2n(n−1)ν/R² are off by 1% and 13%. Finite-amplitude shift from the nonlinear inviscid drop (`finite_amplitude.py`): −0.770 ε², i.e. −7.7e-5.
  - Protocol, pre-registered in `tolerances.json` (`7e0e6867`) before the first run: `SurfaceStress`, PDE transport, reconciliation, lagged normal-increment term, 100 steps per inviscid period shared by all levels (50 would leave the time error, −0.13% on the capillary wave, above the expected R/h = 32 spatial error), Δt/2 at R/h = 32; frequency ≤ 2% and damping ≤ 5% at R/h = 32 with order ≥ 1 over 8/16/32, area ≤ 1e-4, Δt criterion 0.2% / 1%.
  - **Result** (job `46903541`, binary `4cbf2643-ltopgo`, 4 ranks at R/h ≥ 16; `verify.py` PASS on every criterion): frequency +2.70e-3 / +7.08e-4 / −1.37e-4 (order 2.15; about 1.7 after removing the time error estimated from Δt/2), damping +2.53e-2 / +4.29e-3 / +9.09e-4 (order 2.40), area ≤ 3.2e-6; Δt/2 at R/h = 32: 1.47e-4 and 1.75e-3; Δt criterion 2.8e-4 / 8.4e-4. 1 h 28 min for all six runs (R/h = 32: 62 min at Δt, 87 min at Δt/2). The 4-rank R/h = 32 runs log `off_rank_constraint_fill_outside_halo` (2–20 rejected columns, "increase <Ghost_layers>") at two times; a serial run of the same deck (job `46914683`, to step 72) matches to round-off before the first window and differs by 6.5e-9 in velocity and 5e-11 a0 in amplitude after it (within the nonlinear tolerance, decaying), so the gated metrics are unaffected but the 4-rank runs are not bitwise equal to serial there.

### M4 — Wetting (unfitted)

- [x] **D4 implemented and merged 2026-09-30** (commits `36b6966d`, `6ff1377d`, `fecba23d`, `846c745c`).
  - `PrescribedAngle` contact cells now use the angle-preserving wall maintenance: the kind `PreserveAcceptedAngle`, formerly `AcceptedDynamicAngle`.
  - The target-angle reset (`RepairToPrescribedAngle`) is fenced off: `requireAnglePreservingWallMaintenance` throws on every rank if it reaches production maintenance. The implementation stays for verification until M4.
  - Branch tests: `test_fe_levelset` 366 passed + 1 declared skip; MPI 19/19; Physics 7/7 (492 tests); `test_application` 377/377; `test_application_mpi` 32 tests.
  - Follow-up merged 2026-09-30 (`6ab328c8`): unfitted `PrescribedAngle` now requires Navier slip and the strong, normal-only, planar wall condition, as `DynamicRenE` already did. Without slip the setup fails with an explicit message. The rule covers axis-aligned planar walls only, and the orientation test covers ±z only (8 cases).
  - The historical runners `run_test05_velocity_growth_smoke.py` and `static_capillary_3d.py` now use slip, with slip length R/8 in the latter, so those decks differ from their earlier runs.
- [x] **Vertex crossings block moving-interface runs (found and fixed 2026-09-30).** In sessile smoke runs (R/h = 16), every configuration stops at or just after the first mesh-vertex crossing:
  - generalized-α: a cut-topology rejection, and bisection closes in on the crossing without passing it;
  - backward Euler with FSILS: `FsilsVector::dot: layout mismatch`;
  - backward Euler with Eigen and `SVMP_GENERATED_STATE_MAX_DISCONTINUITY_RESTARTS=4`: one crossing is accepted, then "Backward-Euler kinetic work does not bind ..." aborts the run.

  Before the crossing the physics looked right: 60° spreads (88.8° → 73.7°, base 0.627 → 0.656) and 120° recedes (91° → 103°).

  Fix merged 2026-09-30 (`cce6a0fd`..`6dd474d0`):
  - **Causes:**
    - Generalized-α rejected any topology change seen at the start of an attempt, and its final check required the endpoint topology to equal the stage topology, so bisection could never pass the crossing.
    - Some steps cycle A→B→A across a switching surface, which no step size removes.
    - `FsilsVector::dot` compared layout pointers, but small-cut aggregation rebuilds the layout object.
    - After a topology change the new constraints re-project the previous velocity, so the backward-Euler kinetic-work pairing threw.
  - **Changes:**
    - The initial canonicalization adopts the new epoch (not counted against the budget).
    - The generalized-α endpoint may start a new topology.
    - A revisited topology ends the step on that frozen epoch once the inner solve converges (`frozen_epoch_after_cycle=1`, `cut_topology_cycle action=accept_on_frozen_epoch`).
    - FSILS layouts are compared field by field.
    - An unpaired backward-Euler record is logged (`backward_euler_kinetic_work_binding status=unavailable`) and marks the energy history non-contiguous.
    - New key `GeneralSimulationParameters/Max_cut_topology_restarts_per_step`: the default is the outer iteration limit, and 0 restores stop-and-reject. The old environment variable applies only when the key is absent.
  - **Branch tests:** FE 32/32 (job `46089334`), Physics 7/7 and Application 4/4 (jobs `46089334`, `46099710`), pytest 72.
  - **Validation (job `46084684`, serial, R/h = 16, 300 steps to t = 1.31, 11% of T = 12.25):** all six configurations (60° and 120°; generalized-α + FSILS, backward Euler + FSILS, backward Euler + Eigen) reached 300 accepted steps with none rejected.
    - Topology changes per run: 48–138; cycles: 8–23 (3–8% of steps).
    - Backward Euler matches generalized-α within 0.3° and 0.1% in base; FSILS and Eigen give identical results.
    - A static drop without crossings is bit-identical to the pre-change build.
    - Cost: 0.77 s/step (60°) and 2.0 s/step (120°), so the full protocol takes about 0.6–1.6 h at R/h = 16, 6–13 h at 32 and 2.3–6 days at 64.
  - **Open questions (for the user):**
    1. Cycle acceptance: the inner solve meets the Newton tolerance, but there is no fresh zero-update check on a further topology.
    2. Whether to re-anchor the backward-Euler energy history after a topology change, since it is diagnostic only.
    3. Whether to remove `SVMP_GENERATED_STATE_MAX_DISCONTINUITY_RESTARTS`.
  - **Area drift (not addressed here):** the liquid area grows by 0.7–1.0% over 300 steps with coupled transport, about 100× the 1e-4 limit. With `--transport pde_extension` (harmonic, monolithic) the maximum drift falls to 2.45e-3 at 60° and 1.6e-3 at 120°, with similar angles, but that is still over the limit. The sessile protocol default is still coupled.
  - **Area drift fixed by kinematic reconciliation (merged 2026-10-05, `39804989`..`8cda8493`; opt-in `Enable_kinematic_reconciliation`, default off).**
    - **Attribution** (60°, 100 steps): 99.8% of the drift comes from transport. The Galerkin + SUPG residual satisfies the kinematic condition only in L2, and at a moving contact line the contact point runs ahead by O(h·Δt) per step, which does not converge away. Wall maintenance contributes 0 (it never ran), topology epochs 2.8e-6, measurement 0.
    - **Fix:** after each accepted step, a per-node correction on cut-cell vertices only makes the step's area change equal its trapezoidal kinematic interface flux. Guards: sign class kept, halfway limit, cut topology preserved.
    - No tunable parameter, no global shift, no volume target. Rank-independent reductions (2-rank tests pass).
    - **Full sessile runs** (R/h = 16, T = 12.25): maximum drift 6.1e-6 at 60° (was 2.6e-2) and 6.8e-5 at 120° (was 3.7e-3), so both pass D11. Angles and base radius are unchanged within 0.3%.
    - **Other cases:** static drop 1.0e-9, sloshing 4.6e-9, capillary wave 1.1e-11. With the option off, outputs are bit-identical. Cost +18–45% per step.
    - **Why not WP-6:** the conservative phase transport fails on this case, because contact-protected nodes block its local reconciliation.
    - **Decided 2026-10-05 (D14, D15):** enabled in the benchmark generators; solver default stays off; constants accepted for now; sessile transport is the PDE extension.
    - **Remaining issues:**
      - Residual drift comes from the generalized-α interface flux (about 4e-8·A per step at 120°).
      - Spurious near-zero wall vertices behind receding contact lines make `verify.py` reject the full runs (4 wall crossings), with or without the fix. **Resolved by the sign-definite patch bounds (D21, 2026-10-06).**
      - A pre-existing 2-rank `collective_consensus_rejection` with any post-accept maintenance option is handed to `dev/mpi-followup`.
- [x] **Configuration details for the D4 runs (all in place after `6ab328c8`):**
  - Young term;
  - Navier slip on the wetted wall;
  - strong no-penetration;
  - scale-only wall maintenance (`PreserveAcceptedAngle`), as on the dynamic-contact path;
  - no repair-to-target.
- [x] **2D sessile relaxation: PASS at 60° and 120° (2026-10-13)** with the D39 protocol (triggered redistancing). Angle errors at R/h = 64 are 0.003° for both angles; see the D35 item 1 results in §4. 90° was not part of the D29 resolution study. **Protocol since 2026-10-06:** PDE transport (D15), reconciliation (D14) and patch bounds (D21). R/h = 16 passes every single-level check at 60° and 120° (D21 validation). The resolution study at R/h = 16, 32, 64 (60° and 120°; 4 ranks at 32, 8 at 64) runs on one binary that includes the FSILS layout-stamp fix (stale assembly slots after a layout rebuild, found by the uninitialized-read work), because sessile runs rebuild layouts at every topology change. Estimated from the R/h = 16 serial times (29 and 74 min on Milan): about 8 and 21 h serial at R/h = 32 and 6 and 15 days serial at R/h = 64. Benchmark scripts merged 2026-09-30: `tests/cases/fluid/free_surface_benchmarks/sessile_drop_2d/` (angles by local circle fit, within 0.13° at R/h = 16 on exact caps; slip length R/8; La = 12). Unblocked by the vertex-crossing fix. Generalized-α + FSILS is the single default configuration; `--transport coupled|wet_extension|pde_extension` selects the transport (`pde_extension` refused until D9 lands). The first 300 steps (above) show 60° at 59.5/59.3° with base error 2.8% and apex error 4.8%, still slowing down, and 120° at 115.3/118.6°, still receding (base error 13%). `verify.py` requires the last output at the end time. Start from a *non-equilibrium* shape (for example a 90° cap for a 60° target) and relax to equilibrium at R/h = 16, 32, 64. Proposal: angle error ≤ 2° at R/h = 32 and decreasing; base radius and apex height within 2%.
- [x] **Capillary rise** against the prepared Gründing et al. envelope, using `free_surface_wp5_capillary_rise_reference.json` and the comparison runner: L10/L20/L40 PASS on the frozen history envelope (D44, 2026-10-21), which is the acceptance. The features are reported with the intercode spread, not gated (D48 item 2):

  | curve | peak (mm) | t_peak (s) | trough (mm) | t_trough (s) | h(0.69 s) (mm) | overshoot (mm) | log decrement |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | primary median (interTrackFoam, BoSSS, FS3D) | 23.133 | 0.208 | 18.280 | 0.466 | 19.379 | 3.754 | 1.229 |
  | primary range | 22.960–23.179 | 0.208 | 18.251–18.377 | 0.464–0.468 | 19.373–19.400 | 3.587–3.779 | 1.191–1.281 |
  | interFoam (sensitivity only) | 23.644 | 0.218 | 18.203 | 0.495 | 19.431 | 4.213 | 1.233 |
  | L10 / L20 / L40 (arm64, D44) | 23.145 / 23.190 / 23.201 | 0.208 | 18.265 / 18.250 / 18.247 | 0.466 | 19.412 / 19.428 / 19.432 | 3.733 / 3.762 / 3.769 | 1.181 / 1.161 / 1.157 |

  - **Timing.** Peak and trough times equal the primary median at every level.
  - **Heights at L40 against the primary median.**
    - Peak +0.068 mm, height at 0.69 s +0.053 mm, overshoot +0.015 mm, trough −0.033 mm. All are well inside the envelope half-width (about 0.2 mm).
    - Against the primary range: the peak and the height at 0.69 s lie just above it (by 0.022 and 0.032 mm), the trough lies 0.004 mm below it, and the overshoot lies inside it.
  - **Damping.** The log decrement is ln(overshoot/undershoot), with undershoot = h(0.69 s) − trough.
    - At L40 it is 1.157: 6% below the primary median and 0.033 below the lowest primary code (BoSSS).
    - The levels converge toward that value (1.181 / 1.161 / 1.157).
  - **Not reported.** `corrected_equilibrium_height` is named in the contract's feature list but not defined there.
  - **Method.** The frozen comparison's 1 ms grid (0–0.69 s), using apex heights. Script `/scratch/users/zsexton/wp4-closure/tools/capillary_rise_features.py`; output `/scratch/users/zsexton/wp4-closure/verify/capillary_rise_features_d44.json`; inputs `campaign-e7080344/verify-2d-cr/`.
- [x] **Ren–E advancing and receding: PASS under D39 (strong law), on x86 and on arm64.**
  - arm64 confirmation: job 138, 2026-10-22, binary b74ea15c, 18 serial runs (R/h = 8/16/32 with ℓ_s/h = 2/4/8; dt0, dt0/2, dt0/4).
  - Geometric RMS error at dt0/4: 2.34 / 1.26 / 1.41% (advancing) and 1.16 / 1.04 / 2.83% (receding). Mean signed error: +0.74 / −0.23 / +0.67% and −1.02 / −0.63 / −1.03%.
  - Displacement change from dt0/2 to dt0/4 at R/h = 32: 0.29% and 0.06%. Max area drift 3.0e-5. Signs agree in every sample; every run completed. The fluid law error is ≤ 2e-15 (imposed).
  - These match the x86 protocol set (job `47330724`, binary `62df122c`, re-verified 2026-10-11) to the digits reported there; the final displacements agree to 4–5 digits. The advancing displacement does not converge monotonically (0.03313 / 0.03319 / 0.03109; reported only).
  - Outputs: `/scratch/users/zsexton/svmp-dev-outer/runs/138-plan_wp4c1/rene_*`.
- [x] **3D sessile at 90°** (quarter domain, R/h = 8/16 at Δt and Δt/2): PASS (D38, D43, 2026-10-21).
- [x] **3D sessile at 60° and 120° (D48 item 3): PASS (2026-10-23).** At 90° the Young line term −γ cos θe ∫ v·m (§6.1) is zero, so only these angles test it in 3D.
  - **Result** (`verify.py`, OVERALL PASS at both angles; JSON in `wp4-closure/verify/s3d_a60_D48.json` and `s3d_a120_D48.json`; binary `6f23eb08-ltopgo-mumps`, jobs 171-176):
    - 60°: mean angle 60.149° / 60.051° at R/h = 8 / 16; largest sector deviation 0.773° → 0.169° (≤ 2°, decreasing); base 4.6e-4 and apex 1.7e-3 at R/h = 16 (≤ 2%); max dV/V 7.0e-5 / 3.5e-5 (≤ 1e-4); Δt/2 at R/h = 16: angle change 0.020° (≤ 0.1°), base 7.1e-6, apex 1.4e-4 (≤ 1e-3).
    - 120°: mean angle 120.162° / 119.937°; largest sector deviation 0.567° → 0.085°; base 5.2e-4 and apex 5.2e-4 at R/h = 16; max dV/V 1.3e-5 / 1.0e-5; Δt/2 at R/h = 16: angle change 0.003°, base 3.7e-6, apex 9.6e-6.
    - Velocity growth is not gated (final capillary number below the D39 rest floor) at either angle.
  - Benchmark: `2e592e76` (on the main line since 2026-10-22).
    - The generator writes 60° and 120°, each started from 90°.
    - `tolerances.json` lists the angles with every criterion and limit unchanged; it was approved as written before the first run (D48).
    - `verify.py` takes the runs of one angle at a time.
  - Decks, 1,400 steps each (2,800 at Δt/2):
    - 60°: box 1.125 × 1 × 1.125; 3,888 / 31,104 tets at R/h = 8 / 16.
    - 120°: box 1.5 × 1.75 × 1.5; 12,096 / 96,768 tets.
    - Measurement error on sampled exact equilibrium caps, at R/h = 8 / 16: 0.25° / 0.064° (60°) and 0.39° / 0.044° (120°).
  - Runs: six per the protocol (R/h = 8 and 16 at Δt, R/h = 16 at Δt/2, per angle). 8 ranks × 1 thread, `mumps_serial`, on one 8-CPU lane one at a time, with `6f23eb08-ltopgo-mumps` after its D16 check. Estimate 17–31 h in sequence.
    - Jobs (arm64): build 169 (`6f23eb08-ltopgo-mumps`); D16 check 170 (bitwise against the plain `6f23eb08` binary on the nine reference cases); runs 171–176 in the order a60 R/h = 8, a120 R/h = 8, a60 R/h = 16, a60 R/h = 16 Δt/2, a120 R/h = 16, a120 R/h = 16 Δt/2. Every run needs a D16 pass and starts after the previous run ends.

### M5 — Fitted ALE reference path

Merged 2026-09-30 (`f157011b`..`35a81fd3`, branch `dev/fitted-ale-m5`). Branch tests: FE 32/32, Physics 7/7 and Application 4/4 (job `46104940`); 77 benchmark Python tests. Output is in `/scratch/users/zsexton/free-surface-benchmarks/fitted_ale/`.

- [x] **Shared FE assembly bug fixed (`f157011b`).** `StandardAssembler::prepareContextFace` left the face rule in `cached_quad_rule_`, so every non-primary field on a boundary, interior or interface mesh face was evaluated at the canonical face points rather than the face-to-cell mapped points. Constants were exact; anything varying in space was wrong. In the fitted path it caused an 11% slow wave, linear Newton convergence and instability. The fix changes every face integral that uses a non-primary field (fitted kinematics, FSI interface, DG and other boundary terms). The unfitted static drop, sloshing and capillary wave are bitwise identical before and after the fix, at the same cost (job `46121663`).
- [x] Sliding mesh walls: a mesh `Dir` with `Value 0` and `Effective_direction` constrains only the selected components (`DirichletBC::active_components`), with the same input as a free-slip fluid wall.
- [x] **2D fitted sloshing passes D10–D12** (`fitted_sloshing_2d`, job `46104905`).
  - Setup: the same tank, mode, amplitude, viscosity and exact viscous reference as `linear_sloshing_2d`, on a liquid-only mesh.
  - Formulation: `Kinematic_enforcement=MeshNitsche` (the mesh row carries γ_N/h (w−u)·n (ψ·n); γ_N = 10 is fixed from the P1 trace inverse inequality), the `Free` tangential policy, and a harmonic operator on the mesh velocity (`Harmonic_quantity=velocity`). A displacement operator needs a Δt-scaled penalty whose flux defect accumulates into spurious damping (4× the reference at T0/64).
  - Frequency error (time error removed by Richardson extrapolation from the Δt study): −1.17e-3 / −2.67e-4 / −6.6e-6 at L/h = 16/32/64, least-squares order 3.7. The Δt study has order 2.11.
  - Damping error 6.6% / 0.37% / 1.1%; max dA/A 5.8e-7. Every step takes 2 Newton iterations; 0.93 s/step at L/h = 64.
  - The unfitted L/h = 64 errors are +1.5% (coupled transport) and +0.074% (PDE extension).
- [x] **Fitted `SurfaceStress`** is admitted behind `Allow_fitted_surface_stress=true`. It requires an explicit form, coupled ALE or a static mesh, a literal γ and no fitted contact model.
  - Static drop (`fitted_static_drop_2d`, job `46109392`): the relaxed pressure equals γ/(R cos(π/N)) of the inscribed polygon to 7 digits. The error against γ/R is 2.15e-3 / 5.36e-4 / 1.34e-4 at R/h = 8/16/32 (second order). Spurious μ|u|/γ peaks at 3.9e-8 and decays to roundoff; area is conserved to 1e-10.
  - Fitted `CurvatureTraction` with pointwise curvature now warns that it is zero on affine faces; it is not used.
- [x] **Fitted formulation fixes.** Coupled-displacement ALE is now assembled in the current configuration (the reference override had removed the gravity restoring force), and the surface Jacobian is no longer counted twice in `integrand*currentMeasure()`. The fluid equation must precede `mesh_motion`.
- [x] **The 05-26 step-12 failure is explained.**
  - At the old tip, the fitted SPHERIC 10 decks failed at step 0: unpreconditioned Eigen GMRES in 3D, and a Newton stall with FSILS in 2D.
  - With a direct solver the 3D tank "at rest" accelerated at about g/2 at the surface; that spurious growth was the historical failure.
  - After the frame, measure and face-sampling fixes the deck stays at rest to 1e-12 m/s.
  - Its legacy `Nitsche` mode replaces the normal dynamic condition and needs a pressure gauge, so it is not a free-surface model.
- [x] **Open questions (for the user):**
  - Closed 2026-10-22: answered by D35 item 15 (current-frame assembly confirmed; `MeshNitsche` is the qualified default) and D47 item 9 (fitted `Penalty` and `Nitsche` kinematics retired).
  1. Confirm current-frame assembly for coupled ALE.
  2. Retire the legacy fitted `Penalty`/`Nitsche` kinematics for free surfaces, or keep them as legacy only, and make `MeshNitsche` the qualified default.
- [x] **Fitted 3D contact-line leak: root cause found and fixed (2026-09-30, merged `7698d5b7`).**
  - Cause: the legacy face files overlap. `generate_validation_meshes.py` classified faces by centroid with tolerance 0.35h, so `free_surface.vtp` also held all 88 top-row wall faces (12 overlapping file pairs).
  - A boundary face carries one label, which goes to the last face file listed (`MeshTranslator.cpp:595`, `:737`). The top-row wall faces therefore became free-surface faces with natural traction.
  - It is not a Dirichlet precedence problem: wall-normal velocity and displacement stay exactly 0 at every wall node, including shared edges, in a forced 3D run.
  - Fix: new decks with disjoint face sets. `MeshTranslator` and `generate_validation_meshes.py` now warn on overlapping face files; labels and outputs are unchanged.
- [x] **New `MeshNitsche` SPHERIC 10 decks** (`fitted_ale/..._meshnitsche`, 2D section 120×12 and 3D; written by `generate_spheric_test10_fitted_decks.py`; the legacy decks and their pinned tests are unchanged).
  - At rest over 1,000 steps: max|u| 7.9e-15 (3D) and 3.2e-14 m/s (2D), volume constant to roundoff.
  - 2D forced run (job `46155727`, full forcing table, no Coriolis because the solver supports it only in 3D): reached 1.514 s of 8.35 s.
    - Up to 1.40 s: volume change ≤ 4.6e-6, minimum angle ≥ 29.5°.
    - Sensor 1 first peak: 3.38 mbar at 0.925 s against 3.86 mbar measured at 0.953 s (RMS difference 0.18 mbar over 0–1.4 s).
    - It ends when the run-up at the left wall shears the wall cells (minimum angle 0.6° at 1.51 s) and Newton fails. The mesh-velocity operator has no restoring term, so this needs a mesh-quality policy.
  - Performance side fix (`d92af1cd`, Physics `NavierStokesRegister.cpp`): spacetime forcing tables now use a bucket grid and bisection, 16 → 2.0 s per step, bitwise identical.
- [ ] **Legacy unfitted SPHERIC decks with overlapping face sets.** The June Test 05 extrusion assigned the free-slip front/back label to some bottom faces. Tests 02 and 10 were also flagged for regeneration and have pinned tests.
  - Since `363f1264` overlapping face files fail closed. The legacy decks declare `Allow_overlapping_face_files` to retain their labeling. Test 05 used regenerated true-2D decks with disjoint wall faces for the [October and November campaigns](#811-spheric-test-05-wet-bed-dam-break).
- [ ] A mesh-quality policy for long or violent fitted runs: the mesh-velocity operator has no restoring term back to the reference mesh.
- [x] **Fitted capillary wave** (`fitted_capillary_wave_2d`, job `46129890`; same setup, reference and gates as `capillary_wave_2d`).

  | λ/h | frequency error | damping error | max dA/A |
  |---:|---:|---:|---:|
  | 16 | −4.1e-4 | +3.31% | 4.9e-6 |
  | 32 | −7.3e-4 | +0.51% | 1.4e-6 |
  | 64 | −4.3e-4 | −0.17% | 3.7e-7 |

  - Damping (order 2.14) and volume pass, and the frequency is within the 2% limit, but the frequency observed order is −0.04, so that gate fails.
  - The plateau is a finite-amplitude effect: at a0 = 0.0025λ the errors are +1.3e-4, −3.8e-5 and +2.6e-5.
  - Runs at 3.6–7.2× the capillary time-step limit are stable, because the geometry is solved inside Newton.
  - The October Δt study showed first-order behavior (error ≤ 1e-4).
  - **Fitted ALE time refinement, 2026-11-25.** The 32-cells-per-wavelength wave ran for four periods from a base step of 0.00055026521435 in the benchmark's nondimensional units. Each row below gives the observed temporal order from three successive steps on the same mesh. The fixed-scale control held only the time-step contribution in the Navier–Stokes VMS coefficient at its base-step value while refining the physical integration step.

  | Solver revision | ALE momentum | VMS time scale | Step divisors | Surface waveform | Liquid velocity | Fitted damping rate |
  |---|---|---|---|---:|---:|---:|
  | `7fd81048c` | Default and conservative | Integration step | 1, 2, 4 | 0.894 | 0.575 | 0.252 |
  | `7fd81048c` | Default and conservative | Integration step | 2, 4, 8 | 0.921 | 0.680 | 0.553 |
  | `7fd81048c` | Conservative | Fixed | 1, 2, 4 | 2.000 | 2.000 | 1.997 |
  | `7fd81048c` | Conservative | Fixed | 2, 4, 8 | 2.000 | 2.000 | 1.998 |
  | `98c01a500` | Default, revised triangle metric | Integration step | 1, 2, 4 | 0.911 | 0.617 | 0.281 |
  | `98c01a500` | Default, revised triangle metric | Fixed | 1, 2, 4 | 2.000 | 2.000 | 1.997 |

  - The production step changes both τ_M and τ_C. Holding the stabilization time scale fixed recovered second-order integration with either triangle metric. Pressure also gave order 2.000 when compared at matching generalized-α stage times. With the revised metric the base-step damping rate was 1.044% above the analytic reference. A full base-step replay across `98c01a500` and `07e419349` produced 100 byte-identical VTU files. [Study and signed increments](/home/groups/amarsden/zsexton/free-surface/fitted-ale-momentum-7fd81048/report.md) · [Wave and velocity convergence plot](/home/groups/amarsden/zsexton/free-surface/fitted-ale-momentum-7fd81048/wave-and-velocity.png).
  - The separate moving-mesh uniform-flow test gave a generalized-α fluid residual of 0.1744 with the default ALE form and 1.36 × 10⁻¹⁶ with conservative ALE. The wave also exposed an open output defect. The requested VTK `mesh_velocity` array retained its zero input values while the accepted stage and differentiated displacement gave boundary RMS mesh speeds of 0.023917 and 0.023932 at nearly the same time. The wave verifier uses the moving coordinates. [Uniform-flow test](/home/groups/amarsden/zsexton/free-surface/fitted-ale-momentum-7fd81048/evidence/free-stream.log) · [Mesh velocity cross-check](/home/groups/amarsden/zsexton/free-surface/fitted-ale-momentum-7fd81048/evidence/saved-fields.jsonl).
- [x] **Open questions (for the user):**
  - Closed 2026-10-22: answered by D35 item 13 (amplitude 0.0025λ; the fitted capillary wave passes under D36), item 16 (overlapping face files fail closed, `363f1264`) and item 17 (no 2D Coriolis term for now).
  1. Capillary-wave frequency-order gate: lower the protocol amplitude to 0.0025λ, or use an amplitude-corrected reference. This affects unfitted M3 too.
  2. Overlapping face files: keep them as a warning or fail closed?
  3. Extend the Coriolis term to 2D, or run the forced SPHERIC case in 3D.
- [ ] **2D contact point** (a codimension-2 point) with Young term and slip. Compare with the static meniscus. *(Deferred past WP-4 by D51 item 4.)*

### M6 — Violent and long-horizon one-phase flows (T1/T5)

- [ ] SPHERIC 10 to its 7.3 s peak; SPHERIC 02; D18/D38 to the full horizon.
- These pull in the open WP-6 items (conservative transport, no global shift) and WP-7 items (sliver cuts in line-search trial states, pressure-row support).

### M7 — Two-fluid (T4)

- [ ] Handle exact-node topology events (step-size reduction or an event restart). This is the current static-drop blocker.
- [ ] Static drop with both phases, reusing the M2 protocol.
- [ ] Hysing rising bubble, cases 1 and 2.

### M8 — Optional research track (not on the capability critical path)

- [ ] Exact discrete energy law for moving interfaces (WP-8 physical campaigns).
- ~~An energy-consistent KAG pulled back through the actual level-set transport operator.~~ Dropped by D48 item 1 (KAG is retired).
- [ ] Discrete static minimizer with nonsmooth optimization.
- [ ] φ-scale invariance to roundoff.
- [ ] Publication-grade frozen qualification records for completed capabilities.

---

### MR — Refactor: the formulation folder holds the governing equations (D42, D47, D49, D50)

**The five-file formulation target closed on 2026-10-24 with train 8 (`9f9a0522`).** `Physics/Formulations/NavierStokes` holds the module header and source, the boundary-condition factories, the post-processing header and the register.

**D47 configuration work.** P0 removed unused spellings and added `--resolve-only` (D47). P1 introduced `OptionSchema<T>` and effective-value provenance. P2 moved the Navier–Stokes parser onto the schema (D52) and P3 did the same for level-set inputs. P4 added versioned profiles after the folder milestone closed (D62–D63). The P6 retirements are recorded by phase below. D60 superseded the proposed alias transition and D62 specified profile/explicit-deck equivalence. The remaining P5 diagnostics-registry work is tracked under D60, D61 and D66.

The D47 plan defined six verification checks. G0 scanned decks, generators and tests for deleted spellings. G1 compared each leaf of the resolve-only configuration, allowing the differences declared for that change. G2 compared the 16 ordered kernel and constraint manifests with zero candidate JIT misses. G3 compared the 9+7 reference decks in serial and at 2 and 4 ranks. G4 checked FE, Physics and Application CTest outcomes. From P2, G5 added the exhaustive two-rank matrix and rank parity. The original per-step corpus, commands and baselines can be retrieved from §10.3.

**How each step is done (D49, D50).**

- Every re-posing is (a) an FE service with FE unit tests, then (b) a bitwise switch-over.
- **Gate for every (b) step:**
  - refset9 9/9 and refset-ext 7/7, serially and at 2 and 4 ranks;
  - S0 manifests 16/16 with 0 JIT misses;
  - log tokens;
  - energy and record logs byte-identical (in E3, energy values within the D49 tolerance);
  - effective configuration and the resolve-only corpus;
  - CTest with no new failures;
  - the exhaustive two-rank matrix;
  - tank at rest.
- **Target (D50):**
  - `IncompressibleNavierStokesVMSModule.{h,cpp}`;
  - `NavierStokesBCFactories.h`;
  - `NavierStokesPostProcessing.h`;
  - `NavierStokesRegister.cpp`.
- Every hand-back reports the NS-folder file and line delta.
- **Reference:** `agent-status/refactor/ns-folder-target-layout.md`.
- Line numbers below are at `3cb1e408`.

**Phase 0**

- [x] I7: integrate R2 S7 (verify 166) and R1 phase 2 (verify 167). On main by `5b5cc136`, pushed with D49 (`b831e954`).

**Phase 1** (after I7)

- [x] P6a and P6b phase 1 (params): retire the legacy, CurvatureTraction, Penalty/Nitsche and KAG routes of the Navier–Stokes module (D47, D48). Deletes `FreeSurfaceLegacyTerms.{h,cpp}` (84 → 82 on its own). *(On main with the train, `07b67ee4`, 2026-10-23.)*
- [x] M1 (R2): mesh-normal stage measurements and snapshot field evaluators to FE. M1a `cf6f971f` and M1b `657b6ca4` are on `dev/refactor-d49-m1` (82 files / 39,703 lines). *(On main with the train, `07b67ee4`, 2026-10-23.)*
- [x] M1-r (R2): remove the four forwards (`FittedALEStageRecords.h`, `FreeSurfaceFieldEvaluators.h`, `FittedALEOperatorStage.{h,cpp}`) after P6 phase 1 and S9 are on main. 80 → 76 files. *(On main with the train, `07b67ee4`, 2026-10-23.)*
- [x] M2 (R2): `LevelSetVolumeConstrainedMinimizer` in FE/LevelSet, with its certificates as data. Its energy evaluator is unchanged. *(On main with train 4, `015480fc`, 2026-10-24.)*
- [x] X1 (R1): manifest type labels. The pressure-anchor subclass goes; the manifests stay identical. Comes before B1. *(On main with the train, `07b67ee4`, 2026-10-23.)*
- [x] B1 (R1): the free-surface statement moves into `NavierStokesBCFactories.h`, header-only with no `.cpp`; the observer does logging only. *(On main with the train, `07b67ee4`, 2026-10-23.)*
  - Contact laws, the pressure anchor, the semi-implicit integrand, the tangential mesh rows and the contact pin move into the header.
  - `NavierStokesVMSFormulation.h` goes into the module header.
  - `FreeSurfaceCollectives.h` is deleted.
- [x] O1 (R1, params reviews): `FreeSurfaceOptions.h` and the two-fluid option types go into `IncompressibleNavierStokesVMSModule.h`. Type moves only. *(On main with the train, `07b67ee4`, 2026-10-23.)*
- [x] T1 (R1, R2 reviews): fold the two-fluid formulation into `IncompressibleNavierStokesVMSModule` as an option. *(On main with train 2, `1cbd8a2d`, 2026-10-23.)*
  - `IncompressibleTwoFluidModule.{h,cpp}` and `IncompressibleTwoFluidInterface.{h,cpp}` go; the interface forms move into `NavierStokesBCFactories.h`.
  - Comes before G3 and P2.
  - Gate:
    - `conservative_phase` and `two_fluid_hydrostatic`: manifests, logs and artifacts byte-identical, and np2 parity;
    - the two-fluid CTests;
    - a label audit (tags, install sequence, artifact schema 3, message texts).
- [x] E0 (R2): `collectiveExactSum`, with an FE MPI test identical at 1, 2 and 4 ranks. *(On main with the train, `07b67ee4`, 2026-10-23.)*

**Phase 2** (after S8 / integration 6b and S9/S10)

- [x] M3 (R2): run support and step context to FE. *(On main with the train, `07b67ee4`, 2026-10-23.)*
- [x] M4 (S9/S10 with R2): the level-set maintenance work ledger in FE/LevelSet/Maintenance. *(On main with the train, `07b67ee4`, 2026-10-23.)*
- [x] M5 (R2, S9/S10): operator-stage capture, contact-line observables, wall constraints. *(Done by S9/S10; on main with train 2, `1cbd8a2d`, 2026-10-23.)*
- [x] P6b phase 2 (params): the projection and the minimizer's KAG branch. *(On main with train 3, `9d133dad`, 2026-10-23; the source contracts it left stale are updated in `e0d82ad0`.)*
- [x] G4(a) (R1): `FormulationBuilder` functional, work-channel and diagnostic declarations. *(On main with train 4, `015480fc`, 2026-10-24, with G4(a2): the generated-boundary Nitsche route takes its bilinear form as a parameter, and no FE service names the viscosity.)*

**Phase 3**

- [x] G1 (R2): generic accepted-stage and functional records. *(Done by S8; on main with train 2, `1cbd8a2d`, 2026-10-23.)*
- [x] G2 (R2): the energy-balance ledger with named channels and declared identities. *(On main with train 2, `1cbd8a2d`, 2026-10-23. G2d, the energy participant to `FE/LevelSet`, followed with train 3, `9d133dad`.)*
- [x] G3 (R2): two-fluid stage records, with the measures as data. *(Done by R1 with T1; on main with train 2, `1cbd8a2d`, 2026-10-23.)*
- [x] G4(b) (R1): create `NavierStokesPostProcessing.h`. Residual work, diagnostic operators and energy declarations are stated there. *(On main with train 4, `015480fc`, 2026-10-24.)*
- [x] G5 (S8 leads since 2026-10-23; R1 keeps G4(a), G4(b) and L1): `ALEBinding` declarations, `LevelSetGeometry` markers and the contact-certificate hook, field binding, vertex-field initialization. *(Done by S8; on main with train 5, `4ba2aab4`, 2026-10-24. Follow-up G5c moves the remaining generic parts of the module (the side-restricted initial state, the vertex-field reader, the wet-side check and three level-set geometry helpers) into FE services; on main with train 6, `f778e6e5`.)*
- [x] L1 (R1): log formats as FE data. The observer is removed. *(On main with train 4, `015480fc`, 2026-10-24: `FE/Core/LogRecord.h`; the Navier–Stokes term logs are declared records, byte-identical. The other services' log lines follow after milestone MR.)*
- [x] E1 (R2, R1): the snapshot functional evaluator for forms (interpreted, exact reduction). *(On main with train 4, `015480fc`, 2026-10-24: `FE/Systems/FunctionalFormEvaluator`, identical at 1, 2 and 4 ranks; interior-facet functionals are rejected at declaration.)*
- [x] E2 (R2): calibration run at 1, 2 and 4 ranks. The final tolerance limits go to the user before E3. *(Done 2026-10-24: jobs 248 and, for the contact-line forms, 254; limits approved by the user, D56. Proposal: `agent-status/refactor/e2-limits-proposal.md`.)*
- [x] E3 (R2, R1): energies, powers, works and the logged measures as forms in `NavierStokesPostProcessing.h`; the D49 tolerance gate. Two audits: *(On main with train 7, `c327543e`, 2026-10-24. The contact-line wall power, line friction and Navier slip stay pointwise in E3; D56 item 3 switches all but line friction.)*
  - **energy-consumer audit:** no energy value feeds a solver decision except the minimizer, which stays on its evaluator;
  - **measure-read audit:** every solver-side read of a measure keeps its evaluator, by `git grep` at E3's base:
    - the minimizer volumes, `ApplicationDriver.cpp` 17302, 17336, 17698;
    - the wall-aware maintenance contact measure, 6896–6906;
    - kinematic reconciliation and maintenance, which use FE/LevelSet volumes.

**Phases 4–5**

- [x] P2 (params): the parser on `OptionSchema`, and the register thinned to peer size (≤ ~650 lines). Moved to `Physics/Core`: *(Batch A, the verbatim moves to `Physics/Options`, is on main with the train, `07b67ee4`; batch B, the parser on `OptionSchema`, is open.)* *(On main with train 4, `015480fc`, 2026-10-24: batches B and C; the register is 59 lines. The generic module keys and the standard boundary-condition keys follow with the profiles, P4.)*
  - the schema, capability rules and validation;
  - the name tables;
  - the readers;
  - the two-fluid translation;
  - the register API.

  The artifact uses `OptionSchema::describe()` with FE data.
- [x] P3 (params): the level-set equation keys on `OptionSchema`. `levelSetEquationSchema()` (`Application/Translators/LevelSetConfigurationParsing.{h,cpp}`, next to the translator, as D52 placed the Navier-Stokes schema) declares 67 keys over `LevelSetEquationKeys`: transport, maintenance, extension request, conservative phase and static capillary. It replaces `apply_level_set_params`, the second parse of `resolveLegacyLevelSetMaintenanceConfiguration` (which now consumes the installation's equation keys) and the parse lines of `levelSetAdvectionVelocityRequests`; the old reader, its observation records and the retired wet-extension message are deleted. Every accepted deck resolves to the same options; the transport artifact gains a `resolved` section. *(On `dev/d47-p3-level-set-schema`, 2026-10-30, four commits with gates p3-c1 to p3-c4; not yet integrated. P4 waits for the check-in with the user, D60 item 5.)*
- [x] P4 (params): versioned method profiles (decisions 17A and 18A of 2026-10-31, adjusted to D60). A Free_surface boundary names `Capillary@1`, `Wetting@1`, `Gravity_wave@1`, `Fitted_ALE@1` or `None` with `Free_surface_profile` (`Physics/Options/FreeSurfaceProfiles.{h,cpp}`); after reading the input, `EquationTranslator::applyFreeSurfaceProfiles` states each value the boundary or the level-set equation of its field leaves out, so every reader sees the written-out deck and a profile deck resolves exactly as the explicit one. Every explicit key overrides the profile; the advection velocity yields to a stated `Velocity_source`/`Constant_velocity`, the penalty to a stated `Enable_cut_cell_stabilization`, the fitted tangential policy to a stated prescribed velocity or penalty, and the strong law applies to `DynamicRenE` only. The effective configuration records each value as `profile` (with the profile's name), explicit, default or derived; no overlay warnings and no `Level_set_maintenance`/`Level_set_initial_condition` keys (the booleans state every deck at equal length). 18A: 24 level-set keys only C++ tests set are options of C++ alone (`Wet_extension_wall_faces`, the equation's `Level_set_isovalue`, 12 conservative-phase and 10 static-capillary minimizer controls), and the `Field_name` alias and `resolve_basis_type` are deleted; the schema has 43 keys. The 12 benchmark generators, `capillary_rise_2d.py` and the two open-vessel deck generators write profile decks, and the 10 open-vessel decks are converted by `tests/cases/fluid/free_surface_profile_decks.py`; the unfitted reference decks state 8–16 free-surface keys instead of 19–34 (profile-form copies in `perf-reference-arm64/cases-v2` and `cases-ext-v2`). The `Parameters.cpp` acceptance lists stay hand lists, checked against the schema spellings by a test (the legacy unit-test build compiles `Parameters.cpp` without `svphysics` and `svapplication`). *(On `dev/d47-p4-profiles`, 2026-10-31, eight commits with gate p4-final: CTest, manifests and the reference sets at 1, 2 and 4 ranks bitwise against p3-c4, for the explicit and the profile-form reference decks; not yet integrated.)*
- [x] S1 (R1): remove `NavierStokesSupport.h` once the last support file has left. *(On main with the train, `07b67ee4`, 2026-10-23.)*
- [x] E4 (R2): the minimizer reads the form energies, and the pointwise evaluators are deleted. E4 gate (D49 item 4), approved before the run. *(On main with train 8, `9f9a0522`, 2026-10-24. The gate was approved by the user (D56 item 4); the certificate deck was first tightened to a projected-gradient tolerance of 5e-4. E3 and E4 binaries give the same outcome and all 16 verdicts; the target volumes differ by about 2.5 ε V.)*
- [x] `Physics/Formulations/NavierStokes` at 5 files (D50). Progress note in §4 D50. *(Reached with train 5, `4ba2aab4`, 2026-10-24: `IncompressibleNavierStokesVMSModule.{h,cpp}`, `NavierStokesBCFactories.h`, `NavierStokesPostProcessing.h` and `NavierStokesRegister.cpp`, 5,979 lines.)*

## 6. Formulation reference (current code)

Paths are relative to `Code/Source/solver/`, at `fc56527`; the traction,
curvature, initializer and inactive-side entries of 6.1 and the capillarity
entry of 6.2 are at `04287cba` (2026-10-30).

### 6.1 Unfitted one-phase

**Active domain.**
- Liquid is `{φ < 0}`, or `{φ > 0}` if selected. Volume terms use `dCutVolume(marker, side)`; interface terms use `dI(marker)` on the generated `LinearCorner` polygon Γh.
- The generated normal comes from the same rule, oriented outward from the liquid.

**Spaces and stabilization.**
- Continuous P1/P1 with VMS/PSPG (incremental PSPG variant available).
- Small-cut aggregation (AgFEM-type affine constraints on u and p; guards: path ≤ 8, extrapolation ≤ 4, |coefficient| ≤ 16, row L1 ≤ 32). Rootless features are deleted.
- Pressure-gradient facet jump `γ_p · 0.01 · h³ / (μ + ρh²/Δt)` on cut-adjacent facets.
- The velocity ghost penalty was removed on 2026-06-12.
- The inactive side is pinned: u = 0 and p = 0 (`ConstraintPlan::inactiveSide`, `registerOn`). The optional PDE velocity extension is a separate solve for the level-set advection velocity, not a Navier-Stokes term.
- Sources: `free_surface_wp7_combined_p1_method.md`; `Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h`.

**Free-surface traction** (`NavierStokesBCFactories.h`, the free-surface block from about L1310). `SurfaceStress` is the only form (D48): `∫_Γh p_ext n_h·v + γ ∫_Γh (I − n_h⊗n_h) : ∇v`, with the wall line term `−γ cos θ_e ∫_CL v·m`. The KAG, generated-curvature and curvature-traction routes and the curvature projection (`LevelSetCurvatureProjection`, every recovery mode) were deleted (D48; their keys were removed by D60).

- Geometry is `RefreshedFrozenQuadrature`: the capillary terms contribute no geometry Jacobian, and coupling is through outer fixed-point refreshes.

**Pressure diagnostics** (`FE/TimeStepping/NewtonSolver.cpp`).
- LSQR distance of the capillary load to `range(G)`, and a constant-pressure KKT fit.
- They are diagnostic, an optional acceptance gate, or a one-shot pressure initial guess. Force projection is never applied.

**Static initializer** (`ApplicationDriver.cpp::initializeDiscreteStaticCapillaryEquilibrium`, which drives `FE/LevelSet/LevelSetVolumeConstrainedMinimizer.*`; `LevelSetStaticCapillaryEquilibrium` no longer exists).
- An SQP/L-BFGS method with an l1 merit function, working over nodal φ at fixed volume.
- It allows bounded topology-epoch transitions and ends with a KKT certificate.

**Contact lines.**
- `PrescribedAngle`: geometric wall repair at accepted endpoints (`FE/LevelSet/LevelSetReinitialization.*`), plus the route-dependent Young term, with optional slip.
- `DynamicRenE`: line friction `ξ u·m` plus the route-appropriate Young term, sharp Navier slip on the wetted wall, and a strong normal-only wall constraint.
- The literal level-set angle penalty was retired, and code asserts it is absent.

**Level set.**
- Transport: Galerkin + SUPG, optional discontinuity capturing, a bound gate with reject/retry.
- Reinitialization: projection-only and wall-aware. There is no Hamilton–Jacobi or fast-marching method.
- Optional conservative P1 indicator with FCT and reconciliation (backward Euler).
- Geometry is coupled by an outer fixed point that accepts a step only when a fresh pass needs zero Newton updates.

**Time and solvers.**
- Generalized-α (first order) or backward Euler.
- Newton with Armijo line search.
- Eigen direct (serial), or FSILS GMRES / NS block-Schur.

### 6.2 Fitted ALE

- The unknowns are the fluid velocity plus a coupled mesh displacement `d_m`.
- Normal kinematics `(ḋ_m − u)·n = 0` are enforced by penalty or Nitsche.
- Tangential mesh policy is `Free`, `SmoothingOnly` or `Prescribed`.
- Interior mesh motion is harmonic or pseudo-elastic.
- Capillarity: `SurfaceStress` on the current surface, the fitted default (the pointwise-curvature `CurvatureTraction` was deleted with the other curvature routes, D48).
- Rejected: `PrescribedAngle` and `DynamicRenE`.
- Source: `free_surface_wp9_fitted_ale_architecture.md`.

### 6.3 Two-fluid

- Separate P1 velocity and pressure per phase; a sharp pressure jump.
- A weighted symmetric Nitsche interface.
- Surface tension as the area variation with `avg_c(v)`.
- Phase-local stabilization and aggregation.
- Fixed BlockSchur field order.
- The staged core uses constant density and viscosity in each phase, a fixed mesh, and affine P1 triangles or tetrahedra with a single `LinearCorner` interface. Compressible gas, phase change and contact lines fall outside this contract. The [two-fluid method](free_surface_wp10_two_fluid_method.md) and [physical capability boundary](free_surface_wp10_physical_capability_boundary.md) define the supported configurations.

### 6.4 Formulation issues from the September review

- Two geometry definitions (the snapshot versus the recovery/minimizer strict cut). See §3.2.
- The unstabilized KAG trace mass limited the September recovery (§3.2). D48 retired that route.
- Two owners of the prescribed angle; P1 repair targets are not representable (§3.5). Resolved by D4 in favour of the Young term; the implementation is in M4.
- The explicit-in-geometry capillary limit (§3.6) led to the D13 lagged normal-increment term and D19 time-step protocol.
- Weak walls cannot hold a static line force; contact walls need strong normal constraints.
- Two liquid-volume measures coexist: the lumped nodal `M_q` from conservative transport and the sharp cut `V_h`. Reconciliation must preserve the target volume.
- Rootless-feature deletion silently removes liquid. It is recorded as an event, but it is not conservative.
- About 110 environment-variable hooks in `NewtonSolver.cpp`, and more in the NS module and driver (the local-commit audit counted 174 `SVMP_*` variables). Several change residuals.

---

## 7. Legacy tracking IDs and their disposition

The 2026-07-20 audit defines FSR findings, AD decisions, WP work packages and Q gates. They stay as reference IDs. **Progress is tracked by the M-milestones in §5.**

| ID | Topic | Legacy status | New home |
|---|---|---|---|
| WP-0 / FSR-10, 11, 12 | Configuration containment | Closed (FSR-10/11 fitted parts ambiguous) | M5 (fitted) |
| WP-1 / FSR-01, 02, 18 | Extension, dry feedback | Closed; long-horizon D38 not shown | M6 |
| WP-2 / FSR-13, 14, 15, 17 | Authoritative geometry | Closed; "one geometry" later violated by recovery and minimizer | M2 (single geometry definition) |
| WP-3 / FSR-16 | Sharp exterior BCs | Closed within P1 `LinearCorner` | — |
| WP-4 / FSR-03 | Balanced capillary force | Open | **M2** (route selection and static drop), M3 |
| WP-4, WP-5 / FSR-04 | Prescribed angle | Open | **M4** (under D4) |
| WP-5 / FSR-05 | Dynamic wetting, capillary rise | Open (pilot only) | M4 |
| WP-6 / FSR-06 | Conservative transport | Open (18-point release matrix frozen, including component/flux histories and momentum consistency) | M1, M6 |
| WP-7 / FSR-07 | Cut stability, inf-sup | Open (finite certificates only, five prospective WP-7 v5 rows and production-preconditioner evidence outstanding) | M1, M6 |
| WP-8 / FSR-09 | Discrete energy law | Open (fixed-topology backward-Euler prerequisites, physical work/energy campaigns and topology events outstanding) | M8 |
| WP-9 / FSR-10, 11 | Fitted ALE | September operator prerequisites only. Restart, geometric conservation and mesh-quality campaigns were open. | M5 |
| WP-10 / FSR-08 | Two-fluid, gas | Open (planar prerequisites) | M7 |
| AD-1 | Extension | De facto: bounded one-way map with convex fallback | — |
| AD-2 | Capillary force/pressure pair | De facto: unfiltered KAG (09-02). **Reopened** by D2. | M2 |
| AD-3 | Small-cut stability | De facto: aggregation + pressure facet jump | — |
| AD-4 | Conservative interface | Conservative P1 indicator + FCT + reconciliation | M1, M6 |
| AD-5 | Geometry/nonlinear coupling | Outer fixed point (no shape tangent) | M2 (time step), M8 |
| AD-6 | Physical capability staging | One-phase → two-fluid → gas | M7 |
| Q0–Q7 | Qualification gates | All open | Replaced by the per-milestone acceptance in §5. Q-gate text remains the reference for publication-grade studies (M8). |

---

## 8. Log of what has been tried

This section is compact and chronological. Detailed evidence is in the indexed documents (§10) and the checkpoints (§9).

**Dispositions:**
- **KEPT**: the change is in the code today.
- **DROPPED**: tried and removed.
- **OPEN**: unresolved.
- **SUPERSEDED**: replaced by a later approach.

### 8.1 Bring-up of the unfitted level set (2026-05-12 to 05-26)

- **05-12 to 05-16: foundations.**
  - Level-set services migrated from Physics to `FE/LevelSet` (phases 1–16). KEPT.
  - High-order implicit cut quadrature (`HighOrderImplicit`: Saye / HighOrderSubcell) added as opt-in. It is experimental; its production-completion plan has 104 open items.
- **05-17: linear 2D sloshing accepted.** Interface L2 8.9e-5, velocity relative error 1.85e-2, area error 1.3e-5.
- **05-18: "official" MMS record later invalidated.** A static source frozen at t = 0 had caused a −319 Pa offset.
- **05-22 to 05-26: qualification-log campaign.**
  - **High-order MMS.** A Saye fallback at depth 8 was fixed with midpoint hints. A pressure residual of 7.9e10 came from the pressure ghost penalty amplified by the metadata scale; fixed by policy.
  - **MMS pressure spaces.** Equal-order P1/P1 fails (relative RMS 0.15–0.51); Taylor–Hood P2/P1 passes (0.008–0.035).
  - **Square tank tilt.** Fails at step 167. The refined case fails at t = 0.173. The interface pressure error localizes at the contact-line endpoints (677 Pa vs 199 Pa). The verifier was weakened to "settling" and "core" profiles to pass: OPEN.
  - **Capillary sign (F1).** Fixed.
  - **D18/D38.** First profile at t = 0.156 passes (RMSE 0.022 / 0.018 m) at about 10 s per step.
  - The remediation outline (F1–F5, workstreams A–G) was written and its checklist ticked, but W2/W3 remained open. SUPERSEDED.
- **05-26: ordered sweep.** Cases 01, 02 and 04 pass. 03 (MMS stall), 05 (Test10 unfitted), 06 (Test10 **fitted ALE**, failing at step 12), 07 and 08 (D18/D38 FSILS residual) fail.

### 8.2 Open-vessel robustness (2026-06-02 to 06-12)

- **06-02 to 06-04: SPHERIC runs.**
  - **Test 05.** The 0.156 s profiles passed on the extruded D18/D38 decks with volume correction every step (tolerance `1e-10`), projection reinitialization off and nearest-interface-point wet extension. In D18/D38 order, RMSE was 0.0183929/0.0157573 m, maximum profile error was 0.0602431/0.0497431 m and maximum relative wet-volume drift was 4.61585e-8/3.77873e-8. Both runs had zero mask mismatches and zero out-of-range wet fractions. The later D18 false wetting is recorded below.
  - **Test 10.** With pressure stabilization enabled, runs stopped near 0.89–0.90 s. Line-search trial cut fractions reached about 1e-8 while accepted-state topology was clean. Sensor1 reached 667–1078 Pa against 341 Pa. PTC, damping, pruning and metadata caps failed to resolve this. A diagnostic with pressure stabilization disabled reached 1.0 s in 100 steps with 88.46 Pa pressure RMSE. That window covered 12% of the 8.35 s record and ended before the 7.3032 s peak.
  - **Test 02.** The wall `Effective_direction` and `nearest_interface_point` extension fixes were retained. The coarse front reached 0.43 of the reference speed. On the 0.10 m mesh with normal-only walls, H2/P1/P3 first crossed their thresholds at 0.405/0.430/0.455 s against 0.354/0.393/0.422 s in the experiment. Refinement improved arrival times, but impact-pressure spikes persisted. The case definition identifies the gauges and comparison tools.
- **06-05 to 06-07: pressure-jump root-cause campaign (about 40 diagnostics).**
  - Jumps sit on full-wet boundary rows and are residual-consistent.
  - The cause is **not** the ghost penalty, the gauge, the rebuild, trace support, Δt or shape tangents.
  - Tried and DROPPED: clamps; PSPG scale 0 and 10; wall and flux PSPG variants; about 15 graph-completion and Schur modes.
  - KEPT: the trace-only support fix and an optional pre-commit pressure-update guard.
  - OPEN: "direct PSPG pressure-gradient support topology". Never re-examined after 06-12.
- **06-10: fixes and first passing MMS matrix.**
  - A D18/D38 step-0 regression came from the transient ghost-penalty scaling; the 0.01 calibration was KEPT.
  - D18 false wetting after 0.22 s at lid corners: OPEN.
  - The MMS refinement matrix passes for the first time (constraint history, reinitialization DOF binding, metadata aggregation, dry down-weighting, band-preserving reinitialization, trial synchronization). Interface pressure converges at second order.
- **06-11 to 06-12: stabilization overhaul.**
  - The eigenvalue-calibrated ghost penalty failed (coefficients 1e5–5e9) and was DROPPED.
  - Small-cut aggregation for u and p became the default (KEPT), and the velocity ghost penalty was deleted.
  - Found and fixed: cut volumes never contributed to sparsity and Eigen silently dropped writes; the MPC state distribution; a stale slave-DOF span; island pins.
  - Aggregation converges (h-order 1.73 to nx24). nx32 aborts in Saye on corner-degenerate cuts: OPEN.
- The June studies ended with the physical horizons open. The original run-by-run notes, report names and diagnostic controls are available via `git show 5d75d4df46b7:Documentation/moving_free_surface_validation_cases.md`. Later deck and solver changes are recorded in D51, D58, D59 and D64.

### 8.3 Review and audit (2026-07-13 to 07-28)

- **07-13 to 07-17: level-set review (FS-01 to FS-16).**
  - Fixed: the contact residual on an unsolved operator; the codimension-2 frames; sign errors (`n·n_w = −cos θ`; capillary traction `−(p_ext + γκ)n`); acceptance of ambiguous intersections.
  - SurfaceStress became the default.
  - **SurfaceStress closed drop:** pressure error 3.15% / 0.32% / 0.0067% at n = 8/16/32; speed/γ 2.6e-5, 1.2e-5, 2.5e-5 (gate 1e-5). **Projected** curvature error worsens with refinement (0.30 → 0.35 → 1.53).
  - **Sessile (Q1 mesh):** all n = 32 rows pass per-mesh gates. The n = 16 90° and 120° angle errors are 6.09° and 6.49° (gate 5°). Refinement rates fail.
  - **Capillary wave n = 16:** frequency error 1.2%, profile error 1.5%, volume drift 9.26e-7 after the trace-support fix (a 402× reduction).
  - Force-balance probe: cosine −0.954, normalized imbalance 0.153 (became FSR-03).
- **07-20: master audit.**
  - Defines FSR-01 to FSR-18, AD-1 to AD-6, WP-0 to WP-10, Q0 to Q7, a closure rule (six artifacts per box) and a 12-rule acceptance protocol.
  - The local-commit architecture audit (ARC-01 to ARC-15) says "request architectural cleanup before merge". It was never dispositioned.
- **07-20 to 07-22: first closures.**
  - WP-0 PASS (24 tests); WP-1 PASS (53 tests + Enright and drop exits).
  - WP-2: v1 FAIL_METHOD → v2 PASS → v4 PASS (200 tests, 130 checks).
- **07-23 to 07-28:** WP-3 v2 low-level PASS; Nitsche coercivity v1 (108 cases); WP-9 and WP-10 boundary documents; Q0 harness.
- No commits between 07-29 and 08-17.

### 8.4 Prerequisites for the other work packages (2026-08-18 to 09-02)

- **08-18:**
  - Bulk import (809 files).
  - Nitsche v2: exact dyadic aggregate-trace certificate, max C = 1.39 against α = 12.
  - Discrete-energy method document: SurfaceStress + Young + multiplier pressure, with a constrained-minimization initializer.
- **08-24 to 08-26:**
  - Nitsche v3 accepted-state floor c* = 1/4.
  - WP-3 V3, V4 and V5 rejected for *harness* reasons (MPI discovery, `ldd` under RLIMIT_AS, inherited `SLURM_NPROCS`). V6 PASS closed WP-3 within P1 `LinearCorner`.
- **08-30:**
  - WP-5: non-endpoint maintenance publication; capillary-rise plumbing (33 tests); JIT cache-key bug fixed (KEPT).
  - Ren–E pilot: KAG has the correct sign (error 0.25–0.44); SurfaceStress advancing errors 128.66 and 17.38 (wrong sign).
  - WP-8 residual-work, rejected-attempt and complete-connector prerequisites.
  - WP-9 fitted-ALE prerequisite (32 tests).
- **08-31:** WP-6 prerequisite v2 (59 tests). The Enright 64³ point is INCONCLUSIVE_RESOLUTION.
- **09-01:**
  - WP-10 planar prerequisites all PASS: constant state; pressure jump (error 8.9e-16); viscous jump; hydrostatic with density ratio up to 1e4.
  - Two-fluid static drop rejected by an exact-node `CutTopologyChanged` event.
- **09-02:** WP-8 exact-node topology detection and rollback PASS (prerequisite).

### 8.5 WP-4 in detail (2026-08-25 to 09-21)

**Flat and hydrostatic balance (08-25 to 08-27). KEPT; effectively complete.**
- Physical flat equilibrium, serial: 12 cases (2 directions × 2 wall families × 2 signs × 3 offsets). KKT residual 2.2e-16.
- Two-rank MPI version; fixture ownership repairs.
- Gravity and fixed-gauge pressure certificate; direct-residual LSQR pressure correction; LSQR stationarity target tightened 1e-10 → 1e-12.
- Matrix expanded 24 → 60 (3D) → 384 (layouts, numberings, ownership) → **960** two-rank 2D/3D cases. Maximum residuals are about 5e-11 to 7.8e-16.
- Golub–Kahan local reorthogonalization kept residual refinement inside the LSQR budget.

**Curvature routes (08-28 to 08-30).**
- **`GeneratedCurvatureTraction` feasibility.**
  - Manufactured discrete contact geometry is exact to roundoff.
  - A sampled 90° cap at n = 8 gives angle error 12.6°, pressure error 8.3%, Ca 4.4e-3.
  - Status: experimental.
- **`GeneratedInterfacePatch` recovery.**
  - Circle curvature error about second order (2.38 → 0.025 over n = 8 to 64).
  - Sessile 90° pressure error 59.6% / 17.6% / 4.74% at n = 8/16/32; Ca 1.3e-3 to 4.4e-3. With 20 smoothing iterations Ca is 1.5e-4 to 3.0e-4, but nonmonotone.
  - Status: KEPT as an option.
- **KAG (variational kinematic area gradient)** with Young walls.
  - At 60° and 120°, mass-weighted RMS curvature errors are 0.064 / 0.038 / 0.017 and 0.037 / 0.019 / 0.0098 at res 32/64/128 (order about 0.8–1.1).
  - The distributed version matches serial bit for bit.
  - Status: KEPT.
- **08-29 to 08-30.**
  - KAG connected to momentum (`KinematicAreaGradientTraction`).
  - Static initializer uses exact functional derivatives.
  - V2 matrix frozen, then found defective and **never launched**: it requests zero FD components, its scaling lanes do not redistance, and its time refinement changes the horizon.
  - Preserved sphere at R/h = 2.1: pressure error 5.06%.

**Method freeze (09-02 to 09-03).**
- Contract review: keep **unfiltered** KAG plus the fixed-volume minimizer; no enrichment or projection. The identified gap was degree-2 planar polygon quadrature.
- Prescribed-angle review:
  - the penalty is retired and the Young term has one owner;
  - open items: scheduling tied to bulk redistancing, absolute tolerances breaking φ-scale invariance, a non-representable curved 3D strip, stage semantics, no fixed-point study.
- Plan written (`plan_wp4_balanced_force_completion_20260903.md`; removed, retrieve from commit `5b46da55`).
- Implemented: quadratic planar polygon quadrature, order admission, a production adjoint test (1e-12 on one tetrahedron), restoring-force and MPI-parity tests.
- V3 frozen: 2,136 cases.

**Qualification attempt and pilots (09-04).**
- The V3 exact job timed out after 4 h 15 min (a launch issue).
- The physical pilot failed:
  - a sampled circle hit the global 1e-8 gate (0.1397);
  - the radius declared as 0.2 reached the generator as 0.3 (bug fixed);
  - an unsupported FSILS direct request.
- Corrected sampled circles at R/h = 8/16/32:
  - from zero pressure, the pressure jump is 10.71 / 10.02 / 9.69 against the analytic 5;
  - with the analytic initial pressure it is 6.33 / 5.65 / 5.31 (6.2% at the finest level);
  - **measured after one step.**
- Discrete-minimum circle: 64 topology transitions exhausted; a cap-128 repeat failed at 104 transitions with `‖g_proj‖ = 0.0237`.
- A constant-pressure certificate false negative was found and fixed (`1fe82be`).
- Line-search trace instrumentation added.
- **Derivative mismatch** identified: the recovery uses a strict tie-broken cut, while the snapshot uses zero-band and pruned geometry (Triangle3 witness: action −0.7071 vs secant 0).

**Certification machinery (09-05 to 09-07).**
- Producer integer interval arithmetic, "dyadic bounds" and "compact integer brackets". This is analysis tooling that changes no geometry; a sphere test slowed from 0.067 s to 206 s, then to 18 s.
- Coefficient-classification policy.
- Prescribed-angle working-coefficient normalization (`d2b3326`).
- Derivative binding (`fc5e61b`; the overload is a stub).
- Captured-state C9 acceptance.
- **Minimizer job 42294456: FAIL** (see §2.2).

**Conditioning (09-14 to 09-21).**
- Goal document written.
- Quotient condition about 3.4e14.
- Rounding-search publication experiments failed on trial 39: best scaled residual 1.07e-10 to 1.22e-10 against 1e-10.
- User authorized a double-double curvature representation. `fc56527` stores paired prescribed coefficients; the native pair passes 19 private tests (not integrated).
- V3 edited on 09-14 (`AWAITING_SCIENTIFIC_CONTRACTS`).
- Work paused at the usage floor. OPEN, and recommended to stop (D8).

### 8.6 September architecture refactor (2026-09-04 to 09-05)

- R0 captured five Q1 wet-block operator cases in serial and on two ranks, eight fixture spans for functional/contact/phase/cache observations, and six one-rank lifecycle fixtures at `0d77e6cd`. Broader MPI, transient history, energy and performance comparisons were still open. The [baseline manifest](../tests/cases/fluid/free_surface_refactor_baseline.json) identifies the inputs, builds and comparison artifacts. The frozen qualification records are indexed in §10.5.
- R1: options moved to `FreeSurfaceOptions.h`, level-set configuration resolver, maintenance configuration split (−899 driver lines), cut-option conversion.
- R2: thin `FE/Forms/IntegrationDomain.h` selector.
- About 25 failed steps, all in tooling or build-environment, none numerical.
- The September inventory recorded one unmerged commit on local branch `free-surface-architecture-20260904` (`ae11dae`, "Extract legacy free-surface face input adapter").
- Job `42161975` completed on 2026-09-05. D7 paused the remaining September packages. D42 resumed the work with the October ownership and migration design, and the five-file formulation target closed under §5 MR on 2026-10-24. The original R0–R12 specification is archived in §10.3.

### 8.7 Recurring lessons

- **Converged is not correct.** Residual-consistent but unphysical pressure appeared, with a jump-to-residual ratio of about 1e6. Keep physical guards.
- **Sliver cuts cause failures.** They appear mostly in line-search *trial* states, not in accepted states.
- **Scalar tuning never fixed a structural problem.** Every real gain came from finding a bug: dropped writes, sparsity supplied by an unrelated term, aliased spans, dead knobs, and index-numbering mismatches.
- **Regime-dependent regressions.** MMS at O(1) `ρh²/(μΔt)` hid failures in the water regime.
- **The wall and contact line are the persistent weak spot:** endpoint pressure, near-wall bands, wall-row PSPG support, false wetting.
- **Harness failures can consume more time than numerical failures** (WP-3 V3–V5, WP-4 V2/V3).
- **Gates that exceed what the method can achieve create unbounded work**, because every failure looks like a new prerequisite (WP-4 since 09-04).

### 8.8 Navier–Stokes composition refactor (2026-10-28)

- **2026-10-28: Navier–Stokes composition refactor (`fd3d68fb` → `1dd814c4`).** Shared configuration/validation/field services, inlet construction, authoritative functional records, transparent form vocabulary, phase bundles and prepared weak-velocity input are KEPT. Combined Physics/FE production decreases by 133 lines; the five-file formulation layout remains.
  All six bounded adoptions preserve 40 same-rank reference outputs/configurations/artifacts and S0 ordered manifests with zero candidate misses; exact log-capture qualifications are recorded in the handoff. Final build, eight focused checks and all 31 preservation gates pass.
  FE 58/58, Physics 25/25, Application 11 passes plus the existing interpreter skip (unchanged supplemental check passes), and the explicit 960-case two-rank matrix pass (final 592,489 ms on both ranks). All 673 full Python statuses match without allowed changes (587 PASS, 85 ERROR, 1 FAIL).
  Evidence: `/scratch/users/zsexton/svmp-ns-composition-evidence`, with `/tmp/svmp-ns-evidence` retained as an alias; technical details: `Documentation/navier_stokes_composition_refactor.md`. These are preservation results, not new long WP-4 qualification.


### 8.9 Navier–Stokes formulation contracts (2026-10-28)

- **2026-10-28: reviewed support definitions removed (`89b4739f` → `0a5cf14c`).** All 26 definitions in the module's reviewed lines 99–948 are removed from the five-file formulation folder: two dead APIs deleted, four model policies explicitly relocated to existing Options files, and twenty replaced by direct declarations, prepared identities or complete generic operations. No helper collection was copied into BC/PostProcessing or renamed into FE. The folder decreases by 833 lines; after Options +421 and FE +344, combined production decreases by 68 lines (201 from historical `fd3d68fb`). No new production file is added in this stage.
- Both bounded Physics adoptions pass the full preservation gate. Final 40 corresponding-rank reference outputs/configurations and 12 exact log groups match; S0 preserves 16 ordered manifests with zero candidate misses; resolve preserves 30 statuses/26 artifacts and all 9 rank-supplement comparisons. FE 58/Physics 25 CTest entries pass; Application has 11 passes and its existing interpreter skip. Both ranks pass the explicit 960-case hydrostatic matrix (512,210 ms). All 673 Python statuses are unchanged: 587 PASS, 85 existing ERROR, 1 existing FAIL. Internal test skips and numbered entry/test pairs are unchanged; complete logs are retained.
- Required physical equations, work identities, normal/frame conventions, registration/constraint ordering, lazy validation, late fitted constant requirements and live geometry/certification remain. Compact multi-test-row interface lowering and point-cloud reader replacement remain separately deferred with specific technical evidence; the expanded production route is retained. These results preserve the established method; they do not upgrade long WP-4 qualification.
- Evidence: `/scratch/users/zsexton/svmp-ns-helper-evidence`, with frozen stage snapshots, tested-commit mappings, exact commands and baseline-wrapper reconciliations. Technical handoff and all 26 dispositions: `Documentation/navier_stokes_formulation_contracts.md`.

### 8.10 Prescribed-velocity wall advection (2026-11-23)

- D64 item 2 re-ran the impermeable-wall transport isolation at solver revision `2fc97379`. At both `n=8` and `n=16`, all 512 fixed steps were accepted. The counts for false-liquid wall nodes, patch sign flips and representability-slack overflows were all zero. Final P1 level-set RMS errors were `1.43e-5` and `3.23e-6`, giving order 2.149. July RMS errors were `1.73e-5` and `4.20e-6`, with order 2.042. The prescribed velocity isolates level-set transport from the momentum equation and contact law. Evidence was recorded in `26c0d6fb` with the [impermeable-wall runner](../tests/cases/fluid/open_vessel_free_surface/run_impermeable_wall_advection_qualification.py).

---

### 8.11 SPHERIC Test 05 wet-bed dam break

- **2026-10-26.** Local arm64 jobs 322 (D18) and 323 (D38) used solver `01683810`, Eigen direct, and the true-2D, 6 mm free-slip decks at `9802903f` with instantaneous gate removal and triggered redistancing. Both reached the 0.300 s M1 horizon. Cut-cell aggregation stopped them at 0.33234 s and 0.31775 s, respectively. Across the saved outputs the highest wet vertex was at 0.147 m for each depth. The profile criterion failed at both depths.

  | October profile RMSE | 0.156 s | 0.219 s | 0.281 s |
  |---|---:|---:|---:|
  | D18 | 21.6 mm | 24.6 mm | 23.2 mm |
  | D38 | 19.1 mm | 23.4 mm | 21.9 mm |

- **2026-10-27.** On the 3 mm mesh (jobs 328/329), D18 gave 22.5/25.4/25.4 mm and D38 gave 20.7/23.2 mm before stopping at 0.237 s. The extra aggregation tier in jobs 335/336 first acted after 0.300 s and reproduced the 6 mm M1 scores. The original reports are archived in `$GROUP_HOME/zsexton/free-surface/spheric05/20261124-7fd81048/october/` on arm64.
- **2026-11-24, 6 mm release comparison.** The instantaneous controls used the original triangles and default FSILS GMRES on four arm64 ranks at `7fd81048c`. All five available control errors were within 0.26 mm of October. The table gives registered surface-profile RMSE in millimetres. Each reached profile uses the closest accepted state to the experimental time (within 1 ms) and October's upper-contour sampling rule. The limit is 20 mm per frame.

  | Release and depth | 0.156 s | 0.219 s | 0.281 s | Last accepted time | Accepted steps | Local job |
  |---|---:|---:|---:|---:|---:|---:|
  | Instantaneous, D18 | 21.68 | 24.59 | 23.46 | 0.300000 s | 768 | 364 |
  | Lifting gate, D18 | 20.97 | 22.35 | Unreached | 0.234851 s | 757 | 371 |
  | Instantaneous, D38 | 19.07 | 23.40 | Unreached | 0.273500 s | 574 | 365 |
  | Lifting gate, D38 | 16.48 | 17.85 | 18.31 | 0.300000 s | 953 | 370 |

  All four runs had zero wet vertices above 0.16 m in the initial state and at every accepted step through their respective end times. The maximum wet height was 0.147 m. D38 with gate motion passed the M1 test under the historical nearby-vertex scoring rule. Its maximum absolute liquid-area drift was 0.0552% of its initial area. D18 with gate motion had a maximum drift of 0.0108% and stopped when aggregation found no admissible full cell within eight face crossings. The diagnostic prints the search limit plus one when it exhausts the search. In the 0.219 s frame, 97% of its squared profile error fell at x = 0.45–0.60 m. The D38 instantaneous stop occurred at (0.6931, 0.0646) m, where its two possible velocity aggregation roots required extrapolation factors of 4.0513 and 4.1231 against a limit of 4.
- The apparent 25–37 mm reservoir deficit at 0.156 s came from one D38 and two D18 digitized points just outside the camera's nominal left edge at x = 0.38 m. The camera provides no upstream reservoir-wide measurement. In the developing bore (x = 0.45–0.60 m), the current controls overpredicted the observed surface by 32.8 mm on average for D18 and 26.8 mm for D38. The scoring uses the published coordinates and times for both releases. [SPHERIC Test 05 apparatus and measurements](https://www.spheric-sph.org/tests/test-05).
- A separate measurement locates the front of the D18 bore at 0.219 s. At y = 36 mm (twice the bed depth), the rightmost measured crossing was at x = 0.52373 m. Instantaneous release put it at 0.58150 m and the lifting gate at 0.57231 m. Gate motion narrowed the downstream lead by 9.2 mm and left a 48.6 mm lead. This diagnostic uses the original camera coordinates.
- **D38 instantaneous-stop check.** At one rank the current solver also stopped after step 574 at 0.273500 s (job 366). The first two RMSEs agreed with the four-rank run to roundoff. The four-rank solver before D80 (`df4b3ca7`, job 367) completed 0.300 s in 660 steps, with errors of 19.17/23.37/21.94 mm. Its third score matched October's at the identical accepted time of 0.281125 s. The production change between the staged solver versions uses the physical time step in Navier–Stokes volume stabilization. The comparison isolates sensitivity of this trajectory to that change.
- **2026-11-24, lifting-gate method.** A zero-thickness, impermeable free-slip gate at x = 0.38 m rises at the published 1.5 m/s. The tip snaps to the nearest background mesh row (within 3 mm or 2 ms). Each of the 31 opening events joins the newly exposed vertices, leaving the original triangles, outer walls and experimental registration fixed. Each side starts in hydrostatic equilibrium. At D18 the initial liquid area was 0.071760 m² with the gate and 0.07176225 m² with instantaneous release. At D38 both began at 0.088160 m². A closed-gate check gave peak speeds below 1e-15 m/s. After all openings, the grid has the original 6,496 vertices and 12,524 triangles. Independently clipping the P1 liquid before and after each join gave net area changes of +5.54e-6 m² (D18) and +1.04e-5 m² (D38). The projected states were all dry above 0.16 m.
- **Controls with matched gate-event times.** Jobs 375 (D18) and 372 (D38) kept the gate open from the start and restarted at the same 31 prescribed event times as the lifting-gate runs. Within each segment the solver still chose its own adaptive steps. Both completed 0.300 s with zero area change across all 31 transfers and no wetting above 0.16 m. D38 took 977 steps with always-open errors of 19.16/23.37/22.00 mm. Gate motion reduced them by 2.68/5.52/3.68 mm. The always-open D38 run also crossed the ordinary control's 0.2735 s stop, showing that survival depends on time stepping. D18 took 994 steps with always-open errors of 21.52/24.47/23.28 mm. The lifting gate improved the first two by 0.55/2.13 mm. At 0.219 s the two always-open D18 fronts agreed in x within 0.03 mm.
- **Reproduction.** The exact campaign source is commit `9aef7f5bb` on the local branch `experiment/spheric05-gate-lift`. Commit `1a9f7582f` on that branch also provides the always-open control and a verified endpoint alignment for roundoff-sized final time increments. On the same mesh a three-step restart reproduced all 16 endpoint fields bit for bit. A 34+2-step continuation across redistancing reproduced the uninterrupted level set within 2e-16 m. The two primary lifting-gate runs used the first commit. The arm64 group archive at `$GROUP_HOME/zsexton/free-surface/spheric05/20261124-7fd81048/` has a `campaign-index.json` mapping each run to its scores and fields. It contains source and binary hashes in `experiment/`, all accepted fields in `control/` and `moving/`, and station data, profile overlays and the scoring procedure in `analysis/`.

#### Code and mesh review, 2026-11-24

- **Camera timing.** The benchmark montage labels the first two frames 0.156 and 0.219 s. A separate D18 benchmark study compared them with simulations at 0.113 and 0.176 s. Applying its fixed 43 ms offset to the saved lifting-gate fields reduced the D18 front lead at y = 36 mm from 46.1/48.6 mm to 1.0/3.5 mm. The registered sampling operator gave 14.15/12.04 mm RMSE at these earlier times, compared with 20.97/22.35 mm at the nominal times. Between the two nominal frames, the measured and simulated front speeds were 1.015 and 1.055 m/s. The camera-to-gate time origin for these images still needs independent confirmation. The M1 table uses the nominal times. [SPHERIC data](https://www.spheric-sph.org/tests/test-05) and [published D18 timing, Figs. 3 and 5](https://doi.org/10.4236/eng.2015.75022).
- **Profile extraction.** The scorer takes the highest simulated point within 9.7–16.4 mm of a station in the six scored reference frames, then compares it with each digitized row, including lower branches of folded waves. Feeding each measured curve back as simulation points gives 7.50–16.96 mm RMSE for identical vertices. With upper surfaces sampled at exactly the same x on both curves, the D18 lifting-gate score at 0.156 s is 18.17 mm and the D38 score at 0.219 s is 20.21 mm. Each crosses the 20 mm threshold in the opposite direction from its registered result. All reached stations have direct support. A qualification metric needs an explicit definition of the measured surface and a test that compares a curve with itself. [Sampling](../tests/cases/fluid/open_vessel_free_surface/compare_test05_profiles.py) and [reference data](../tests/cases/fluid/open_vessel_free_surface/reference_profiles/spheric_test05_wet_bed).
- **Gate transfer and redistancing.** Joining submerged vertices averages their signed-distance values even when the two liquid surfaces have different heights. Before any time advances, the downstream contact moves up 2.46 mm in D18 and 5.44 mm in D38 in the examined openings. The redistancer also extends the ends of the interface as infinite rays across the internal gate. In a separate D38 step-53 replay the signed-distance update alone moved the surface vertically by 3.74 mm at x = 0.383 m, with identical velocity, pressure and transport velocity. A dry vertex 109 mm from the finite surface was assigned a distance of 4.85 mm. The restoration reached its iteration cap on 28 of 80 committed D18 calls and 39 of 89 D38 calls. The full profile change from correcting these mechanisms still needs a paired run. [Redistancing](../Code/Source/solver/FE/LevelSet/LevelSetInterfacePreservingRedistancing.cpp), [restoration](../Code/Source/solver/FE/LevelSet/LevelSetKinematicReconciliation.cpp) and [commit path](../Code/Source/solver/FE/LevelSet/Maintenance/LevelSetMaintenancePipeline.cpp).
- **D18 aggregation and timestep recovery.** Four partially wet triangles held a detached liquid pocket near (0.485, 0.063) m. Its area was 4.77 mm² in the last accepted field and 4.52 mm² at the failed endpoint. It contained no wholly liquid triangle. At failure the shortest path to a wholly liquid triangle in the solver's background mesh crossed nine faces, including an entirely dry edge with positive φ of 0.797 and 0.335 mm at its ends. An independent reconstruction measured that path. The log's `maximum_observed_path=9` only reports exhaustion of the eight-hop search. The stepper responds to this guard during the predictor by reducing the step, but a guard exception in endpoint synchronization restores the state and terminates. From a verified step-757 checkpoint, the original 62.5 µs step reproduced the failure. With the same safeguards, three smaller steps reached the original failed endpoint at 0.2349136 s. The next attempt failed even at the configured 15.625 µs floor. A repair needs to distinguish wet components and retry recoverable endpoint failures. Components without a fully wet triangle need an explicit treatment of their volume and momentum because the default rootless constraints pin their degrees of freedom. [Aggregation graph and guards](../Code/Source/solver/FE/Constraints/SmallCutAggregationConstraint.cpp) and [time-step finalization](../Code/Source/solver/FE/TimeStepping/TimeLoop.cpp).
- **Mesh and boundaries.** Both control inputs and all 64 lifting stages passed physical-coordinate, orientation, manifold, boundary-label, gate-tip and rank-ownership checks. Each has 12,524 positive-area triangles with angles of 26.6°–90°. The pressure traction references both initially separate liquid surfaces, and the closed-gate checks reached hydrostatic rest. The D18 bed spans three full element layers plus a cut layer, and D38 spans six plus a cut layer. The computational channel downstream of the gate is 0.82 m long compared with 9.55 m in the experiment. The right-wall surface moved by at most 7.3e-9 m across 3,052 accepted fields. The meshes are geometrically valid. Accuracy of the thin jet and detached liquid still requires a moving-gate refinement study. The decks use free-slip walls, a zero-thickness gate and a one-phase model with zero surface tension. The experiment observed air entrainment during overturning. [Mesh generator](../tests/cases/fluid/open_vessel_free_surface/generate_validation_meshes.py) and [Jánosi et al., apparatus and Fig. 2](https://doi.org/10.1007/s00348-004-0804-4).
- **Fluid equations and restart fields.** The executed momentum and continuity forms integrate over the liquid. The vertical body acceleration is −9.81 m/s², density enters the force once, and the liquid surface has zero external traction. The level set uses advection by the monolithically coupled harmonic velocity extension and transient SUPG stabilization. In the lifting runs all 16 saved fields transferred exactly at vertices outside the join. The per-stage VTK array `phi` contains the evolving surface. Its `state_phi` array retains the stage's input. The campaign manifest records the lifting protocol, while a note inherited in each stage's `benchmark.json` describes the instantaneous control. [Momentum and continuity](../Code/Source/solver/Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.cpp), [traction](../Code/Source/solver/Physics/Formulations/NavierStokes/NavierStokesBCFactories.h) and [level-set transport](../Code/Source/solver/FE/LevelSet/LevelSetTransport.cpp).
- **Standalone diagnostics.** The profile CLI requests 3D cell volumes for the planar triangles. At D18 step 724 it reported zero liquid volume and zero kinetic energy. Integration over the owned wet triangles gives 0.071759 m² of liquid and 8.001 J/m of kinetic energy. The CLI labels `front_error_m` diagnostic-only. It measures the extent of the cropped contour (−0.21 mm here), while the 36 mm-high bore front leads by 48.58 mm. Its default `validation.passed` was true on that frame with 22.35 mm RMSE. The campaign applied its own RMSE threshold and integrated liquid area independently. [Field metrics and validation](../tests/cases/fluid/open_vessel_free_surface/compare_test05_profiles.py).
- **Evidence and order of work.** The sibling arm64 archive at `$GROUP_HOME/zsexton/free-surface/spheric05/20261124-7fd81048-review/` contains the mesh audit, archived-curve self-tests, figures showing the timing comparison and detached liquid, and native solver replays. Its `review-index.json` points to the scripts and numerical evidence. Establish the camera time origin and a self-consistent curve metric before interpreting a phase discrepancy as excess wave speed. Use the gate-opening and D18 step-757 replays as regression cases for solver changes, then repeat both depths on a refined lifting-gate mesh.

#### Corrected profile scores and camera timing, 2026-11-24

The default scorer measures both upper surfaces at each distinct measured x. It keeps the digitizer's point order to trace folds and uses actual VTK cell edges to intersect the simulated surface. A missing intersection reduces coverage. All 15 measured profiles reproduced themselves to within 1e-12 m through the CLI after changing the simulated edge density, order and direction. An explicit `--sample-radius` reproduces the historical window method. [Scorer](../tests/cases/fluid/open_vessel_free_surface/compare_test05_profiles.py) · [Regression tests](../tests/test_spheric_test05_profiles.py).

Each of the 15 coordinate files matched its numbered row in the SPHERIC photographs, and each photograph matched the corresponding original Fig. 2 panel. The first three labels are 0.156, 0.219 and 0.281 s for both depths. The benchmark authors reported an approximately 43 ms discrepancy and attributed it to difficulty detecting the first gate motion. Published comparisons for **both** depths use simulation times 0.113, 0.176 and 0.238 s for these photographs. The public records establish the labels and this comparison convention. An independent measurement of either wet run's gate-to-camera delay would require a synchronized trigger or gate-onset exposures. M1 continues to use the printed photograph times. [Original photographs](https://doi.org/10.1007/s00348-004-0804-4) · [Benchmark authors, p. 5](https://9449af45-2363-44f6-8b03-03b6b7c2aee5.usrfiles.com/ugd/9449af_4162080ba58044b7a5d8e5b9e0ad25be.pdf#page=5) · [Violeau, §7.3.2, Figs. 7.21–7.22](https://academic.oup.com/book/8904/chapter/155238510).

The table gives height RMSE in millimetres for the 0.156 / 0.219 / 0.281 s photographs. Each scored field covered every measured station and lay within 0.25 ms of its requested simulation time. The same 20 mm threshold applies to the corrected metric. The June and October scores used the historical method.

| Release and time used for comparison | D18 RMSE (mm) | D38 RMSE (mm) |
|---|---|---|
| Instantaneous, photo labels | 18.60 / 22.74 / 19.01 | 16.95 / 23.37 / unreached |
| Always open with gate-event restarts, photo labels | 18.60 / 22.70 / 18.75 | 16.98 / 23.34 / 23.48 |
| Lifting gate, photo labels (M1) | 18.17 / **20.60** / unreached | 13.42 / **20.21** / 18.63 |
| Lifting gate, published 43 ms earlier comparison | 4.78 / 7.03 / unreached | 8.21 / 13.11 / 6.53 |

D18 ended at 0.234851 s, before even the earlier third target of 0.238 s. D38 reached 0.300 s and missed the nominal second-frame limit by 0.21 mm. The existing gate-transfer, redistancing and detached-liquid replays remain the next solver work. The arm64 group archive at `$GROUP_HOME/zsexton/free-surface/spheric05/20261124-7fd81048-profile-timing/` contains `index.json`, file-to-photo registration, source provenance, the field times and scores for all six runs, and the test results. The native solver was not rerun.

#### Independent dam-break comparisons, 2026-11-24 campaign

Crespo's published SPH profiles cover experimental frames 2–7 for both wet depths. The red experimental markers identify each panel independently of its blue simulated surface. At the 0.219 s photograph, the published SPH front at twice the downstream water depth was about 6 mm upstream of the measured crossing for both D18 and D38. The archived svMultiPhysics lifting-gate fronts were 48.6 and 53.1 mm downstream at the printed time, and 3.5 and 5.4 mm downstream when evaluated 43 ms earlier. The published outlines support a comparison with that photograph. The figure captions do not specify an independent gate-trigger time. [Crespo, chapter 5, figures 5.4–5.5](https://ephyslab.uvigo.es/wp-content/uploads/2019/06/crespo_thesis.pdf).

| 0.219 s photograph, height RMSE (mm) | D18 | D38 |
|---|---:|---:|
| Published SPH outline, digitized from figure | 10.6 | 11.1 |
| svMultiPhysics lifting gate at printed time | 20.6 | 20.2 |
| svMultiPhysics lifting gate 43 ms earlier | 7.0 | 13.1 |
| SPHysics v2.2 Case 2, 2 mm particles, at printed time | 20.4 | 20.2 |
| SPHysics v2.2 Case 2, 2 mm particles, 43 ms earlier | 11.8 | 13.8 |

All rows use the same 49 D18 and 69 D38 measurement stations. Re-reading the printed axes within two pixels and varying the treatment of overprinted red dots gave 9.0–15.2 mm and 7.8–15.0 mm for the first row. These ranges describe sensitivity to figure digitization. The SPHysics runs use the free surface at half the initial particle-density estimate. At the printed time, SPHysics and svMultiPhysics differ directly by 7.1 mm for D18 and 3.3 mm for D38. The released Case 2 examples and the original published calculation use different integration and gate settings. The archive at `$GROUP_HOME/zsexton/free-surface/dambreak-comparison-20261124/` on the arm64 machine contains the comparison scripts, numerical data and figures. [SPHysics v2.2 guide, §4.3](https://wiki.manchester.ac.uk/sphysics/images/SPHysics_v2.2.000_GUIDE.pdf).

Two additional SPHysics runs per depth used the thesis's 9 m channel, 6 mm smoothing length and Verlet integration. On D38, changing the initial particle clearance at the gate changed the 0.219 s height RMSE from 36.6 to 20.1 mm. With the smaller clearance, a few particles travelled up the lifting gate beyond the camera's 130 mm upper edge. Restricting the comparison to the visible window gave 17.3 mm for that run. The exact initialization and raw numerical fields for the published figures are unavailable. The archive retains the particle fields, full-height and camera-window metrics, and the 5, 2.5 and 2 mm particle-spacing study.

**Lobovský, 0.30 m reservoir, dry bed.** On the common 0–0.399 s observation interval the front RMSE was 53.4 mm for instantaneous release on the 25 mm mesh, 18.0 mm for a finite lifting gate on that mesh, and 15.7 mm on the 18.75 mm mesh. The lifting model used the reported representative 3.46 m/s gate speed. The finer run covered all 137 optical front measurements with 19.4 mm RMSE. Its H1–H4 surface-height RMSE against ETSIN 01 was 1.9 / 4.8 / 4.2 / 2.2 mm over the simulated interval. First wall wetting occurred between 0.45231 and 0.45306 s, within one camera frame of the plotted 0.45333 s arrival. [Lobovský et al., figures 12 and 16](https://doi.org/10.1016/j.jfluidstructs.2014.03.009).

The fine mesh wetted the wall above the floor and stopped at 0.46431 s on the aggregation path-length guard. Its lowest transducer P1 at 3 mm stayed dry. P2 and P3 reached 6.794 and 5.143 kPa, above the experimental 97.5th percentiles of 6.331 and 4.962 kPa. On the 25 mm mesh the P1 impulse from 0.400 to 0.47253 s was zero against 263.6 Pa·s in the published example over that same interval. The authors report a 515 Pa·s median for the full impact. Replays on both meshes recovered each accepted step near impact and reproduced the original overlapping pressure, velocity and level-set fields exactly. The archive's `lobovsky/analysis/` contains the wall-wetting, diaphragm-pressure, convergence and parity records. [Authors’ digital pressure trace, figure 18, sensor 1](https://canal.etsin.upm.es/papers/lobovskyetaljfs2014/data_ASCII/Fig18_peak_event_5_sensors_5.dat).

**Vosoughi, 0.30 m reservoir, 0.04 m clear-water tail.** With the 0.12 s lifting-gate model, the strict 40 mm streamwise mesh reached 0.80123 s. Across 160 of 300 published station-time pairs, height MAE was 9.74 mm and RMSE was 21.07 mm. On the 82 observations displaced at least 5 mm from the initial level, RMSE was 29.42 mm. The authors' celerities of 1.92 / 2.02 / 1.74 / 1.67 m/s use pairs of frames within each reach. A full metre measured from release gave 1.91 m/s for the instantaneous run and uses a different time interval. [Original water levels](https://data.mendeley.com/datasets/nc573y67tp/3) · [Clear-water videos](https://data.mendeley.com/datasets/k74x6vxwxx/3) · [Measurement method, equation 1 and figure 7](https://opus.lib.uts.edu.au/bitstream/10453/149989/3/1-s2.0-S2352340921003668-main.pdf).

Matching the clear-water videos at 0.10 and 0.40 s after visible gate motion gives 1.079 and 1.115 m/s in recordings 17 and 20, 1.372 m/s for the lifting gate and 1.509 m/s for instantaneous release. The lifting-gate front began 80 and 32 mm behind the two measured positions and ended 8 and 45 mm ahead. The paper does not give the exact clear-water frame pair used for 1.92 m/s. Testing the image threshold, sampling height and release time by one frame gave ranges of 1.017–1.391 and 1.043–1.249 m/s for the two recordings. Times were checked against the published figure using fixed flume markers and the archived footage. Over the whole first metre, tracking the same horizontal line 5 mm above tailwater gave 1.626 m/s for the lifting gate against 1.636 and 1.641 m/s in the videos. Sampling the uppermost water anywhere over the end station gave 1.641 m/s in the model. An overturning tongue can reach above the station while the horizontal line there is still dry. The fourth fixed endpoint lies outside the camera view. These measurements distinguish an early propagation error from the overall transit. The calibration, individual front positions and signed errors are in `vosoughi/video/` and `vosoughi/moving/`.

The 25 mm streamwise refinement on Sherlock reached 0.63241 s and stopped when the required aggregation path grew to nine cells against the limit of eight. Its 0.10–0.40 s front speed was 1.438 m/s. Its first whole-metre transit was 1.656 m/s, within 1.3% of both videos. On identical observations through 0.40 s, height RMSE was 20.34 mm for the refined mesh and 19.95 mm for the 40 mm mesh. A coarser instantaneous-release diagnostic reached 6 s with all 300 water levels, MAE 6.48 mm and RMSE 13.18 mm. It recorded 60 pressure or velocity pinning events. Integrating the 20 station heights over their common 5.52 m span gave 0.2923 m² numerically and 0.2896 m² experimentally at 6 s. The downstream boundary was modelled as an open 4 cm sill. The coarse run retained too few outlet velocities to reconstruct its total discharge.

The 40 mm lifting-gate diagnostic with pinning also reached 6 s. Across all 300 pairs its height MAE was 8.07 mm, RMSE 16.74 mm and bias −2.36 mm. Across the 217 observations that moved at least 5 mm its MAE was 11.05 mm. It logged 248 candidate pinning events in 112 constraint updates. Integrating outlet flux from 0.9093 to 6 s accounted for 0.29356 of the 0.29593 m² lost per unit width, leaving a 0.00236 m² balance residual. Its horizontal front transits for the first three metres were 1.626 / 1.762 / 1.723 m/s against 1.636 / 1.995 / 1.666 and 1.641 / 1.959 / 1.522 m/s in the two video repeats. The same-mesh instantaneous diagnostic reached 5.808 s within its two-hour allocation. The archive's `vosoughi/REPORT.md` links all observations, snapshot and transit estimates, sampled accepted fields, mass budgets and source files.

**MARIN / SPHERIC 02, 3D dry-bed impact on a box.** The official 7,395-sample workbook places the first H2 reading above 10 mm at 0.358015 s and the first-second P1 peak of 11.2394 kPa at 0.415025 s. The official H4 gauge is at x = 2.638 m. The pressure taps on the upstream and top faces are displaced 25.5 mm to opposite sides of the obstacle centreline. This comparison samples those coordinates on the actual surface triangles. Dry sensor points receive the specified ambient gauge pressure of zero. The archive also records the raw finite-element pressure interpolated on dry support. [Official geometry, gauge locations and measured histories](https://www.spheric-sph.org/tests/test-02).

The 30,096- and 98,712-tetrahedron meshes with production guards accepted 0.344500 and 0.314500 s. Both had positive tetrahedron volumes and reproduced the tank volume minus the obstacle. Both stopped before the measured H2 arrival when the required aggregation path reached nine cells against a limit of eight. On the coarse mesh the first rejected velocity candidate lay at the foot of H2 (x = 0.992 m). Comparing that run to the D59 pinning diagnostic on the same mesh gave identical nodal and cell fields at all 34 common saves through 0.340 s.

With pinning enabled, H2 first exceeded 10 mm at 0.376 s. P1 was dry at the experimental peak, although its raw interpolated finite-element pressure was 19.0 kPa. The simulated P1 impulse over 0.390–0.550 s was zero against 1,158.3 Pa·s measured. P1 first wetted at 0.61977 s and its highest wetted pressure was 8.60 kPa at 0.82885 s. Through the last accepted state at 0.94751 s, the time-weighted RMS errors in H2, H4 and P1 were 156.4 mm, 7.0 mm and 3.42 kPa. The diagnostic used 124 distinct velocity- or pressure-location pairs and reached the three-hour allocation limit before the 1.0 s target. At the sampled times, tetrahedra touching a reported pin contained at most 0.0324% of the liquid volume. That figure measures the geometric support of those constraints. M1 remains open on both production meshes. Local jobs 387 and 443 and Sherlock job 53638283 supply the runs. The archive's `marin/` contains the input meshes, corrected gauge histories, validation against VTK and solver logs. The arm64 `campaign-index.json` indexes all four benchmarks, with checksums for the reported results. The comparison used 24.2 allocated CPU-hours on the arm64 machine and 37.6 on Sherlock, with two Sherlock nodes in use at peak. The compact scores and figures are in `comparison-results.zip`, also archived on Sherlock at `$OAK/zsexton/svMultiPhysics-archives/dambreak-comparison-20261124/comparison-results.zip`.

### 8.12 Impact pressure and unfitted damping (2026-11-25)

**Lobovský, 0.450–0.470 s after release.** The 18.75 mm mesh covered the complete interval at two smaller time steps with the production aggregation guards. The 4.2 mm diameter of the lowest transducer (P1) spans 0.9–5.1 mm above the floor. Its entire face stayed dry in every accepted field on both meshes. The wet wall above it carried kilopascal loads. M1 impact pressure remains open. The optical front and the representative Fig. 18 pressure record use separate experimental series. All comparisons use the published release clock. [Lobovský et al., experimental methods and figures 12 and 18](https://arxiv.org/abs/1308.0115).

| Mesh (mm) | Maximum time step (ms) | Last accepted time (s) | Floor front short of wall at 0.470 s (mm) | Wet wall height range at 0.470 s (mm) | P1 / P2 / P3 impulse, 0.450–0.470 s (Pa·s) |
|---|---:|---:|---:|---:|---:|
| 25 | 1.0 | 0.472534 | 2.23 | 20.31–69.00 | 0 / 0 / 31.03 |
| 25 | 0.5 | 0.475000 (target) | 1.91 | 21.93–54.50 | 0 / 0 / 24.78 |
| 25 | 0.25 | 0.475000 (target) | 1.63 | 22.42–44.14 | 0 / 0 / 19.80 |
| 18.75 | 0.75 | 0.464306 | — | — | — |
| 18.75 | 0.375 | 0.470306 | 0.98 | 17.17–74.96 | 0 / 23.58 / 22.66 |
| 18.75 | 0.1875 | 0.474079 | 0.68 | 17.67–65.27 | 0 / 25.95 / 23.86 |
| Experiment, Fig. 18 | | | | | 105.43 / 108.03 / 80.05 |

The continuations share the accepted 0.44903 s (25 mm) or 0.44931 s (18.75 mm) state, all field and rate histories, and the redistancing counters. Repeating the original settings reproduced the accepted times exactly and all overlapping pressures to within 6 × 10⁻⁹ Pa. The table integrates pressure over the modeled wet portion of each circular diaphragm, assigns zero gauge pressure to the dry portion, and interpolates only between accepted samples. On the original fine mesh over its available 0.450–0.464306 s, P1 / P2 / P3 impulses were 0 / 29.03 / 14.75 Pa·s against 78.24 / 79.08 / 54.82 measured. [Matched controls and pressure traces](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/replays/controlled-impact.png) · [Impulse data](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/replays/common-release-impulses.csv).

**Where contact was lost.** On both original meshes the interface first crossed the second wall node above the floor, at 22.86 / 17.78 mm (25 / 18.75 mm mesh). The first wet samples bracket contact at 0.45703–0.45803 / 0.45231–0.45306 s. At 0.464 s the interface at P1 center height lay only 2.36 / 1.32 mm upstream. The liquid 10 mm upstream at that height carried 5.41 / 5.44 kPa against 5.04 kPa measured on the wall. The normal velocity constraints from the two slip walls make both components zero at their shared corner. Physical and level-set transport velocities agreed on the cut support in all 160 archived impact fields. After wall contact, the floor front advanced at only 0.036 / 0.021 m/s while the mean local tangential transport speed there was 0.202 / 0.167 m/s. These measurements localize the missing P1 load to phase coverage. [Interface, pressures and floor gap](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/impact/impact-evolution.png) · [Horizontal sensor sections](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/impact/horizontal-sensor-sections.csv).

**Guard and interface controls.** The rejected fine velocity candidate lies 17.68 mm upstream at 62.22 mm elevation. Its two wetted supporting triangles in the last accepted state each held about 0.0035% liquid by area. The guard value nine means the search exhausted its eight-hop budget. Raising only the budget to 12 exposed extrapolation rejections at the same time. The coarse rejection occurred at 103.06 mm elevation with normalized extrapolation 5.017 against a limit of four. Two late, conforming corner refinements preserved all initial piecewise-linear fields and liquid area to round-off. With floor/wall edge lengths reduced to 8.84/4.44 and 4.42/2.22 mm, the runs stopped on the path guard at 0.45495 and 0.46093 s. On the most refined patch the floor gap fell to 0.117 mm and P1 was still dry. Turning off redistancing alone on the original fine mesh lowered the wet strip to 7.28 mm at 0.460 s and stopped earlier (0.460415 s). In the baseline interval the solver applied four nonconverged redistancing restorations on each mesh. The largest logged shifts of an open end were 1.87 / 1.22 mm. The location of those maxima is unspecified. [Guard geometry](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/impact/guard-geometry.json) · [Accepted redistancing events](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/replays/redistance-accepted.csv).

**Confirmed stabilization defect.** Cyclically renumbering the vertices of an unchanged linear triangle changes the Navier–Stokes stabilization. The implementation uses the inverse-Jacobian metric of a right reference simplex. In the production-compiled, one-element momentum residual at a 1 ms physical step, the three orderings gave divergence-stabilization coefficients of 249.25, 138.47 and 207.71 Pa·s. Molecular viscosity, the physical test field and the mesh were identical. Changing only the time-stencil coefficient left these values unchanged. Halving the physical step doubled them. A one-element trial using the regular-simplex reference metric gave 215.86 Pa·s for all three orderings. The level-set streamline stabilization uses the same order-dependent metric. [Assembled coefficients for all 24 cases](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/operators/metric-probe.json) · [Fluid formulation](../Code/Source/solver/Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.cpp) · [Level-set transport](../Code/Source/solver/FE/LevelSet/LevelSetTransport.cpp) · [Reference-simplex metric, equations 22–34](https://arxiv.org/html/1812.02070).

Renumbering every triangle in the actual 25 mm impact mesh changed the sampled P3 peak from 3.94 kPa to 5.78 or 3.85 kPa on the identical 0.450–0.470 s clock. The fine mesh gave 5.14, 5.47 and 4.84 kPa through its common 0.464306 s limit. Every ordering retained the same first-contact bracket and a dry P1. Cut quadrature and root selection can also respond to local ordering in a coupled run. The single-element residual isolates the fluid defect. Across the archived 0.40 s–end fields, the divergence-stabilization contribution evaluated on the original endpoint velocities was 2.39–2.40 / 1.456–1.463 J per metre of tank breadth, compared with 0.000846 / 0.000685 J/m for molecular viscosity. Roughly 42% of the stabilization contribution came from triangles touching the right wall. These estimates use endpoint fields. The generalized-α run did not record a complete discrete work balance. [Endpoint operator integrals](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/operators/endpoint-operator-summary.json).

Setting the generalized-α high-frequency spectral radius from 0.5 to 1 just before impact preserved both first-contact brackets and dry P1. On the coarse mesh it produced alternating P3 values from −5.79 to +12.02 kPa, with 30.30 Pa·s impulse against the original 31.03. Output attaches algebraic stage pressure to endpoint interface geometry. At the original maximum step the pressure precedes that geometry by 0.333 / 0.250 ms on the two meshes. This matters for short pressure spikes. P1 was dry across the entire interval. [Generalized-α implementation](../Code/Source/solver/FE/TimeStepping/TimeLoop.cpp).

**Independent wave damping.** Eight new local gravity-wave runs used the stock solver at `7fd81048c`. Fitting the signed spatial Fourier amplitude against the finite-depth release-from-rest solution gave +1.43% and +0.58% damping-rate errors at 32 and 64 cells across the standard sloshing tank. The independent capillary fit at Laplace number 3000 reproduced +23.19%, +7.52% and +0.406% at 16, 32 and 64 cells per wavelength. The authentic 64-cell half-step changed the capillary rate by 0.249%. These results preserve the scope of the existing smooth-wave qualifications. [Windowed rate measurements and references](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/waves/windowed-damping.csv).

With viscosity scaled to the Lobovský reservoir Reynolds number (578,264), the measured gravity-wave damping rate was 5.53× physical at 32 cells and 3.83× at 64. The latter corresponds to a four-period amplitude loss of 0.0698% against 0.0182% physical. At 32 cells, halving the time step reduced the rate to 4.86× physical and reducing the initial amplitude by four gave 3.66×. The two cyclic mesh relabelings gave 5.58× and 6.01× with the same input fields. Four-period energy loss changed from 0.2001% to 0.2018% and 0.2175% while integrated viscous dissipation stayed at 0.0365% of initial wave energy. Reordering already-solved fields reproduced the modal amplitude and energy bit for bit. For this weakly damped case, an unweighted fit to interface vertices gave 3.65× while independent crest/trough decrements gave 5.28× on the original 32-cell mesh. A single wall gauge even showed apparent growth. The signed mode and independent energy integral establish excess numerical damping in the smooth wave. Its contribution to the impact pressure error is unresolved. [Wave decay and energy](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/waves/wave-damping.png) · [Cyclic-order control](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/waves/cyclic-order-check.json).

**Other checks.** All 23 targeted compiled operator tests passed. The generalized-α initial-rate grouping issue was exercised only at closed-gate, hydrostatic startup. The largest initial endpoint speed was below 6 × 10⁻¹⁶ m/s and subsequent gate stages restored the rate. On the complete archived impact histories (0.40 s onward), the sign-bounds limiter prevented zero sign crossings. Redistancing retained the set of cut cells on all 19 / 22 applications. The logged modeled level-set maintenance energy change totaled −0.789 / −0.522 J/m. On the same endpoint fields the second cyclic relabeling raised the estimated divergence-penalty integral to 3.166–3.178 / 1.922–1.930 J/m. The fluid volume stabilization uses the physical time step. Level-set streamline stabilization uses the inverse time-derivative stencil coefficient, equal to 0.5333 times the physical step at the original spectral radius. [Operator tests, commands and hashes](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/operators/operator-provenance.json) · [Clock, maintenance and startup records](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/operators/stage-controls.json).

A separate defect affected the capillary benchmark verifier at `7fd81048c`. Passing the same 64-cell history twice under different time-step labels produced a false pass with zero damping change. The corrected verifier in `b60cbc914` (file SHA-256 prefix `d2ace3216330`) rejected the duplicate and passed the genuine 0.007979 / 0.003989 s pair. Both verifier versions passed the genuine pair. [Stock duplicate-input result](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/replays/verifier-stock-duplicate.json) · [Working-copy duplicate check](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/replays/verifier-working-duplicate.json) · [Genuine refinement](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/replays/verifier-working-genuine.json).

**Follow-up.** The [simplex metric and wall-wetting investigation](#813-simplex-metric-and-wall-wetting-2026-11-25) repeated the residual, wave and impact comparisons and traced the individual level-set updates.

The arm64 group archive is `$GROUP_HOME/zsexton/free-surface/lobovsky-impact-damping-20261125/`. The two-rank impact controls used the `1a9f7582f` endpoint-continuation build against `7fd81048c` physics. Eighteen impact solver jobs, including the two checkpoints, took 0.60 allocated CPU-hours. Eight stock gravity runs took 0.65. All new simulations ran locally. The archive holds the mesh and history checks, accepted fields, raw solver logs, pressure traces and analytical reference data. Independent checks covered 600 new continuation fields, 160 earlier dense impact fields and 1,808 wave output fields across the current and historical runs. [Continuation checks](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/replays/verification.json) · [Independent geometry and pressure checks](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/impact/verification.json) · [Wave archive and provenance](/home/groups/amarsden/zsexton/free-surface/lobovsky-impact-damping-20261125/waves/manifest.json).

### 8.13 Simplex metric and wall wetting (2026-11-25)

**Geometry and operators.** Commit `98c01a500` uses the equal-volume regular-simplex metric $G=J^{-T}MJ^{-1}$. For a simplex of dimension $d$, $M=(I+\mathbf{1}\mathbf{1}^T)/(d+1)^{1/d}$. Wedges use the triangular block and their original axial scale. Line, quadrilateral, hexahedral and square-pyramid reference charts retain their original metric. The FE helper takes the reference cell and evaluates the symbolic inverse Jacobian at quadrature points. Fluid stabilization coefficients and pressure subscales belong to the Navier–Stokes formulation. The scalar transport form consumes the same geometry. [FE geometry](../Code/Source/solver/FE/Forms/CellMetric.h) · [Fluid formulation](../Code/Source/solver/Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.cpp) · [Regular-simplex derivation, equations 22–34](https://arxiv.org/html/1812.02070#S3.SS2).

Across cyclic labels, the spread in the assembled divergence penalty fell from 110.78 to 0 Pa·s on the triangle and from 115.80 to 5.7 × 10⁻¹⁴ Pa·s on the tetrahedron. The corrected coefficients agree with the independent values 215.8568 and 188.4094 Pa·s. The passive-scalar residual spread fell from 0.07491 and 0.02994 to at most 1.2 × 10⁻¹⁶. A sheared-cell test checked 121 integrated tensor components on 18 linear and higher-order element types. Substituting the original right-simplex metric failed 38 components. [Assembled regressions, raw differences and source hashes](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/tests/operator-test-summary.json).

The single-argument FE helper uses a full-dimensional cell. An embedded caller supplies the ambient dimension and obtains a tangential tensor with zero normal response. Functional assembly tests covered tilted lines in two and three dimensions and a tilted triangle and quadrilateral in three dimensions. Full-dimensional expressions matched operation for operation on all 18 element types. A separate native test identified an existing limitation in `StandardAssembler`. It rejects the Jacobian frame for the tested embedded curve and surface before evaluating any form. The public two-argument Navier–Stokes integrand builder continues to infer the parent family from composite fields and uses its original chart metric when a form supplies no unique family. [Geometry regressions](../Code/Source/solver/FE/Tests/Unit/Forms/test_NonlinearFormKernel_ElementCoverage.cpp) · [Native frame check](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/build/verified/embedded-assembly-probe.log) · [Full-dimensional expression checks](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/build/verified/forms-tree.log).

**Tetrahedral pressure control blocks promotion.** Three FS14 tests exercise fixed cut positions, mesh refinement and a persistent moving cut. All passed on the original solver with the fixture's connectivity. The corrected operator missed the 0.45 lower bound in all three and the 1.75 refinement-spread limit. Cyclically renumbering exactly the same physical tetrahedra made the stock solver fail these tests too. The corrected scores reproduce under both orderings. The matrices retain full mixed rank. [Matched fixture results and attribution](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/build/cut-attribution/matched-controls.csv) · [FS14 acceptance tests](../Code/Source/solver/Physics/Tests/Unit/test_FreeSurfaceCutStability.cpp).

| Tetrahedral operator | Minimum pressure control, fixed cuts | Minimum pressure control, moving cuts | Pressure-control spread over three meshes |
|---|---:|---:|---:|
| Original, supplied ordering | 0.46137 | 0.45559 | 1.71021 |
| Original, cyclic ordering | 0.41894 | 0.41457 | 1.75409 |
| Corrected, either ordering | 0.40862 | 0.40457 | 1.76441 |
| Acceptance | ≥ 0.45 | ≥ 0.45 | ≤ 1.75 |

Changing only the metric trace in the divergence penalty reproduced the moving-cut minimum to within 0.000006. On each unit tetrahedron of the coarse mesh the trace changes from 5 to 3.77976, giving a divergence coefficient of 5.29149. Constant pressure is an admissible mode. Both the pressure-gradient stabilization and the pressure-jump penalty vanish on it. The velocity energy contains the positive divergence penalty, so Cauchy–Schwarz bounds the pressure-control score by $1/\sqrt{5.29149}=0.43472$, already below 0.45. The assembled weakest mode has a pressure-mass correlation of 0.99998 with constant pressure. The fluid formula and reference tensor agree with the published incompressible VMS formulation. The original thresholds remain the qualification criteria. [Constant-mode bound and matrix checks](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/build/cut-attribution/constant-mode-bound.json) · [Liu et al., equations 2.23–2.28 and Remark 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC7365595/).

**Smooth-wave damping.** Five matched gravity-wave runs each completed 512 steps. At the reservoir Reynolds number, the three 32-cell orderings gave 5.861562, 5.861562 and 5.861564 times the analytical decay rate. Their relative spread fell from 8.505% to 0.0000333%. The largest signed-mode difference fell from 1.06 × 10⁻⁴ to 4.22 × 10⁻¹⁰ of the initial amplitude. Refining to 64 cells reduced the rate to 3.887 times physical. The four-period amplitude loss there was 0.07083% against 0.01823% analytical. At standard viscosity the 32-cell error moved from +1.426% to +1.448%. [Matched damping and energy](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/waves/matched-damping-energy.csv) · [Wave figure](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/waves/wave-order-and-loss.png).

On the 64-cell low-viscosity run, total energy loss was 0.14005% of initial energy. Molecular dissipation accounted for 0.03650% and kinematic reconciliation for 0.04732%, leaving 0.05622% unassigned. The corresponding 32-cell residual was 0.13094%. The endpoint integral of the divergence penalty fell from 0.05052% to 0.00598% under refinement. A complete discrete energy budget requires generalized-α stage work. These smooth-wave losses and the dry impact diaphragm are independent observations. [Energy by accepted step](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/waves/wave-maintenance-summary.json) · [Endpoint operator integrals](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/waves/endpoint-wave-operators.json).

**Lobovský restart comparison.** Each continuation imported the original accepted 0.44903 s (25 mm) or 0.44931 s (18.75 mm) checkpoint and its complete field, rate and redistancing histories. The metric change starts at that checkpoint. The 25 runs covered two meshes, local vertex order, time-step caps and MPI ownership. Nineteen reached 0.470 s. All six original-cap fine runs stopped at 0.465806 s on the production eight-hop path guard, compared with 0.464306 s for the original-order stock run. P1 stayed dry in all 7,306 stage snapshots in the observation window. The table uses original connectivity and two ranks. Impulses integrate only the wetted diaphragm on the original release clock. [All runs and terminal states](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/impact/corrected-impact-runs.csv) · [Pressure integrals on common time windows](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/impact/pressure-impulses.csv).

| Mesh (mm) | Step cap (ms) | Floor gap at 0.470 s (mm) | Lowest wet wall at 0.470 s (mm) | P1 / P2 / P3 impulse, 0.450–0.470 s (Pa·s) |
|---|---:|---:|---:|---:|
| 25 | 1.0 | 2.171 | 20.90 | 0 / 0 / 31.08 |
| 25 | 0.5 | 1.777 | 22.03 | 0 / 0 / 25.20 |
| 25 | 0.25 | 1.638 | 22.51 | 0 / 0 / 18.25 |
| 18.75 | 0.375 | 0.863 | 17.43 | 0 / 27.50 / 25.08 |
| 18.75 | 0.1875 | 0.634 | 18.92 | 0 / 25.13 / 27.82 |
| Experiment, Fig. 18 | | | | 105.43 / 108.03 / 80.05 |

On the 25 mm mesh at the original step cap, the three-order spread in P3 impulse fell from 3.152 to 0.00116 Pa·s. Repeating the two original-cap meshes on one rank reproduced the small remaining differences. At 0.464 s the original-cap fields still carried 6.93 / 5.26 kPa at P1 elevation 10 mm upstream, against 5.04 kPa measured on the wall. P1 spans 0.9–5.1 mm above the floor. [Order comparison](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/impact/cyclic-order-comparison.csv) · [One- and two-rank comparison](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/impact/one-vs-two-ranks.csv) · [Lobovský et al., experimental measurements](https://arxiv.org/abs/1308.0115).

**Where the interface moved.** Transport first wetted the wall above P1 on both meshes. Across the original-cap steps for which the wall stayed wet throughout, transport advanced the floor front by 3.515 / 3.463 mm (25 / 18.75 mm meshes). Kinematic reconciliation retreated it by 3.161 / 3.453 mm. Transport lowered the bottom of the wet wall by 29.24 / 34.45 mm in aggregate, and reconciliation raised it by 28.29 / 34.88 mm. The sign bounds moved neither crossing. Redistancing added 0.228 / 0.274 mm of net floor advance. At the fine step ending at 0.459056 s, the floor gap went from 1.376 to 1.173 to 1.379 mm through transport and reconciliation. The lowest wet wall went from 14.532 to 13.262 to 15.352 mm. P1 was still below the transported interface. An independent check intersected 12,439 boundary roots. Across 264 native fields, the tracer reproduced all saved pressures, velocities and level sets exactly. A repeat with the observer disabled reproduced the coarse endpoint and all four history slots bit for bit. [Stage figure](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/impact/corrected-impact-stages.png) · [Stage sums](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/impact/stage-attribution.csv) · [Native-field checks](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/impact/impact-verification.json) · [Observer comparison](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/impact/observer-parity.json).

**Runs and records.** The five matched wave runs and 25 impact continuations used 0.379 and 0.731 allocated CPU-hours, respectively, on the local arm64 machine. Build, instrument checks and suite jobs are additional. The wave and impact archives preserve the inputs, solvers' output, reconstruction scripts, verification reports and 369 file checksums. [Wave verification](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/waves/wave-verification.json) · [Impact checksums](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/impact/SHA256SUMS).

Commit `98c01a500` contains the verified source patch (SHA-256 prefix `0fdec70faa87`) tested against `7fd81048c`. All 66 active tests in the three affected test files passed. The complete CTest run passed 90 of 93 entries with zero skips. The three failures were the tetrahedral pressure-control tests above. With the final build, the 32-cell low-viscosity wave reproduced all 512 accepted times and 128 VTK files bit for bit. The 18.75 mm half-step impact replay reproduced all 56 accepted times and both ranks' complete endpoint histories through 0.470 s bit for bit. [Final verification and hashes](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/build/verified/verification.json) · [Source patch](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/build/verified/source.patch) · [Full CTest report](/home/groups/amarsden/zsexton/free-surface/simplex-metric-20261125/build/verified/ctest-results.xml).

**Follow-up.** The [manufactured pressure and corner tests](#814-manufactured-traction-and-corner-transport-2026-11-25) measure the consequences of the pressure-control score and separate interface transport from reconciliation in a prescribed velocity field. The full-release history and the high-Reynolds-number wave energy budget remain open.

### 8.14 Manufactured traction and corner transport (2026-11-25)

**Pressure on the original FS14 cut.** We tested the original operator at `7fd81048c` and the invariant metric at `98c01a500` on the same oblique plane in the 2 m cube. Each native Backward Euler assembly started from exact previous velocity, with a uniform acceleration and an affine pressure field. The generated interface carried prescribed pressure. An independent clipping and quadrature calculation supplied the loads on the six outer faces. We solved the constrained mixed system from zero, with natural traction as its sole pressure datum. The 54 combinations covered 2, 3 and 4 cells per cube edge, time steps from 0.025 to 0.2 s, and different pressure offsets and slopes. Maximum absolute errors were 2.2 × 10⁻¹⁵ m/s in nodal velocity, 1.3 × 10⁻¹⁴ Pa in nodal pressure and 1.5 × 10⁻¹⁵ m³/s in any face flux. Raising the imposed pressure by 1 Pa changed every pressure by 1 Pa to within 8.0 × 10⁻¹⁵ Pa. Omitting the outer tractions produced at least 0.043 m/s velocity error in the positive-pressure controls. The manufactured fields are exactly representable on these meshes. [Patch results and independent volume and pressure checks](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/cut/verification.json) · [Independent clipping and solves](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/cut/analyze.py).

A second solve applied a spatially uniform 0.001 s⁻¹ source to the discrete continuity equation. Both operators delivered the imposed net flux. The invariant metric produced a 20–28% larger change in volume-mean pressure across the 12 mesh and time-step pairs. At Δt = 0.1 s the original/invariant pressure changes were 0.00470/0.00599 Pa on the coarsest mesh and 0.00161/0.00193 Pa on the finest. At fixed mesh the pressure sensitivity increased as the step shortened. This gives a measurable consequence of the weaker constant-pressure control in §8.13. The three FS14 limits still apply. [All perturbation and flux measurements](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/cut/patch-results.csv) · [Pressure response across the twelve pairs](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/cut/mean-pressure-response.png).

**Transient pressure and velocity.** A second manufactured Stokes problem used the production generalized-α time loop and traction on all five wet exterior faces and the horizontal generated interface of a partially filled cube. Independent integration checked six individual face fluxes, the pressure at its algebraic stage and velocity at the accepted endpoint. In 32 runs with 276 accepted steps both metrics recovered the absolute pressure datum. Shifting the imposed pressure by 3.75 Pa changed wet-node pressures by 3.75 Pa to within 4.5 × 10⁻¹⁵ Pa. Across the unshifted three-by-three sweep the largest net flux magnitude was 8.4 × 10⁻¹⁶ m³/s. At Δt = 0.025 s the invariant metric's velocity L2 errors were 0.03161, 0.01310 and 0.002143 on meshes with 2, 4 and 8 cells per edge. Pressure L2 errors were 0.01417, 0.006194 and 0.001020. At fixed finest mesh, shortening Δt from 0.1 to 0.025 s increased both errors. Spatial convergence and the exact pressure shift coexist with the pressure sensitivity measured on FS14. [Study inputs](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/traction/stokes_cut.cpp) · [Errors by mesh and step](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/traction/final-errors.csv) · [Offset and ordering controls](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/traction/paired-controls.csv).

At h = 0.25 m and Δt = 0.025 s, we changed one coefficient at a time. The divergence penalty uses the metric trace and the momentum stabilization time scale. The rows below use identical physical time steps, forcing and boundary data.

| Coefficients used in the manufactured test | Velocity L2 error | Pressure L2 error | Divergence L2 norm |
|---|---:|---:|---:|
| Original | 0.01135 | 0.005556 | 0.03831 |
| Invariant metric | 0.01310 | 0.006194 | 0.03482 |
| Invariant trace only | 0.01310 | 0.006195 | 0.03481 |
| Invariant momentum time scale only | 0.01135 | 0.005555 | 0.03832 |
| Invariant metric, divergence coefficient held at its Δt = 0.1 s value | 0.006286 | 0.004126 | 0.04997 |

The metric trace accounts for most of the change between the original and invariant operators on this field. Holding the divergence coefficient fixed shows the tradeoff directly. The stronger penalty reduced divergence and increased the velocity and pressure errors. The modified coefficients were used only in these experiments. [All 35 Stokes runs, input hashes and coefficient controls](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/traction/campaign-summary.json) · [Matched results](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/traction/final-errors.csv).

**Wall and floor transport.** The manufactured slip field has constant divergence zero and strains the corner at ±8 s⁻¹. Its exact floor gap and wall height are `g(t) = g₀ exp(−at)` and `h(t) = h₀ exp(at)`. A close interface starts with a 2.30 mm gap and an 18.20 mm wall height. The 132 application runs took 2,200 accepted steps and included straight and curved interfaces, two strain signs, time and mesh refinement, two triangulations, and two level-set representations of the same curve. The affine control stayed within 0.0081 mm at Δt = 1.25 ms. On the 20 mm mesh at positive strain, the curved interface missed the exact wall height at 25 ms by −10.65 mm. On the 0.625 mm mesh its final floor and wall errors were +0.0036 and +0.0449 mm. Reversing the strain gave −0.0001 and −0.0822 mm on that mesh. Reversing the physical triangle diagonals at 10 mm changed the final wall height from 21.880 to 16.876 mm against the exact 22.230 mm. At 20 mm, positively rescaling the level-set field while preserving the continuous zero curve and both wall traces reduced the final wall error to −0.617 mm. [Mesh and step results](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/corner/corner-runs.csv) · [Endpoint trajectories](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/corner/corner-endpoints.png) · [Native regression in `46066180c`](../Code/Source/solver/FE/Tests/Unit/LevelSet/test_LevelSetTransport.cpp).

Reconciliation was also run in isolation on 1,600 pairs of exactly transported nodal fields. On the first 1.25 ms step at 20 mm, raw transport missed the floor and wall by +0.0164 and −0.914 mm. After reconciliation the errors were +0.0402 and −0.379 mm. With exact nodal inputs, the same correction moved the exact endpoints by −0.0034 and −0.0275 mm as it corrected a −0.0401 mm² discrepancy in the interpolated P1 area. On the finest mesh this wall displacement stayed below 0.0013 mm in every positive-strain pair. Both stages can move the endpoints, and conserving the P1 area supplies no independent condition on either endpoint. The solver reached its eight-iteration cap on 223 of 1,600 application reconciliations and 167 of the exact pairs. The comparisons include the fields it returned on those steps. The measured sensitivity to mesh size, orientation and level-set representation makes local refinement at the actual impact corner the next experimental check. [Native and independent stage checks](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/corner/corner-verification.json) · [Exact-interpolant comparisons](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/corner/exact-interpolant-isolation.csv) · [Transport and reconciliation tests](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/corner/siblings-test.json).

**FE geometry and assembly.** Commit `658612ff5` fixes two general mapping errors. On a line or surface embedded in a higher-dimensional mesh, the assembler built the Jacobian from the ambient dimension. It now takes the tangent columns from the reference cell dimension and completes the local frame. A second error affected threaded mixed blocks on non-affine first-order cells. The worker reused the inverse Jacobian at the first quadrature point and omitted mapping curvature in basis Hessians. Some field gradients also depended on which cell the assembler had visited previously. On tilted bilinear trapezoids the weak first-derivative error fell from 0.335 to 5.1 × 10⁻¹⁴, and the mixed second-derivative error from 0.723 to 2.7 × 10⁻¹⁴. Eight analytical tests cover embedded segments, triangles, curved lines and surfaces, moving coordinates and mixed blocks. Six ordinary full-dimensional controls retained all 142 source and stiffness entries bit for bit. The assembly suite passed 818 active tests, geometry passed 343 and threaded assembly passed 13. Two- and four-rank assembly suites also passed. The dam-break meshes use planar, full-dimensional triangles. [Assembler and mappings](../Code/Source/solver/FE/Assembly/StandardAssembler.cpp) · [Regression tests](../Code/Source/solver/FE/Tests/Unit/Assembly/test_StandardAssembler.cpp) · [Assembly, MPI and full-dimensional controls](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/embedded/verification.json).

Two additional mapped-cell checks identified omissions in commit `658612ff5`. When moving reference or current geometry selected the general cell loop, a mixed container passed directly to the assembler could silently evaluate only its first block. On an interior facet shared by a trapezoid and an affine rectangle, the minus-side gradient could inherit the plus cell's mapping. Commit `26badf3c2` expands each active mixed block with its own DOF maps and the parent's integration rule, and takes each field derivative from the owning cell's quadrature-point mapping. The moving test covers both composite kernel types on 256 tilted triangles at one and two threads, including an integrated fifth-degree load. The facet test checks both cell orderings. Before the fix the two nodal loads on the affected side were 1.6830 and 2.1830 against 1.5 for each. Both tests pass, along with all 820 active cases in the FE assembly executable. [Mixed blocks, facet gradients and the quadrature control](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/embedded/moving/verification.json).

**Named loads on cut cells.** The prescribed-traction study exposed an independent FE binding error. Six named functions supplied the body acceleration and tractions. On a representable transient patch, the original binding produced maximum wet-node velocity and pressure errors of 0.953 m/s and 0.0560 Pa. Entering the same functions directly as expressions of time recovered the exact fields. Registering thirteen unused names ahead of the original six also reduced their errors to roundoff. The first thirteen numerical parameter slots were shared with cell-local geometry quantities. This affected interpreted and compiled evaluation. D18, D38 and the Lobovský replay use constant atmospheric pressure. [Matched unshifted names](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/traction/diagnostics/slots/pad0.csv) · [Same functions after thirteen unused names](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/traction/diagnostics/slots/pad13.csv).

Commit `07e419349` gives resolved parameter names their own numerical range while preserving existing positional indices. Each cut rule supplies its geometry data, and stored named expressions can bind to their current values on subsequent setup calls. Tests cover ordinary interior facets, simultaneous cut measures and named loads, late snapshots, repeated setup, and the monolithic tangent and residual. Replacing only the corrected monolithic object with its predecessor fails the rebind test. All 13 cases in the parameter-registry test file and all five active Navier–Stokes manufactured tests passed. Six eight-step physical replays compared the named and direct time expressions on the rebuilt solver. Their largest wet-node differences were 2.7 × 10⁻¹⁵ m/s in velocity and 1.8 × 10⁻¹⁵ Pa in pressure. The representable case recovered analytical velocity and absolute stage pressure within 3.0 × 10⁻¹⁵ m/s and 1.4 × 10⁻¹⁵ Pa. [Parameter regressions and before/after evidence](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/traction/registry-summary.json) · [Manufactured traction regression](../Code/Source/solver/Physics/Tests/Unit/test_NavierStokesVMSManufactured.cpp) · [Final physical replay and binary hashes](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/build/stokes/verification.json).

**Integrated verification.** The final source revision `07e419349` was tested with a dependency-based native rebuild of 508 translation units and 33 linked executables, including the checkpoint observer. The full CTest run passed 90 of 93 entries with zero skipped entries. The three failing tests were the fixed-cut, three-mesh and persistent moving-cut FS14 pressure-control checks identified in §8.13. The experimental limits remain in force. All 229 Python checks for SPHERIC scoring, the capillary-wave verifiers and the open-vessel decks passed. The low-viscosity wave reproduced 512 accepted times and 128 VTK fields bit for bit. The 18.75 mm half-step Lobovský replay reproduced 56 accepted times and both ranks' complete endpoint histories through 0.470 s bit for bit. Consequently the lowest wall transducer still missed the measured impulse of 105.43 Pa·s in the 0.450–0.470 s window. The campaign used the local arm64 machine. The 69 recorded Slurm jobs and array tasks, including builds, diagnostic attempts and repeated verification, used 4.50 allocated CPU-hours. [Final source, CTest failures and replay hashes](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/build/verification.json) · [Full CTest report](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/build/ctest-results.xml) · [Python benchmark tests](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/build/python-regressions.xml) · [Local compute accounting](/home/groups/amarsden/zsexton/free-surface/traction-corner-20261125/build/compute-accounting.json).

**Next experimental run.** Repeat the Lobovský window with local refinement around the floor, wall and P1 footprint. Hold the release history, time step and physics settings fixed. Evaluate the floor gap and lowest wet-wall height after transport and after reconciliation, then integrate pressure over the wetted sensor footprint on the experimental clock. This tests whether the mesh sensitivity measured in the manufactured corner is present in the impact. For the separate 3D stability issue, use the measured divergence-versus-field-error tradeoff when testing a fluid-formulation change against the original FS14 criteria.

---

### 8.15 Benchmark campaign at `fb088bad4` (2026-12-23)

The full benchmark set and the gate set G1–G15 of the validation plan were run on `amarsden` (x86, `x86-64-v3` JIT) with
the binaries of `fb088bad4`. The driver is the benchmark-set mode of
`tests/cases/fluid/open_vessel_free_surface/unfitted_level_set/run_validation_matrix.py`, with the sets in
`tests/cases/fluid/free_surface_benchmarks/benchmark_sets.json`. Raw outputs are on Sherlock scratch until the results
are accepted.

- **Reproduced the October records.** These are tank at rest, linear sloshing (2.4e-5 at L/h = 64) and the static drop
  (3.29e-5 and 2.99e-5 at R/h = 32, orders 2.18 and 2.08). Also:
  - the sessile drop at 60° (0.0043° at R/h = 32, 0.0040° at 64: R/h = 64 shows a floor near 0.004°, not further
    convergence) and at 120° (0.017° at R/h = 32);
  - Ren–E (RMS ≤ 2.5%), under generalized-α and backward Euler;
  - the fitted ALE trio and the impermeable-wall advection (rate 2.1);
  - capillary rise L10 + L20 (0/691 outside, RMS 0.039 mm; two levels, not qualifying).
  - KEPT.
- **The phase-transport release matrix.** 17 of 18 points pass. The 32³ and 64³ Enright errors at CFL 0.125 equal those
  of the August campaign (job `53893584`, `0840e4d4e`) to every printed digit. The 3D-128 point at CFL 0.125 needs
  about 35 h, more than its 24 h envelope. The envelope is re-frozen at 72 h (owner decision FV8 (b): it caps hardware
  time, not accuracy), and the 18 points are rerun under the re-frozen matrix. If the 128³ error again equals
  August's 0.00644763, the 64³-to-128³ order is 0.785 < 0.8 and the release fails on the Enright spatial study, as
  in August. OPEN (FV8; pending the rerun).
- **Capillary wave and oscillating drop.**
  - The capillary wave fails its Δt criterion at λ/h = 64: damping 0.32% at dt and 5.47% at dt/2.
  - The oscillating drop fails its damping order (0.40% at R/h = 16, 0.61% at 32).
  - With the kinematic reconciliation off, the wave's damping is 0.16% and 0.14%, and the Δt criterion passes. The
    accepted-step reconciliation adds damping per step. FAIL → FV5, merged into the FD6b reconciliation rewrite (§2.1).
- **The 120° sessile drop at R/h = 64** (8 ranks) stops at step 34 on a kinematic candidate rejection (defect 8.1e-10,
  tolerance 1.4e-13), the 3D failure mode, now seen in 2D. OPEN (FD6b).
- **The carried material interface.** It stops on the tank deck in step 1 ("unrepresentable planar material segment")
  and hangs on the sloshing decks after 2–5 steps. OPEN (FV2).
- **Quad4.** The 2 × 2 flat deck is refused at setup, because no rooted cell is left for small-cut aggregation. The tilt
  settling misses its intercept (0.035 > 0.02). The sloshing errors grow from 32 to 64 cells at the generator's step.
  FS-16 static wetting at n16 still misses 5° at 90° and 120° (6.10°, 6.50°). OPEN (FV1 flat deck, FV6 tilt settling,
  FV7 sloshing, FV3 FS-16 n16).
- **Harness and coverage.** G14's droplet mirror is vacuous, because the deck has no surface tension (FV4). The physical
  two-fluid benchmarks have no deck (FV9). OPEN.

## 9. State inventory

Recorded on 2026-09-29. Re-check before acting.

| Item | Location / identity | State |
|---|---|---|
| Authoritative branch | `origin/issue-449-modern-mesh-core` at `fc56527` (2026-09-21) | Clean; latest WP-4 commits |
| Home checkout | `/home/users/zsexton/svMultiPhysics`, branch `issue-449-modern-mesh-core` | Synchronized with origin on 2026-09-29. The 53 previously uncommitted files were committed (§5 M0), and this tracker plus the document cleanup were committed on top. Still untracked, and deliberately left out: the WP-10 static-drop matrix, runner and test (`tests/cases/fluid/free_surface_wp10_static_drop_matrix.json`, `tests/cases/fluid/run_free_surface_wp10_static_drop_qualification.py`, `tests/test_free_surface_wp10_static_drop_qualification.py`) and the generated `svmp_fe_jit_dumps_tests_basis_baking/` directory. |
| WP-4 worktree "W" | `/scratch/users/zsexton/wp4-application-regression-fixes-20260902` | **Removed 2026-09-29.** Its uncommitted work is archived in `/home/groups/amarsden/zsexton/svMultiPhysics-archives/wp4-worktree-20260929/` (D8). |
| Latest WP-4 checkpoint | `/scratch/users/zsexton/wp4-continuation-20260921-szBnNq/checkpoint.md`; `W/.superpowers/sdd/.../delegation-checkpoint.md` | Paused; no live jobs |
| Other run roots | `/scratch/users/zsexton/wp4-continuation-20260906`, `wp4-conditioning-20260914-jpcnJX`, `wp4-delegation-briefs-20260905-Z6OoSG`, `free-surface-refactor-20260904-905239de` | Historical |
| Scratch volume | About 380 `wp4-*` and about 740 `wp*` / `free-surface*` entries under `/scratch/users/zsexton` | **Subject to the 90-day purge** (oldest 2026-08-25, so from about 2026-11-23). Copy anything to keep to `$GROUP_HOME` (`/home/groups/amarsden`) or Oak (`/oak/stanford/groups/amarsden`). |
| Baseline worktree | `/scratch/users/zsexton/svmp-baseline-fef0d02f/` (`source/` is a detached worktree of the home repository at `fef0d02f`; `build/`, `logs/`, `jobs/`) | Build and test baseline for M1; job `45961287` |
| Scratch results archive | `/oak/stanford/groups/amarsden/zsexton/svMultiPhysics-archives/free-surface-scratch-results-20260929/` | 28,665 result files from the Aug–Sep free-surface scratch directories (172 MB compressed) |
| Sync backups | `/scratch/users/zsexton/sync-backup-20260929/` (patches of the pre-rebase commits, the obsolete untracked capability-ledger copy, syntax-check logs); local branch `pre-sync-backup-20260929` | Temporary; delete once the pushed state is confirmed |
| Local branches | `free-surface-architecture-20260904` (`ae11dae`, 1 commit not in origin); `wp3-v5-qualification`, `wp3-v6-qualification` (merged); `issue-604`, `performance/solver-efficiency-review` (unrelated) | — |
| Reference text | Gross & Reusken, *Numerical Methods for Two-phase Incompressible Flows* (2011): `/home/users/zsexton/wp4-references` (a PDF without an extension) | Kept outside Git |
| Tooling note | System git 1.8.3 cannot operate the W worktree; use `/share/software/user/open/git/2.45.1/bin`. LFS objects need `git-lfs` 2.4.0 from `/share/software/user/open/git-lfs/2.4.0/bin`. | — |

---

## 10. Document index

Progress is maintained in §§2, 4, 5 and 8. The references below give the equations, input contracts, reproducible case definitions and evidence behind those entries. Historical status statements in a design or run record describe its dated revision.

### 10.1 Method and contract references (R)

The WP-3/WP-7, WP-5, WP-7, WP-8, WP-9 and WP-10 qualification matrices name their method or architecture file by path. Several benchmark tolerance files also cite specific measurements in §9 of the semi-implicit surface-tension note.

| Subject | Reference and scope |
|---|---|
| FE level set and Navier–Stokes boundary terms | [FE level-set services](../Code/Source/solver/FE/Docs/LevelSet.md) and [Navier–Stokes free-surface forms](../Code/Source/solver/Physics/Docs/NavierStokesFreeSurface.md) |
| Surface tension | [Semi-implicit surface tension](free_surface_semi_implicit_surface_tension_design.md) derives the lagged normal increment approved in D13. Its §9 supplies the measurements used to set benchmark tolerances. [Discrete energy balance](free_surface_discrete_energy_balance_method.md) gives the surface and Young energies, KKT conditions and static-initializer rationale. |
| Wetting and conservative transport | [WP-5 contact-line contract](free_surface_wp5_contact_line_architecture.md) covers sign, frame, prescribed angle, Ren–E and dissipation. [Conservative phase transport](level_set_conservative_phase_transport.md) specifies the P1 indicator and flux correction. |
| Cut stability | [WP-7 combined P1 method](free_surface_wp7_combined_p1_method.md) covers aggregation, facet jumps and node crossings. [WP-3/WP-7 Nitsche v3](free_surface_wp3_wp7_symmetric_nitsche_coercivity_method_v3.md) gives the accepted-state coercivity floor. |
| Energy and fitted ALE | [WP-8 energy accounting](free_surface_wp8_geometry_energy_architecture.md) specifies the outer iteration and energy channels. [WP-9 fitted ALE](free_surface_wp9_fitted_ale_architecture.md) specifies boundary-local kinematics and accepted-stage provenance. |
| Two-fluid scope | [WP-10 discrete method](free_surface_wp10_two_fluid_method.md) and [physical capability boundary](free_surface_wp10_physical_capability_boundary.md) |
| October refactor design (D42) | Three studies at `e7080344` give the [Navier–Stokes formulation and option contracts](free_surface_refactor_20261019/formulation_design.md), [FE services and staged migration S0–S13](free_surface_refactor_20261019/infrastructure_design.md), and [level-set ownership and moves C1–C4](free_surface_refactor_20261019/levelset_placement.md). These supersede the September target where the designs differ. §5 MR records what landed and its verification. |
| Configuration design (D47) | The [inventory summary and column definitions](free_surface_configuration_20261021/inventory_summary.md), [machine-readable inventory](free_surface_configuration_20261021/inventory.tsv) and [schema and profile proposal](free_surface_configuration_20261021/reduction_proposal.md) describe the `490f03aa` baseline. D47, D52, D60 and D62 record the adopted choices and revisions. |
| Navier–Stokes technical handoffs | [Composition refactor](navier_stokes_composition_refactor.md) documents API behavior, ordering and preservation checks. [Formulation contracts](navier_stokes_formulation_contracts.md) records the disposition of all 26 reviewed helpers. Outcomes are in §§8.8–8.9. |
| Mesh-motion infrastructure for M5 | [Formulation guide](mesh_motion_math_first_formulation_guide.md), [ALE data and coupled displacement](plan_ale_mesh_motion_data_and_coupled_displacement.md), [mesh-motion formulations](plan_mesh_motion_math_first_formulations.md) and [moving-mesh infrastructure](plan_moving_mesh_infrastructure.md) |
| Experimental high-order geometry | [Curved implicit quadrature](plan_high_order_curved_implicit_level_set_quadrature.md) and [geometry completion](plan_high_order_implicit_geometry_completion.md) |
| Historical qualification evidence | [Frozen record catalog](#105-frozen-qualification-records) with the exact outcomes, claim limits and source revisions |

### 10.2 Case definitions (C)

- The [benchmark suite](../tests/cases/fluid/free_surface_benchmarks/README.md) and its case READMEs document setup, analytic references, tolerances, run commands and per-resolution measurements. Record the milestone verdict in this tracker.
- The [moving free-surface case definitions](moving_free_surface_validation_cases.md) and the [open-vessel case directories](../tests/cases/fluid/open_vessel_free_surface/) give the geometry, gauges and comparison protocols for the literature cases. §8.2 records the June SPHERIC outcomes.
- The [WP-5 capillary-rise reference](../tests/cases/fluid/free_surface_wp5_capillary_rise_reference.json) pins the comparison data used by M4.

### 10.3 Removed (H) and suspended (S) documents

The September cleanup removed 26 historical documents on 2026-09-29. Commit `fc565279` still contains every one of them; retrieve one with, for example:

```bash
git show fc565279:Documentation/free_surface_boundary_unfitted_audit_20260720.md
```

Frozen qualification records, matrices and runners that name these paths were left unchanged; they describe the historical inputs of their runs.

| Document (under `Documentation/` unless noted) | Key | One-line summary |
|---|---|---|
| `unfitted_level_set_free_surface_qualification_log_20260522.md` | H | May bring-up log (W2/W3/W4/W6 gates); §8.1 |
| `unfitted_level_set_free_surface_bc_remediation_outline_20260526.md` | H | F1–F5 and workstreams A–G; checklist ticked but gaps remained |
| `open_vessel_free_surface_remaining_test_case_issues_20260526.md` | H | 05-26 sweep triage; all boxes unchecked and stale |
| `open_vessel_free_surface_{active_pressure_support_rank_guard, cut_context_transition_audit, linear_pressure_cut_volume_patch, newton_pressure_residual_diagnostic, pressure_constraint_coverage_diagnostic, pressure_row_contribution_diagnostic, pressure_stabilization_contribution_audit, pressure_update_guard_diagnostic, supportfix_replay_audit, test02_test10_root_cause_report, vms_pressure_path_control}_20260605.md` (11 files) | H | Test02/Test10 pressure-jump diagnostics; §8.2 |
| `d18_d38_spheric_test05_validation_root_cause_20260610.md` | H | Transient ghost-penalty calibration; profile error classes |
| `plan_ghost_penalty_eigen_calibration_20260611.md` | H | Eigen penalty failed → aggregation; sparsity bug; §8.2 |
| `plan_aggregation_band_churn_phi_coupling_investigation_20260612.md` | H | MPC state distribution, stale span, island pins |
| `plan_level_set_fe_library_migration.md` | H | Migration complete (Phase 17 partly open → M1) |
| `free_surface_level_set_review_20260713.md` | H | FS-01 to FS-16 review; source of the 07-17 static and wave numbers; §8.3 |
| `free_surface_boundary_unfitted_audit_20260720.md` | H | Master audit, 2,386 lines. FSR, AD, WP and Q definitions remain reference IDs (§7); its 85 checkpoint entries are history (§8). |
| `free_surface_local_commit_architecture_audit_20260720.md` | H | ARC-01 to ARC-15; succeeded by the refactor plan |
| `free_surface_q0_harness_provenance_architecture.md` | H | Q0 harness; eight exits open |
| `free_surface_wp3_wp7_symmetric_nitsche_coercivity_method.md`, `..._v2.md` | H | Superseded by v3 |
| `free_surface_refactor_job_ledger_20260904.md` | H | Refactor jobs (it still listed job `42161975` as running; that job completed on 2026-09-05) |
| `tests/cases/fluid/open_vessel_free_surface/unfitted_level_set/linear_sloshing_2d/LEVEL_SET_FREE_SURFACE_SUPPORT_STATUS.md` | H | 05-17 support status; stale on stabilization |
| `plan_wp4_balanced_force_completion_20260903.md` | H (removed after D2, D3 and D8; retrieve from `5b46da55`) | Unfiltered-KAG completion plan; Tasks 1–3 done, Task 4 blocked |
| `goal_wp4_conditioning_to_qualification_20260914.md` | H (removed after D2, D3 and D8; retrieve from `5b46da55`) | Conditioning/double-double goal; stopped by D8 |
| `W/Documentation/wp4_qualification_gate_contract_20260906.md` (untracked, W only) | H | V3 gate contract; retired by D1; archived under D8 |

Both suspended plans were removed on 2026-09-29 after D2, D3 and D8 were adopted. Commit `5b46da55` is the last one that contains them.

On 2026-11-24 four more files were consolidated. Commit `5d75d4df46b7` contains the complete versions immediately before this cleanup. For example, `git show 5d75d4df46b7:Documentation/free_surface_capability_ledger.md` retrieves the original ledger.

| Retired file under `Documentation/` | Where its content lives |
|---|---|
| `free_surface_capability_ledger.md` | §2.1 owns capability status, §8.10 preserves the November wall-advection result and §10.5 carries all 20 frozen records with revisions and claim limits. |
| `free_surface_architecture_refactoring_plan_20260904.md` | §8.6 records the R0–R2 baseline and extractions. D7 and D42 explain the change of direction. §5 MR records the implementation under the October design. |
| `free_surface_refactor_20261019/README.md` | §10.1 links all three D42 design studies. §5 MR retains the verification rules. |
| `free_surface_configuration_20261021/implementation_plan.md` | D47 and its successors record the parameter decisions. §5 MR carries the P0–P6 history and G0–G5 comparisons. §10.1 links the inventory and schema design. |

### 10.4 Known stale statements

The traveling-interface MMS case README still describes the retired velocity ghost penalty. The case and its June refinement runs are identified in §5 M1 and §8.2.

On 2026-09-29 the following were corrected in
`NavierStokesFreeSurface.md` and `LevelSet.md`:

- the default unfitted capillary form, which is `SurfaceStress`;
- the removed level-set contact-angle penalty;
- optional prescribed-angle slip;
- the sharp wetted-wall operator;
- the 3D `LinearCorner` interface order, which is 2;
- the capillary-curvature contract.

Add new entries here when a document is found to disagree with the code.

### 10.5 Frozen qualification records

The September R0 inventory reviewed solver source `0d77e6cd`. Each row below preserves the outcome, scope and source revision of its own run. Read later physical benchmark outcomes in §2.1. For example, the WP-9 row covers an operator prerequisite, and the 2D fitted benchmark results are recorded under M5.

| Area and record | Exact outcome | Permitted claim and boundary | Recorded source revision |
|---|---|---|---|
| [WP-0 configuration](qualification_logs/free_surface_wp0_configuration_20260720_ffef62d3/record.md) | `PASS` | Configuration containment for 24 predeclared tests; the record explicitly included hashed local supplemental build inputs. | `ffef62d3bd7af3f125074297d6f98c81e3cd916f` |
| [WP-1 extension](qualification_logs/free_surface_wp1_extension_20260720_398a2477/record.md) | `PASS` | WP-1 closure only; two phase points do not qualify Q3 or D18/D38 horizons. | `398a24773be4c2e757aa642ce642a029f8be1381` |
| [WP-2 geometry v1](qualification_logs/free_surface_wp2_geometry_20260720_c1ffec1f/record.md) | `FAIL_METHOD` | Retained failed method epoch; never a tolerated success. | `c1ffec1f7e81e0e3784ae91a890c8f53929de0b0` |
| [WP-2 geometry v2](qualification_logs/free_surface_wp2_geometry_20260720_b6c60d9f/record.md) | `PASS` | Earlier WP-2 closure epoch; later physical gates remain separate. | `b6c60d9f0bd6ec169bc4e7fee420fa6802d2715d` |
| [WP-2 geometry v4](qualification_logs/free_surface_wp2_geometry_20260722_5cf65650/record.md) | `PASS` | Current authoritative-geometry WP-2 closure; no force-balance, wetting, transport, stability, or release closure. | `5cf65650f93faf8d6f4c264ca50d03c70daea373` |
| [WP-3 sharp boundary v2](qualification_logs/free_surface_wp3_sharp_boundary_20260725_9f7e2ded/record.md) | `PASS` | Low-level prerequisite including coupled RCR/RCRCR routing; did not close WP-3. | `9f7e2deda9eb897edf3634cc90210b8f437e9ded` |
| [WP-3 sharp boundary v6](qualification_logs/free_surface_wp3_sharp_boundary_v6_20260826_a73c77f4/record.md) | `PASS` | Closes FSR-16 and WP-3 only in the one-phase affine C0 P1 `LinearCorner` envelope. | `a73c77f44ac1741df730dc4102ac938b9b1b6922` |
| [WP-3/WP-7 Nitsche v2](qualification_logs/free_surface_wp3_wp7_nitsche_coercivity_v2_20260818_e9ae9f82/record.md) | `PASS` | Finite aggregate-trace prerequisite; no uniform method coercivity bound or WP-7 closure. | `e9ae9f8211ff8cac59bf9e128bfcd461ebeb7ff8` |
| [WP-3/WP-7 Nitsche v3](qualification_logs/free_surface_wp3_wp7_nitsche_coercivity_v3_20260824_cb6cf91a/record.md) | `PASS` | Accepted-state `c*=0.25` floor for the supported Navier--Stokes viscous/Nitsche subform; no WP-7 or Q1 closure. | `cb6cf91a090414eef020e3c30924b0b30570ed27` |
| [WP-5 compiled-kernel parity](qualification_logs/free_surface_wp5_specialized_kernel_parity_20260830_41361402/record.json) | `PASS_PREREQUISITE_NONCLOSURE` | Baked-geometry and term-weight cache parity only; capillary rise, physical Ren--E convergence, WP-5, and Q4 remain open. | Split geometry `a7298ace2a3700c72cc5f1fd0ad1043e84df3abf`; term-weight cache `1f590caa943537489222fc3367623c26319c447a` |
| [WP-8 residual work](qualification_logs/free_surface_wp8_residual_work_20260830_41312481/record.json) | `PASS_PREREQUISITE_NONCLOSURE` | Seven-channel accepted-stage residual-work prerequisite. | Parent `3ee5556efe90d0dc2c10557660c67b802f93824b` |
| [WP-8 rejected attempt](qualification_logs/free_surface_wp8_rejected_attempt_20260830_41333499/record.json) | `PASS_PREREQUISITE_NONCLOSURE` | Rejected-attempt ordering, rollback, and zero accepted contribution; no topology-jump energy qualification. | Implementation `646e947d0ce18407b0dc70f1b9783bd8978b1179` |
| [WP-8 complete connector](qualification_logs/free_surface_wp8_complete_energy_connector_20260830_41319348/record.json) | `PASS_PREREQUISITE_NONCLOSURE` | Narrow fixed-topology one-phase Backward-Euler connector; physical complete-energy record was not executed. | Parent `0fca222c04978727c6b4c1cf76132703e2b8f3ce` |
| [WP-8 exact-node topology](qualification_logs/free_surface_wp8_exact_node_topology_20260902_41703398/record.json) | `PASS_PREREQUISITE_NONCLOSURE` | Exact topology-change detection and exact rollback. Its centered circular-drop trace is an expected rejection with zero accepted steps, not static-drop qualification. | Early rejection `002dad1ba7f744f48b3f341c360b3fd76811f6a9`; rejection evidence `f7721f484bc9b626f2143190aeb7a079cda3d260`; exact-node regression `478b6dcf79b952425a5c976d156d13393c565945` |
| [WP-9 fitted ALE](qualification_logs/free_surface_wp9_fitted_ale_prerequisite_20260830_41333535/record.json) | `PASS_PREREQUISITE_NONCLOSURE` | Clean 32-test schema-2 prerequisite plus velocity-projection telemetry; no fitted physical campaign. | Clean matrix source `6213ef09988a1e364a62ab20d5cd174c57da49f6` |
| [WP-10 core boundary](qualification_logs/free_surface_wp10_capability_boundary_v5_20260901_41545273/record.json) | `PASS` | Categorical `staged_two_fluid_capability_boundary`; no two-fluid physical, WP-10, FSR-08, or Q7 closure. | `1d1a4e96e49541ab5f884371c5ca1ac3c80be94b` |
| [WP-10 constant state](qualification_logs/free_surface_wp10_constant_state_v2_20260901_41571517/record.json) | `PASS` | Exact stationary planar constant-state prerequisite only. | `0ec52a795eeab515302ab261357b678d9a1369bd` |
| [WP-10 pressure jump](qualification_logs/free_surface_wp10_pressure_jump_v1_20260901_41581461/record.json) | `PASS` | Exact stationary planar prescribed-pressure-jump prerequisite only. | `fed44f91f0e7aca24ec49ed499dc06d738e994f0` |
| [WP-10 viscous jump](qualification_logs/free_surface_wp10_viscous_jump_v2_20260901_41628821/record.json) | `PASS` | One finite low-Courant stationary affine planar viscous-traction-jump prerequisite only. | `33fdb6ac23d6c9bd5df13344b868821d7f11fcbe` |
| [WP-10 hydrostatic](qualification_logs/free_surface_wp10_two_fluid_hydrostatic_v1_20260901_41658487/record.json) | `PASS` | Stationary planar two-fluid hydrostatic prerequisite only. | `42386f345c1c06ca501727e4fd532a27192790ac` |

D60 removed 40 tests for retired inputs in `0d5b9bec`. Historical references to those tests still appear in the WP-0 and WP-1 records, the WP-3/WP-7 Nitsche v2 and v3 test listings, and the Q0 harness, configuration, WP-1, WP-5 and WP-6 matrices. Those files preserve the inputs and test names used for their runs.

The July capillary-wave and prescribed-velocity wall-advection results in the original review lacked a source commit and retained payload in the R0 catalog. M3 records the later capillary-wave benchmarks and §8.10 records the wall-advection rerun. The untracked WP-10 static-drop inputs in §9 are prospective. The four stationary planar prerequisites above delimit the retained two-fluid evidence.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| `LinearCorner` | Production cut backend: a piecewise-planar interface from a P1 level set on simplices |
| `CutVolume` | Active-domain integration over the cut liquid sub-volume |
| Snapshot | `LevelSetGeometrySnapshot`: the single published cut geometry for assembly, constraints and diagnostics |
| SurfaceStress | Laplace–Beltrami capillary form `γ ∫ (I − n⊗n) : ∇v` on the generated interface |
| KAG | Kinematic area gradient: curvature recovered as `M⁻¹` times the φ-gradient of the discrete surface-plus-wall energy |
| Aggregation (AgFEM) | Small-cut DOFs constrained to extrapolations from well-supported root cells |
| Pressure facet jump | Ghost-penalty-type `[∇p]·[∇q]` term on cut-adjacent facets |
| Sampled vs minimized | Sampled: interface interpolated from an analytic shape. Minimized: nodal φ optimized to a discrete energy stationary point. |
| `Ca_sp` | Parasitic capillary number `μ max|u| / γ` |
| La | Laplace number `ρ γ D / μ²` |
| FSR / AD / WP / Q | Audit finding / architecture decision / work package / qualification gate (2026-07-20 audit) |
| M0–M8 | Milestones in this tracker (§5) |
| W | The WP-4 scratch worktree (§9) |

---

## 12. How to update this file

- **Status changes:** edit §2.1, tick the milestone box in §5, and add one dated bullet to §8 with the key numbers, the commit hash, and where the raw output lives. Two to five lines is the norm.
- **Decisions:** record them in §4 with a date and one sentence of rationale.
- **Tolerances:** set them before first use, in the milestone text. If a tolerance proves unrealistic, change it with a one-line justification rather than creating a new document or matrix version.
- **Evidence:**
  - a benchmark script and tolerance file under `tests/cases/fluid/free_surface_benchmarks/`;
  - the commit hash;
  - the results row here;
  - raw output for accepted milestones in group storage (not scratch).
  - Frozen, hash-bound qualification records are reserved for publication-grade studies (M8).
- **Time-box:** if an investigation passes about 3 working days without a physics-visible improvement, stop. Write the question and the options in §4 and decide before continuing.
- **Do not** create new status, plan or checkpoint documents for this work. Link detail documents from §10 if they are truly needed.
- **Commits:** keep the existing author/committer identity and the commit-message vocabulary scan used on this branch. Submitted jobs keep the begin/end/fail mail settings.
