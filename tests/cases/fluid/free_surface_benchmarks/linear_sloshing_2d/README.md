# linear_sloshing_2d

The first antisymmetric standing wave in a 2D rectangular tank, released from
rest with a small cosine displacement of the free surface. Gravity is the only
restoring force (zero surface tension). The unfitted level-set solution is
compared with linear theory over a three-level refinement study: the
frequency and damping rate of the free-surface mode amplitude, and
liquid-volume conservation (milestone M1 in
`Documentation/free_surface_program_tracker.md`).

It wraps the older regression case
`tests/cases/fluid/open_vessel_free_surface/unfitted_level_set/linear_sloshing_2d/`
(same mode and tank aspect ratio) into the benchmark convention, with two
changes explained below: free-slip walls instead of prescribed analytic wall
velocity, and a viscosity large enough for the damping to be measured.

The protocol was revised on 2026-09-30 for decisions D9 to D12 of the
tracker: the level set is advected with the PDE extension of the fluid
velocity (D9), space and time errors are studied separately (D10), the volume
criterion gates the maximum deviation over the run (D11), and the damping
error is gated at 5% (D12).  Since decision D35 (2026-10-10) the frequency
criterion, including its order check, and the damping criterion use the fit
of the modal amplitude of `cos(k x)` instead of the wall probe, which is now
reported only.  Since decision D36 (2026-10-11) the observed-convergence
requirements of the frequency criterion (strict decrease and minimum order)
are not gated when the spatial frequency error at every level is below the
error floor 1e-3 (0.1% of `omega_ref`); the 1% limit at `L/h = 64` still
applies.  The first protocol and its results are kept in "Results" below.

Files:

| File | Role |
|---|---|
| `generate_case.py` | writes `solver.xml`, the mesh with the initial fields, the wall faces and `case.json` (including the reference frequency and damping rate) for one level |
| `verify.py` | reads the solver output of the levels (of a carried run, its material part), fits frequency and damping, applies `tolerances.json` |
| `tolerances.json` | acceptance criteria and their sources, fixed on 2026-09-29, revised for D9 to D12 on 2026-09-30 (each time before the first run), for D35 on 2026-10-10 and for D36 on 2026-10-11 |
| `tests/test_free_surface_benchmark_linear_sloshing_2d.py` | checks of the two scripts on synthetic data |

## Physical setup

Nondimensional units: density `rho = 1`, gravity `g = 1` along `-y`, tank
length `L = 1`. With `L = 1 m` and `g = 9.81 m/s^2` the numbers below become
`omega0 = 5.33 rad/s`, `T0 = 1.18 s` and `nu = 1.57e-3 m^2/s`.

| Quantity | Value |
|---|---|
| Tank (background mesh) | `[0, 1] x [0, 0.625]` |
| Mean depth `H0` | `0.5 + 1/128 = 0.5078125` |
| Mode | `n = 1`, `k = pi/L`, `kH0 = 1.595` |
| Amplitude `A` | `0.005` (`kA = 0.0157`, `A/H0 = 0.0098`) |
| Kinematic viscosity `nu` | `5e-4` (`nu k^2/omega0 = 2.9e-3`; free-surface boundary layer `sqrt(2 nu/omega0) = 0.024`) |
| Initial state | `phi = y - H0 - A cos(k x)`, `u = 0`, and the linear pressure `p = rho g (H0 - y) + rho g A cosh(k y)/cosh(k H0) cos(k x)` (zero on the surface to second order in `A`), sampled on every vertex |
| Walls | free slip on left, right and bottom walls; dry top wall without condition |
| Exterior | void, `p_ext = 0`, surface tension 0 |

**Why `H0` is `0.5 + 1/128`.** The surface stays inside `H0 +- A =
(0.5028, 0.5128)`, which contains no vertex row at any level (rows are at
multiples of `1/64`). The interface therefore never passes through a vertex,
and the benchmark measures the wave rather than vertex-crossing events; those
are exercised by the dam-break cases. The gap between the band and the
nearest vertex row is 0.045, 0.09 and 0.18 cells at `L/h = 16, 32, 64`. The
interface sits at 0.125, 0.25 and 0.5 of its cell row, and at every level all
dry vertices of the cut cells are aggregated (their velocity and pressure
extrapolate the cell below).

**Why free-slip walls.** Linear standing-wave theory assumes impermeable slip
walls. The parser supports them on axis-aligned walls: a `Dir` condition with
`Value 0` and `Effective_direction` selecting the normal component (`1 0` on
the side walls, `0 1` on the bottom) constrains only the normal velocity
strongly, and the tangential traction is zero naturally. The corners get both
components. The potential-flow mode satisfies these conditions exactly: the
horizontal velocity `~ sin(k x)` vanishes on the side walls, the vertical
velocity `~ sinh(k y)` on the bottom, and the shear stress vanishes on all
three walls. There are no wall boundary layers. The older case prescribed the
analytic potential-flow velocity on the walls as time-dependent Dirichlet
data; that forces the tank at the analytic frequency and so cannot measure it.

**Why this viscosity.** The older case used `nu = 1e-8`, for which the
physical damping over four periods is 3e-6 of the amplitude and the measured
damping would be purely numerical. With `nu = 5e-4` the amplitude decays by
13% over the run, which is measurable, while `nu k^2/omega0 = 2.9e-3` keeps the
wave in the weakly viscous regime where the linear theory below applies.
Viscosity is a physical input of the case (P1).

## Reference solution (linear theory)

**Inviscid frequency** (Faltinsen and Timokha 2009):

```text
omega0^2 = g k tanh(k H0),   omega0 = 1.7009685,   T0 = 3.693887
```

**Viscous standing wave with free-slip walls.** Write `u = grad Phi +
curl(Psi e_z)` with `Phi = A1 cosh(k y) cos(k x) e^{st}` and
`Psi = B1 sinh(m y) sin(k x) e^{st}`, `m^2 = k^2 + s/nu`. Both satisfy the
free-slip conditions on `x = 0, L` and `y = 0` exactly. The linearized
kinematic, tangential-stress and normal-stress conditions at `y = H0` give the
dispersion relation

```text
D(s) = g k (S - beta) + s^2 C + 2 nu k^2 s C - 2 nu k m beta s coth(m H0) = 0,
S = sinh(k H0),  C = cosh(k H0),  beta = 2 k^2 S / (m^2 + k^2).
```

For `H0 -> infinity` it reduces to Lamb's deep-water relation
`(s + 2 nu k^2)^2 + g k = 4 nu^2 k^3 m` (Lamb 1932, art. 349); the tests check
this limit. `generate_case.py` finds the root `s = -gamma + i omega_d` by
complex Newton iteration from `i omega0 - 2 nu k^2`:

| Quantity | Value | Use |
|---|---|---|
| `omega_ref = Im(s)` | 1.7006229 (`omega0 (1 - 2.03e-4)`) | frequency reference |
| `gamma_ref = -Re(s)` | 9.5229e-3 | damping reference |
| Lamb estimate `2 nu k^2` | 9.8696e-3 (`gamma_ref / 2 nu k^2 = 0.9649`) | reported beside it |

The Lamb estimate is the dissipation of the irrotational mode. It is exact to
leading order in `nu` here because free-slip walls add no boundary layer; its
validity condition is `nu k^2/omega0 << 1`. The first correction comes from
the vorticity layer at the free surface and is
`-(1/sqrt 2)(nu k^2/omega0)^(1/2) = -3.8%` of `2 nu k^2` at this viscosity
(the exact relation gives -3.5%). The frequency shift from viscosity is
`-2.0e-4` relative.

**Limits of the reference.**
- Amplitude: the nonlinear frequency correction is second order in
  `kA = 0.0157`. The Tadjbakhsh and Keller (1960) coefficient at `kH0 = 1.60`
  gives about `-2.5e-5` relative; even an O(1) coefficient would stay below
  `3e-4`.
- Initial condition: the run starts from the inviscid mode shape at rest, not
  the viscous eigenmode. The difference is a weak vortical transient of
  relative size `O((nu k^2/omega0)^(1/2))` near the surface, which barely
  moves the surface.

## Discretization and fixed inputs

Every value is fixed for all levels (principle P1). The numerical constants
are the production values used in `static_drop_2d` (tracker section 6.1);
none was chosen for this case.

| Input | Value | Source |
|---|---|---|
| Mesh | affine `Triangle3`, diagonals alternating with cell parity (mirror-symmetric about `x = L/2`), `L/h = 16, 32, 64` (187, 693, 2,665 vertices); `--element Quad4`: the same vertices as square `Quad4` cells (below) | geometry choice |
| Free surface | `UnfittedLevelSet`, `Active_domain=LevelSetNegative`, `Active_domain_method=CutVolume`, `Generated_interface_geometry=LinearCorner`, `Surface_tension=0` | production unfitted path |
| Cut stabilization | pressure-gradient facet penalty 1.0, `Use_cut_metadata_scale=false`, `Small_cut_aggregation=true`, no velocity extension | production defaults |
| Level-set transport | P1, SUPG with tau scale 0.5 and transient scale 2.0; no reinitialization, no volume correction, no interface kinematic term; advected by the harmonic PDE extension of the fluid velocity with monolithic coupling (`Advection_velocity_extension_method=pde_harmonic`, `Advection_velocity_extension_coupling=monolithic`) | decision D9; see "Level-set advection velocity" |
| Level-set kinematic reconciliation | on (`Enable_kinematic_reconciliation=true`; `--kinematic-reconciliation off` reproduces the earlier decks): after every accepted step the transported `phi` is corrected locally so that the step's change of the sharp P1 area equals the interface flux of the transport velocity (`FE/LevelSet/LevelSetKinematicReconciliation.h`) | parameter-free and local, not a volume target or global shift; the area drift stays a measured quantity (the flux of a discretely divergence-free velocity) |
| Time integration | generalized-alpha, `rho_inf = 0.5`; spatial study: 128 steps per inviscid period at every level; time-step study: 64, 128 and 256 steps per period at `L/h = 32`; 4 periods; 32 outputs per period | decision D10; see below |
| Nonlinear solve | relative tolerance 1e-4 per equation, at most 8 Newton iterations; level-set absolute floor 1e-10 | production decks |
| Linear solve | Eigen direct (sparse LU), tolerances 1e-8 / 1e-10 | small 2D meshes; the older case used the same solver |

**Level-set advection velocity (D9).** The fluid velocity is defined only on
the wet vertices and on the vertices of the cut cells; the vertices beyond are
inactive and their velocity is zero.  Advecting `phi` with the fluid velocity
itself freezes `phi` one row above the cut cells, and the level set on the dry
vertices of the cut row then lags the flow increasingly with refinement (the
first protocol failed at `L/h = 64` for this reason).  The advection velocity
`w` is therefore the PDE extension of the fluid velocity `u`
(`FE/LevelSet/Extension/LevelSetPdeVelocityExtension.h`):

- `w = u` on every wet vertex and every vertex of the retained interface
  cells, so that `w_h = u_h` on the interface;
- on the remaining (dry) vertices `w` solves, with that Dirichlet data,
  `(grad w, grad v) = 0` over the dry cells (harmonic, the protocol value) or
  `((n.grad) w, (n.grad) v) = 0` with `n = grad phi_h / |grad phi_h|` (the
  least-squares normal extension, `pde_normal`: `w` constant along the
  level-set normals).  Both are linear, symmetric and parameter-free (P1);
- velocity components that a strong homogeneous wall condition constrains
  (here the wall-normal component of the free-slip walls) are zero on dry wall
  vertices; the others have the natural condition.  The domain is every dry
  vertex, so there is no band edge.

With the monolithic coupling the discrete problem is installed, at every
geometry refresh, as frozen rows of an auxiliary unknown (each dry value is
the operator-weighted average of its neighbors), so the Newton tangent
contains the dependence of the transport on `u`.  The extension never enters
the momentum rows.  The prescribed coupling instead solves the same system
once per geometry refresh and writes the result into a prescribed field; the
transport then sees it lagged by one outer pass, which costs extra outer
passes (see the diagnostics below).  Neither coupling writes per-step files.

**Time step (D10).** Space and time are studied separately, because the
first protocol refined the time step with the mesh and opposite-sign time and
space errors cancelled.  All levels of the spatial study use the same step,
128 steps per inviscid period.  The time-step study runs `L/h = 32` at 64, 128
and 256 steps per period.  Its time error at 128 steps per period,
`e_time = (e(128) - e(256)) / (1 - 2^-p)` with `p` the observed temporal
order of the three runs (`4/3` for second order; owner decision OD-V1-4 (a),
2026-12-22, so that the study holds for any integrator), is subtracted from
every spatial frequency error.  Where the three runs define no positive order,
the time error is reported as unavailable and the spatial errors stay
uncorrected.  For the
oscillator `y' = i omega y`, the first-order generalized-alpha method with
`rho_inf = 0.5` has a relative phase error of `-1.1e-3`, `-2.7e-4` and
`-6.7e-5` at 64, 128 and 256 steps per period and a numerical damping rate of
`9e-6`, `1e-6` and `1.4e-7` times `omega`, against the physical
`gamma/omega = 5.6e-3`; the damping therefore needs no time correction.  The
level-set Courant number is below 0.02 at every level.

**Quad4 mode (owner decision OD-V1-9 (d)).** `generate_case.py --element
Quad4` writes the same tank, levels, schedule, fields and deck on square
`Quad4` cells: the vertices of the triangle mesh without the diagonals.  The
accepted-step kinematic reconciliation accepts only affine simplices, so a
Quad4 deck must state `--kinematic-reconciliation off` (the generator refuses
it otherwise); everything else is the protocol.  `verify.py` reads the element
from `case.json` and judges each element as its own study with the same
criteria (`tolerances.json`, `protocol.elements`).  On a Quad4 run the interface
points are the zero crossings of `phi_h` on the cell edges, and the liquid area
is that of `{phi_h < 0}` for the Q1 (bilinear) interpolant: on each line of
constant first reference coordinate the interpolant is linear in the second,
and the length of its negative part is integrated with Gauss-Legendre
quadrature between the roots on the bottom and top edges.  Benchmark set study
`F_sloshing_quad4` runs the five protocol runs.

## Metrics (`verify.py`)

All quantities come from the solver's VTU/PVTU point data (`phi`,
`Velocity`) at `t = 0` (the mesh file) and at every output.

| Metric | Definition |
|---|---|
| modal amplitude `a1(t)` | coefficient of `cos(k x)` in the least-squares fit `y = sum_{n<4} a_n cos(n k x)` to all interface points (the zero crossings of `phi_h` on the mesh edges) |
| fit | least-squares fit of `a1(t) = c + exp(-gamma t)(a cos(omega t) + b sin(omega t))` over all outputs: a scan over `omega` picks the start, then Levenberg-Marquardt refines all five parameters (D35) |
| `frequency_relative_error` | `abs(omega - omega_ref)/omega_ref` (signed value reported) |
| `frequency_spatial_error` | `abs(omega/omega_ref - 1 - e_time)` on the spatial study, `e_time` from the time-step study with the same fit (D10) |
| `damping_rate_relative_error` | `abs(gamma - gamma_ref)/gamma_ref` |
| `liquid_area_relative_drift_max` | max over outputs of `abs(A(t) - A(0))/A(0)`, `A` the exact area of `{phi_h < 0}` (cut triangles clipped by the linear `phi_h`; on Quad4, the bilinear `phi_h`'s negative set) |
| probe elevation `eta_p(t)` (reported only) | height of the lowest upward zero crossing of `phi_h` on the left wall `x = 0` (a mesh line, so `phi_h` is linear between its vertices), minus `H0`; the same fit gives `probe_omega`, `probe_frequency_signed_error`, `probe_damping_rate` and `probe_damping_rate_over_reference`.  The symmetric `cos(2 k x)` mode and a slow mean-level change enter the probe but not `a1(t)`, which is why the gates use `a1(t)` (D35) |
| Reported only | signed frequency error; error against `omega0`; `gamma/(2 nu k^2)`; fitted amplitude over `A`; fit residual; the probe fit; maximum liquid speed; the histories; from `solver_run.log(.gz)` if present: outer passes and Newton iterations per step, the largest final residual, and the wall time |

Observed orders are least-squares slopes of `log(error)` against `log(L/h)`;
pairwise orders are printed too. `verify.py` exits with status 2 on missing
or inconsistent data (no `case.json`, no output, missing arrays, a mesh that
is not purely of the case's element, non-finite values where they are read:
points and `phi` everywhere, `Velocity` at the liquid vertices `phi < 0`, a
run that stopped before its end time, no crossing on the probe line) and on
`--max-steps` smoke runs unless `--allow-truncated` is given.

### Carried material interface (owner decision OD-FV2D-2 (a), 2026-12-31)

A run whose deck carries the material interface
(`<Carry_material_interface>true</Carry_material_interface>` in the free-surface
condition, the `carried_interface` edit of `benchmark_sets.json`, study
`F_sloshing_carried`) is read from the material itself. Beside each output the
solver writes the carried material as part 1 of `result.pvd`,
`result_NNN_material.vtu` (`.pvtu` under MPI): Triangle3 cells covering the
material only, each with its own three points. Its `phi` is the signed
distance to the carried interface, and it writes no velocity (NaN) at the
vertices outside the material; that is why only the liquid vertices' velocity
must be finite. For such a run:

| Metric | Carried reading |
|---|---|
| modal amplitude `a1(t)` | `(2/L) int_0^L eta(x) cos(k x) dx = (2/L) int_material cos(k x) dA` (each column holds liquid from the bottom to `eta`; the walls and the bottom add nothing), summed exactly over the material's triangles: by Green's theorem each triangle's integral is the sum over its edges of the exact segment integral of `sin(k x)/k dy` (the capillary-wave verifier's `liquid_measures`). It is the `cos(k x)` coefficient of the least-squares fit in the same four modes to the whole interface instead of to sampled points |
| `A(t)` | the sum of the material's triangle areas |
| probe elevation | the top of the lowest connected piece of the material's edges on the left wall `x = 0` (the probe line is a mesh line, so the material meets it only along triangle edges), minus `H0` |
| `t = 0` | the mesh file's sampled initial `phi_h`, whose zero contour the carried material starts from, with the same exact integrals over `{phi_h < 0}` |
| maximum liquid speed | as above, from `Velocity` at the vertices with `phi < 0` |

Carried runs are a gated study of their own under the same criteria and limits
(`tolerances.json` is unchanged), beside the level-set study of each element;
`verify.py` prints them as `..., carried material interface  [PROTOCOL]` and
writes `interface_reading` (`carried_material` or `level_set_contour`) on each
group and run of the JSON report. A carried deck without its material part at
every output exits with status 2. The carried material exists on Triangle3
cells only.

## Tolerances and their sources

| Criterion | Limit | Where | Source |
|---|---|---|---|
| `frequency` | spatial error (time error removed) at most 0.01; strictly decreasing; observed order at least 1, unless every level is below the error floor 1e-3 (`convergence_error_floor`) | limit at `L/h = 64`; monotonicity, order and floor over 16/32/64 | tracker M1 working criterion ("frequency error <= 1% at the finest mesh with observed convergence"), with the time error removed (D10), on the modal-amplitude fit (D35). "Observed convergence" is read as a strictly decreasing error with an observed order of at least 1, as for M2 in `static_drop_2d`; the expected order is 2. Decision D36: below the error floor the decrease and the order are reported but not gated, and `verify.py` states which branch was taken (`convergence_gated` and `convergence_branch` in the JSON) |
| `damping` | at most 0.05 | `L/h = 64` of the spatial study | decision D12, on the modal-amplitude fit (D35) |
| `volume_drift` | maximum deviation over the run at most 1e-4 | every run of the spatial and time-step studies | tracker M1 working criterion; decision D11 |

Runs with another level-set velocity or mean depth are reported beside the
protocol runs as comparisons and are never gated.

## How to run

Use the Python stack from the benchmark README (numpy; pyvista for
`verify.py`). Put generated cases and output under `$SCRATCH`, and start the
solver through `mpiexec` in a batch job (benchmark README):

```bash
B=tests/cases/fluid/free_surface_benchmarks/linear_sloshing_2d
OUT=$SCRATCH/free-surface-benchmarks/linear_sloshing_2d/$(git rev-parse --short HEAD)
for L in 16 32 64; do python3 $B/generate_case.py --level $L --output-dir $OUT/L${L}_T128; done
for T in 64 256; do
  python3 $B/generate_case.py --level 32 --steps-per-period $T --output-dir $OUT/L32_T$T
done
# in each case directory, inside a Slurm job:
#   mpiexec -n 1 --bind-to none /path/to/svmultiphysics solver.xml 2>&1 | gzip -1 > solver_run.log.gz
python3 $B/verify.py $OUT/L*_T* --json $OUT/verify.json
```

The Quad4 study is the same five runs with `--element Quad4
--kinematic-reconciliation off` (benchmark set study `F_sloshing_quad4`).

Other options of `generate_case.py`; `verify.py` reports such runs beside the
protocol runs but never gates them:

- `--level-set-velocity`: `pde_harmonic_monolithic` (protocol),
  `pde_normal_monolithic`, `pde_harmonic_prescribed`, `pde_normal_prescribed`,
  `coupled_field` (the fluid velocity itself, the first protocol).  The
  `wet_extension` value (the algebraic wall-compatible extension of the
  earlier SPHERIC Test 05 decks) was retired by decisions D47 and D55; its
  results below are history.
- `--mean-depth H0`: moves the rest level, and with it the interface's
  position in its cell row; the reference is recomputed for `H0`.

## Results

### Quad4 mode, OD-V1-9 (d) (2026-12-24)

**Generator, verifier and tolerances of the commit that adds the Quad4 mode
(it changes no solver code); solver built from `ae6ded1af` (binary sha256
`ddccf46c...`), x86 (Xeon Gold 5118, JIT target `x86-64-v3`), Slurm job
`56985278`, verified in job `56991292`.  Result: PASS** on every criterion.
Beside it, the Triangle3 protocol from the same files with the kinematic
reconciliation off as well (not gated; the same deck but for the cells).

| L/h | steps/T | Quad4 frequency error | Quad4 spatial | Quad4 `gamma/gamma_ref` | Quad4 `max dA/A` | Triangle3 frequency error | Triangle3 spatial | Triangle3 `gamma/gamma_ref` | Triangle3 `max dA/A` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 128 | -0.007% | +0.015% | 1.061 | 1.4e-5 | -0.000% | +0.022% | 1.029 | 9.2e-6 |
| 32 | 64 | -0.043% | - | 1.002 | 3.8e-6 | -0.045% | - | 1.007 | 4.9e-6 |
| 32 | 128 | +0.032% | +0.053% | 1.005 | 3.8e-6 | +0.029% | +0.052% | 1.006 | 5.1e-6 |
| 32 | 256 | +0.048% | - | 1.008 | 3.8e-6 | +0.046% | - | 1.006 | 5.2e-6 |
| 64 | 128 | +0.042% | +0.064% | 0.997 | 3.3e-5 | +0.035% | +0.057% | 0.999 | 3.2e-5 |

Time-step study at `L/h = 32`: observed temporal order 2.17 (Quad4) and 2.12
(Triangle3); time error at 128 steps per period -0.021% and -0.022%.

| Criterion (Quad4) | Result |
|---|---|
| `frequency` | PASS: 0.064% <= 1% at `L/h = 64`; not decreasing (0.015%, 0.053%, 0.064%), observed order -1.06: decrease and order not gated, all errors below the error floor 1e-3 (D36) |
| `damping` | PASS: 0.29% <= 5% |
| `volume_drift` | PASS: at most 3.3e-5 on all five runs |

The quadrilaterals reproduce the triangles: the spatial frequency errors
differ by at most 0.007% of `omega_ref`, and they sit at the floor the
Triangle3 protocol showed before the kinematic reconciliation (0.020%, 0.051%,
0.057% under D36, below).  Raw output:
`/scratch/users/zsexton/ns-remig-v/out/FV7/fix-56985278` on Sherlock (`verify-Q.txt`,
`verify-Q.json`, `verify-R.txt`).

### Re-verification with the error floor, D36 (2026-10-11)

The same protocol runs re-verified with `verify.py` after D36 (no new solver
runs; metrics unchanged from the D35 table below).  **Result: PASS.**  Every
spatial frequency error (0.020%, 0.051%, 0.057%) is below the error floor
0.1%, so the decrease and the order are reported but not gated.

| Criterion | Result |
|---|---|
| `frequency` | PASS: 0.057% <= 1% at `L/h = 64`; not decreasing (0.020%, 0.051%, 0.057%), observed order -0.75 (pairwise -1.35, -0.16): decrease and order not gated, all errors below the error floor 1e-3 (D36) |
| `damping` | PASS: 0.10% <= 5% |
| `volume_drift` | PASS: at most 3.2e-5 on all five runs |

### Re-verification with the modal-amplitude gates, D35 (2026-10-10)

The protocol runs of job `46089180` (below; output kept under
`free-surface-benchmarks/pde-extension/campaign-b4b376a0/sloshing/pde_harmonic_monolithic`)
re-verified with `verify.py` after D35.  **Result: FAIL on the frequency
convergence criterion only; the frequency limit, the damping and the volume
criteria pass** (superseded by D36 above).

| L/h | steps/T | modal frequency error | spatial (time error removed) | `gamma/gamma_ref` (modal) | probe frequency error | `gamma/gamma_ref` (probe) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 128 | -0.005% | +0.020% | 1.028 | -0.004% | 0.991 |
| 32 | 64 | -0.051% | - | 1.005 | -0.038% | 0.978 |
| 32 | 128 | +0.027% | +0.051% | 1.005 | +0.039% | 0.979 |
| 32 | 256 | +0.045% | - | 1.006 | +0.056% | 0.981 |
| 64 | 128 | +0.032% | +0.057% | 0.999 | +0.050% | 0.967 |

Time-step study at `L/h = 32` on the modal fit: observed temporal order 2.06,
`e_time(128) = -0.0247%`.

| Criterion | Result |
|---|---|
| `frequency` | **FAIL**: 0.057% <= 1% at `L/h = 64`, but not decreasing (0.020%, 0.051%, 0.057%); observed order -0.75 |
| `damping` | PASS: 0.10% <= 5% (3.3% on the probe before D35) |
| `volume_drift` | PASS: at most 3.2e-5 on all five runs |

### Revised protocol, D9 to D12 (2026-09-30)

**Source `b4b376a0` on branch `dev/pde-velocity-extension`, solver built from
the same commit, Slurm job `46089180`. Protocol transport
`pde_harmonic_monolithic`. Result: FAIL on the frequency convergence
criterion only; the frequency limit, the damping and the volume criteria
pass.**

Spatial study (all levels at 128 steps per period); "spatial" is the probe
frequency error with the time error of that step removed.  The time-step
study at `L/h = 32` (64, 128, 256 steps per period; raw errors -0.038%,
+0.039%, +0.056%) has observed temporal order 2.11 and gives
`e_time(128) = -0.0235%`, the same for every transport to 1e-6.

| Transport | spatial error at L/h = 16 / 32 / 64 | observed order | damping error at 64 (probe) | max `dA/A` over all runs | s/step at 64 | outer passes/step |
|---|---|---:|---:|---:|---:|---:|
| `pde_harmonic_monolithic` (protocol) | +0.019% / +0.062% / +0.074% | -0.96 | 3.3% | 3.2e-5 | 3.83 | 3.08 |
| `pde_normal_monolithic` | +0.016% / +0.054% / +0.059% | -0.93 | 3.1% | 2.6e-5 | 3.84 | 3.08 |
| `pde_harmonic_prescribed` | +0.019% / +0.062% / +0.074% | -0.96 | 3.3% | 3.2e-5 | 3.67 | 4.09 |
| `wet_extension` | +0.017% / +0.053% / +0.120% | -1.41 | 3.4% | 4.0e-5 | 3.88 | 3.08 |
| `coupled_field` (first protocol) | +0.081% / +0.383% / +1.455% | -2.08 | 7.6% | 6.5e-4 | 3.29 | 3.11 |

| Criterion (protocol transport) | Result |
|---|---|
| `frequency` | **FAIL**: 0.074% <= 1% at `L/h = 64`, but not decreasing (0.019%, 0.062%, 0.074%); observed order -0.96 |
| `damping` | PASS: 3.3% <= 5% |
| `volume_drift` | PASS: at most 3.2e-5 on all five runs |

Observations:

- The PDE extension removes the growing error of the coupled-field
  transport: at `L/h = 64` the frequency error falls from 1.46% to 0.074%,
  the area oscillation from 6.5e-4 to 3.2e-5 and the damping error from 7.6%
  to 3.3%.  The symmetric mode `cos(2 k x)` stays at 2.0% of `A` (9.5% with
  the coupled field), the level expected from second-order theory for a
  release from rest.
- The monolithic and prescribed couplings reach the same solution to four
  digits (the same fixed point); the prescribed coupling needs one more outer
  pass per step.  The harmonic and least-squares normal operators differ by
  at most 0.015% in frequency and 0.2% in damping.
- With every extension the spatial error grows from about 0.02% to
  0.05–0.07% and then flattens.  This variation is of the order of the
  measurement and modelling uncertainty: the probe and modal-amplitude fits
  differ by up to 0.018% at `L/h = 64` (modal spatial errors +0.019%,
  +0.050%, +0.056%), and the viscous frequency shift in the reference is
  itself 0.020%.  An observed order cannot be demonstrated at this level;
  the criterion needs a decision (for example an error floor below which it
  is not applied).
- The probe damping error reflects the wall probe, where a slow mean-level
  change (0.5% of `A`) and the second harmonic enter the fit.  The damping of
  the modal amplitude converges to the linear viscous rate
  (`gamma/gamma_ref` = 1.028, 1.005, 0.999 at `L/h` = 16, 32, 64).
- Two-rank runs at `L/h = 16` (24 steps; FSILS GMRES and three ghost layers,
  which the distributed small-cut aggregation needs) reproduce the serial
  probe elevation and area to 1e-16 for both couplings and both operators
  (jobs `46089180` and `46100049`).
- Per-step cost with the PDE extension is 16% above the coupled field at
  `L/h = 64` (3.83 against 3.29 s/step), about the same as the algebraic wet
  extension, which additionally writes a 3.5 MB map file per step.

Raw output: `/scratch/users/zsexton/free-surface-benchmarks/pde-extension/campaign-b4b376a0/`
(`sloshing_verify.txt`, `sloshing_verify.json`).

### First protocol (2026-09-30, superseded)

The first protocol advected `phi` with the fluid velocity, refined the time
step with the mesh (`dt = T0/(2 L/h)`), reported the damping without a limit,
and gated the volume drift at every level.

**Source `7aac1e29`, solver built at `fef0d02f`, Slurm job `46023412`.
Result: FAIL** (frequency and volume drift at `L/h = 64`).

| L/h | steps/T | `omega` | frequency error (signed) | `gamma/gamma_ref` | `gamma/(2 nu k^2)` | fitted `A/A0` | fit residual `/A` | `max dA/A` | final `dA/A` | s/step | wall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 32 | 1.695201 | -3.19e-3 | 1.017 | 0.982 | 1.006 | 3.8e-3 | 5.5e-5 | 1.9e-7 | 0.81 | 104 s |
| 32 | 64 | 1.705433 | +2.83e-3 | 0.979 | 0.944 | 1.008 | 1.0e-2 | 5.4e-5 | 2.2e-7 | 2.1 | 547 s |
| 64 | 128 | 1.724971 | +1.43e-2 | 0.924 | 0.891 | 1.011 | 3.8e-2 | 6.5e-4 | 2.0e-5 | 9.8 | 5,036 s |

| Criterion | Result |
|---|---|
| `frequency` | **FAIL**: 1.43% > 1% at `L/h = 64`; not decreasing (0.32%, 0.28%, 1.43%); observed order -1.08 (pairwise 0.17, -2.34) |
| `damping` (reported) | 1.7%, 2.1%, 7.6% from `gamma_ref` |
| `volume_drift` | **FAIL**: 5.5e-5 and 5.4e-5 pass at 16 and 32; 6.5e-4 > 1e-4 at 64 |

Observations:

- Every step converged (4 to 5 outer passes, 3 to 5 Newton iterations per
  step, final residuals below 1e-10). No run failed.
- At 16 and 32 the error is within 0.32% but changes sign; the generalized-
  alpha phase error alone is -0.42% and -0.11% at these time steps.
- At 64 the wave runs 1.4% fast. The modal amplitude `a1(t)` gives the same
  (+1.32%), so it is not a probe artefact. The symmetric mode `cos(2 k x)`,
  which linear theory does not excite and which is 1% of `A` at `L/h = 16`
  (the second-order nonlinear level), oscillates at its own frequency with
  10% of `A`; it dominates the probe fit residual.
- The liquid area oscillates with the wave and returns to its initial value
  each period (final drift 2e-7 at 16 and 32). The oscillation amplitude
  (5.5e-5, 5.4e-5, 6.5e-4) is what fails at 64.
- The level set on the dry vertices of the cut row lags the flow increasingly
  with refinement: at `t = T/2` its change is 8%, 11% and 17% below the
  extrapolated potential flow at 16, 32 and 64. The next row of vertices is
  inactive (velocity pinned to zero), so its `phi` stays at the initial
  shape. The diagnostic runs below separate the time, mesh and cut-position
  effects and compare the other level-set advection velocity.

Raw output: `/scratch/users/zsexton/free-surface-benchmarks/linear_sloshing_2d/m1-7aac1e29/`
(`verify.txt`, `verify.json`).

#### Diagnostic runs of the first protocol (not gated)

Three diagnostic series were run after the first protocol study, with the options
`--steps-per-period`, `--mean-depth` and `--level-set-velocity` of
`generate_case.py` (source `f57e1e02` to `4dc2cfb9`, Slurm jobs `46033465` and
`46041062`). `verify.py` reports such runs but never gates them. "Spatial"
below is the frequency error with the time error removed, using the time
error measured at the same mesh and time step.

**Time step at fixed mesh** (coupled-field transport, protocol `H0`):

| L/h | frequency error at steps/T = 32 / 64 / 128 / 256 | time error at the protocol step | spatial (dt -> 0) |
|---:|---|---:|---:|
| 16 | -0.319% / -0.013% / +0.058% / +0.074% | -0.40% | +0.080% |
| 32 | - / +0.283% / +0.360% / +0.377% | -0.10% | +0.383% |
| 64 | - / +1.334% / +1.432% / - | -0.03% | +1.465% |

Successive differences shrink by 4.3 to 4.5 per halving of `dt`, so the time
error is second order and matches the generalized-alpha oscillator estimate
(-0.42%, -0.11%, -0.027%). The spatial error grows about fourfold per mesh
refinement.

**Position of the interface in its cell row** (coupled-field transport,
protocol time step). `s` is the rest level's height above the vertex row
below it, in cells:

| L/h | `s` | `H0` | frequency error | spatial | `max dA/A` |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.125 | 0.5078125 | -0.319% | +0.080% | 5.5e-5 |
| 16 | 0.25 | 0.515625 | -0.321% | +0.078% | 2.7e-5 |
| 16 | 0.5 | 0.53125 | -0.340% | +0.059% | 1.7e-4 |
| 32 | 0.25 | 0.5078125 | +0.283% | +0.383% | 5.4e-5 |
| 32 | 0.5 | 0.515625 | +0.317% | +0.417% | 3.3e-4 |
| 64 | 0.5 | 0.5078125 | +1.432% | +1.465% | 6.5e-4 |

The frequency error depends on the mesh, not on `s`. The amplitude of the
area oscillation depends on `s` (largest for a mid-cell interface), which is
why it fails at `L/h = 64`.

**Level-set advection velocity.** The same study with the wall-compatible
wet-velocity extension of the SPHERIC Test 05 decks
(`--level-set-velocity wet_extension`, protocol `H0` and time steps):

| L/h | frequency error | spatial | `gamma/gamma_ref` | fit residual `/A` | `max dA/A` | largest `cos(2kx)` amplitude `/A` (coupled-field) | s/step |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | -0.385% | +0.014% | 0.995 | 5.3e-3 | 8.8e-6 | 1.4% (1.1%) | 0.98 |
| 32 | -0.046% | +0.054% | 0.978 | 5.6e-3 | 3.5e-6 | 1.6% (2.3%) | 2.5 |
| 64 | +0.097% | +0.130% | 0.966 | 7.0e-3 | 4.0e-5 | 2.1% (9.5%) | 11.3 |

With the wet extension the spatial error is ten times smaller at `L/h = 64`,
the area oscillation stays below 4e-5, and the symmetric mode stays at the
level expected from second-order theory for a release from rest (about 1.5%
of `A`). Judged by the protocol criteria this series would pass the 1% limit
(0.097%) and the volume limit, and fail monotonicity and the order (0.385%,
0.046%, 0.097%; least-squares order 0.99): the time error is negative and
dominates at `L/h = 16`, while the spatial error is positive and still grows
with refinement.

Interpretation: with the coupled-field transport and no velocity extension,
the velocity on the inactive vertices one row above the cut cells is pinned to
zero and their `phi` never moves. The level set on the dry vertices of the cut
row is coupled to those frozen values through the consistent mass and the
SUPG terms, and lags the flow increasingly as `h` shrinks (see above). The
wet extension moves `phi` on a band of dry vertices consistently with the
flow and removes most of the error.

Raw output: `/scratch/users/zsexton/free-surface-benchmarks/linear_sloshing_2d/`
(`m1-dt-study/`, `m1-cut-position/`, `m1-diagnostics/`; all runs verified
together in `m1-all-verify.txt` and `m1-all-verify.json`).
