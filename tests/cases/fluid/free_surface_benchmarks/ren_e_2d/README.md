# 2D Ren-E moving contact line (tracker M4)

A 2D liquid cap on the flat bottom wall relaxes under the Ren-E contact-line law

    V_CL = gamma * M * (cos(theta_e) - cos(theta_d)),    V_CL > 0 advancing,

with the line mobility `M` imposed as line friction `1/M` together with the
variational Young term (`Contact_line_model` `DynamicRenE`), Navier slip on the
wetted wall and a strong normal-only wall velocity (decision D4).  Everything
else is the sessile-drop deck (`../sessile_drop_2d`): SurfaceStress with
small-cut aggregation, harmonic PDE velocity extension (D15), kinematic
reconciliation (D14), sign-definite patch bounds (D21), generalized-alpha
(rho_inf = 0.5) and FSILS GMRES.

It refines the 2026-08-30 pilot (job 41286834; master audit L1819: cap of radius
0.3 in a unit box, theta_e = 90 deg, theta_0 = 95/85 deg, M = 1, slip 0.1,
resolution 16, dt = 1e-3, 20 steps, gate 0.5 on the relative law error).

## Protocol

| quantity | value | reason |
|---|---|---|
| R, rho, gamma | 1, 1, 1 | units; the sessile-drop scaling |
| mu | from La = rho gamma 2R / mu^2 = 12 | as static_drop_2d and sessile_drop_2d |
| theta_e | 90 deg | the pilot |
| theta_0 | 105 deg (advancing), 75 deg (receding), equal liquid area | 15 deg: a law speed 0.26 gamma M, three times the pilot's |
| M | 1 | the pilot |
| slip length | R/4, fixed | l_s/h = 2, 4, 8 on R/h = 8, 16, 32 |
| dt | dt0 = 1/800, dt0/2, dt0/4 | dt0 is below the capillary limit of R/h = 32 |
| end time | 0.25 | the line moves under a sizable law speed |
| outputs | every 0.0125 (20) | |

`generate_case.py --level {8,16,32} --case {advancing,receding} --dt-divisor {1,2,4} --output-dir DIR`
writes one run (18 runs in all).  Runs are 2D; serial or up to 4 ranks.

## Measurement (verify.py)

At every saved state the two phi = 0 roots on y = 0 are found.  At each root the
dynamic angle comes from the P1 contour segment entering the liquid domain.
For a root exactly at a wall vertex, the verifier follows the segment into the
incident triangle or along the shared mesh edge. A crossing needs wet and dry
wall neighbors and one interface branch. The prediction is the Ren-E speed at
that angle. The wall fluid speed is the outward tangential velocity interpolated
at the root, and the geometric speed is the central difference of the outward
contact position. Errors are relative to the prediction, RMS over
the window t >= 0.025 and both contact points.

## Criteria for the exactly imposed law (decision D39, 2026-10-11)

Since D39 the protocol imposes the Ren-E law at the contact points
(`Contact_line_law_enforcement=Strong`; `generate_case.py --law-enforcement Weak`
writes the earlier decks byte for byte). The wall fluid speed then equals the law
by construction, so the test is whether the transported interface follows it:

* Geometric contact-speed error (centred difference of the wall zero crossings
  against the law at the measured angle): RMS <= 10% and mean signed error within
  +/-2% at every level of the dt0/4 mesh study (R/h = 8, 16, 32), both cases.
  These replace the finest-level gate on the fluid law error and the strict
  decrease with h.
* Unchanged: signs, the dt0/2 to dt0/4 displacement change <= 2% at R/h = 32,
  area drift <= 1e-4, completion.
* Reported, not gated: the fluid law error, and the displacement
  self-convergence (displacement at t = 0.25 over R/h = 8, 16, 32, its changes and
  observed order).
* `verify.py --law-criteria weak` applies the superseded criteria below.

## Superseded criteria for the weakly imposed law (registered 2026-10-07)

* Signs: wall fluid speed and geometric speed have the sign of the prediction in
  every window sample of every run.
* Accuracy at the finest pair (R/h = 32, dt0/4): both RMS relative errors <= 10%
  for the advancing and the receding case.
* Mesh convergence at dt0/4: both RMS errors decrease strictly over R/h = 8, 16, 32.
* Time step at R/h = 32: the mean contact displacement at t = 0.25 changes by at
  most 2% between dt0/2 and dt0/4.
* Liquid area: maximum relative drift <= 1e-4 in every run (D11).
* Completion: every run reaches t = 0.25; an outer-cap failure is retried once
  with `<Outer_fixed_point_relaxation_start_pass>1</Outer_fixed_point_relaxation_start_pass>`
  (every update relaxed) for diagnosis only.

The 10% and 2% values are proposals (no published discrete benchmark exists for
this constitutive check): 10% is a fifth of the pilot's loose gate and the size of
error at which a law speed is still quantitatively useful; 2% mirrors the D19
time-step criteria of the static drop and capillary wave in relative terms.  The
convergence requirement is the D1 working criterion (error decreasing with h).

## Regression after the wall-crossing projection and its correction (2026-11-28)

**FAIL at the integration tip, PASS after 6637bb913.** At 4e784ef9b, and already at
780720311, the 18 runs failed `advancing_time_step`, `receding_geometric_rms_every_level`,
`receding_geometric_mean_signed_every_level` and `receding_time_step`.  Binaries
6e21160c (2026-10-11) and 7fd81048c (2026-11-24) reproduce the recorded pass on the
runs repeated with them.  For example, R/h = 32 receding at dt0 gives a displacement of
-0.03665 and -0.03667 and a geometric RMS of 2.9% and 2.8%, against -0.03432 and 7.3%
at the tip.

The cause was the R5 wall-crossing projection of kinematic reconciliation
(a241d4ad8).  Each cut wall edge keeps its zero at the wall-characteristic fraction,
and the projection measured the change of the wall vertex values in the interface
weight gbar.  The contact triangle of an edge whose third vertex lies above its
inactive end is (active wall vertex, inactive wall vertex, vertex above it).  As the
root nears the active end (s -> 0), the gbar of the inactive end, which lies in no
other cut cell, falls like s^2 while its constraint coefficient falls like s, so that
vertex was moved by the residual over s.

The per-step trace at R/h = 32, dt0 shows the effect.  The inactive wall vertex took
-1.4e-3 at s = 0.008, twenty times its lumped step, and the cell angle that the strong
law reads fell from 80.3 to 70.6 degrees.  The law speed nearly doubled before the
crossing of an even wall vertex.  Just after the crossing one output sample had
theta_d = 89.57 degrees, and that single sample produced the receding RMS of 1.93 at
dt0/2.  Both wall triangles that share an even-numbered wall vertex have their third
vertex above the other end of their edge, so the same geometry occurs on both sides of
every even-vertex crossing.  The advancing contact met it on its way to x = 0.875 early
in the run, where its angle rose from 104.5 to 105.6 degrees, and the advancing RMS
grew as dt shrank.

6637bb913 weighs the projection by the lumped measure of the cut cells around each
node, which does not vanish with the cut.  The 18 runs with that binary pass every
gate:

| case | geometric RMS error, R/h = 8 / 16 / 32 (dt0/4) | mean signed geometric error | displacement at t = 0.25 | displacement changes, observed order |
|---|---|---|---|---|
| advancing | 2.1% / 0.98% / 1.3% | +0.4% / +0.3% / +0.4% | 0.03303 / 0.03291 / 0.03103 | 1.2e-4, 1.9e-3 (order -3.95) |
| receding | 0.23% / 0.56% / 2.5% | -0.1% / -0.1% / -0.7% | -0.05216 / -0.04065 / -0.03644 | 1.2e-2, 4.2e-3 (order 1.45) |

At R/h = 32 the displacement changes by 0.30% (advancing) and 0.03% (receding) from
dt0/2 to dt0/4 (tip: 4.8% and 6.6%).  The geometric RMS now decreases as dt shrinks
(advancing R/h = 32: 1.6%, 1.4%, 1.3%).  Signs agree in every sample, and the area drift
is at most 3.0e-5.

### What the geometric statistic sees

* With the strong law the wall fluid speed equals V(theta_cell).  The wall trace of
  phi_h moves on the wall characteristic of the advection velocity (A30/R5).  The
  geometric error therefore measures how well the transported wall root follows the
  imposed speed, sampled at the output cadence.
* theta_d is the angle of the P1 contour in the one cut wall triangle.  On the
  alternating-diagonal mesh the third vertex of a wall triangle lies above one end of
  its edge, and the column of that vertex changes when the contact line crosses an
  even-numbered wall vertex.  theta_d then jumps by about 2 degrees even in a correct
  run (R/h = 32 receding: 80.0 to 82.1 degrees), and the imposed speed jumps with it.
  The centred difference over the 2 x 0.0125 window around the crossing differs from
  the instantaneous law after the crossing by 9 to 13% in that one sample.  Such
  samples set a floor of about 1 to 3% on the RMS and up to about 1% on the mean signed
  error.  This floor comes from the single-cell angle and is not a defect.
* The per-sample normalization by |V(theta_d)| is ill-conditioned near theta_e.  In a
  correct run |V| stays at or above 0.077 here, so the statistic is well defined.  The
  sample at theta_d = 89.57 degrees recorded a real solver event, not differencing
  noise.
* A window-consistent statistic would remove the crossing floor.  It would compare the
  centred difference with the law averaged over the same window, which needs per-step
  law speeds, and normalize by the RMS of the law over the run.  It is recommended for
  a revision of the criteria; the D39 criteria are unchanged.
* The dt0/2 to dt0/4 displacement criterion compares a nonzero endpoint at fixed mesh
  and time.  It uses no differencing and is sound as a time-step sensitivity check.
* With the physical slip length fixed (l_s = R/4, so l_s/h = 2, 4, 8) the continuum
  problem is the same at every level.  The displacement should converge as h
  decreases, at about first order for a P1 angle taken one cell from the wall.  The
  crossing times and jumps make the observed order noisy, and the advancing case is
  still not monotone, as in the 2026-10-11 result.

## Result with the strong law (job 47330724, re-verified under D39 on 2026-10-11)

**PASS.** The 18 runs of the strong-law protocol set (binary 62df122c, decks equal to
the current generator's default) re-verified from their outputs:

| case | geometric RMS error, R/h = 8 / 16 / 32 (dt0/4) | mean signed geometric error | displacement at t = 0.25 | displacement changes, observed order |
|---|---|---|---|---|
| advancing | 2.3% / 1.3% / 1.4% | +0.7% / -0.2% / +0.7% | 0.03313 / 0.03319 / 0.03109 | 5.9e-5, 2.1e-3 (order -5.2) |
| receding | 1.2% / 1.0% / 2.8% | -1.0% / -0.6% / -1.0% | -0.05216 / -0.04076 / -0.03661 | 1.1e-2, 4.2e-3 (order 1.5) |

The fluid law error is 0 to round-off (imposed); signs agree in every sample; the
area drift is at most 3.0e-5; the displacement changes by at most 0.3% from dt0/2 to
dt0/4 at R/h = 32. The displacement does not converge monotonically in the advancing
case (reported only).

## Result (2026-10-07, protocol job 46900681, binary 4cbf2643-ltopgo, commit 73c095a9)

**FAIL on finest accuracy only.**  All 18 runs complete with no outer-cap failure.
The signs are correct and the area drift is at most 4e-7.  The errors decrease
strictly with h, and the time-step change is below 1%.  The RMS law error at
dt0/4 on R/h = 8, 16, 32 is:

* advancing: 0.307, 0.242, 0.171
* receding: 0.584, 0.434, 0.346

The verify angle is the solver's own operator angle (`dynamic_contact_operator_angle`).
The wall fluid speed agrees with the geometric contact speed to 1-2%.  The measured
speed stays below the law, by a factor of 0.43 / 0.58 / 0.66 for receding at all
times, and by 0.66-0.75 early for advancing.

A diagnosis-only sensitivity at R/h = 16, dt0 (job 46906511) changed one parameter
at a time:

* M/10: the speed ratio rises to 1.03 (advancing) and 0.88 (receding).
* mu/10: the ratio becomes 1.05-1.17 (advancing) and 0.80 (receding).
* l_s x4: little change.

The deficit is therefore set by mu*M.  The weak point force balance shares the
uncompensated Young force between the line friction 1/M and the viscous and slip
stress in the contact element, and this share decays only slowly with h.  The
criteria above are unchanged.
