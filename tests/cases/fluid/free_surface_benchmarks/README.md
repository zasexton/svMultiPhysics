# Free-surface benchmarks

These benchmarks supply the evidence for decision D6. Record progress in the [free-surface program tracker](../../../../Documentation/free_surface_program_tracker.md). Each result includes the following items.

- the commit hash;
- the benchmark's driver and tolerance file from this directory;
- one results row in the tracker (§2.1 and §8);
- raw outputs in group storage, for accepted results only.

No other record is required.

## Layout

One subdirectory per benchmark:

```text
free_surface_benchmarks/
  <benchmark>/
    README.md          physical setup, reference solution, source of each tolerance
    generate_case.py   writes solver.xml and the mesh for one resolution level
    tolerances.json    acceptance criteria, fixed before first use
    verify.py          reads solver output, computes the metrics, applies tolerances.json
```

`generate_case.py` takes the resolution level and an output directory, so a
refinement study is a loop over levels. Generated cases and solver output
go to `$SCRATCH`, never into this directory.

## Tolerance files

`tolerances.json` lists one entry per quantity:

```json
{
  "benchmark": "static_drop_2d",
  "milestone": "M2",
  "levels": {"R_over_h": [8, 16, 32, 64]},
  "criteria": [
    {
      "quantity": "pressure_jump_relative_error",
      "definition": "|(p_in - p_out) - gamma/R| / (gamma/R) on the relaxed state",
      "limit": 0.01,
      "at_level": 32,
      "minimum_observed_order": 1.0,
      "source": "Decision D1 working criterion (tracker section 5, M2)"
    }
  ]
}
```

Each criterion names:

- the quantity and how it is computed;
- its limit, and the level where the limit applies;
- any required convergence rate;
- where the value comes from: a decision, the literature, or an analytic reference.

Tolerances are set before the first run. If a tolerance proves unrealistic,
change it once, with a one-line justification in the tracker.

## Rules for every benchmark

- **No tuning (P1).** A benchmark must not require a numerical parameter chosen per case or per mesh. Physical inputs (surface tension, viscosity, contact angle, slip length) come from the case definition.
- **Relaxed states (D1, D3).** Static equilibria start from the sampled analytic shape and run until the flow relaxes, typically 5–10 viscous times. Metrics are taken from the relaxed state, and the history of the maximum velocity is reported.
- **Method profiles (D47, P4).** A deck names the method profile of its protocol on the free-surface condition (`Free_surface_profile`; `Code/Source/solver/Physics/Docs/NavierStokesFreeSurface.md`, "Method profiles"): `Capillary@1` for the static drop and sphere, the oscillating drop and the capillary wave; `Wetting@1` for the sessile drops, the Ren–E drop and the capillary rise; `Gravity_wave@1` for linear sloshing and the tank at rest; `Fitted_ALE@1` for the fitted cases. The profile states the method values the rules below name; a generator writes a key only where one of its options differs from the profile (for example `--kinematic-reconciliation off` writes `Enable_kinematic_reconciliation=false`), so each deck resolves to the same input as the deck that writes every value out.
- **Surface tension inputs.** Unfitted surface tension requires `Geometry_tangent_policy=RefreshedFrozenQuadrature` (stated by `Capillary` and `Wetting`). Check the time step against the capillary limit `sqrt(rho*h^3/(2*pi*gamma))`.
- **Level-set advection (D9).** Moving-interface benchmarks advect `phi` with the harmonic PDE extension of the fluid velocity, monolithically coupled: `Velocity_source=prescribed_data`, `Velocity_field_name=LevelSetAdvectionVelocity`, `Auto_register_velocity_field=true`, `Source_velocity_field_name=Velocity`, `Advection_velocity_extension_method=pde_harmonic`, `Advection_velocity_extension_coupling=monolithic` (`linear_sloshing_2d` README, "Level-set advection velocity"); the unfitted profiles state these values, and a deck that states its own `Velocity_source` takes none of them.
- **Space and time (D10, D11).** Gate spatial convergence with the time-step error removed and run a separate time-step study; volume criteria gate the maximum deviation over the run.
- **Cost.** Each resolution level should run in minutes to about an hour on one node, submitted through Slurm with an explicit time limit and begin/end/fail mail.
- **Launching the solver.** Start every MPI-linked binary with `mpiexec -n <N> --bind-to none` (or `srun --mpi=pmix -n <N> --exact`), never bare.
  - Submit with `sbatch --export=NONE` and set the environment in the job script.
  - Reason: this Open MPI build uses Slurm's PMI when started without a launcher. A job submitted from inside an interactive `sh_dev` session inherits that session's `srun` contact variables, so a bare process contacts the interactive `srun` and hangs. That `srun` prints `PMK_KVS_Barrier task count inconsistent` in the user's terminal.
- **Long runs on 4 ranks.** Since the MPI correctness fixes (`ac273512`), runs with FSILS linear algebra match serial to round-off on 1, 2, 4 and 8 ranks. Long runs (static drop R/h ≥ 16, capillary wave λ/h ≥ 32, sessile drop) therefore use 4 MPI ranks on one node, for example 3.1× faster at R/h = 32.
  - Leave `<Ghost_layers>` unset: the solver derives 12 layers in 2D and in 3D for an aggregating free surface (2D used 8 before `d61f469d`; tracker D39 item 5) (fewer layers drop constraint-fill columns and can make the aggregation roots depend on the partition).
  - Decks with Eigen linear algebra (for example `linear_sloshing_2d`, `tank_at_rest`) stay serial.
  - Bitwise comparisons between solver builds stay serial, because rank counts change the round-off.
- **JIT object cache.** Benchmark run scripts set `SVMP_JIT_CPU=x86-64-v3` and `SVMP_CACHE_PROFILE=L1d:32768,L1i:32768,L2:1048576,L3:16777216`, so one kernel cache serves both the Skylake and the Milan nodes of the partition. Outputs are bitwise identical to the default host target, and cold runs skip 10–15 s of kernel compilation (tracker D17; `Code/Source/solver/FE/Docs/BuildOptimization.md`). Bitwise comparisons between solver builds use the default target.
- **Requesting resources.** amarsden allows at most 8000 MB per CPU. A request above that silently adds CPUs: a one-task job with `--mem=8G` gets 2 CPUs, half of them idle. Request at most 8000 MB × CPUs (for example `--mem=7G` serial, `--mem=8G` for 4 ranks). Check finished jobs with `seff <jobid>`.
- **Run configurations (tracker D35).**
  - **Linear solver (owner decision OD-P7-1 (a), 2026-12-24).** The GMRES generators (`static_drop_2d`, `static_sphere_3d`, `capillary_wave_2d`, `sessile_drop_2d`, and `oscillating_drop_2d`, `ren_e_2d` and `sessile_drop_3d`, which take their blocks) write FSILS GMRES with row-column scaling and the aggregation multigrid as right preconditioner (`<Right_preconditioner>amg</Right_preconditioner>` in each `<LS type="GMRES">`).
    - It gives the same results on every rank count up to round-off, and it changes results only within the linear tolerance: fields move by about 1e-9 relative against row-column scaling alone. In the comparison runs the benchmark metrics moved by at most 6.4e-7 relative, except values near zero (area drifts near 1e-9, the 0.004° contact-angle error of the sessile drop at R/h = 64), which moved far inside their bands; every verdict was unchanged.
    - In those runs full protocols ran 2.0 times faster on the oscillating drop, 1.6 times on the capillary wave and 1.07 times on the static drop. On relaxing sessile runs the solves cost between 5 % more (R/h = 16) and 1 % less (R/h = 64) of the run. The 3D sphere at R/h = 16 converged its second step only with the multigrid.
    - Runs recorded before 2026-12-24 used row-column scaling alone.
  - **3D production runs** use 8 ranks × 3 assembly threads per node (`<Assembly_threads>3</Assembly_threads>` in the deck):

    ```
    #SBATCH --nodes=1 --ntasks=8 --cpus-per-task=3
    export OMP_NUM_THREADS=1
    mpiexec -n $SLURM_NTASKS --map-by slot:PE=$SLURM_CPUS_PER_TASK --bind-to core svmultiphysics solver.xml
    ```

    The assembly and geometry threads give bitwise-identical results for any thread count.
  - **3D production runs from R/h = 16 on (tracker D36)** also factorize the PDE velocity extension with sequential MUMPS: a binary built with `FE_ENABLE_MUMPS=ON` (`-ltopgo-mumps`), run with `export SVMP_PDE_EXTENSION_FACTORIZATION=mumps_serial` and ScaLAPACK and METIS (`/share/software/user/open/{scalapack/2.2.0,metis/5.1.0}/lib`) on `LD_LIBRARY_PATH`. The result is bitwise independent of the rank count; a step takes about 22% less time at R/h = 16. Distributed `mumps` is not reproducible run to run and is not used.
  - **Startup partition (tracker D45).** Multi-rank runs with an unfitted level-set free surface use the cost-weighted startup partition by default (`<Partition_weighting>` in `<Add_mesh>`, default `auto`). It changes the partition and hence the results at round-off, within the spread between rank counts, which the run record must state. Serial runs are not partitioned and are unaffected.
    - The partition weights each cell by the sign of the initial level set at its vertices, and ParMETIS balances two things per rank: the cell count and the cut-volume work.
    - Weights: `<Partition_weight_active>` 1 for a full liquid cell, `<Partition_weight_cut>` 2 for a cut cell (its measured cut-volume assembly time is 1.93 times that of a full cell, 1.85–2.01, in the 3D sphere and sessile decks on 4–16 ranks), `<Partition_weight_inactive>` 0 for a dry cell.
    - `<Partition_weighting>none</Partition_weighting>` restores the cell-count partition bitwise. Fitted (ALE) free surfaces, two-fluid material interfaces and decks without a free surface keep the cell-count partition. When the level-set field is not a vertex field of the mesh file, the run falls back to the cell-count partition with one log line (`diagnostic=weighted_startup_partition_fallback`); `free_surface` requires the field.
    - The 3D sphere (R/h = 8) and sessile drop (R/h = 16 quarter) run 19–32% faster on 8 and 16 ranks.
    - The weights come from the initial level set only, so they go stale as the interface moves. In the 3D sessile drop at R/h = 16, once the drop has spread, the busiest rank's liquid work is 1.4–2.0 times the mean on 4–16 ranks, against 2.7–3.8 without weighting (offline METIS estimate).
    - History: opt-in before 2026-10-22; class weights 3, 4 and 1 before 2026-10-21. No recorded run used the key before then.

The [milestone list](../../../../Documentation/free_surface_program_tracker.md#5-remaining-work) gives each benchmark's purpose, acceptance criteria and outstanding work.
