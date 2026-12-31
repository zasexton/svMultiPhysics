# Incremental and threaded cut-geometry rebuilds

A free-surface time step rebuilds the generated cut geometry several times
(outer fixed-point passes, the endpoint candidate, maintenance): the
generated interface domain (`LevelSetGeneratedInterfaceLifecycle`), the
authoritative geometry snapshot (`buildLevelSetGeometrySnapshot`), the
cut integration context and the constraints.  Successive passes move the level
set only slightly.  This note describes how a rebuild reuses the work of the
previous one and how the per-cell work runs on several threads, both without
changing any result: the outputs are bitwise identical to a rebuild from
scratch on one thread.

## Reuse between rebuilds

**Generated domain.**  The lifecycle keeps every cell's fragments and regions.
A cell is recomputed only when its level-set coefficients changed, and a
linear cell that stays full on one side keeps its region when its values
change (its signature records only the side).  Cut cells are recomputed.

**Snapshot records.**  `LevelSetGeometrySnapshotReuseCache` (one per
generated domain, held by the driver) keeps the previous snapshot through a
weak pointer and, for every record, the content-only part of its validation:
the ledger counts and maxima of its rule checks and the digest state of its
identity-free content.  A full-cell volume record depends only on the rule's
classification fields, the parent cell and the snapshot policy; its source
identities embed the source value revision.  A new build under the same mesh
(object and revisions), communicator and policy copies the record of a
full-cell volume rule whose inputs compare equal bit for bit (every rule field
except the revision stamps, plus the region's source topology key and
construction observation), re-stamps its identities, replays the content-only
ledger contributions and evaluates the level-set dependent phase checks again.
Every other record is built as before.  The rule content digest covers the
identity-free content followed by the identities, so the kept digest state
completes the digest of a copied record.

**Carried regions.**  A cell the lifecycle carries unchanged into a new
build gets a new stable id (it holds the source value revision) and the
current level-set extrema; every other field of its region stays bit for bit.
`sameCutInterfaceVolumeRegionBits(a, b, VolumeRegionBits::ExceptCarriedStamps)`
(`LevelSetInterfaceDomain.h`) compares two regions this way.  The rule of such
a region equals the earlier one's under the same request except for the
revision stamps, so the snapshot build does not materialize it: the reuse
cache keeps, for every record, the index of the region it was built from or
matched (`FullCellRecordReplay::source_region`), and a full-cell region that
equals that region of the previous snapshot's domain, under the same request
but for the source value revision, takes the record that
`findReusableFullCellRecord` would take, re-stamped from the region's stable
id and the request.  The volume rules are then materialized one region at a
time, in the order `LevelSetInterfaceDomain::volumeRuleRegionOrder()` gives
them, and only for regions that are not carried.
`LevelSetGeometrySnapshotReuseCache::Statistics::full_cell_records_carried`
counts them.

**Storage between rebuilds.**  A rebuild replaces the installed snapshot and
context; the replaced ones are released once the new ones are installed.
Their storage is kept for the next rebuild of the same chain instead of being
freed, and the next build writes into it:

- a snapshot built with a reuse cache hands its records back to the cache
  when its last owner releases it; the next build assigns each copy of a
  reused record into the released record of the same index, whose strings and
  point lists keep their storage, and then fits each container to the
  capacity a copy has (only a container larger than its content is
  reallocated), so the snapshot holds and reports (`residentBytes()`) the
  storage it would hold without the reuse;
- a context made by `CutIntegrationContext::makeReplacing(previous)` (the
  geometry service makes every rebuilt context this way) shares a storage pool
  with the context it replaces; when it is released, its volume rules, their
  metadata and bindings go to the pool, and the imports of the next context
  of the chain assign into them
  (`CutInterfaceVolumeRegion::assignCutQuadratureRule`,
  `LevelSetInterfaceDomain::assignVolumeQuadratureRules`).

What is written never depends on what storage it reuses: every field is
assigned, so the results are bitwise those of a build into new storage
(`test_LevelSetSnapshotReuse.cpp`:
`ReplacingContextsReuseTheRuleStorageOfReleasedOnes` and the motion
sequences).

The kept storage costs memory.  Between rebuilds, beside the installed
snapshot and context, the reuse cache holds the records of the snapshot
released last, and the chain's pool holds the volume rules, metadata and
bindings of the context released last; a release frees what was held before,
so each holds at most one released object's storage.  During a snapshot
build, the released records that no reused record takes stay allocated until
the build returns.  A context takes the pool's storage when it is made and
keeps what its imports did not take until it is released, and the rules it
reuses keep their capacities: only snapshot records are fitted, so the
cut-geometry memory report (`SVMP_CUT_MEMORY_REPORT`) shows the memory a
context actually holds.  A rebuild therefore holds up to about one more
snapshot's records and one more context's rules than a build into new
storage.  In a 2D problem of 1,140 cells, about 70 of them cut, the maximum
resident set of a 1,600-step run grew by 2.0 % to 3.3 % (4 to 7 MB of about
210 MB).

**Context and measures.**  A classification-only full-cell rule is imported
into the cut integration context without its points (it released them right
after import before), and its physical measure is taken from the positions
and weights its source region holds.

The assembler, its cut-volume epoch cache and the sparsity pattern persist
across passes and steps: `FESystem::setup()` runs only when the constraint
structure dependencies change, not once per step.

## Constraint state

Each new cut context is followed by `FESystem::rebuildConstraintState()`.
A full rebuild clears the system's `AffineConstraints`, applies every
constraint in registration order, synchronizes, closes, refreshes the
sparsity and rebuilds the summary.  Most rebuilds change nothing a
constraint reads, so the rebuild keeps the closed set when it can:

- **Keys.**  A constraint may state a rank-local key of every input its
  lines, values and printed records read besides the lines registered before
  it (`ISystemConstraint::inputKey()`, a `ConstraintInputKey`: the two words
  of a `WordPairDigest`, `FE/Core/WordDigest.h`).  A setting its apply reads,
  or the logger level of a record it prints again, is part of the key, or the
  constraint states no key for that rebuild.  A key never reads the
  constraint set, so it has one value anywhere in the rebuild.
- **The decision.**  The rebuild first computes the key of every constraint,
  in registration order and before it clears anything.  It keeps the closed
  set when, on every rank, every key equals the key of the last full rebuild,
  the FE space, DOF and block layout revisions and the mesh revision words are
  those of that rebuild (with a time-dependent constraint also the constraint
  clock), and the set's content epoch (`AffineConstraints::contentEpoch()`,
  renewed by every mutation, copy and move) shows it unmodified since.  One
  collective decides it.  When some class can never state a key
  (`statesInputKey()` is a constant of the class), every rank skips the keys
  and rebuilds in full.  By induction over the registration order, each apply
  would then see the same earlier lines and write the same lines, so the kept
  set is the one a full rebuild writes.
- **A kept rebuild** applies nothing.  Each constraint refreshes what it holds
  beside its lines and prints the records its apply prints
  (`onLinesKept()`); the system's constraint layout revision and revision
  snapshot advance as on a full rebuild, so stale reports are still detected.
  The set's own layout revision does not advance.  The assembler still
  rebuilds its constrained-cell flags at each assembly: its
  `setConstraints()`, `setRowDofMap()` and `setColDofMap()` mark them invalid
  on every call, whatever the revision, so a kept rebuild does not save that
  work.  Keeping the flags across calls that change neither the set nor the
  DOF maps is left open.
- **The memo** of the last full rebuild (its keys, the content epoch and the
  system words) is written whole after each successful full rebuild, and
  `setup()` and every failed rebuild reset it.  It is never checkpointed: a
  rollback assigns the set, which renews its epoch.

Keys stated today: the affine boundary conditions and the coupled-field gauge
(constant keys), the strong conditions (the sorted active faces of their
subsets), the active-side vertex constraint (the sign of each level-set vertex
value against the isovalue, its support cells and its two settings) and the
small-cut aggregation (the topology and input parts of its reuse key, while it
holds the record of its last apply).  Every other class states none and is
applied in every rebuild.  `SVMP_DISABLE_SMALL_CUT_AGGREGATION_REUSE=1` makes
the aggregation state no key, so a system holding one never keeps.

In the 2D problem above (1,140 cells, about 70 cut), 97.3 % to 98.6 % of the
rebuilds of a 300-step run keep, at one and two ranks.  In paired 1,600-step
runs of that problem (the binaries before and after the keep, run at the same
time on one AMD EPYC 7543 node, two rounds), the keep saves 1.1 % of the user
CPU with a first-order integrator and 1.5 % to 1.7 % with a second-order one at
one rank, and 2.6 % to 4.1 % and 3.4 % to 7.0 % at two ranks, where the node's
shared load widens the spread.  The outputs are bitwise identical.
`FESystem::constraintStateRebuildStatistics()` counts kept, full and
self-checked rebuilds.

## Threads

The per-cell work of a rebuild runs on `N` threads of one MPI rank:

- the generated-domain cells to (re)compute (cut construction, LinearCorner
  geometry), including every cell of a full rebuild;
- the snapshot records to build (moment certificates, mapping, identity),
  their rule checks and their content digests.

`N` is the threaded-assembly setting, `AssemblyOptions::num_threads`
(`FESystem::assemblyThreadCount()`, the deck key `<Assembly_threads>`).
The contract is the one of the threaded assembly (`ThreadedAssembly.md`):

- every item (cell, rule, record) is computed by the same code as in the
  serial loop into its own slot, and the slots are gathered in item order;
- items are split into fixed blocks, block `b` on participant `b mod N`;
- a failing item keeps its exception, which is raised where the serial loop
  would have raised it;
- `N = 1`, or few items, runs the serial loop; workers keep OpenMP at one
  thread.

The level-set evaluator caches the last cell's coefficients, so each thread
uses its own copy (`LevelSetCellEvaluator` is copied per participant; the
snapshot's scalar evaluator provides `make_concurrent_copy`).  Counts and
maxima of the validation ledger are merged from per-thread scratch ledgers,
which is exact; floating-point sums stay in the ordered loop.  The helper is
`FE/Core/DeterministicParallel.h`; its `ParallelTeam` interface lets the
assembly thread pool provide the threads.

## Checks and switches

| Setting | Effect |
|---|---|
| `SVMP_DISABLE_INCREMENTAL_REBUILD=1` | build every snapshot record (the constraint state is still kept) |
| `SVMP_INCREMENTAL_REBUILD_SELF_CHECK=1` | also build every snapshot without the cache on one thread; fail unless identical (`compareLevelSetGeometrySnapshots`).  Also rebuild in full every constraint state that would be kept; fail unless the two closed sets agree line for line (slave, value, flag, masters and weights by their bits) and in their semantic fingerprints.  With `FE_LOG_LEVEL=DEBUG`, one record per rebuild gives its decision and first miss (`diagnostic=constraint_state_self_check`) |
| `SVMP_GEOMETRY_THREADS_SELF_CHECK=1` | recompute every threaded generated-domain cell serially; fail unless identical |
