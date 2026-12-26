# Checkpoint and restart

Euler, Navier–Stokes, Allaire, sharp-interface flow and incompressible VOF
accept the same checkpoint controls. Keep the original case and physical
end time when dividing a simulation across jobs. Shortening the physical
end time can clip the last step of a segment and change the trajectory.

For example, add the following settings to [the Sod input](../examples/sod.yaml).
Merge the time keys into its existing `time` mapping.

```yaml
time:
  cfl: 0.4
  max_time: 0.2
  max_steps: 100000
  segment_steps: 30

checkpoint:
  directory: checkpoints/sod
  interval: 10
  keep: 2
```

The first job stops after step 30 and leaves `chk00000020.hkc` and
`chk00000030.hkc`. For the next job, add this top-level key.

```yaml
restart: latest
```

Remove `segment_steps` to run through the remaining time in one job.
To select a specific step, set `restart: checkpoints/sod/chk00000020.hkc`.
The equivalent mapping `restart: {file: latest}` also works. Relative paths
use the solver's working directory. Give each case and each branch from an
older checkpoint its own directory to avoid replacing a later result.

## Schedule

| Key | Default | Effect |
| --- | --- | --- |
| `checkpoint.directory` | Plot directory | Shared location for all MPI ranks |
| `checkpoint.interval` | 0 | Save on global step multiples |
| `checkpoint.time_interval` | 0 | Save at the first completed step crossing a multiple of this physical time |
| `checkpoint.wall_time_interval` | 0 | Save after this many seconds since startup or the previous save |
| `checkpoint.keep` | 2 | Retain this many published files in the current series |
| `time.segment_steps` | 0 | Stop after this many additional complete steps |
| `time.segment_time` | 0 | Stop after at least this much additional simulated time |
| `time.segment_wall_time` | 0 | Stop after this many seconds in the time loop |

Zero disables an interval or a segment limit. Enabling a segment limit
requires a positive checkpoint interval. Physical-time checkpoint requests keep the original CFL step. The first limit
reached wins. The solver also saves at the end of each segment and at the
physical endpoint when checkpointing is enabled. It never stores an
intermediate Runge–Kutta stage. Rank zero measures elapsed time and sends
the same decision to every rank. Allow time for the last full step, I/O
and shutdown when choosing a scheduler deadline.

The existing `output.checkpoint_interval` and `output.checkpoint_keep` keys
still work. Choose either those keys or the `checkpoint` mapping.
`time.max_steps` counts from the start of the simulation, including all
earlier jobs. In VOF it remains a guard against failing to reach `time.end`.

## Saved state and compatibility

| Files | State recovered on the new partition |
| --- | --- |
| `.hkc` | AMR leaves, completed step and physical time, conserved cells, global positivity counters, both ghost-fluid phase states and the interface variables when present |
| `.hkc` with laser heating | Also the last deposited power and energy densities, source step used for the next heating limit and accumulated deposited energy |
| `.hkv` | VOF leaves, cell mixture and momentum, projected face velocities including upper faces, pressure, clock, initial volume and pressure iteration count |

Continue with the same model, dimensions, domain, block shape, curve order,
periodicity and materials. The mesh must accommodate every saved leaf.
Compressible restarts also check the coordinate system, prescribed boundary
states and profiles, solid geometry including STL contents, and beam and
pulse definitions. Keep the numerical scheme, CFL, AMR thresholds, laser
controls and time-based output schedule unchanged for a continuation
comparison. The solver reparses valid case input, reconstructs halos, cut
cells and derived fields, and skips initialization of the flow.

A different MPI size is supported on CPU. The VOF CUDA solver uses one rank.
Floating-point reductions can change when the partition or backend changes.
The format uses native double precision and requires compatible byte order
and scalar representation. For VOF, select a new empty `output.directory`
on every restart and use a separate checkpoint directory. For compressible
runs the laser summary appends to an existing CSV. If a previous job wrote
plots or diagnostics beyond the saved step, choose a fresh `output.dir`
and `laser.diagnostics.summary_csv` directory. Keep `checkpoint.directory`
pointing at the files to resume. The preflight check rejects newer plots
with the same prefix and newer laser summary rows. Use a fresh directory
also for ray paths when branching. Resuming an already finished compressible
run leaves its last frame unchanged.

## Integrity and recovery

The writer uses bounded batches of whole blocks and disjoint MPI file
offsets. It checksums the header and leaf list together, then each block
with its global ID. It synchronizes and closes the pending file before
renaming it. A hidden `.heliosk.hkc.history` or `.heliosk.hkv.history` file
tracks the series across jobs. Restarting from the recorded head in the
same directory continues retention. Starting from a different file starts a
new series. Replaced files with different size or modification time and
untracked files are retained. A name collision stops publication, so use a
new directory when branching.

`latest` chooses the highest numbered
published checkpoint with the appropriate extension and skips `.part` files.
A truncated or corrupt selection stops the run. Inspect the error and
select a known good file explicitly to recover.

[Compressible tests](../test/io/test_compressible_checkpoint.cpp) ·
[VOF tests](../test/io/test_vof_checkpoint.cpp) ·
[VOF restart study](ins_vof/predictive.md)
