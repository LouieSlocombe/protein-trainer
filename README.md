# protein-polar

An implementation of the [MACE-POLAR experiment plan](MACE_POLAR_Protein_Fine_Tuning_Plan.md)
for soluble proteins. Start with a local PDB or mmCIF file, an RCSB accession,
or a mapped OpenMM topology and periodic DCDs. The workflow prepares the
protein, generates solvated replicas, selects paired fragments and collects
ORCA energies and forces. The development objective is to measure matched
energy differences and physical core forces. The blind set stays closed until
you authorize [one final evaluation](#final-evaluation).

## Quick start

Use Python 3.12 or newer on a POSIX system. From the repository root, run
the synthetic example to check the installation without ORCA or a GPU.

```bash
conda env create -f build_tools/environment.yml
conda activate protein-polar
python -m pip install --no-build-isolation --no-deps -e .
protein-polar --help
protein-polar run --pdb tests/fixtures/peptide.pdb --dry-run
protein-polar demo
```

The demo uses five bundled DCDs and produces twenty synthetic labels. Open
`work/demo/reports/decision.md` to review the result. Run
`protein-polar scan --help` or substitute another stage name to see its
options and output location.
For pip installation and local checks, see [CPU development](build_tools/README.md).

Relative paths resolve from the parent of `config/` for the bundled profiles.
For a custom YAML outside a directory named `config`, they resolve from the
YAML file's directory. A dry run prints a JSON plan without creating artifacts.
Use a new run directory if the input files, settings or seed change.

| Starting point | Guide |
| --- | --- |
| PDB, mmCIF or RCSB accession | [Prepare and sample](#from-a-structure-to-labels) |
| Mapped topology and trajectories | [Import prepared inputs](#prepared-input-contract) |
| Selected families | [Stage and collect reference calculations](#reference-calculations) |
| Training fragments | [Preview geodesic scans](#geodesic-scans) |
| Collected labels | [Benchmark and train](#benchmarks-and-training) |
| Trained model | [Export, run trials and acquire](#export-and-trials) |
| Finished trials | [Compare observables](#ensemble-observables) and [evaluate](#final-evaluation) |
| Evaluated model | [Archive a release](#release) |
| Existing run directory | [Resume after upgrading](#resuming-after-an-upgrade) |

## Resuming after an upgrade

- Standalone commands and `run` share stage checks under `checks/`. Keep
  checked files inside the run directory. Older outputs without checks
  cannot be verified retroactively. Each finished reference attempt now
  has a `completed.json` checksum record. Older accepted attempts keep the
  baseline in `accepted.json`. An attempt that changed afterwards is
  quarantined, kept as evidence and repeated within the retry limit.
- Changed code or dependencies are appended to `software.jsonl` when a run
  resumes. `run.json` keeps the original environment and the development
  report lists all of them.
- The selection descriptor now measures φ, ψ, χ1, the named contact, water
  orientation and the nearest other solvent. Selections made with the earlier
  definition cannot be staged or extended. Rounds that already have a manifest
  under `qm/` can still be finished and collected. Otherwise use a fresh run
  directory to regenerate fragments and selections together.
- Models exported from MACE's nonlinear blocks with `apply_cutoff=True` jump in
  energy when an atom crosses the cutoff. TurboMACE prints a warning on export.
  The energy drift reported by `dynamics` then does not improve with the timestep.
- Preflight manifests from earlier versions keep their original families.
- Regenerate old inference launchers with `protein-polar benchmark`. Each
  launcher now identifies a specific request. Keep local checkpoint files
  accessible for verification. A new request under an existing model name
  makes the old results stale until the new benchmark finishes.

## From a structure to labels

Preview the pilot without downloading a structure, creating files or running
calculations. Supply exactly one source. The dry run lists assumptions and
missing prerequisites. It cannot resolve structural ambiguities before reading
the entry.

```bash
protein-polar run --pdb inputs/protein.pdb --run-dir work/local --dry-run
protein-polar run --pdb-id "$PDB_ID" --run-dir work/pilot --dry-run
```

For a short CPU check of preparation and sampling, run the following commands
from the repository. The [smoke profile](config/smoke.yaml) saves only two
frames per replica and cannot establish equilibrium. It uses no ORCA license
when stopping at selection.

```bash
protein-polar prepare --config config/smoke.yaml --run-dir work/small --pdb tests/fixtures/peptide.pdb
for stage in sample fragment select; do
  protein-polar "$stage" --config config/smoke.yaml --run-dir work/small
done
```

For the actual pilot, configure [ORCA resources](#reference-calculations)
first. The following command includes five 5 ns classical trajectories and
up to 12 initial gradient jobs. Use the local file option in place of the
accession if desired. Use `--submit` in place of `--execute-local` to submit
and monitor Slurm arrays for sampling and labeling.

```bash
protein-polar run --pdb-id "$PDB_ID" --run-dir work/pilot --execute-local
# Only after checking the initial results and projected cost
protein-polar run --run-dir work/pilot --execute-local --expand --budget-core-hours "$PILOT_CEILING"
```

Rerun the same command to resume. Keep the configuration, source and seed
unchanged and the original local file available. The run remembers the source
and checks the cached accession download. Keep specifying `--config` for a
custom profile. The CLI prints stage progress to stderr and a JSON result to
stdout. Inspect `progress.json`, `qm/progress.json` and stage checks under
`checks/`. The controller verifies completed files and stops on changes.
A failed stage leaves its inputs and diagnostics available for inspection.

### Preparation and sampling choices

- `source` preserves the original bytes and records the selection in
  `source/origin.json`. Use `--assembly deposited` for the deposited model, or
  name an assembly with `--assembly 1`. Multiple models require
  `--structure-model`. Repeat `--chain` to select chains after assembly.
  The default uses a unique assembly when present.
- `repair` selects one alternate location per residue by mean occupancy,
  repairs supported missing heavy atoms with PDBFixer and rebuilds hydrogens
  at the configured pH. Review `system/preparation.md` for variants, disulfides,
  termini, repairs, omissions and charges. Internal gaps or unsupported
  ligands, metals and cofactors require a resolved structure or mapped inputs.
  Preserve essential partners. Explicit exclusions and overrides use author
  chain and residue identifiers including insertion codes. For example, a
  configuration can specify `preparation.altlocs: {"A:42B": "A"}`,
  `preparation.variants: {"A:15": HID}`, `preparation.retain_waters: true`
  or `preparation.remove_residues: ["B:801"]` for a confirmed disposable group.
- `prepare` generates a periodic ff19SB system with OPC water, 1.2 nm padding,
  neutralizing ions and 0.15 M added NaCl. The initial water packing uses
  OpenMM's four-site TIP4P-Ew box. OPC constraints and virtual sites define
  the final coordinates. Inspect the net charge, actual salt concentration and
  particle counts in `system/solvation.json`. The topology, final atom map,
  system XML and full-precision starting coordinates are under `system/`.
- `sample` minimizes, heats under restraints, releases them in stages and
  runs constant-pressure replicas. Use `sampling.platform` for CPU, Reference,
  CUDA or OpenCL on a compatible installation. The default uses one CPU thread.
  Review density, energy and temperature in `trajectories/<seed>/simulation.json`.
  Checkpoints include the simulation state and the last confirmed DCD boundary.
  Use the same OpenMM build, platform and hardware for resuming a replica.
- `fragment` and `select` discover sites when none are supplied. Set
  `fragments.residues` to a list of residue identifiers to restrict centres,
  or `fragments.sites` to explicit definitions to replace discovery. Review
  `selection/availability.json` for class counts and shortages. The pilot's
  `shortfall: redistribute` fills shortages within the same replica. Set
  `shortfall: error` for strict quotas. Insufficient total candidates still
  stop the run. Oversized complete fragments retain a separate job queue.
  `fragments/decorrelation.json` estimates the effective number of independent
  frames per replica from the backbone torsions. Values far below the number
  of selected families mean that the families repeat the same information.

## Prepared input contract

Use [the pilot configuration](config/protein.yaml) and a separate state file
following [the peptide example](tests/fixtures/state.yaml). Supply one PDB or
mmCIF topology readable by OpenMM and a periodic DCD per replica. The SHA-256
in the map binds it to the exact topology. List every residue in topology order,
its formal charge, and its atom names with zero-based DCD indices. Include
virtual particles in the map. The virtual site list uses the same indices.
Verify trajectory ordering independently since DCD carries no atom names.
Give the first saved time and stride in ps. Supply a fully resolved singlet
system with physical hydrogens and complete connectivity.

For optional manual sites, define each by a unique name, category, generator, core indices, two
bonded indices forming a rotation axis, moving core atoms and a small nonzero
angle in degrees. The protected list pairs zero-based residue indices that
must stay together. The bundled Gly–Ser–Gly, water and sodium coordinates are
synthetic software fixtures and have no experimental interpretation.

## Import and selection

For prepared systems omit the raw source options and use `run` with the
prepared-input configuration. Alternatively, run `prepare`, `sample`, `fragment`
and `select` in order with the same configuration, seed and run directory.
In this mode `sample` imports existing DCDs.
It checks the box and atom count, stores length in Å and resumes by verified
replica. Fragments use the first radius and first strictly larger shell.
Use `segment` for contiguous backbone neighbours or `contact` for spatial
contacts. Define rotations that preserve bonds, and inspect the proposed cuts,
formal charges, conformations and masks before sending calculations.

The class quotas apply independently per replica. The selector fits scaling
on training candidates and records its seeded random comparator in
`selection/audit.jsonl`. Examine `fragments/rejected.jsonl` for failed cuts
or insufficient shells. Cross-split duplicates stop selection.

## Reference calculations

`protein-polar demo` runs the fixture through preflight and collection with
an analytical harmonic gradient. These labels, predictions and timings are
artificial. The demo never launches ORCA, MACE training, GPU jobs or Slurm.

After selection, `protein-polar label` stages inputs for up to three training
families and writes local and Slurm launchers under `workflow/`. The families
cover different fragment classes first and then the range of fragment sizes.
`qm/preflight.json` lists the classes that are not covered and the pilot jobs
whose costs would be extrapolated. The default
reference uses ORCA 6. For ORCA 7, set `orca_major: 7` under `reference` in
your YAML before starting a new run. This changes the protocol and job IDs.
Collection rejects logs from a different major version. See the
[Baskerville smoke test](build_tools/README.md#baskerville-with-orca-7) for
a small Slurm example.

Choose one executor for automatic execution, retries and collection. For
example, in the default pilot directory with the Conda environment active, use

```bash
export ORCA_EXE=/absolute/path/to/orca
export ORCA_NPROCS=1 ORCA_MAXCORE_MB=2000 ORCA_MIN_SCRATCH_MB=100
protein-polar label --execute-local --workers 1
# After checking the preflight, set PILOT_CEILING to the approved total core-hours.
protein-polar label --execute-local --expand --budget-core-hours "$PILOT_CEILING"
```

The worker starts ORCA directly with per-process memory in MB and private
scratch in `SLURM_TMPDIR` or the system temporary directory. Increase the
minimum free scratch per job for your system. Size local concurrency for
available RAM and CPU. On Slurm, replace `--execute-local` with `--submit`,
use a shared filesystem and set your site's `SBATCH_*` variables. The worker
uses `ORCA_NPROCS` or, when unset, `SLURM_CPUS_PER_TASK`. Setting `ORCA_NPROCS`
when staging or submitting an ORCA array requests that many MPI tasks on one
node with one CPU per task. Set `SBATCH_MEM_PER_NODE` to cover all processes
plus overhead. Keep the controller running where `sbatch`, `squeue`,
`sacct` and ORCA are available. Use `--poll-seconds` for the polling interval.

Repeat the same command after interruption. The controller checks submission
receipts and finished array tasks before launching more work. If a submission
has no confirmed job ID, reconcile `workflow/*/submitting.json` with the queue
before resuming. Review `qm/progress.json`, the raw attempts, `qm/quarantine.jsonl`
and `qm/cost.json`. An interrupted or truncated job can retry within the configured
limit. A protocol mismatch, failed SCF or stale coordinates require investigation.
Use `protein-polar collect` to recheck archived results without launching work.

Each attempt records its host and Slurm task in `started.json`. A controller on
another host asks the scheduler whether that task has ended before it repeats
the calculation. If it cannot tell, it stops and names the file to delete once
you have confirmed that the worker is gone.

Only complete families enter `data/train.xyz` and `data/valid.xyz`. The pilot
includes the first 12 accepted jobs. Explicit expansion stages the other 228
under the default configuration. The 48 blind labels and their manifest stay
under `reserved/`. Only the final evaluation reads them. The cost forecast
uses means per 50 atoms and the overall mean for unmeasured bins. Review
those extrapolations before expansion. Staging rechecks the preflight against
the archived attempts. If a preflight result was damaged after expansion, run
`label` without `--expand` to repair only the preflight.

The pilot and each acquisition round have separate totals under `rounds` in
`qm/cost.json`. They include failures and retries plus the forecast for the
remaining jobs. Slurm tasks are charged for their allocated CPUs and elapsed
time once `sacct` reports them. Attempts without any timing have an unknown
cost, which blocks expansion and acquisition. After reviewing the scheduler
records, add `--accept-unknown-costs` to approve the understated forecast.
The budget check cannot enforce a scheduler spending cap.

### Replace an exhausted family

One family that cannot be completed keeps the whole development set incomplete.
Take its `family_id` from `qm/quarantine.jsonl` and inspect the raw attempts
first. Then run

```bash
protein-polar replace --family "$FAMILY_ID" --reason "SCF failed twice"
protein-polar label --execute-local
```

The substitute is the unused candidate of the same replica and class that lies
farthest from the families that remain. This keeps the split, the quotas and
the number of labels. Continue with `label --expand` and the approved budget if
the pilot was already expanded. Use `--round` for an acquisition round. The
decision is recorded in `selection/replacements.jsonl`. The retired attempts
stay in the archive, the costs and the replay exclusions but leave the datasets.
Failed cases are often unusual, so the report states how many were replaced.

### Check the reference

Collection compares the two shells of every development family in
`qm/boundary.json`. A family is sensitive if its reference gap, shift or core
forces change between the shells by more than a development target. Test a third
shell or an embedded reference for such cases. More labels of the same kind
cannot fix them.

After collecting the preflight, compare the ORCA forces with energy differences.

```bash
protein-polar check-forces
# Run the printed local or Slurm launcher, then compare the results.
protein-polar check-forces
```

This takes the smallest accepted training job. It displaces three core atoms of
different elements by 0.001 and 0.0005 Å in both directions and adds one rotated
and translated copy, which makes 13 gradients. Use `--job` and `--atoms` to
choose others. The calculations stay under `force-check/`, outside the pilot
budget and the datasets. The check passes if every difference is within a tenth
of the core force target. The development report names failed checks and says if
none was made.

On a licensed installation, first run a single calculation. Set `JOB` to the
absolute `qm/<job_id>` directory of a small training family and run
`python -m protein_polar.workflow "$JOB" 0`. Use `protein-polar collect` to
inspect its parsed record. Check the actual ORCA version, echoed method, basis,
nonlocal correlation, convergence, charge, spin and atom order on that build.
Review net force and torque before continuing with the preflight.

## Geodesic scans

After `fragment`, use `scan` to interpolate a training fragment between its
existing A and B geometries with
[reactiontools](https://github.com/LouieSlocombe/reactiontools). The endpoints
set the scan range. Each path uses a single shell with the same atoms, caps,
charge and spin throughout. These are local, unrelaxed paths. A torsion scan
covers the existing perturbation, which can be just a few degrees.

For example, after the CPU smoke example above, preview the available sites
and stage one five-image path per available kind.

```bash
opts=(--config config/smoke.yaml --run-dir work/small --scan-name local)
protein-polar scan "${opts[@]}" --dry-run
protein-polar scan "${opts[@]}" --images 5 --per-kind 1
```

| `--scan-kind` | Coordinate measured on each image |
| --- | --- |
| `backbone` | Changing φ or ψ dihedral in degrees |
| `sidechain` | χ1 dihedral in degrees |
| `hbond` | Donor–acceptor distance in Å |
| `salt` | Oppositely charged contact distance in Å |
| `water` | Partner–O–H1–H2 orientation dihedral in degrees |
| `ion` | Partner–ion distance in Å |
| `close` | Short contact distance in Å |
| `custom` | Aligned RMSD from A in Å for manually defined sites |

Repeat `--scan-kind` or `--site` to filter the training candidates by kind or
exact site name. Scans take the first eligible paths in fragment index order,
independently of pilot quotas. `--shell` selects `small` (default) or `large`.
Use at least three images including both endpoints. Use another `--scan-name`
when changing options. For example, to inspect a single water orientation,

```bash
protein-polar scan --config config/smoke.yaml --run-dir work/small \
    --scan-name hydration --scan-kind water --images 7 --shell large
```

Inspect `scans/<name>/coverage.json`, `rejected.jsonl`, `paths/*.xyz` and
`images.jsonl` under the run directory. Missing kinds have an explicit
shortfall. Each path retains the parent frame, family, replica, atom map and
split. The scan checks bonds, contacts and alpha-carbon chirality. The
reported path fraction uses cumulative Cartesian displacement. Geodesic
images can move neighbouring atoms and need not be evenly spaced in the
measured coordinate.

The command stages a separate ORCA queue and prints the pending task count
and script paths. Identical images within the scan share one job. Scan
calculations are outside the pilot budget and dataset. Review costs and
[configure ORCA](#reference-calculations) before launching any work. Set
`ORCA_NPROCS` when staging parallel Slurm jobs. Fixture runs omit launchers.

Run `bash "$LOCAL"` inside a suitable allocation with `LOCAL` set to
`batch.local`. Alternatively, when `batch.tasks` is positive, set `TASKS`
and `SLURM` to `batch.tasks` and `batch.slurm`, then use
`sbatch --array="0-$((TASKS-1))" "$SLURM"`. After the jobs finish, collect
the first example with

```bash
protein-polar collect-scan "${opts[@]}"
```

`energies.csv` gives the coordinate, status, total energy and energy relative
to image zero for each path. Missing energies stay blank. `results.jsonl`
also includes forces and provenance. Inspect `qm/quarantine.jsonl` for failed
attempts. Rerun the same scan command to stage remaining jobs. The worker
lock protects active calculations and interrupted attempts count against
the retry limit. The `jobs` counts printed by `collect-scan` separate accepted,
pending and quarantined calculations. Check the scheduler for manually queued
arrays before resubmitting. The original pilot labels and blind set stay separate.

## Benchmarks and training

Use a separate Conda environment with this package, compatible PyTorch,
mace-torch, graph-electrostatics and TurboMACE on the workers. Pin the builds
you actually validate, starting from [these versions](build_tools/README.md#accelerator-stack).
The CPU environment has no training stack.
`benchmark`, `fit` and `export` write launchers by default. Review the commands
and run the local script or use `--submit` explicitly.

```bash
protein-polar benchmark --model F0
protein-polar benchmark --model F0-L
# Run the baseline scripts and inspect runs/F0/metrics.json first.
protein-polar fit --policy target --smoke --confirm-e0s
protein-polar fit --policy target --committee --confirm-e0s
protein-polar fit --policy mixed --replay inputs/replay.xyz --confirm-e0s
protein-polar fit --policy multihead --replay inputs/replay.xyz --confirm-e0s
# Use the name of a finished training run, as listed by fit.
protein-polar benchmark --model "$NAME"
```

A name from `fit` needs no `--checkpoint` or `--head`. The stage first compares the
settings and files that MACE logged with the staged ones. It refuses unfinished
runs, changed learning rates and nonfinite errors. `runs/<name>/trained.json`
records the selected epoch and warns if the foundation had lower validation
errors. Pass `--checkpoint` for weights trained elsewhere.

Only use `--confirm-e0s` after checking the atomic reference energies against
the foundation checkpoint. The smoke run uses two epochs. Inspect the actual
trainer settings, both heads, gradients and reload behaviour before scaling.
Use `--head` for a verified target head. Committee inputs resample whole training
families. The validation file is fixed. Replay extended XYZ requires the same
unreferenced label convention, `REF_energy`, `REF_forces`, `charge`, `spin`,
`protocol_id`, independent `sample_id`, `frame_id`, `family_id` and
`split=replay`. Check independent provenance manually in addition to the
automatic identity and geometry checks. Replay checks cover every validation
and blind frame and all their candidates, selected or not. Geometries match in
any orientation or atom order within `fragments.duplicate_rmsd_A`. Training
manifests record the replay sample, frame and family identifiers. MACE always
trains multihead fits with its universal Huber loss, so compare their loss
values only with each other.

Alternatively pass `benchmark --model NAME --predictions FILE.jsonl` to
import exactly one row per development sample with `sample_id`,
`geometry_hash`, `energy_eV` and ordered `forces_eV_A`. This input mode
immediately computes the metrics. `source` in `metrics.json` identifies the
model weights or the imported file. The first worker for a named foundation
pins the checksum of the downloaded weights, and later workers refuse others.
Superseded results stay under `runs/<model>/results/`. Gap and shift errors
are in kcal/mol.
Core, cap and shell force change errors are in eV/Å.

## Export and trials

```bash
# Repeat for each committee member with the names from fit.
protein-polar export --model "$NAME"
# Run the generated worker and review models/$NAME/agreement.json.
protein-polar dynamics --model "$NAME"
# Run the generated launcher, one independent start per training replica.
```

Use `--head` for a multihead checkpoint from elsewhere. Only specify `--include-pair-repulsion`
if the checkpoint used that convention. The export worker uses FP64 and exact
radial evaluation. Initial numerical limits are 0.0001 eV for matched gaps
and periodic energy, 0.0001 eV/Å for maximum force component error and
0.00001 e for net charge. Check these limits on the installed builds.
The periodic comparison uses the first full training frame. Plan GPU memory
accordingly. `POLAR_DEVICE` overrides the accelerator default.

`dynamics` moves only physical atoms with their physical masses, one potential
and no constraints. Each trial starts from the last classical frame of a
training replica. It runs Langevin dynamics at constant volume with
`initial_timestep_fs`, `pilot_steps_per_replica` and `rescore_stride_steps` from
the `exploration` settings. Increase the number of steps in a new run once short
trials are stable. An interrupted trial continues from its last saved frame.

A trial stops on nonfinite predictions, a bond outside 0.6 to 1.5 times its
initial length, unbonded atoms closer than 1 Å or three times the target
temperature. `dynamics/<model>/<replica>/result.json` gives the reason, the atoms
and the time per step. The structures before the failure are kept in
`precursors.jsonl`. Finished trials also compare the energy drift without a
thermostat at the full and the halved timestep.

## Acquisition

```bash
members=(member11 member23 member37 member53)
protein-polar explore --round 1 --members "${members[@]}" --live member11
# Run the generated scoring array, one independent model per task.
protein-polar explore --round 1 --members "${members[@]}" --acquire
protein-polar label --round 1 --budget-core-hours "$ROUND_CEILING"
# Run the resulting ORCA batch before collection.
protein-polar collect
```

Acquisition uses unused training candidates from the classical replicas. With
`--live` it adds fragments from the finished trials of one model. Candidates that
repeat a labelled or held-out geometry are rejected in `live_rejected.jsonl`. One
family from each unstable trial is always selected, centred on the atoms that
failed. Per-member files retain frame IDs, hashes and ordered forces.

Inspect `rounds/round_01/calibration.json` before labelling. It compares the
disagreement of the committee with its errors on validation labels. Look at
`confidently_wrong`, which lists atoms with large errors and low disagreement. A
`member_error_overlap` near one means that the members make the same mistakes and
their disagreement says little.

Four labels travel together. The default 25 families alternate 13/7/5 and 12/8/5
for disagreement, diversity and random controls. Unstable trials count towards
disagreement. Rerun F0 and refit on cumulative data after each round. The
configured round limit forces a review.

## Ensemble observables

```bash
protein-polar observe
protein-polar observe --ensemble F0
protein-polar observe --ensemble "$NAME"
```

The first command describes the classical training and validation replicas. The
others describe finished trials and skip their first quarter. The reports under
`observables/` cover density, native contacts, helical and extended backbone
fractions, waters near polar protein atoms, χ1 populations, Cα fluctuations and
the oxygen distribution of water. Trials have a fixed volume, so their density
says nothing about the model. The water distribution is normalized by the whole
box and does not approach one near a protein.

Intervals treat replicas as independent. A mean needs at least three replicas
with ten decorrelated frames each. Otherwise it is marked inconclusive. A side
chain that never changes state is also inconclusive.

## Development review

After benchmarking F0 and any candidates, run `protein-polar validate`.
The report at `work/pilot/reports/decision.md` summarizes validation errors.
`reports/metrics.json` includes per-class statistics and paired 95% bootstrap
intervals from 2,000 resamples of source frames. Families from the same frame
stay together. One frame gives no interval, and adjacent frames can remain
correlated. Stale results are excluded until rebenchmarked. The report also shows
the reference checks, unstable trials and ensemble observables. It never chooses
a model or reads blind data.

The default pilot aims for gap and shift MAE below 0.5 kcal/mol and core
force component MAE below 0.05 eV/Å. Edit these values before creating a run.
See [the follow-up checklist](FOLLOW_UP.md) for steps that need the target system.

## Final evaluation

The blind set can test one candidate once. First finish the development stages
for F0 and the candidate, including `check-forces`, `dynamics` and `observe`. Then
copy [the plan template](config/evaluation.yaml) and fill in every entry. These are
scientific decisions, such as the independent reference populations, the
tolerances and the fragment classes that must not deteriorate.

```bash
protein-polar evaluate --plan inputs/evaluation.yaml
# This prints a frozen_id. Reserved labels are still closed.
protein-polar evaluate --plan inputs/evaluation.yaml --open-blind-set "$FROZEN_ID"
# Run the generated launcher, then finish with
protein-polar evaluate --plan inputs/evaluation.yaml
```

Freezing binds the plan, data, code, weights, exports and observables. After the
blind set is opened, any change to them is refused. Finish with the same installed
version. `evaluation/report.md` states one of four decisions with its reasons.

| Decision | When |
| --- | --- |
| `resolve_reference_or_sampling_issue` | The reference or sampling cannot settle the comparison |
| `deploy_refined` | The candidate meets every tolerance and improves the observable beyond its uncertainty |
| `retain_foundation` | F0 meets every tolerance and the candidate shows no clear benefit |
| `collect_targeted_data` | Neither model meets the tolerances, or the candidate is unstable |

An opened blind set cannot test another model. If its result guides further
training, collect a new one. Each pilot replica holds only a few independent
frames, so add blind replicas for quantitative conclusions.

## Release

Copy [the release terms](config/release.yaml) and fill in the licenses, the
limitations and whether weights may be passed on. Then archive one model.

```bash
protein-polar bundle --model "$NAME" --terms inputs/release.yaml
```

This verifies every stage receipt and writes `release/<model>.tar.gz` with the
settings, development labels, splits, software versions, reports, costs and
commands to repeat the study. Reserved labels, trajectories and raw ORCA output
stay behind and are listed. The recipient can check the unpacked archive with
`python -m protein_polar.bundle FOLDER`. Before sharing, review the files listed
under `contain_local_paths`, which can reveal user or machine names.
