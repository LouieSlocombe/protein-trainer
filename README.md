# protein-polar

A Conda-based implementation of the [MACE-POLAR experiment plan](MACE_POLAR_Protein_Fine_Tuning_Plan.md)
for pre-prepared, explicitly mapped OpenMM systems. The development objective is to
measure matched energy differences and physical core forces. Blind evaluation
and production calculations are deferred.

```bash
conda env create -f build_tools/environment.yml
conda activate protein-polar
python -m pip install --no-build-isolation --no-deps -e .
protein-polar label --config config/protein.yaml --run-dir work/pilot --dry-run
protein-polar demo
```

Open [the demo report](work/demo/reports/decision.md) after running the example.
The bundled peptide uses five DCDs and produces twenty synthetic labels.

All paths are relative to the directory containing `config/` unless absolute.
A dry run prints the resolved inputs, missing files, dependency, counts and
output without creating run artifacts. Use a new run directory if the input
files, settings or seed change. See [CPU development](build_tools/README.md).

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

Define each site by a unique name, category, generator, core indices, two
bonded indices forming a rotation axis, moving core atoms and a small nonzero
angle in degrees. The protected list pairs zero-based residue indices that
must stay together. The bundled Gly–Ser–Gly, water and sodium coordinates are
synthetic software fixtures and have no experimental interpretation.

## Import and selection

Run `prepare`, `sample`, `fragment` and `select` in order with the same
configuration, seed and run directory. Here `sample` imports existing DCDs.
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

On real inputs, after selection, `protein-polar label` writes ORCA 6 inputs
for three training families and local and Slurm scripts under `workflow/`
in the run directory. Paths resolve on the worker and require a shared
filesystem. Activate the CPU environment, export an absolute `ORCA_EXE` and
set `ORCA_NPROCS` and `ORCA_MAXCORE_MB` (per process). Use the printed
`bash /path/to/local.sh` or explicitly request `protein-polar label --submit`
with your site's `SBATCH_*` variables. Each task uses `SLURM_CPUS_PER_TASK`
when present. Submission receipts prevent repeat submission of the same batch.
Do not submit a replacement while earlier jobs are running.

Run `protein-polar collect` to check attempts and write `qm/cost.json`,
`qm/quarantine.jsonl`, `data/train.xyz` and `data/valid.xyz`. Only complete
families enter the datasets. Rerun label for bounded retries. Inspect the
reference protocol, charge, force signs, large forces, numerical convergence,
cost bins and unmeasured size classes before expanding. The forecast uses
means per 50 atoms and falls back to the overall mean for missing bins.
The budget checks projected cost and cannot enforce a scheduler spending cap.

```bash
protein-polar label --expand --budget-core-hours "$PILOT_CEILING"
# Review the expanded launchers, then run them locally or add --submit.
protein-polar collect
```

The pilot includes the first 12 accepted jobs. The 48 blind labels and
their manifest go under `reserved/`. No blind scoring command is provided.

## Benchmarks and training

Use a separate Conda environment with this package, compatible PyTorch,
mace-torch, graph-electrostatics and TurboMACE on the workers. Pin the builds
you actually validate. The CPU environment has no training stack.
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
protein-polar benchmark --model F1 --checkpoint /path/to/trusted.model
```

Only use `--confirm-e0s` after checking the atomic reference energies against
the foundation checkpoint. The smoke run uses two epochs. Inspect the actual
trainer settings, both heads, gradients and reload behaviour before scaling.
Use `--head` for a verified target head. Committee inputs resample whole training
families. The validation file is fixed. Replay extended XYZ requires the same
unreferenced label convention, `REF_energy`, `REF_forces`, `charge`, `spin`,
`protocol_id`, independent `sample_id`, `frame_id`, `family_id` and
`split=replay`. Check independent provenance manually in addition to the
automatic identity and geometry checks.

Alternatively pass `benchmark --model NAME --predictions FILE.jsonl` to
import exactly one row per development sample with `sample_id`,
`geometry_hash`, `energy_eV` and ordered `forces_eV_A`. This input mode
immediately computes the metrics. Gap and shift errors are in kcal/mol.
Core, cap and shell force change errors are in eV/Å.

## Export and acquisition

```bash
protein-polar export --model member11 --checkpoint /path/to/member11.model
# Run the generated worker for each member and review its agreement.json.
protein-polar explore --round 1 --members member11 member23 member37 member53
# Run the generated scoring array, one independent model per task.
protein-polar explore --round 1 --members member11 member23 member37 member53 --acquire
protein-polar label --round 1 --budget-core-hours "$ROUND_CEILING"
# Run the resulting ORCA batch before collection.
protein-polar collect
```

Use `--head` for a multihead export. Only specify `--include-pair-repulsion`
if the checkpoint used that convention. The export worker uses FP64 and exact
radial evaluation. Initial numerical limits are 0.0001 eV for matched gaps
and periodic energy, 0.0001 eV/Å for maximum force component error and
0.00001 e for net charge. Check these limits on the installed builds.
The periodic comparison uses the first full training frame. Plan GPU memory
accordingly. `POLAR_DEVICE` overrides the accelerator default.

Acquisition uses unused training candidates from the supplied DCDs. It does
not run MD. Per-member files retain frame IDs, hashes and ordered forces.
Inspect validation calibration in `rounds/round_01/calibration.json` before
labelling. Four labels travel together. The default 25 families alternate
13/7/5 and 12/8/5 for disagreement, diversity and random controls. Rerun
F0 and refit on cumulative data after each round. The configured round
limit forces a review. Generating new trajectories requires a separate
sampling campaign and a new immutable run directory.

## Development review

After benchmarking F0 and any candidates, run `protein-polar validate`.
The report at `work/pilot/reports/decision.md` summarizes validation errors.
`reports/metrics.json` includes per-class statistics and paired 95% bootstrap
intervals from 2,000 resamples of source frames. Families from the same frame
stay together. One frame gives no interval, and adjacent frames can remain
correlated. Stale results are excluded until rebenchmarked. No stage chooses
a model for deployment or evaluates blind data.

The default pilot aims for gap and shift MAE below 0.5 kcal/mol and core
force component MAE below 0.05 eV/Å. Edit these values before creating a run.
The development configuration has a project-wide 85% coverage threshold
including branches. See [the follow-up checklist](FOLLOW_UP.md) for
hardware validation and work deliberately left outside the CPU example.
