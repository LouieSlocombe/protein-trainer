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
python -m protein_polar prepare --config config/demo.yaml --run-dir work/demo
```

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
