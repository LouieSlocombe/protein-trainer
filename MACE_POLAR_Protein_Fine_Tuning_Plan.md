# Fine-tuning MACE-POLAR for an individual protein

**Portable implementation plan · Version 1.0 · 21 December 2026**

**Goal.** Given a protein structure and a specified biological state, produce a validated MACE-POLAR potential for atomistic molecular dynamics (MD) in explicit solvent. Use OpenMM for initial sampling, ORCA for electronic reference data, `mace-torch` for fitting and TurboMACE for inference and exploration. The acceptance decision is whether a fine-tuned model improves the target observable while retaining stable behaviour across the solvated system.

**Recommended first experiment.** Measure the pretrained model's errors on paired fragments of increasing size. Correct the largest reproducible errors, then repeat the same tests in full-system simulations. Keep the pretrained model if it already meets the scientific requirements.

**How to use this file.** Start with the configuration in section 1 and build the stages in the order listed in section 9. The stage names specify a proposed Python package. Sections 6 and 7 contain commands for existing software. This is an implementation plan with adjustable defaults. The shell syntax, example configuration and the two NumPy helpers have been checked. The electronic calculations, training and MD require validation on the target hardware.

**Where to start**

- If trajectories already exist, validate their states, units and atom mappings in section 3, then start fragment extraction.
- If electronic labels already exist, audit their conventions and split provenance in section 5 before purchasing new calculations.
- If a model is already trained, begin with export agreement and independent tests in sections 7 and 8. Use any failed checks to guide the next data collection round.

## 1. Define the experiment before running calculations

The default case is one soluble, folded protein in a defined assembly and protonation state. Include all physical atoms of the protein, water, ions and any supported partners in production. Use finite, chemically complete fragments for most electronic structure calculations. Evaluate the final potential on the entire system in one consistent periodic calculation.

Choose one primary observable and a measurement protocol. Record the temperature, pH used for preparation, salt concentration, reference uncertainty, and the largest error that would change the scientific conclusion.

| Scientific objective | Include in the candidate pool | Main validation |
|---|---|---|
| Native-state dynamics | Core packing, surface hydration, turns, secondary structure, alternate rotamers | Residue-resolved flexibility, NMR couplings or order parameters where available |
| Conformational switching | Both endpoint structures, intermediates and partially broken contacts | State populations and free-energy differences with sampling uncertainty |
| Ligand binding | Apo and bound states, free ligand in water, alternate poses and displaced waters | Relative interaction energies and an independently converged binding observable |
| Metal or cofactor chemistry | Alternative coordination and hydration motifs, relevant electronic states | Geometry, state-resolved energy differences and distortion forces |
| Reactive chemistry | Reactants, products, competing pathways, barrier regions and off-path distortions | Energy profiles, projected forces and converged free-energy barriers |

Record the intended scope of the model. Folding, mutations, new ligands, disordered proteins and membrane environments each need representative training and validation ensembles. Treat changes of protonation, oxidation or spin explicitly. A single fixed-composition trajectory does not establish pH-dependent populations.

### Configuration to implement

Save this example as `config/protein.yaml` in a new project. All paths are relative to its project root. Replace the input and scientific targets for each system. Use separate manifests for different chemical states.

~~~yaml
schema_version: 1
project: protein_pilot
input: inputs/protein.cif
state_id: native_01
target: native_state_dynamics
primary_observable: sidechain_rotamer_populations
conditions:
  temperature_K: 300
  pressure_bar: 1.0
  preparation_pH: 7.0
  added_salt_M: 0.15
sampling:
  protein_xml: amber19/protein.ff19SB.xml
  water_xml: amber19/opc.xml
  solvent_padding_nm: 1.2
  production_ns_per_replica: 5
  output_stride_ps: 10
  seeds: [101, 202, 303, 404, 505]
  split_by_replica:
    train: [101, 202, 303]
    validation: [404]
    blind_test: [505]
fragments:
  heavy_atom_cutoffs_A: [3.5, 5.5, 7.5]
  soft_atom_limit: 250
  boundary: ACE_NME
  pilot_families_per_replica: 12
  structures_per_family: 4
reference:
  engine: ORCA
  method: wB97M-V
  basis: def2-TZVPD
  task: EnGrad
  max_accepted_pilot_labels: 240
fit:
  foundation: polar-1-m
  compare_foundation: polar-1-l
  member_seeds: [11, 23, 37, 53]
  batch_size: 2
  max_epochs: 60
  single_head_lr: 0.001
  replay_lr: 0.0001
  replay_fraction_if_mixed: 0.25
exploration:
  labels_per_round: 100
  selection_fraction: {disagreement: 0.50, diversity: 0.30, random: 0.20}
  max_rounds_before_review: 3
  initial_timestep_fs: 0.5
  pilot_steps_per_replica: 20000
  rescore_stride_steps: 100
~~~

During preparation, resolve assembly, alternate locations, termini, retained waters, residue variants, missing residues, disulfides, cofactors, metal identities, net charges and multiplicities in `inputs/state.yaml`. Fail early on unresolved chemistry. Derive each fragment's charge from its actual atoms and caps. A neutral periodic cell can contain many charged fragments.

## 2. Build the smallest useful pipeline

Use a Python package with a command-line interface, a validated configuration model and independent stages. A local run and a Slurm run should use the same scientific functions. Keep system-specific executable paths, scheduler settings and credentials outside the portable configuration.

| Stage to implement | Responsibility | Persistent output |
|---|---|---|
| `prepare` | Resolve the structure, assign states, map atoms and create the solvated system | `system/state.json`, topology, coordinates and OpenMM system XML |
| `sample` | Run and resume independent replicas, save box vectors and times | `trajectories/<replica>/` |
| `fragment` | Extract, cap, validate and deduplicate candidates | `fragments/index.jsonl` and geometries |
| `select` | Apply quotas and diversity selection inside each split | `selection/round_00.jsonl` |
| `label` and `collect` | Write ORCA jobs, parse results, quarantine failures and assemble datasets | `qm/<job_id>/`, `data/*.xyz`, `data/manifest.jsonl` |
| `benchmark` and `fit` | Score the foundation models, train eligible candidates and store diagnostics | `runs/<run_id>/` |
| `export` and `explore` | Verify exported weights, run short MD, rank new environments | `models/`, `rounds/<round_id>/` |
| `validate` | Compare fragment, periodic and experimental observables | `reports/decision.md` and `reports/metrics.json` |

**Dependencies.** Use OpenMM and MDTraj or MDAnalysis for topology and trajectories, ASE for structures and extended XYZ, NumPy and SciPy for analysis, and RDKit or equivalent residue templates for chemical checks. Use a compatible PyTorch, `mace-torch` with its polar dependencies and TurboMACE. Provision ORCA separately. Prefer separate locked environments for sampling and fitting if GPU dependency versions conflict. Start with CPU functional tests, then benchmark the intended GPU build.

**Reproducibility.** Record package versions, source revisions, checkpoint hashes, ORCA version, basis settings, GPU and driver, random seeds, config hash and input hashes. Assign immutable IDs to states, source frames, fragment families and calculations. A changed geometry or reference protocol creates a new job. Write outputs atomically and make repeated runs skip only verified complete work.

**Interface.** Give each stage the same arguments for the project configuration, run directory, seed and dry-run mode. For example, the first proposed command is `python -m protein_polar prepare --config config/protein.yaml --run-dir work/pilot --dry-run`. Resolve data paths against the project root, treating the run directory as a location for logs and job state. A dry run prints resolved inputs, stage dependencies, estimated job counts and planned outputs without submitting jobs.

**First deliverable.** Implement a local dry run that takes one stored frame through extraction, capping, job writing and dataset assembly with a known gradient fixture. Test a neutral peptide, a charged contact, a disulfide and a water crossing a periodic boundary before generating a large candidate pool.

## 3. Sample the whole protein and split the data

1. **Prepare.** Build the intended biological assembly. Check missing loops, histidine tautomers, terminal charges, disulfide connectivity and buried waters. Verify every atom matches an appropriate force-field template. Supply independently checked parameters for nonstandard partners. Unsupported states need alternative sampling or imported trajectories.
2. **Equilibrate.** For an ordinary soluble system, start with Amber ff19SB and OPC water in OpenMM [1]. Minimise, heat under restraints, release restraints in stages and equilibrate at the specified pressure. Use periodic electrostatics. Check density, energy, contacts and the target coordinate before collecting production frames.
3. **Pilot.** Run five independent 5 ns production replicas, initially saving every 10 ps. This yields about 2,500 candidate frames excluding initial snapshots. A constrained classical 2 fs step is a starting choice. Estimate decorrelation from contact or torsion autocorrelation. Extend sampling or start from additional conformers if the relevant states are absent. Five short replicas do not establish equilibrium.
4. **Split before extraction.** Three replicas supply training, one supplies validation, and one remains blind. All nested fragments, nearby perturbations, path images and derivatives of one parent stay together. Check exact and near duplicates across splits. Reserve an independent conformer or contact family if claiming transfer to a new state. Prevent any blind-test structure from entering replay or active learning.
5. **Convert carefully.** Reassemble bonded components across periodic boundaries and image neighbours relative to the extraction centre using the cell vectors. Convert nm to Å once. Strip virtual sites, including the fourth OPC site, before electronic calculations and full-ML inference. Keep physical H and O atoms and an explicit source-index map. Restore physical masses when leaving a mass-repartitioned classical model.

The classical force field supplies configurations. Use electronic single points for training labels. Add short unconstrained model trajectories after the first stability check to cover X–H stretches and other motions suppressed by classical constraints.

## 4. Fragment, select and diagnose missing physics

### 4.1 Make chemically meaningful fragments

Use two generators. One extracts contiguous peptide segments around backbone torsions. The other extracts spatial contacts, including residues far apart in sequence. Treat radii as initial selection rules for whole groups.

1. Choose the central atoms, interaction or torsion. Select residues by minimum heavy-atom distance to that centre. Build successive shells from the configured radii. Include complete water molecules and retain relevant first-shell ions.
2. Expand across protected bonds, covalent modifications, disulfides and metal coordination shells. Preserve real termini. Cap internal peptide cuts with acetyl and N-methylamide groups aligned to the original backbone. Merge adjacent segments when caps would overlap. Move a problematic cut farther out or reject the fragment.
3. Keep the observed core fixed during cap placement. Optimise only newly added atoms where required. Check valence, chirality, collisions, missing ligands, protonation and formal charge. Verify electron count and multiplicity are compatible. Flag highly charged, exposed fragments for shell expansion or independent embedded validation.
4. Use 250 atoms as an advisory cost limit. Route larger intact fragments to a separate queue, or choose a smaller centre. Never satisfy the limit by silently dropping essential coordination partners. Retain core, boundary, cap and solvent masks.

The OMol25 preparation protocol provides a precedent for capped pocket and protein-contact fragments [2]. Explicitly test how sensitive each central force is to the choice of boundary.

### 4.2 Spend the first 240 labels on matched comparisons

For each replica select **12 families**. A family comprises a single environment, two related geometries and two shell sizes. The four labels are small A, small B, expanded A and expanded B. Change only a local coordinate between A and B, for example a small rotamer displacement, hydrogen-bond compression or a water reorientation. Keep the same atom list, charge, multiplicity and boundary within each A/B pair. Keep common core coordinates identical across sizes. Choose displacements that avoid clashes and represent accessible states.

| Family class | Families per replica | Labels over five replicas |
|---|---:|---:|
| Backbone, turns and secondary structure | 3 | 60 |
| Side-chain rotamers and buried packing | 3 | 60 |
| Hydrogen bonds and salt bridges | 2 | 40 |
| Hydrated surface and ion contacts | 2 | 40 |
| Target-specific, rare or compressed contacts | 2 | 40 |
| **Total** | **12** | **240** |

This gives 144 training, 48 validation and 48 blind labels. Adapt quotas to the protein, documenting changes. Start with three families from training for a 12-job cost and quality check. Count those accepted jobs towards the 240. Pilot labels exclude retries, finite-difference checks and separate external controls.

Select representative families within each class using farthest-point sampling on standardised local descriptors. Encode backbone and side-chain angles as sine/cosine pairs. Include contact distances, hydration, charge, coordination and optional pretrained atomic features. Keep rare chemistry represented. Fit descriptor scaling on training candidates only and apply the frozen transform to validation and blind pools. Use a seeded random comparator. A descriptor-based selector can be replaced later without changing the fragment or label format.

### 4.3 Compare the pretrained checkpoints first

Compute predictions for `polar-1-m` and, where affordable, `polar-1-l` on identical development geometries [3]. For each method calculate

~~~text
gap_small = E(small B) - E(small A)
gap_large = E(large B) - E(large A)
environmental_shift = gap_large - gap_small
~~~

Score the model error against DFT for each quantity. Also compare the change in force on common core atoms as the shell grows. These quantities reveal sensitivity to the added environment and to capping. They are finite-cluster diagnostics. No energy difference between systems of unlike composition is interpreted as a reaction energy.

| Observation | Decision |
|---|---|
| The small-fragment gap is inaccurate | Add targeted torsion, distortion or short-range interaction scans. |
| The gap is accurate but the environmental shift is poor | Add larger hydrated fragments and charged contacts. Move the boundary and retest. |
| DFT core forces change substantially with shell size | Test a third shell or converged embedded reference before fitting more small fragments. |
| Both fragment sizes pass but the periodic ensemble fails | Investigate long-range electrostatics, solvent, protonation, integration and sampling. |
| The foundation model meets the target | Retain it and spend the remaining budget on independent validation. |

## 5. Generate and verify electronic reference labels

**Default reference.** Use isolated, nonperiodic, explicit-atom clusters at the OMol25 level, ωB97M-V/def2-TZVPD. Use ORCA 6, RIJCOSX, def2/J, DEFGRID3, tight SCF settings and analytical gradients [2, 4]. Check all numerical settings against the linked reference implementation. The following input is a starting template for a conventional closed-shell singlet. Render the charge, multiplicity and XYZ filename from the manifest. Select the electronic state deliberately for open shells, metal complexes or bond breaking.

~~~text
! wB97M-V def2-TZVPD def2/J RIJCOSX DEFGRID3 NoUseSym EnGrad
%scf
  Convergence Tight
  MaxIter 300
  Thresh 1e-12
  TCut 1e-13
end
* xyzfile 0 1 geometry.xyz
~~~

Use identical settings across all members of a comparison. Check the functional, nonlocal correlation, basis and gradients in the actual output before scaling. Avoid additional dispersion corrections with this reference. If a different reference is chosen, assign it a separate protocol ID and align the atomic energies or fit a separate head.

**Protect the mapping from inputs to labels.** Exclude all MD bias, restraint and classical energy terms. Store every atom used in the electronic calculation, including caps. Do not train a bare fragment against energies that depend on unseen external charges. For a reference with electrostatic embedding, keep the full external environment and boundary convention. Use those results as independent validation unless the training and deployed model explicitly support the same coupling. A uniform input field cannot reproduce an arbitrary charge distribution.

### Required data contract

| Field | Storage and meaning |
|---|---|
| `species`, `pos` | Ordered elements and Cartesian positions in Å, as used in the final calculation |
| `REF_energy` | Total electronic single-point energy including nuclear repulsion, eV per configuration |
| `REF_forces` | Physical forces, shape `(N, 3)`, eV/Å |
| `charge`, `spin` | Integer net charge in elementary charges and spin multiplicity `2S+1`, with 1 for a singlet |
| `pbc` | False on all axes for the finite training clusters |
| `sample_id` | Stable key connecting the extended XYZ record to provenance and masks |

The ordinary energy-and-force fit needs no DFT-derived atomic charge or multipole targets [3]. Write unreferenced energies consistently with the selected checkpoint. Check any imported replay dataset's energy zero, including any atom or charge offsets, before mixing it into the same output head.

**Manifest.** Write one JSON object per sample, including `sample_id`, `family_id`, `state_id`, `replica`, `frame_index`, `time_ps`, `split`, `round`, `fragment_class`, `shell`, `variant`, `source_atom_indices`, `core_indices`, `cap_indices`, `charge`, `spin`, `protocol_id`, `geometry_hash`, `job_id`, `status` and `raw_output_path`. Use zero-based indices and `null` for synthetic caps in the source map. Record class, site and selection scores even for rejected candidates.

**Conversion helper.** Read the total energy and Cartesian gradient from the same successful ORCA calculation. For an `.engrad` parser returning hartree and hartree/bohr, apply this conversion exactly once. ASE calculator results may already be in eV and eV/Å.

~~~python
import numpy as np

def convert_orca(energy_hartree, gradient_hartree_bohr, n_atoms):
    g = np.asarray(gradient_hartree_bohr, dtype=np.float64)
    if n_atoms < 1 or g.shape != (n_atoms, 3):
        raise ValueError("Expected one Cartesian gradient per atom")
    if not np.isfinite(energy_hartree) or not np.isfinite(g).all():
        raise ValueError("Non-finite electronic label")
    hartree_eV, bohr_A = 27.211386245981, 0.529177210544
    return float(energy_hartree) * hartree_eV, -g * hartree_eV / bohr_A
~~~

**Collection tests**

- Accept only normally terminated, converged calculations with matching atom order, coordinates, state, electron count and finite energy and gradients. Check spin contamination when applicable. Inspect anomalously small gaps, electron loss, extreme forces and endpoint discontinuities rather than deleting all high-force examples.
- Verify the force sign with central energy differences on several atoms. Start at ±0.001 Å and vary the displacement to distinguish numerical noise from a real discrepancy. Check translation and rotation invariance within numerical precision.
- Round-trip through ASE extended XYZ and the actual MACE loader. Assert units, shapes, charge, multiplicity, PBC and sample IDs. Verify that a deliberately charged example remains charged. Produce `data/train.xyz`, `data/valid.xyz` and `data/blind.xyz`. Keep the blind file out of training and model selection.
- Quarantine failed jobs with a reason and bounded retries. Preserve the original outputs. Replace a failed paired comparison within its original split if necessary. Count complete families separately from valid individual labels.

**HPC execution.** Group Slurm arrays by measured cost, basis size and electronic state. Give each task a private scratch directory. Match ORCA parallelism and memory per process to the allocation, and archive the input, output, gradient, timings and exit status. Calculate core-hours as allocated cores × elapsed hours per job. Use the first 12 jobs to forecast the remaining cost by size class, including failed attempts. Set a cost ceiling before each expansion.

## 6. Train competing models with mace-torch

Use the same validation examples, training labels and compute accounting for all candidates. Establish the simplest viable baseline before adding custom losses. General MACE benchmarks support full-parameter fine-tuning for narrow targets and replay for preserving performance outside the new dataset [5, 6]. Verify the trade-off for the selected protein.

| Candidate | Training policy | Reason to include |
|---|---|---|
| F0 | Unmodified MACE-POLAR-1-M, plus 1-L if affordable | Quantify the benefit of additional training |
| F1 | All parameters trainable, target labels only | Measure attainable local improvement |
| F2 | All parameters trainable with diverse replay | Check whether preserving the foundation model improves stability |

### F1 starting command

Run from the project root in an environment with polar support. Pre-stage the trusted foundation checkpoint on systems without internet access. Check `mace_run_train --help` against the pinned release, then try `--dry_run` if available and a two-epoch smoke test in a separate directory. Verify initial energy differences and forces against the foundation calculator. Use `--E0s=foundation` only after confirming compatible reference energies.

~~~bash
mkdir -p runs/F1_11 models
mace_run_train \
  --name=protein_F1_11 --seed=11 \
  --work_dir=runs/F1_11 --model_dir=models \
  --model=PolarMACE --foundation_model=polar-1-m \
  --foundation_model_elements=True --multiheads_finetuning=False \
  --train_file=data/train.xyz --valid_file=data/valid.xyz \
  --energy_key=REF_energy --forces_key=REF_forces \
  --total_charge_key=charge --total_spin_key=spin \
  --E0s=foundation --loss=weighted --stress_weight=0 \
  --energy_weight=10 --forces_weight=10 \
  --lr=0.001 --ema --ema_decay=0.999 --clip_grad=1.0 \
  --weight_decay=0 --batch_size=2 --valid_batch_size=2 \
  --max_num_epochs=60 --patience=10 \
  --default_dtype=float64 --device=cuda --save_cpu
~~~

Treat the learning rate as a starting point. If the first steps sharply worsen the original predictions, inspect the data and initialisation, then compare `0.0001`. Avoid fitting the atomic reference energies by a straight average over molecular training structures. Record the actual learning rate, effective batch size, exponential moving average decay, selected epoch and held-out metrics. Check that the exported model includes every production element.

### F2 replay experiment

Reserve diverse, independent examples of backbone chemistry, solvent, ions, noncovalent contacts and short-range repulsion. Include environments that are common in the production box even when they are rare in the new labels. Keep an additional control set outside replay.

- **Preferred comparison when supported.** Try a two-head run with a separate pretraining file, `--multiheads_finetuning=True` and `--pt_train_file=data/replay.xyz`. Supply compatible original labels or predictions of the frozen foundation on the replay structures. Start around `1e-4`. Check the effective loss and optimiser settings in logs because the trainer can override defaults [7]. Verify two distinct outputs, correct per-head data assignment, gradients, model reload and export of the target head before scaling.
- **Portable fallback.** Use the F1 command with new output paths and a combined training file containing initially 75% target and 25% compatible replay structures by count. With 144 training labels this is 48 replay structures. Use one consistent reference convention. Report this as a mixed single-head experiment. Keep the target validation set unchanged.
- **Guard against forgetting.** Compare independent control errors, close-contact repulsion, water structure and trajectory stability. Teacher predictions preserve existing behaviour and cannot supply missing reference physics. Use new DFT labels where the original model is wrong.

Choose between F0, F1 and F2 on validation results. Include relative energy gaps, environmental shifts and forces on core atoms excluding caps. If these metrics remain poor despite low average errors, implement a family-aware batch sampler with an additional loss on within-composition energy gaps or projected forces. This is custom development beyond the command above.

## 7. Export and run active learning with TurboMACE

The TurboMACE revision inspected for this plan excludes polar electrostatics from its trainable path. It supports PolarMACE inference. Its built-in `Committee` constructor rejects polar models [8]. Evaluate members independently and aggregate the resulting forces. This keeps the workflow usable without a TurboMACE code change.

### Export and numerical agreement

For the F1 example, confirm the file exists at the logged output path. Check the checkpoint's pair-repulsion convention against the pinned exporter. Add `--polar-pair-repulsion include` if the checkpoint actually used the corrected pair-repulsion term. For a multihead checkpoint, use `--head` with the verified target head name. Export one polar head per file [9].

~~~bash
turbomace-export models/protein_F1_11.model -o models/protein_F1_11.tmace
~~~

Compare the original and exported calculators on neutral and charged clusters, distorted contacts and a small periodic solvated cell. Use identical positions, cell, periodic flags, system charge, multiplicity and zero applied field. Start with `tm.load(path, device="cuda:0", precision="fp64", radial="exact")`. Compare the same energy differences, maximum force-component error, net charge and, for fully periodic cells, stress if required. Investigate discrepancies above the numerical tolerances for the installed release [10]. Verify any later precision or spline change on the same panel. Keep numerical errors well below the scientific tolerance.

For the entire solvated system, measure time per step and peak memory on the actual box. Preserve physical masses and remove classical water constraints and virtual sites. Use a single well-defined potential for all physical atoms. Do not add classical protein or solvent interactions a second time.

### Exploration and acquisition

1. If refinement is needed, fit four candidates using different seeds and bootstrap resampling of complete training families. Keep the validation and blind partitions fixed. Confirm that the members have meaningfully different residuals. Use the best validated member for short MD and rescore saved frames with all members.
2. Start with 20,000 steps at 0.5 fs per independent trial, equivalent to 10 ps. Save a scoring frame every 100 steps. Monitor temperature, minimum distances, chemistry, finite forces and energy. Check short unthermostatted trajectories for integration drift. Compare against a halved timestep. These runs expose immediate failures only.
3. For each saved frame, call `model.compute(atoms, forces=True, stress=False)["forces"]` for each exported member. Save the ordered forces with the frame ID, atom-map hash, model ID and units. Process one checkpoint at a time if GPU memory is limited. Reject mismatched maps before stacking the arrays.
4. Compute the per-atom root-mean-square deviation of each force vector from the member mean. Use the following helper on one frame at a time.

~~~python
import numpy as np

def force_disagreement(member_forces):
    """Input has shape (members, atoms, 3). Output is in eV/Å."""
    f = np.asarray(member_forces, dtype=np.float64)
    if f.ndim != 3 or f.shape[0] < 2 or f.shape[1] < 1 or f.shape[2] != 3:
        raise ValueError("Expected at least two aligned force arrays")
    if not np.isfinite(f).all():
        raise ValueError("Non-finite prediction")
    delta = f - f.mean(axis=0, keepdims=True)
    return np.sqrt(np.mean(np.sum(delta * delta, axis=2), axis=0))
~~~

5. Calibrate disagreement against observed force errors on labelled validation geometries. Report error by score bin and identify confidently wrong cases. Rank within each chemical class by a high percentile over the local core. Keep separate quotas for bulk solvent and protein sites. Combine the ranking with distance to existing descriptors. A cell-wide maximum alone is strongly affected by atom count.
6. For an initial 100-label round, target 50 labels around uncertain environments, 30 around diverse environments and 20 random controls. Deduplicate across classes. With four labels per family, use 13 uncertain, 7 diverse and 5 random families in the first round. Alternate 12, 8 and 5 in the next round to recover the intended proportions over two rounds. Include precursors to any instability. Remove restraint contributions from all new labels.
7. Add accepted labels to training only. Retrain using cumulative data and the same starting foundation. Compare each round with the prior best model and F0. Recheck after three rounds or earlier if improvements plateau. Investigate systematic failures before purchasing more labels.

**Cost rule.** A 240-label pilot plus three 100-label rounds gives 540 accepted new DFT labels before separate controls. Treat several thousand calculations as a possible later expansion justified by learning curves. For very expensive environments, prioritise matched validation over increasing the number of similar samples.

## 8. Validate the complete system and decide whether to deploy

Choose quantitative criteria *before* opening the blind set. The values below are proposed initial targets for a pilot, with tighter tolerances for effects smaller than the thresholds. Compare F0, F1, F2 and the classical baseline on matched observables. Report uncertainty by independent parent family for fragment errors and by replica or decorrelated blocks for MD. The initial single blind replica tests limited generalisation. Add independent replicas for quantitative conclusions.

| Check | Measurement and initial decision rule |
|---|---|
| Energy differences | Target a mean absolute error below 0.5 kcal/mol for within-family gaps and environmental shifts. Inspect signed errors, tails and failures by class. |
| Forces | Aim for core component MAE below 0.05 eV/Å. Report the 95th percentile, critical-site projections and excluded cap errors separately. |
| Transfer to larger environments | Compare matched perturbations in a third shell or on independent embedded snapshots. Test reference convergence and the trend across pockets. |
| Stability | Require finite predictions, no unexplained chemistry, sensible short-range repulsion and converging energy drift as timestep decreases. Benchmark at least three independent starts. |
| Solvent | Compare pure water and protein solution separately. Check density under NPT, mean pressure at fixed volume, water radial distributions and hydration. |
| Protein ensemble | Monitor secondary structure, backbone torsions, side-chain populations, residue fluctuations and key contact lifetimes. Check convergence and compare the primary observable with an independent reference. |
| Application | For binding or switching, check state coverage, window overlap and free-energy uncertainty. For reaction chemistry, check competing paths and barrier-region forces. |

**Scientific controls**

- The MACE-POLAR paper reports water densities around 1.08–1.10 g/cm³ at room temperature in its comparison [3]. If solvent behaviour limits the observable, check numerical conventions and sensitivity to the reference method. Further same-level protein labels may leave that bias intact.
- For electrostatic validation, perform matched perturbations with the outer region fixed. Compare *changes* in full-model energy with changes in a converged QM/MM total including all changing cross-boundary terms. Avoid comparing absolute full-box energies with cluster totals.
- For a periodic stability campaign, progress from short runs to roughly 100 ps and then independent ns-scale runs if affordable. Extend according to correlation times and the observable. Stable RMSD alone cannot validate equilibrium populations. If no experimental measurement exists, state the scope of the computational validation.
- For a reactive extension, sample paths and transverse distortions separately. Include the relevant partners and relay waters. If path-integral MD is in scope, check individual bead geometries, converge bead count and timestep, and distinguish equilibrium sampling from a rate calculation.

**Example primary observable.** For the default rotamer test, select a fixed set of residues with independently characterised populations before training. Define the χ₁ atom order, periodic angle convention and three angular bins centred at −60°, +60° and 180°. For each residue, compute half the sum of the absolute population differences across bins between simulation and reference. Report the mean over residues and individual outliers with block-bootstrap intervals. If the data are too sparse to resolve transitions, extend sampling or report that the test is inconclusive. A classical trajectory alone is a comparator for this test.

**Decision procedure**

1. Select the candidate using development data. Require improvement over F0 in the chosen observable or a predeclared computational benefit at equivalent accuracy. Reject deterioration beyond tolerance in critical control classes.
2. Freeze the model, evaluation code and criteria. Open the blind set once. If a failure informs retraining, retire that set to development and collect a new independent blind set.
3. Record one of `retain_foundation`, `deploy_refined`, `collect_targeted_data` or `resolve_reference_or_sampling_issue`. If uncertainty exceeds the claimed improvement, report the comparison as inconclusive.
4. Deliver the selected checkpoint or a reproducible source reference, exported model, configuration, data manifest, split assignments, locked software versions, validation report, resource usage, limits of applicability and rerun commands. Record dependencies and redistribution terms for models and data.

## 9. Implementation order and acceptance tests

| Milestone | Demonstration required before scaling |
|---|---|
| M0. Fixtures and software | Parse the YAML, validate a structure and round-trip a charged example. Confirm one pretrained prediction and one export on the target hardware. |
| M1. Sampling and fragments | Reproduce fragment IDs from a stored frame, including a periodic crossing. Show correct caps, masks and charges. Prove no parent IDs cross splits. |
| M2. Reference pipeline | Complete the first 12 jobs. Check finite differences, failure recovery, units and the cost forecast. |
| M3. Benchmark and train | Complete the matched pilot. Produce per-class F0 metrics, run an F1 smoke test and verify F2 behaviour or record the fallback. |
| M4. Active learning | Pass export comparisons, reproduce a known disagreement score, and finish one acquisition → labelling → refit cycle without touching blind data. |
| M5. Release decision | Demonstrate full-system stability, report sampling uncertainty and complete a blind evaluation with the final decision. |

Suggested package layout is `src/protein_polar/` with one module per stage, `tests/fixtures/` for small structures and parser outputs, `config/` for versioned settings, and `workflow/` for local and Slurm launchers. Keep large checkpoints, trajectories and raw QM files outside version control. Each run should generate a manifest that allows another machine to reconstruct it.

## Sources and software references

1. [OpenMM force fields and simulations](https://docs.openmm.org/latest/userguide/application/02_running_sims.html) and [model preparation](https://docs.openmm.org/latest/userguide/application/03_model_building_editing.html). Check the installed XML files and handling of extra particles.
2. [Levine et al., The Open Molecules 2025 dataset](https://arxiv.org/html/2505.08762v2). See the biomolecular fragments and electronic structure methods.
3. [Batatia et al., MACE-POLAR-1](https://arxiv.org/html/2602.19411v1) and [PolarMACE documentation](https://mace-docs.readthedocs.io/en/latest/guide/polar_mace.html). The paper reports protein-fragment, active-site and liquid-water benchmarks.
4. [FAIR Chemistry reference ORCA input generator](https://github.com/facebookresearch/fairchem/blob/10e9bdc272e13e5cf98d78fb188553f663d9cb12/packages/fairchem-data/fairchem-data-omol/src/fairchem/data/omol/orca/calc.py). Compare the rendered production inputs with this implementation.
5. [Tompa et al., Fine-tuning MLIP foundation models](https://doi.org/10.1038/s41524-026-02418-x). General comparison of tuning strategies, with [open preprint](https://arxiv.org/abs/2606.12704).
6. [MACE fine-tuning guidance](https://mace-docs.readthedocs.io/en/latest/guide/finetuning_guidance.html) and [replay documentation](https://mace-docs.readthedocs.io/en/latest/guide/multihead_finetuning.html).
7. [MACE training driver](https://github.com/ACEsuit/mace/blob/79e484ac46e3de5d061caa8be4de885456b41787/mace/cli/run_train.py) and [argument definitions](https://github.com/ACEsuit/mace/blob/79e484ac46e3de5d061caa8be4de885456b41787/mace/tools/arg_parser.py).
8. [TurboMACE training scope](https://github.com/SMTG-Bham/TurboMACE/blob/12d25d173aba70a15606bb57702a15efd351cace/docs/guide/training.md) and [committee implementation](https://github.com/SMTG-Bham/TurboMACE/blob/12d25d173aba70a15606bb57702a15efd351cace/python/turbomace/committee.py). Recheck these restrictions when upgrading.
9. [TurboMACE polar model guide](https://github.com/SMTG-Bham/TurboMACE/blob/12d25d173aba70a15606bb57702a15efd351cace/docs/guide/polar.md) and [export guide](https://github.com/SMTG-Bham/TurboMACE/blob/12d25d173aba70a15606bb57702a15efd351cace/docs/guide/export.md).
10. [TurboMACE accuracy and validation](https://github.com/SMTG-Bham/TurboMACE/blob/12d25d173aba70a15606bb57702a15efd351cace/docs/accuracy.md).

