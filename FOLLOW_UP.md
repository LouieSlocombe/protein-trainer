# Follow-up on the target system

The CPU tests use generated coordinates, analytical reference fixtures and
stand-ins for accelerator calls. They establish software behaviour only.
Use the [run instructions](README.md) and the [original scientific plan](MACE_POLAR_Protein_Fine_Tuning_Plan.md)
for the following steps.

1. **Validate the target state.** Review the selected assembly, protonation,
   disulfides, retained waters, ions, source indices and actual concentration.
   Resolve missing loops and essential unsupported partners before launching
   the full run. Validate the equilibration schedule, inspect density,
   temperature, energy and relevant contacts, and compare the estimated
   effective frames in `fragments/decorrelation.json` with the number of
   selected families. The CPU smoke profile only tests data flow.
   Inspect discovered sites, class shortfalls and cap placement. Assess whether
   any cuts require constrained cap optimization or independent embedded checks.
2. **Check the reference engine.** Review cuts, collisions, stereochemistry,
   charges and perturbations. Run the 12-job ORCA preflight with site-specific
   CPU and memory allocations. Confirm basis, functional, nonlocal correlation,
   SCF output format and final gradients on that build. Run `check-forces` on
   a small job and on a charged one. Review `qm/boundary.json`. Inspect the
   net force, torque, failed attempts and cost forecast before supplying the
   pilot ceiling. Reassess bins with no measured costs and the coverage gaps
   listed in `qm/preflight.json`.
3. **Validate the GPU environment.** Pin PyTorch, graph-electrostatics,
   mace-torch, the exporter and TurboMACE in a separate Conda environment.
   Run [the model check](build_tools/README.md#accelerator-stack) on the GPU
   with a released foundation. It has only been run on a CPU with an untrained
   model, which tests interfaces and numerical agreement but not accuracy.
   Record hardware, drivers, model hashes and licenses. Confirm the actual
   MACE loader preserves charge, spin, units and atom order. Check F0 and the
   larger foundation on matched examples, then try a two-epoch F1 run if the
   measured errors justify it. Verify effective F2 learning rates, loss, replay
   provenance and target-head assignment before training longer.
4. **Check exports and stability.** Test calculator result keys, FP64 limits
   and pair repulsion on the installed releases. Run `dynamics` for F0 and each
   refined model, and check that the energy fluctuation falls about fourfold at
   the halved timestep. Review periodic memory and step time. The stage has only
   run on a CPU with an untrained model and with analytical springs. Then extend
   the trials towards 100 ps and longer as far as the uncertainty requires.
5. **Complete one acquisition cycle.** Label one round under an approved budget,
   collect, refit and compare with F0 and the previous model. Inspect the
   validation calibration and confidently wrong environments. Authorize a new
   round only after a gain.
6. **Decide on the evaluation.** Fill in [the plan](config/evaluation.yaml) before
   looking at refined results in detail. It needs an independent measurement,
   its uncertainty, tolerances and critical classes. Compare pure water
   separately if solvent limits the observable. Check whether one blind replica
   is enough for the intended claim.
7. **Leave the blind set sealed until then.** The 48 reserved pilot labels have a
   separate dataset and can be used once. The decision follows fixed rules, but
   people remain responsible for releasing a model and for its license terms.
