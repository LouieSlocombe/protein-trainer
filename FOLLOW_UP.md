# Follow-up on the target system

The CPU tests use generated coordinates, analytical reference fixtures and
stand-ins for accelerator calls. They establish software behaviour only.
Use the [run instructions](README.md) and the [original scientific plan](MACE_POLAR_Protein_Fine_Tuning_Plan.md)
for the following steps.

1. **Validate the target state.** Review the selected assembly, protonation,
   disulfides, retained waters, ions, source indices and actual concentration.
   Resolve missing loops and essential unsupported partners before launching
   the full run. Validate the equilibration schedule, inspect density,
   temperature, energy and relevant contacts, and estimate decorrelation on
   production trajectories. The CPU smoke profile only tests data flow.
   Inspect discovered sites, class shortfalls and cap placement. Assess whether
   any cuts require constrained cap optimization or independent embedded checks.
2. **Check the reference engine.** Review cuts, collisions, stereochemistry,
   charges and perturbations. Run the 12-job ORCA 6 preflight with site-specific
   CPU and memory allocations. Confirm basis, functional, nonlocal correlation,
   SCF output format and final gradients on that build. Independently check
   analytical forces with finite differences on multiple atoms. Inspect the
   net force, torque, failed attempts and cost forecast before supplying the
   pilot ceiling. Reassess bins with no measured costs.
3. **Validate the GPU environment.** Pin PyTorch, graph-electrostatics,
   mace-torch, the exporter and TurboMACE in a separate Conda environment.
   Record hardware, drivers, model hashes and licenses. Confirm the actual
   MACE loader preserves charge, spin, units and atom order. Check F0 and the
   larger foundation on matched examples, then try a two-epoch F1 run if the
   measured errors justify it. Verify effective F2 learning rates, loss, replay
   provenance and target-head assignment before training longer.
4. **Check exports and stability.** Test calculator result keys, FP64 limits
   and pair repulsion on the installed releases. Measure periodic memory and
   step time. Use physical masses and a single potential without classical
   constraints or virtual sites. Compare integration drift at two timesteps,
   assess solvent and protein observables across independent starts and
   extend simulations only as justified by uncertainty. Live MD is outside
   the prepared-frame workflow.
5. **Review each acquisition.** Inspect validation calibration, inspect
   confidently wrong environments, account for retries and authorize a new
   round budget only after comparing gains with F0. New trajectories require
   new input hashes. The current implementation ranks unused imported frames.
6. **Leave the blind set sealed.** The 48 reserved pilot labels have a separate
   dataset. A future evaluation needs frozen criteria, a fixed checkpoint and
   independent sampling. The development report provides no release approval.
