# CPU development environment

Run from the repository root on a POSIX system. The workflow uses file locks
and Bash launchers. The Conda environment includes the development tools.

```bash
conda env create -f build_tools/environment.yml
conda activate protein-polar
python -m pip install --no-build-isolation --no-deps -e .
```

Alternatively, in a clean Python 3.12+ virtual environment with pip 25.1 or
newer, install the project and its development dependency group together.

```bash
python -m pip install --group dev -e .
```

## Local checks

```bash
export OPENMM_CPU_THREADS=1 OPENMM_DEFAULT_PLATFORM=CPU
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ruff check .
ruff format --check .
mypy
pytest
python -m build --no-isolation
```

The editable install registers the local package and its entry point. For a
Conda campaign, record the platform-specific environment with
`conda list --explicit > work/conda-spec.txt` after creating
`work/`. Check that private channel URLs contain no credentials before sharing.
Keep ORCA and the GPU software on the machines where they will run.

The integration suite runs short OpenMM replicas, mocks the RCSB response and
Slurm accounting, and uses a temporary stand-in executable for ORCA. The
stand-in emits zero gradients solely to test process handling and collection.
CI repeats the suite on every supported Python version and requires 85% coverage
including branches.
No downloads, Slurm allocations, GPU kernels or electronic calculations are
needed during the tests.

## Accelerator stack

The training and export packages need their own environment. The versions in
[accelerator.txt](accelerator.txt) work together. mace-torch 0.3.17 cannot be
imported with PyTorch 2.16. For a GPU, choose the PyTorch build that matches
the driver.

```bash
python -m pip install -e . -r build_tools/accelerator.txt
python build_tools/check_models.py --run-dir work/model-check --device cuda --foundation polar-1-s
```

The check takes the synthetic demo labels through the production code. It
compares the training file as read by MACE with the source records, scores F0,
runs two epochs of each training policy, reloads every checkpoint, exports it
and compares both implementations on neutral, charged and periodic cases. It
also stops if MACE ignored the requested learning rate or averaging decay.
A short trial then runs through the generated launcher, and the energy error must
shrink with the timestep. An untrained model usually stops the trial early.
`model-check.json` records versions, hardware, checksums, errors, timing and
peak memory. The labels are artificial, so the model errors have no meaning.

Without `--foundation` the script uses a tiny untrained model. Together with
`--device cpu` this needs no GPU or download and takes about a minute. So far
the check has only been run this way.

## Baskerville with ORCA 7

The following check uses the local ORCA 7.0.0 AVX2 build and the Fortran-enabled
Open MPI build required by the parallel nonlocal correlation step. It assumes
the `protein-polar` environment above and the account's existing activation
script. Run from the repository root. Keep the controller connected while
Slurm runs the workers.

Start with one training replica and one replica for each held-out split.
This reduces the preflight to four real gradients on the bundled peptide.
The short trajectories only exercise the software. They cannot establish
equilibrium or agreement with the ORCA 6 reference in the original plan.

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate protein-polar
export OPENMM_DEFAULT_PLATFORM=CPU OPENMM_CPU_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p work
python - <<'PY'
from pathlib import Path
import yaml

cfg = yaml.safe_load(Path("config/smoke.yaml").read_text())
cfg["reference"]["orca_major"] = 7
cfg["sampling"]["seeds"] = [202, 404, 505]
cfg["sampling"]["split_by_replica"]["train"] = [202]
path = Path("work/baskerville-smoke.yaml")
if not path.exists():
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
elif yaml.safe_load(path.read_text()) != cfg:
    raise SystemExit(f"Existing profile differs: {path}")
PY
opts=(--config work/baskerville-smoke.yaml --run-dir "$PWD/work/baskerville")
export SBATCH_PARTITION=compute SBATCH_TIMELIMIT=00:05:00
export SBATCH_MEM_PER_NODE=5G SBATCH_OUTPUT="$PWD/work/replicas-%A_%a.log"
sbatch --wait -N 1 -n 1 -c 1 -o work/prepare-%j.log <<'JOB'
#!/bin/bash
set -e
protein-polar prepare --config work/baskerville-smoke.yaml \
    --run-dir "$PWD/work/baskerville" --pdb "$PWD/tests/fixtures/peptide.pdb"
JOB
protein-polar sample "${opts[@]}" --submit --poll-seconds 10
```

Once sampling succeeds, activate ORCA and run selection, the four-job
preflight and collection. Each array element requests 16 ranks and 48 GB.
The activation script sets `ORCA_DIR` and the matching MPI library paths.

```bash
source "$HOME/opt/env/orca-cpu-fortran.sh"
export ORCA_EXE="$ORCA_DIR/orca" ORCA_NPROCS=16 ORCA_MAXCORE_MB=2000
export SBATCH_MEM_PER_NODE=48G SBATCH_TIMELIMIT=00:30:00
export SBATCH_OUTPUT="$PWD/work/labels-%A_%a.log"
protein-polar run "${opts[@]}" --submit --poll-seconds 10
```

Expect four accepted labels, one complete family and
`preflight_complete: true`. Repeating the command verifies existing results.
Use `protein-polar collect "${opts[@]}"` to inspect the archive without
submitting work. A production run needs a separate profile, run directory,
time and memory estimates, and a review of the reference protocol.
