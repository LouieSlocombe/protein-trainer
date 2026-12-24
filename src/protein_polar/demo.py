"""Tiny synthetic regression path. Never dispatch electronic structure jobs."""

import numpy as np
from ase.data import atomic_numbers

from .benchmark import development, score
from .collect import collect
from .geometry import Array
from .jobs import round_manifest
from .label import Budget, label
from .orca import BOHR_A, PROTOCOL
from .pipeline import extract_fragments, initialize, prepare_system, select_families
from .prepare import electrons
from .sample import sample
from .storage import Row, Run, rows, save, write
from .validate import validate


def harmonic(pos: Array) -> tuple[float, Array]:
    """Analytic energy and gradient on a centred cluster, in atomic units."""
    centred = pos - pos.mean(axis=0)
    return float(0.00005 * np.sum(centred**2)), 0.0001 * centred


def fixture_output(run: Run, job: Row, attempt: int = 0) -> None:
    """Create a clearly tagged synthetic log and engrad for collection tests."""
    if not run.cfg.fixture or not job["fixture"]:
        raise ValueError("Synthetic labels are restricted to fixture runs")
    folder = run.out / "qm" / job["job_id"]
    path = folder / f"attempt_{attempt:02d}"
    if path.exists():
        return
    path.mkdir()
    for name in ("geometry.xyz", "orca.inp"):
        write(path / name, [(folder / name).read_text()])
    pos = np.asarray(job["pos"]) / BOHR_A
    energy, gradient = harmonic(pos)
    count = electrons(job["species"], job["charge"], job["spin"])
    log = f"""SYNTHETIC SOFTWARE FIXTURE
Program Version {job.get("orca_major", 6)}.0.0
{PROTOCOL}
Total Charge Charge .... {job["charge"]}
Multiplicity Mult .... {job["spin"]}
Number of Electrons .... {count}
SCF CONVERGED AFTER 1 CYCLES
FINAL SINGLE POINT ENERGY {energy:.14f}
ORCA TERMINATED NORMALLY
"""
    write(path / "orca.out", [log])
    data = [
        "# Synthetic fixture\n",
        f"{len(pos)}\n{energy:.14f}\n",
        "# Gradient\n",
        *(f"{x:.16f}\n" for x in gradient.ravel()),
        "# Atom numbers and coordinates\n",
    ]
    for e, (x, y, z) in zip(job["species"], pos, strict=True):
        data.append(f"{atomic_numbers[e]} {x} {y} {z}\n")
    write(path / "orca.engrad", data)
    save(
        path / "status.json",
        {
            "job_id": job["job_id"],
            "exit_code": 0,
            "elapsed_s": 1,
            "cores": 1,
            "synthetic": True,
        },
    )


def fixture_batch(run: Run, round_id: int = 0) -> Row:
    """Fill missing fixture attempts and exercise the production collector."""
    for job in rows(round_manifest(run, round_id)):
        fixture_output(run, job)
    return collect(run)


def mock_predictions(run: Run, offset: float) -> list[Row]:
    """Give B a known error so unit and sign mistakes surface in metrics."""
    return [
        {
            "sample_id": j["sample_id"],
            "geometry_hash": j["geometry_hash"],
            "energy_eV": j["REF_energy"] + (offset if j["variant"] == "B" else 0.0),
            "forces_eV_A": (np.array(j["REF_forces"]) + offset).tolist(),
        }
        for j in development(run)
    ]


def demo(run: Run) -> Row:
    """Run the bundled small CPU-only example through dataset assembly."""
    if not run.cfg.fixture:
        raise ValueError("Demo requires a fixture configuration")
    if round_manifest(run, 0).exists():
        # Keep the exact selection behind an existing demo, including legacy runs.
        initialize(run, "label")
    else:
        run.initialize()
        for stage in (prepare_system, sample, extract_fragments, select_families):
            stage(run)
        label(run)
    fixture_batch(run)
    label(run, expand=True, budget=Budget(1.0))
    summary = fixture_batch(run)
    source = {"kind": "synthetic"}
    score(run, "F0", mock_predictions(run, 0.03), source=source)
    score(run, "F1", mock_predictions(run, 0.01), source=source)
    return {"synthetic": True, "run_dir": str(run.out), **summary, **validate(run)}
