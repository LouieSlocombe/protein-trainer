"""Optional accelerator worker. Heavy packages are loaded only by the worker."""

import os
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

from ase import Atoms

from .benchmark import development, inference_request, score
from .storage import Row, Run, digest, save


def atoms_for(job: Row) -> Atoms:
    """Use only the specified physical atoms and zero applied field."""
    return Atoms(
        job["species"],
        positions=job["pos"],
        cell=job.get("cell"),
        pbc="cell" in job,
        info={
            "charge": job["charge"],
            "spin": job["spin"],
            "external_field": [0.0, 0.0, 0.0],
        },
    )


def infer(out: Path, model: str, request_hash: str | None = None) -> None:
    """Score a trusted local checkpoint or named foundation with mace-torch."""
    run = Run.from_manifest(out)
    jobs = development(run)
    dest = out / "runs" / model
    req = inference_request(dest, digest(jobs), request_hash)
    device = os.getenv("POLAR_DEVICE", "cuda")
    calc = import_module("mace.calculators").mace_polar(
        model=req["checkpoint"],
        device=device,
        default_dtype="float64",
        **({"head": req["head"]} if req["head"] else {}),
    )
    predictions = []
    for job in jobs:
        atoms = atoms_for(job)
        atoms.calc = calc
        predictions.append(
            {
                "sample_id": job["sample_id"],
                "geometry_hash": job["geometry_hash"],
                "energy_eV": float(atoms.get_potential_energy()),
                "forces_eV_A": atoms.get_forces().tolist(),
            }
        )
    score(run, model, predictions, request_hash=digest(req))
    save(
        dest / "software.json",
        {"device": device, "mace": version("mace-torch"), "torch": version("torch")},
    )


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Missing request digest. Restage the benchmark")
    infer(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
