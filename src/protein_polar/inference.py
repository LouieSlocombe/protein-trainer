"""Optional accelerator worker. Heavy packages are loaded only by the worker."""

import os
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

from ase import Atoms

from .benchmark import development, score
from .config import Experiment
from .storage import Row, Run, checksum, digest, read, save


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


def infer(out: Path, model: str) -> None:
    """Score a trusted local checkpoint or named foundation with mace-torch."""
    meta = read(out / "run.json")
    run = Run(
        Experiment.model_validate(meta["configuration"]),
        out,
        out,
        meta["identity"]["seed"],
    )
    jobs = development(run)
    dest = out / "runs" / model
    req = read(dest / "inference.json")
    if req["data_hash"] != digest(jobs) or (
        req["sha256"] and checksum(Path(req["checkpoint"])) != req["sha256"]
    ):
        raise ValueError("Prediction inputs have changed")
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
    score(run, model, predictions)
    save(
        dest / "software.json",
        {"device": device, "mace": version("mace-torch"), "torch": version("torch")},
    )


if __name__ == "__main__":
    infer(Path(sys.argv[1]), sys.argv[2])
