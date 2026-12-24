"""Optional accelerator worker. Heavy packages are loaded only by the worker."""

import os
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

from ase import Atoms

from .benchmark import development, inference_request, score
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


def resolve_weights(dest: Path, request: Row, key: str) -> Row:
    """Pin a named foundation to the weights found by its first worker."""
    if request["sha256"]:
        return {"path": request["checkpoint"], "sha256": request["sha256"]}
    foundations = import_module("mace.calculators.foundations_models")
    path = Path(foundations.download_mace_polar_checkpoint(request["checkpoint"]))
    weights = {"path": str(path.resolve()), "sha256": checksum(path)}
    pinned = dest / "requests" / f"{key}.weights.json"
    if not pinned.exists():
        save(pinned, weights)
    elif read(pinned)["sha256"] != weights["sha256"]:
        raise ValueError(
            f"Foundation weights for {request['checkpoint']} differ from {pinned}"
        )
    return weights


def predict(weights: str, head: str | None, jobs: list[Row]) -> list[Row]:
    """Evaluate finite clusters in double precision with mace-torch."""
    calc = import_module("mace.calculators").mace_polar(
        model=weights,
        device=os.getenv("POLAR_DEVICE", "cuda"),
        default_dtype="float64",
        **({"head": head} if head else {}),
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
    return predictions


def infer(out: Path, model: str, request_hash: str | None = None) -> None:
    """Score a trusted local checkpoint or named foundation with mace-torch."""
    run = Run.from_manifest(out)
    jobs = development(run)
    dest = out / "runs" / model
    req = inference_request(dest, digest(jobs), request_hash)
    key = digest(req)
    weights = resolve_weights(dest, req, key)
    predictions = predict(weights["path"], req["head"], jobs)
    source = {"kind": "inference", "weights_sha256": weights["sha256"]}
    score(run, model, predictions, source=source, request_hash=key)
    save(
        dest / "software.json",
        {
            "device": os.getenv("POLAR_DEVICE", "cuda"),
            "mace": version("mace-torch"),
            "torch": version("torch"),
        },
    )


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Missing request digest. Restage the benchmark")
    infer(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
