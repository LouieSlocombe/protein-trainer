"""Plan single-head exports and compare periodic and finite predictions."""

import os
import subprocess
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from .benchmark import development
from .inference import atoms_for
from .prepare import prepared
from .storage import Row, Run, checksum, read, save
from .training import trained
from .workflow import batch


def periodic(state: Row, frame: Row) -> Row:
    """Strip virtual particles and keep an explicit source map for inference."""
    physical = [i for i, e in enumerate(state["elements"]) if e != "X"]
    return {
        "species": [state["elements"][i] for i in physical],
        "pos": [frame["pos"][i] for i in physical],
        "source_atom_indices": physical,
        "charge": state["charge"],
        "spin": state["spin"],
        "map_hash": state["map_hash"],
        "cell": frame["cell"],
        "frame_id": frame["frame_id"],
    }


def comparison_panel(run: Run) -> list[Row]:
    """Choose two matched charge cases and one prepared training box."""
    data = development(run)
    panel: list[Row] = []
    for charged in (False, True):
        case = next((j for j in data if bool(j["charge"]) == charged), None)
        if case is None:
            raise ValueError(
                "Export panel needs neutral and charged development clusters"
            )
        panel.extend(
            j
            for j in data
            if j["family_id"] == case["family_id"] and j["shell"] == case["shell"]
        )
    replica = run.cfg.sampling.split_by_replica["train"][0]
    panel.append(periodic(prepared(run), next(run.frames(replica))))
    return panel


def export(
    run: Run,
    model: str,
    checkpoint: Path | None,
    head: str | None,
    include_repulsion: bool,
    submit: bool,
) -> Row:
    """Write a worker request for a trusted checkpoint and one verified head."""
    if checkpoint is None and (weights := trained(run, model)):
        checkpoint, head = weights[0], head or weights[1]
    if checkpoint is None:
        raise ValueError(
            "Export requires --checkpoint or the name of a training run as --model"
        )
    source = (run.root / checkpoint).resolve()
    directory = run.out / "models" / model
    cmd = ["turbomace-export", str(source), "-o", str(directory / "model.tmace")]
    if head:
        cmd.extend(["--head", head])
    if include_repulsion:
        cmd.extend(["--polar-pair-repulsion", "include"])
    request = {
        "command": cmd,
        "head": head,
        "checkpoint": str(source),
        "checkpoint_hash": checksum(source),
        "panel": comparison_panel(run),
    }
    save(directory / "request.json", request)
    return batch(
        run,
        f"export_{model}",
        [["python", "-m", "protein_polar.export", str(directory)]],
        submit,
    )


def load_model(path: Path) -> Any:
    """Load one TurboMACE member at the comparison precision."""
    return import_module("turbomace").load(
        str(path),
        device=os.getenv("POLAR_DEVICE", "cuda:0"),
        precision="fp64",
        radial="exact",
    )


def total_charge(results: Row) -> float:
    """Require an explicit density or charge output from each implementation."""
    if "charges" in results:
        return float(np.sum(results["charges"]))
    if "density_coefficients" in results:
        return float(np.sum(np.asarray(results["density_coefficients"])[:, 0]))
    raise ValueError("Calculator did not provide charges for comparison")


def agreement(original: Any, exported: Any, panel: list[Row]) -> Row:
    """Check differences within each pair, periodic energy, forces and charge."""
    energy = []
    force = []
    charge: list[float] = []
    for case in panel:
        atoms = atoms_for(case)
        atoms.calc = original
        ref_energy = atoms.get_potential_energy()
        ref_forces = atoms.get_forces()
        result = exported.compute(atoms.copy(), forces=True, stress=False)
        candidate = np.asarray(result["forces"])
        if candidate.shape != ref_forces.shape:
            raise ValueError("Export force dimensions differ")
        energy.append(float(result["energy"] - ref_energy))
        force.append(float(np.max(np.abs(candidate - ref_forces))))
        charge.extend(
            abs(total_charge(source) - case["charge"])
            for source in (original.results, result)
        )
    if not all(np.isfinite(values).all() for values in (energy, force, charge)):
        raise ValueError("Nonfinite export prediction")
    deviation = max(
        abs(energy[1] - energy[0]), abs(energy[3] - energy[2]), abs(energy[4])
    )
    return {
        "energy_error_eV": deviation,
        "force_error_eV_A": max(force),
        "charge_error_e": max(charge),
        "passed": deviation <= 1e-4 and max(force) <= 1e-4 and max(charge) <= 1e-5,
    }


def worker(directory: Path) -> None:
    """Export and measure on the worker, retaining diagnostics even on failure."""
    request = read(directory / "request.json")
    source = Path(request["checkpoint"])
    if checksum(source) != request["checkpoint_hash"]:
        raise ValueError("Checkpoint changed")
    subprocess.run(request["command"], check=True)  # noqa: S603
    model = directory / "model.tmace"
    kwargs = {"head": request["head"]} if request["head"] else {}
    original = import_module("mace.calculators").mace_polar(
        model=str(source),
        device=os.getenv("POLAR_DEVICE", "cuda:0"),
        default_dtype="float64",
        **kwargs,
    )
    result = agreement(original, load_model(model), request["panel"])
    save(
        directory / "agreement.json",
        {
            **result,
            "model_hash": checksum(model),
            "request_hash": checksum(directory / "request.json"),
            "turbomace": version("turbomace"),
        },
    )
    if not result["passed"]:
        raise ValueError("Export failed numerical comparison")


def verified_model(directory: Path) -> Path:
    """Refuse changed weights or a stale comparison."""
    model = directory / "model.tmace"
    check = read(directory / "agreement.json")
    if (
        not check["passed"]
        or checksum(model) != check["model_hash"]
        or checksum(directory / "request.json") != check["request_hash"]
    ):
        raise ValueError("Unverified or modified TurboMACE export")
    return model


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
