"""Exercise the installed MACE and TurboMACE packages from data to export.

The script runs outside the test suite because it needs the accelerator stack. It
uses the synthetic demo labels, so the reported errors say nothing about accuracy.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import write as write_xyz

from protein_polar.benchmark import benchmark, development
from protein_polar.demo import demo
from protein_polar.export import export, worker
from protein_polar.fit import fit
from protein_polar.inference import infer
from protein_polar.jobs import protocol_id
from protein_polar.storage import Row, Run, checksum, digest, read, save

PACKAGES = ("torch", "mace-torch", "graph-longrange", "e3nn", "turbomace", "ase")
ELEMENTS = {1: -13.6, 6: -1029.0, 7: -1484.0, 8: -2042.0, 11: -4414.0, 17: -12520.0}


def tiny_model(path: Path) -> None:
    """Save an untrained PolarMACE small enough to run on a CPU."""
    torch = import_module("torch")
    blocks = import_module("mace.modules").interaction_classes
    irreps = import_module("e3nn.o3").Irreps
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    interaction = blocks["RealAgnosticResidualNonLinearInteractionBlock"]
    model = import_module("mace.modules.extensions").PolarMACE(
        r_max=4.0,
        num_bessel=4,
        num_polynomial_cutoff=3,
        max_ell=1,
        interaction_cls=interaction,
        interaction_cls_first=interaction,
        num_interactions=2,
        num_elements=len(ELEMENTS),
        hidden_irreps=irreps("4x0e + 4x1o"),
        MLP_irreps=irreps("8x0e"),
        atomic_energies=torch.tensor(list(ELEMENTS.values())),
        avg_num_neighbors=8.0,
        atomic_numbers=list(ELEMENTS),
        correlation=1,
        gate=torch.nn.functional.silu,
        radial_MLP=[16, 16],
        radial_type="bessel",
        kspace_cutoff_factor=1.0,
        atomic_multipoles_max_l=1,
        atomic_multipoles_smearing_width=1.5,
        field_feature_max_l=1,
        field_feature_widths=[1.5],
        field_feature_norms=[20.0, 0.5],
        num_recursion_steps=1,
        include_electrostatic_self_interaction=True,
        add_local_electron_energy=True,
        heads=["Default"],
        field_norm_factor=1.0,
        fixedpoint_update_config={
            "type": "AgnosticEmbeddedOneBodyVariableUpdate",
            "potential_embedding_cls": "AgnosticChargeBiasedLinearPotentialEmbedding",
            "nonlinearity_cls": "MLPNonLinearity",
        },
        field_readout_config={"type": "OneBodyMLPFieldReadout"},
    )
    torch.save(model, path)


def replay_file(run: Run, path: Path) -> Path:
    """Write independent hydrogen molecules in the replay format."""
    records = []
    for i in range(4):
        atoms = Atoms("HH", positions=[[0.0, 0, 0], [0.7 + 0.05 * i, 0, 0]])
        atoms.info.update(
            charge=0,
            spin=1,
            split="replay",
            protocol_id=protocol_id(run),
            REF_energy=-27.2,
            sample_id=f"replay_sample_{i}",
            frame_id=f"replay_frame_{i}",
            family_id=f"replay_family_{i}",
        )
        atoms.new_array("REF_forces", np.zeros((2, 3)))
        records.append(atoms)
    write_xyz(path, records, format="extxyz")
    return path


def options(command: list[str]) -> dict[str, str]:
    """Split the generated command line into its options."""
    return dict(item.partition("=")[::2] for item in command[1:])


def check_loader(run: Run, folder: Path) -> Row:
    """Compare what MACE reads from the training file with the source records."""
    utils = import_module("mace.data.utils")
    record = read(folder / "training.json")
    # Use the property names passed on the generated command line.
    names = {k.removeprefix("--"): v for k, v in options(record["command"]).items()}
    keys = utils.update_keyspec_from_kwargs(
        utils.KeySpecification.from_defaults(), names
    )
    loaded = utils.load_from_xyz(
        str(folder / "train.xyz"), key_specification=keys, head_name="Default"
    )[-1]
    records = {j["sample_id"]: j for j in development(run)}
    order = record["sample_ids"]
    for config, sample_id in zip(loaded, order, strict=True):
        job = records[sample_id]
        found = config.properties
        same = (
            list(config.atomic_numbers) == list(Atoms(job["species"]).numbers),
            np.allclose(config.positions, job["pos"], atol=1e-7),
            np.isclose(found["energy"], job["REF_energy"], atol=1e-7),
            np.allclose(found["forces"], job["REF_forces"], atol=1e-7),
            found["total_charge"] == job["charge"],
            found["total_spin"] == job["spin"],
            not any(config.pbc),
        )
        if not all(same):
            raise ValueError(f"MACE changed {sample_id}: {same}")
    charges = {records[name]["charge"] for name in order}
    return {"configurations": len(order), "charges": sorted(charges)}


def train(command: list[str], foundation: str, device: str) -> Row:
    """Run the generated command with only its device and weights exchanged.

    MACE can replace options for some policies, so compare the values it reports.
    """
    values = options(command)
    values.update({"--device": device, "--foundation_model": foundation})
    folder = Path(values["--work_dir"])
    log = folder / "training.log"
    with log.open("w") as stream:
        subprocess.run(  # noqa: S603
            [command[0], *(f"{k}={v}" if v else k for k, v in values.items())],
            check=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    text = log.read_text()
    effective = {}
    for name, pattern in (
        ("--lr", r"INFO: Learning rate: ([\d.e-]+)"),
        ("--ema_decay", r"Moving Average with decay: ([\d.e-]+)"),
    ):
        found = re.search(pattern, text)
        if not found or not np.isclose(float(found[1]), float(values[name])):
            raise ValueError(f"MACE did not use {name}={values[name]}. Inspect {log}")
        effective[name.removeprefix("--")] = float(found[1])
    losses = re.findall(r"INFO: (\w+Loss\(.*\))", text)
    heads = re.findall(r"INFO: Using heads: (.*)", text)
    model = folder / "models" / f"{values['--name']}.model"
    return {
        **effective,
        "loss": losses[0],
        "heads": heads[0],
        "model": str(model),
        "sha256": checksum(model),
    }


def score(run: Run, name: str, checkpoint: Path | None, head: str | None) -> Row:
    """Stage and run the production inference worker."""
    benchmark(run, name, None, checkpoint, False, head)
    folder = run.out / "runs" / name
    infer(run.out, name, digest(read(folder / "inference.json")))
    metrics = read(folder / "metrics.json")
    return {
        "source": metrics["source"],
        **{
            split: {k: metrics[split][k]["mae"] for k in ("gaps", "shift", "core")}
            for split in ("train", "validation")
        },
    }


def separate_heads(run: Run, checkpoint: Path) -> Row:
    """Require the replay head to answer differently from the target head."""
    score(run, "check_replay_head", checkpoint, "pt_head")
    hashes = {
        name: read(run.out / "runs" / name / "metrics.json")["prediction_hash"]
        for name in ("check_multihead", "check_replay_head")
    }
    if len(set(hashes.values())) != 2:
        raise ValueError("Both heads return the same predictions")
    return hashes


def exported(run: Run, name: str, checkpoint: Path, head: str | None) -> Row:
    """Export with the production worker and keep its numerical comparison."""
    export(run, name, checkpoint, head, False, False)
    folder = run.out / "models" / name
    worker(folder)
    return read(folder / "agreement.json")


def environment(device: str) -> Row:
    """Record the packages and hardware behind the reported numbers."""
    torch = import_module("torch")
    info: Row = {
        "python": platform.python_version(),
        "device": device,
        "versions": {name: version(name) for name in PACKAGES},
    }
    if device.startswith("cuda"):
        gpu = torch.cuda.get_device_properties(device)
        info["gpu"] = {"name": gpu.name, "memory_bytes": gpu.total_memory}
        info["cuda"] = torch.version.cuda
        info["driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],  # noqa: S607
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()[0]
    return info


class Report:
    """Save each completed step, so a failure keeps the earlier evidence."""

    def __init__(self, path: Path, device: str) -> None:
        """Start with a description of the software and hardware."""
        self.path = path
        self.device = device
        self.data: Row = {"environment": environment(device), "steps": {}}

    @contextmanager
    def timed(self, result: Row) -> Iterator[None]:
        """Add wall time and GPU memory to a step."""
        torch = import_module("torch")
        gpu = self.device.startswith("cuda")
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        yield
        result["elapsed_s"] = round(time.perf_counter() - start, 3)
        if gpu:
            # Training runs in its own process and is not included.
            result["peak_memory_bytes"] = torch.cuda.max_memory_allocated()

    def step(self, name: str, action: Callable[..., Any], *args: Any) -> Any:
        """Run and record one named check."""
        entry: Row = {}
        with self.timed(entry):
            result = action(*args)
        entry["result"] = result
        self.data["steps"][name] = entry
        save(self.path, self.data)
        return result


def main() -> None:
    """Run every check in order and write one report."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=Path("work/model-check"))
    cli.add_argument("--device", default="cuda", help="Torch device (default cuda)")
    cli.add_argument(
        "--foundation",
        help="Released model such as polar-1-s (default is a tiny untrained model)",
    )
    args = cli.parse_args()
    out = args.run_dir.resolve()
    if out.exists():
        raise SystemExit(f"{out} exists. Choose a new --run-dir")
    os.environ["POLAR_DEVICE"] = args.device
    # MACE must be imported before e3nn, which loads its constants on import.
    import_module("mace")

    run = Run.open(Path("config/demo.yaml"), out, 101)
    demo(run)
    report = Report(out / "model-check.json", args.device)
    checkpoint = None
    if not args.foundation:
        checkpoint = out / "tiny.model"
        tiny_model(checkpoint)
    foundation = args.foundation or str(checkpoint)
    report.step("F0", score, run, "F0", checkpoint, None)

    replay = replay_file(run, out / "independent.xyz")
    for policy, head in (("target", None), ("mixed", None), ("multihead", "Default")):
        source = None if policy == "target" else replay
        command = fit(run, policy, source, smoke=True)["commands"][0]
        if policy == "target":
            folder = Path(options(command)["--work_dir"])
            report.step("target_loader", check_loader, run, folder)
        fitted = report.step(f"{policy}_train", train, command, foundation, args.device)
        model = Path(fitted["model"])
        report.step(f"{policy}_reload", score, run, f"check_{policy}", model, head)
        if policy == "multihead":
            report.step("multihead_heads", separate_heads, run, model)
        report.step(f"{policy}_export", exported, run, f"check_{policy}", model, head)
    print(json.dumps(report.data, indent=2))


if __name__ == "__main__":
    main()
