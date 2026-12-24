"""Run short, restartable trials of an exported model from training frames."""

import hashlib
import json
import os
import sys
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter
from typing import Any, BinaryIO

import numpy as np
from ase import Atoms, units

from .export import load_model, periodic, verified_model
from .geometry import Array
from .inference import atoms_for
from .integrate import (
    Chemistry,
    UnstableError,
    Walker,
    checked,
    conservation,
)
from .prepare import prepared
from .storage import (
    Row,
    Run,
    atomic_output,
    checksum,
    digest,
    encode,
    exclusive,
    read,
    rows,
    save,
    save_rows,
)
from .workflow import batch

FRICTION_PS = 1.0
# Structures checked between two scoring frames. These are kept when a run stops.
CHECKS = 10


def expand(state: Row, physical: list[int], pos: Array) -> Array:
    """Restore the source atom order, with virtual sites on their first atom.

    Virtual sites have no mass or charge here and are never used. Their entries
    only keep the source indices valid for fragments and torsions.
    """
    full = np.zeros((len(state["elements"]), 3))
    full[physical] = pos
    virtual = set(state["virtual_sites"])
    for group in state["groups"]:
        members = list(group["atoms"].values())
        anchor = min(i for i in members if i not in virtual)
        for i in virtual.intersection(members):
            full[i] = full[anchor]
    return full


def start_frame(run: Run, replica: int) -> Row:
    """Take the last stored frame, which has the longest classical equilibration."""
    if run.cfg.sampling.split(replica) != "train":
        raise ValueError("Live trials start from training replicas only")
    return deque(run.frames(replica), maxlen=1)[0]


def request(run: Run, model: str) -> Row:
    """Fix the model, atom map, starts and integration settings of all trials."""
    cfg = run.cfg.exploration
    state = prepared(run)
    return {
        "model": model,
        "model_hash": checksum(verified_model(run.out / "models" / model)),
        "map_hash": state["map_hash"],
        "run_hash": checksum(run.out / "run.json"),
        "starts": {
            str(replica): start_frame(run, replica)["frame_id"]
            for replica in run.cfg.sampling.split_by_replica["train"]
        },
        "temperature_K": run.cfg.conditions.temperature,
        "friction_ps": FRICTION_PS,
        "timestep_fs": cfg.initial_timestep_fs,
        "steps": cfg.pilot_steps_per_replica,
        "stride_steps": cfg.rescore_stride_steps,
        "drift_steps": cfg.drift_steps,
    }


class Trial:
    """One start, its model and the committed part of its trajectory."""

    def __init__(self, run: Run, req: Row, replica: int) -> None:
        """Prepare physical atoms only, without classical constraints."""
        self.req = req
        self.replica = replica
        self.state = prepared(run)
        self.source = start_frame(run, replica)
        if (
            self.source["frame_id"] != req["starts"][str(replica)]
            or self.state["map_hash"] != req["map_hash"]
        ):
            raise ValueError("The starting frame or atom map changed")
        case = periodic(self.state, self.source)
        self.physical: list[int] = case["source_atom_indices"]
        self.atoms: Atoms = atoms_for(case)
        local = {i: k for k, i in enumerate(self.physical)}
        bonds = [(local[a], local[b]) for a, b in self.state["bonds"]]
        self.chemistry = Chemistry(self.atoms.copy(), bonds)
        self.model = load_model(verified_model(run.out / "models" / req["model"]))
        self.key = digest([req, replica])
        self.folder = run.out / "dynamics" / req["model"] / str(replica)
        self.rng = np.random.default_rng([run.seed, replica])
        self.recent: deque[tuple[Walker, int, Row]] = deque(maxlen=CHECKS)

    def potential(self, pos: Array) -> tuple[float, Array]:
        """Evaluate the single potential for all physical atoms."""
        self.atoms.positions[:] = pos
        result = self.model.compute(self.atoms, forces=True, stress=False)
        energy = float(result["energy"])
        forces = np.array(result["forces"], dtype=float)
        checked(energy, forces, pos.shape)
        return energy, forces

    def frame(self, walker: Walker, step: int, measured: Row) -> Row:
        """Write a frame in the same layout as an imported training frame."""
        pos = expand(self.state, self.physical, walker.pos).round(6).tolist()
        coordinates = {"pos": pos, "cell": self.source["cell"]}
        identity = [self.state["state_id"], self.req["map_hash"], coordinates]
        return {
            **coordinates,
            **measured,
            "frame_id": digest(identity),
            "frame_index": step // self.req["stride_steps"],
            "step": step,
            "replica": self.replica,
            "split": "train",
            "time_ps": step * self.req["timestep_fs"] / 1000,
            "trial": self.req["model"],
        }

    def commit(self, info: Row, walker: Walker, stream: BinaryIO, row: Row) -> None:
        """Publish a frame and the exact state needed to continue after it."""
        line = (encode(row) + "\n").encode()
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())
        self.hasher.update(line)
        info.update(
            step=row["step"],
            frames=info["frames"] + 1,
            size=stream.tell(),
            frames_hash=self.hasher.hexdigest(),
            random=self.rng.bit_generator.state,
        )
        with atomic_output(self.folder / "restart.npz") as output:
            np.savez(
                output,
                metadata=encode(info),
                pos=walker.pos,
                vel=walker.vel,
                forces=walker.forces,
                energy=walker.energy,
                masses=walker.masses,
            )

    def resume(self, stream: BinaryIO) -> tuple[Row, Walker]:
        """Drop frames after the last commit and restore the matching state."""
        with np.load(self.folder / "restart.npz", allow_pickle=False) as archive:
            info: Row = json.loads(archive["metadata"].item())
            arrays = {k: archive[k] for k in ("pos", "vel", "forces", "masses")}
            walker = Walker(**arrays, energy=float(archive["energy"]))
        if info["key"] != self.key:
            raise ValueError(f"{self.folder} belongs to another request")
        stream.seek(0)
        self.hasher = hashlib.sha256(stream.read(info["size"]))
        if self.hasher.hexdigest() != info["frames_hash"]:
            raise ValueError("Trajectory changed before the last restart point")
        stream.truncate()
        self.rng.bit_generator.state = info["random"]
        return info, walker

    def propagate(self, stream: BinaryIO, resuming: bool) -> tuple[Row, Walker]:
        """Continue thermostatted dynamics, saving a frame at every stride."""
        target = self.req["temperature_K"]
        if resuming:
            info, walker = self.resume(stream)
        else:
            self.hasher = hashlib.sha256()
            info = {"key": self.key, "step": 0, "frames": 0, "elapsed_s": 0.0}
            start = self.atoms.positions.copy()
            symbols = self.atoms.get_chemical_symbols()
            walker = Walker.start(symbols, start, self.potential, target, self.rng)
        dt = self.req["timestep_fs"] * units.fs
        thermostat = (
            self.req["friction_ps"] / (1000 * units.fs),
            units.kB * target,
            self.rng,
        )
        stride = self.req["stride_steps"]
        interval = max(1, stride // CHECKS)
        began = perf_counter()
        for step in range(info["step"] + 1, self.req["steps"] + 1):
            walker = walker.step(self.potential, dt, thermostat=thermostat)
            saved = step % stride == 0 or step == self.req["steps"]
            if saved or step % interval == 0:
                measured = self.chemistry.check(walker, target)
                self.recent.append((walker, step, measured))
                if saved:
                    info["elapsed_s"] += perf_counter() - began
                    row = self.frame(walker, step, measured)
                    self.commit(info, walker, stream, row)
                    began = perf_counter()
        return info, walker

    def drift(self, walker: Walker) -> Row:
        """Compare energy conservation at the working and the halved timestep."""
        dt = self.req["timestep_fs"] * units.fs
        steps = self.req["drift_steps"]
        full, half = (
            conservation(walker, self.potential, dt / n, steps * n, 100) for n in (1, 2)
        )
        return {
            "full": full,
            "half": half,
            # Halving the step should reduce the fluctuation about fourfold.
            "converging": half["fluctuation_meV_atom"]
            < 0.5 * full["fluctuation_meV_atom"],
        }


def peak_memory() -> int | None:
    """Report GPU memory if the model runs on one."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_allocated())


def simulate_trial(run: Run, model: str, replica: int) -> Row:
    """Finish or resume one trial and keep the evidence if it becomes unstable."""
    folder = run.out / "dynamics" / model / str(replica)
    stage = f"dynamics_{model}_{replica}"
    with exclusive(folder / "trial.lock"):
        if run.complete(stage):
            return read(folder / "result.json")
        trial = Trial(run, read(folder.parent / "request.json"), replica)
        path = folder / "frames.jsonl"
        resuming = (folder / "restart.npz").is_file()
        outcome: Row = {"status": "completed"}
        phase = "thermostat"
        with path.open("r+b" if resuming else "w+b") as stream:
            try:
                _, walker = trial.propagate(stream, resuming)
                phase = "constant energy"
                outcome["drift"] = trial.drift(walker)
            except UnstableError as error:
                focus = [trial.physical[i] for i in error.atoms]
                outcome.update(
                    status="stopped", phase=phase, reason=str(error), atoms=focus
                )
        info: Row = {"step": 0, "frames": 0, "elapsed_s": 0.0}
        if (folder / "restart.npz").is_file():
            with np.load(folder / "restart.npz", allow_pickle=False) as archive:
                info = json.loads(archive["metadata"].item())
        outputs = [path]
        if outcome["status"] == "stopped" and phase == "thermostat":
            outputs.append(folder / "precursors.jsonl")
            save_rows(
                outputs[-1],
                (
                    {**trial.frame(*recent), "focus": outcome["atoms"]}
                    for recent in trial.recent
                ),
            )
        result = {
            **outcome,
            "model": model,
            "replica": replica,
            "key": trial.key,
            "model_hash": trial.req["model_hash"],
            "map_hash": trial.req["map_hash"],
            "start_frame_id": trial.source["frame_id"],
            "atoms_simulated": len(trial.physical),
            "steps": info["step"],
            "frames": info["frames"],
            "seconds_per_step": info["elapsed_s"] / max(1, info["step"]),
            "peak_memory_bytes": peak_memory(),
        }
        save(folder / "result.json", result)
        outputs.extend((folder.parent / "request.json", folder / "result.json"))
        run.seal(stage, outputs)
        return result


def trial_results(run: Run, model: str) -> dict[str, Row | None]:
    """Read the verified outcome of every requested start."""
    folder = run.out / "dynamics" / model
    return {
        replica: read(folder / replica / "result.json")
        if run.complete(f"dynamics_{model}_{replica}")
        else None
        for replica in read(folder / "request.json")["starts"]
    }


def trial_frames(
    run: Run, model: str, replica: int, *, precursors: bool = True
) -> Iterator[Row]:
    """Stream verified frames, by default after any precursors of an instability."""
    if not run.complete(f"dynamics_{model}_{replica}"):
        raise ValueError(f"Finish the {model} trial from replica {replica} first")
    folder = run.out / "dynamics" / model / str(replica)
    seen = set()
    names = ("precursors.jsonl", "frames.jsonl")
    for name in names if precursors else names[1:]:
        path = folder / name
        for row in rows(path) if path.is_file() else ():
            if row["frame_id"] not in seen:
                seen.add(row["frame_id"])
                yield row


def dynamics(run: Run, model: str, submit: bool) -> Row:
    """Stage the unfinished starts of one model and summarize finished ones."""
    req = request(run, model)
    path = run.out / "dynamics" / model / "request.json"
    if not path.is_file():
        save(path, req)
    elif read(path) != req:
        raise ValueError(
            f"The model or settings differ from {path}. Export the model under a "
            "new name to run it again"
        )
    results = trial_results(run, model)
    commands = [
        ["python", "-m", "protein_polar.dynamics", str(run.out), model, replica]
        for replica, result in results.items()
        if result is None
    ]
    return {
        "starts": {
            replica: result and {k: result[k] for k in ("status", "steps", "frames")}
            for replica, result in results.items()
        },
        **batch(run, f"dynamics_{model}", commands, submit),
    }


def stability(run: Run) -> dict[str, Any]:
    """Collect the finished trials of every model for the development report."""
    return {
        path.parent.name: [r for r in results.values() if r]
        for path in sorted((run.out / "dynamics").glob("*/request.json"))
        for results in [trial_results(run, path.parent.name)]
    }


if __name__ == "__main__":
    simulate_trial(Run.from_manifest(Path(sys.argv[1])), sys.argv[2], int(sys.argv[3]))
