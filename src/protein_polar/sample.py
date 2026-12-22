"""Stream prepared OpenMM DCD replicas with explicit time and length units."""

from collections.abc import Iterator

import numpy as np
from ase.geometry import cellpar_to_cell
from mdtraj.formats import DCDTrajectoryFile

from .prepare import prepared
from .simulate import simulate
from .storage import Row, Run, checksum, digest, exclusive, read, save, save_rows
from .workflow import batch, batch_path, wait_for_array


def frames(run: Run, state: Row, replica: int) -> Iterator[Row]:
    """Use MDTraj's low-level reader, which already returns angstroms."""
    cfg = run.cfg.sampling
    split = cfg.split(replica)
    index = 0
    with DCDTrajectoryFile(str(run.inputs[str(replica)])) as stream:
        while True:
            xyz, lengths, angles = stream.read(n_frames=32)
            if not len(xyz):
                break
            if (
                xyz.shape[1:] != (len(state["elements"]), 3)
                or not np.isfinite(xyz).all()
                or lengths is None
                or angles is None
            ):
                raise ValueError(
                    f"Replica {replica} requires mapped, finite periodic DCD frames"
                )
            for pos, length, angle in zip(xyz, lengths, angles, strict=True):
                if not (
                    np.isfinite([length, angle]).all()
                    and np.all(length > 0)
                    and np.all((angle > 0) & (angle < 180))
                ):
                    raise ValueError("Invalid periodic cell parameters")
                box = cellpar_to_cell([*length, *angle])
                if np.linalg.det(box) <= 0:
                    raise ValueError("Degenerate periodic cell")
                coordinates = {
                    "pos": pos.astype(float).round(6).tolist(),
                    "cell": box.tolist(),
                }
                frame_id = digest([state["state_id"], state["map_hash"], coordinates])
                yield {
                    **coordinates,
                    "frame_id": frame_id,
                    "frame_index": index,
                    "replica": replica,
                    "split": split,
                    "time_ps": cfg.first_time_ps + index * cfg.output_stride_ps,
                }
                index += 1
    if not index:
        raise ValueError(f"No frames in replica {replica}")


def generate(run: Run, submit: bool, poll: float) -> None:
    """Resume existing jobs before considering a replacement array."""
    if submit and not 0 < poll < 86400:
        raise ValueError("Invalid polling interval")
    if not run.complete("solvation"):
        raise ValueError("Run prepare before sample")
    run.cfg.sampling.schedule()
    scheduled = run.out / "workflow"
    with exclusive(scheduled / "sampling.lock"):
        for pending in scheduled.glob("sampling-*/submitting.json"):
            if not pending.with_name("submission.json").exists():
                raise ValueError(f"Unconfirmed Slurm submission. Check {pending}")
        prior = sorted(scheduled.glob("sampling-*/submission.json"))
        for receipt in prior:
            wait_for_array(receipt.parent, poll)
        seeds = [
            s for s in run.cfg.sampling.seeds if not run.complete(f"simulation_{s}")
        ]
        if not submit:
            for seed in seeds:
                simulate(run, seed)
        elif seeds:
            commands = [
                ["python", "-m", "protein_polar.simulate", str(run.out), str(seed)]
                for seed in seeds
            ]
            name = f"sampling-{len(prior)}"
            batch(run, name, commands, True)
            wait_for_array(batch_path(run, name, commands), poll)
            if not all(run.complete(f"simulation_{s}") for s in seeds):
                raise ValueError(
                    "Incomplete Slurm replicas. Inspect logs and resume sample"
                )


def sample(run: Run, *, submit: bool = False, poll: float = 30) -> Row:
    """Resume import only for previously verified, complete replicas."""
    if run.cfg.source:
        generate(run, submit, poll)
    elif submit:
        raise ValueError("Prepared DCDs need no submission")
    state = prepared(run)
    counts = {}
    for replica in run.cfg.sampling.seeds:
        directory = run.out / f"trajectories/{replica}"
        path = directory / "frames.jsonl"
        done = directory / "complete.json"
        if not (
            done.exists() and path.exists() and read(done)["sha256"] == checksum(path)
        ):
            save_rows(path, frames(run, state, replica))
            with path.open() as stream:
                count = sum(1 for _ in stream)
            save(done, {"count": count, "sha256": checksum(path)})
        counts[str(replica)] = read(done)["count"]
        if run.cfg.source and counts[str(replica)] != run.cfg.sampling.schedule()[1]:
            raise ValueError("Imported frame count differs from the simulated schedule")
    return {"frames": counts, "length_unit": "angstrom"}
