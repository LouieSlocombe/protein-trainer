"""Stream prepared OpenMM DCD replicas with explicit time and length units."""

from collections.abc import Iterator

import numpy as np
from ase.geometry import cellpar_to_cell
from mdtraj.formats import DCDTrajectoryFile

from .prepare import prepared
from .storage import Row, Run, checksum, digest, read, save, save_rows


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


def sample(run: Run) -> Row:
    """Resume import only for previously verified, complete replicas."""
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
    return {"frames": counts, "length_unit": "angstrom"}
