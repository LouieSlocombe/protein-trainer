"""Rescore prepared physical frames one member at a time and acquire families."""

import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .benchmark import development
from .export import load_model, periodic, verified_model
from .fragment import check_descriptors
from .geometry import Array
from .inference import atoms_for
from .jobs import replacements
from .prepare import prepared
from .storage import Row, Run, checksum, digest, read, rows, save, save_rows
from .workflow import batch


def force_disagreement(member_forces: ArrayLike) -> Array:
    """Per-atom RMS vector deviation from the member mean in eV/Å."""
    forces = np.asarray(member_forces, dtype=np.float64)
    if (
        forces.ndim != 3
        or forces.shape[0] < 2
        or forces.shape[1] < 1
        or forces.shape[2] != 3
    ):
        raise ValueError("Expected at least two aligned force arrays")
    if not np.isfinite(forces).all():
        raise ValueError("Non-finite prediction")
    delta = forces - forces.mean(axis=0, keepdims=True)
    return np.asarray(
        np.sqrt(np.mean(np.sum(delta * delta, axis=2), axis=0)), dtype=float
    )


def quotas(fractions: dict[str, float], families: int, round_id: int) -> dict[str, int]:
    """Use largest remainders with alternating tie breaks."""
    channels = ["disagreement", "diversity", "random"]
    if not round_id % 2:
        channels.reverse()
    exact = {k: fractions[k] * families for k in channels}
    counts = {k: int(v) for k, v in exact.items()}
    order = sorted(
        channels, key=lambda k: round(exact[k] - counts[k], 10), reverse=True
    )
    for key in order[: families - sum(counts.values())]:
        counts[key] += 1
    return counts


def inputs(run: Run, pool: list[Row]) -> Iterator[Row]:
    """Yield only validation clusters and previously unlabelled training frames."""
    for j in development(run):
        if j["split"] == "validation":
            yield {**j, "id": j["sample_id"], "map_hash": j["geometry_hash"]}
    wanted = {r["frame_id"] for r in pool}
    state = prepared(run)
    for replica in run.cfg.sampling.split_by_replica["train"]:
        for frame in run.frames(replica):
            if frame["frame_id"] in wanted:
                yield {**periodic(state, frame), "id": frame["frame_id"]}
                wanted.remove(frame["frame_id"])
    if wanted:
        raise ValueError("Training frames missing")


def predict(directory: Path, member: str) -> None:
    """Run one independent exported model on the identical ordered panel."""
    request = read(directory / "request.json")
    path = verified_model(directory.parents[1] / "models" / member)
    if request["members"][member] != checksum(path):
        raise ValueError("Committee checkpoint changed")
    model = load_model(path)

    def predictions() -> Iterator[Row]:
        for job in rows(directory / "panel.jsonl"):
            forces = model.compute(atoms_for(job), forces=True, stress=False)["forces"]
            yield {
                "member": member,
                "id": job["id"],
                "map_hash": job["map_hash"],
                "model_hash": request["members"][member],
                "units": "eV/A",
                "forces": np.asarray(forces).tolist(),
            }

    save_rows(directory / f"{member}.forces.jsonl", predictions())


def calibration(pairs: list[tuple[float, float]]) -> list[Row]:
    """Report labelled validation errors in equal-count uncertainty bins."""
    ordered = np.array(sorted(pairs))
    return [
        {
            "n": len(part),
            "score_max": float(part[:, 0].max()),
            "error_mean": float(part[:, 1].mean()),
            "error_max": float(part[:, 1].max()),
        }
        for part in np.array_split(ordered, min(5, len(ordered)))
    ]


def rank(directory: Path, request: Row, pool: list[Row], state: Row) -> None:
    """Check member provenance first and rank only forces in the local core."""
    members = request["members"]
    by_site = {s["name"]: s["core"] for s in state["sites"]}
    labelled: list[tuple[float, float]] = []
    streams = [rows(directory / f"{name}.forces.jsonl") for name in members]
    for job, *preds in zip(rows(directory / "panel.jsonl"), *streams, strict=True):
        for member, pred in zip(members, preds, strict=True):
            if (
                pred["member"] != member
                or pred["id"] != job["id"]
                or pred["model_hash"] != members[member]
                or pred["units"] != "eV/A"
                or pred["map_hash"] != job["map_hash"]
                or len(pred["forces"]) != len(job["species"])
            ):
                raise ValueError(
                    "Force prediction atom map, model, units or frame mismatch"
                )
        forces = np.array([p["forces"] for p in preds])
        disagreement = force_disagreement(forces)
        if "REF_forces" in job:
            error = np.linalg.norm(forces.mean(axis=0) - job["REF_forces"], axis=1)
            core = job["core_indices"]
            labelled.extend(zip(disagreement[core], error[core], strict=True))
        else:
            local = {i: k for k, i in enumerate(job["source_atom_indices"])}
            for r in pool:
                if r["frame_id"] == job["id"]:
                    indices = [
                        local[i] for i in (r.get("source_core") or by_site[r["site"]])
                    ]
                    r["disagreement"] = float(np.percentile(disagreement[indices], 95))
    save(directory / "calibration.json", calibration(labelled))


def acquire(run: Run, pool: list[Row], prior: list[Row], round_id: int) -> list[Row]:
    """Balance classes across uncertainty, diversity and random control slots."""
    cfg = run.cfg.exploration
    target = cfg.labels_per_round // 4
    if len(pool) < target:
        raise ValueError("Not enough independent training families for this round")
    counts = quotas(
        {str(k): v for k, v in cfg.selection_fraction.items()}, target, round_id
    )
    rng = np.random.default_rng([run.seed, round_id])
    selected: list[Row] = []
    totals: Counter[str] = Counter()
    remaining = pool.copy()
    features = [r["features"] for r in prior]
    for method in ("disagreement", "diversity", "random"):
        for _ in range(counts[method]):
            category = min(
                sorted({r["fragment_class"] for r in remaining}),
                key=lambda c: totals[c] / run.cfg.fragments.quotas.get(c, 1),
            )
            candidates = [r for r in remaining if r["fragment_class"] == category]
            for item in candidates:
                item["diversity"] = float(
                    np.linalg.norm(
                        np.asarray(features) - item["features"], axis=1
                    ).min()
                )
            if method == "random":
                choice = candidates[int(rng.integers(len(candidates)))]
            else:
                choice = max(candidates, key=lambda r: r[method])
            selected.append({**choice, "acquisition": method})
            remaining.remove(choice)
            totals[category] += 1
            features.append(choice["features"])
    return selected


def explore(
    run: Run,
    round_id: int,
    members: list[str],
    *,
    acquiring: bool = False,
    submit: bool = False,
) -> Row:
    """Create rescoring arrays or acquire a new immutable training-only round."""
    cfg = run.cfg.exploration
    if not 1 <= round_id <= cfg.max_rounds_before_review:
        raise ValueError("Round must be within the configured review window")
    records = development(run)
    if max(j["round"] for j in records) != round_id - 1:
        raise ValueError("Collect the preceding round first")
    prior = [
        j
        for j in records
        if j["split"] == "train" and j["variant"] == "A" and j["shell"] == "small"
    ]
    used = {j["family_id"] for j in prior}
    used.update(entry["retired"] for entry in replacements(run))
    pool = [
        r
        for r in rows(run.out / "selection/train_pool.jsonl")
        if r["family_id"] not in used
    ]
    if (
        any(r["split"] != "train" for r in pool)
        or len(pool) < cfg.labels_per_round // 4
    ):
        raise ValueError("Insufficient or contaminated training pool")
    check_descriptors([*prior, *pool])
    directory = run.out / f"rounds/round_{round_id:02d}"
    selection = run.out / f"selection/round_{round_id:02d}.jsonl"
    if selection.exists():
        raise ValueError("Round already acquired")
    hashes = {m: checksum(verified_model(run.out / "models" / m)) for m in members}
    if len(members) < 2 or len(set(hashes.values())) != len(members):
        raise ValueError("Need distinct committee members")
    request = {"members": hashes, "pool": digest(pool), "data": digest(records)}
    path = directory / "request.json"
    panel = directory / "panel.jsonl"
    if not acquiring:
        receipt = save_rows(panel, inputs(run, pool))
        save(path, {**request, "panel": receipt["sha256"]})
        cmds = [
            ["python", "-m", "protein_polar.explore", str(directory), m]
            for m in members
        ]
        return batch(run, f"rescore_{round_id}", cmds, submit)
    if submit or read(path) != {**request, "panel": checksum(panel)}:
        raise ValueError("Cannot acquire with a changed panel or submission request")
    rank(directory, request, pool, prepared(run))
    chosen = acquire(run, pool, prior, round_id)
    scores = directory / "scores.jsonl"
    save_rows(scores, pool)
    save_rows(selection, chosen)
    evidence = [path, panel, scores, directory / "calibration.json"]
    run.seal(directory.name, [selection, *evidence])
    return {"round": round_id, "families": len(chosen), "labels": len(chosen) * 4}


if __name__ == "__main__":
    predict(Path(sys.argv[1]), sys.argv[2])
