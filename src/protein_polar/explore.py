"""Rescore prepared physical frames one member at a time and acquire families."""

import sys
from collections import Counter
from collections.abc import Iterator
from itertools import chain
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import spearmanr

from .benchmark import development
from .dynamics import trial_frames
from .export import load_model, periodic, verified_model
from .fragment import check_descriptors
from .geometry import Array
from .inference import atoms_for
from .jobs import replacements
from .live import live_candidates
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


def inputs(run: Run, pool: list[Row], live: str | None) -> Iterator[Row]:
    """Yield only validation clusters and previously unlabelled training frames."""
    for j in development(run):
        if j["split"] == "validation":
            yield {**j, "id": j["sample_id"], "map_hash": j["geometry_hash"]}
    wanted = {r["frame_id"] for r in pool}
    state = prepared(run)
    for replica in run.cfg.sampling.split_by_replica["train"]:
        trial = trial_frames(run, live, replica) if live else ()
        for frame in chain(run.frames(replica), trial):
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


def calibration(atoms: list[Row], residuals: list[Array], target: float) -> Row:
    """Test on labelled validation atoms whether disagreement predicts error.

    An error above three times the target component error counts as large.
    """
    ordered = sorted(atoms, key=lambda a: a["disagreement"])
    score = np.array([a["disagreement"] for a in ordered])
    error = np.array([a["error"] for a in ordered])
    median = float(np.median(score))
    wrong = [
        a for a in ordered if a["disagreement"] <= median and a["error"] > 3 * target
    ]
    correlation = None
    if np.ptp(score) > 0 and np.ptp(error) > 0:
        correlation = float(spearmanr(score, error).statistic)
    # Members that share their errors cannot reveal them by disagreeing.
    vectors = np.concatenate(residuals, axis=1).reshape(len(residuals[0]), -1)
    norms = np.linalg.norm(vectors, axis=1)
    overlap = None
    if norms.all():
        cosine = (vectors @ vectors.T) / np.outer(norms, norms)
        overlap = float(cosine[np.triu_indices(len(vectors), 1)].mean())
    return {
        "units": "eV/A",
        "rank_correlation": correlation,
        "member_error_overlap": overlap,
        "bins": [
            {
                "n": len(part),
                "score_max": float(score[part].max()),
                "error_mean": float(error[part].mean()),
                "error_max": float(error[part].max()),
            }
            for part in np.array_split(np.arange(len(score)), min(5, len(score)))
        ],
        "large_error": 3 * target,
        "confidently_wrong": sorted(wrong, key=lambda a: -a["error"]),
    }


def rank(directory: Path, request: Row, pool: list[Row], run: Run) -> None:
    """Check member provenance first and rank only forces in the local core."""
    members = request["members"]
    by_site = {s["name"]: s["core"] for s in prepared(run)["sites"]}
    labelled: list[Row] = []
    residuals: list[Array] = []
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
            core = job["core_indices"]
            residual = (forces - job["REF_forces"])[:, core]
            residuals.append(residual)
            error = np.linalg.norm(residual.mean(axis=0), axis=1)
            labelled.extend(
                {
                    **{k: job[k] for k in ("sample_id", "site", "fragment_class")},
                    "atom": atom,
                    "element": job["species"][atom],
                    "disagreement": float(disagreement[atom]),
                    "error": float(value),
                }
                for atom, value in zip(core, error, strict=True)
            )
        else:
            local = {i: k for k, i in enumerate(job["source_atom_indices"])}
            for r in pool:
                if r["frame_id"] == job["id"]:
                    indices = [
                        local[i] for i in (r.get("source_core") or by_site[r["site"]])
                    ]
                    r["disagreement"] = float(np.percentile(disagreement[indices], 95))
    save(
        directory / "calibration.json",
        calibration(labelled, residuals, run.cfg.criteria.core_force_mae),
    )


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
    # Always learn from an unstable trial, but never let one fill the whole round.
    for replica in sorted({r["replica"] for r in pool if r.get("precursor")}):
        if not counts["disagreement"]:
            break
        choice = max(
            (r for r in remaining if r.get("precursor") and r["replica"] == replica),
            key=lambda r: r["disagreement"],
        )
        selected.append({**choice, "acquisition": "precursor"})
        remaining.remove(choice)
        counts["disagreement"] -= 1
        totals[choice["fragment_class"]] += 1
        features.append(choice["features"])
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


def training_pool(run: Run, prior: list[Row], live: Path | None) -> list[Row]:
    """List unlabelled training families, optionally with those of live trials."""
    used = {j["family_id"] for j in prior}
    used.update(entry["retired"] for entry in replacements(run))
    paths = [run.out / "selection/train_pool.jsonl", *([live] if live else [])]
    pool = [r for path in paths for r in rows(path) if r["family_id"] not in used]
    if (
        any(r["split"] != "train" for r in pool)
        or len(pool) < run.cfg.exploration.labels_per_round // 4
    ):
        raise ValueError("Insufficient or contaminated training pool")
    check_descriptors([*prior, *pool])
    return pool


def explore(
    run: Run,
    round_id: int,
    members: list[str],
    *,
    acquiring: bool = False,
    submit: bool = False,
    live: str | None = None,
) -> Row:
    """Create rescoring arrays or acquire a new immutable training-only round."""
    if not 1 <= round_id <= run.cfg.exploration.max_rounds_before_review:
        raise ValueError("Round must be within the configured review window")
    records = development(run)
    if max(j["round"] for j in records) != round_id - 1:
        raise ValueError("Collect the preceding round first")
    directory = run.out / f"rounds/round_{round_id:02d}"
    selection = run.out / f"selection/round_{round_id:02d}.jsonl"
    if selection.exists():
        raise ValueError("Round already acquired")
    hashes = {m: checksum(verified_model(run.out / "models" / m)) for m in members}
    if len(members) < 2 or len(set(hashes.values())) != len(members):
        raise ValueError("Need distinct committee members")
    path = directory / "request.json"
    extra = directory / "live.jsonl"
    if acquiring:
        staged = read(path).get("live")
        if live not in {None, staged}:
            raise ValueError("Scores were staged with other trials. Score them first")
        live = staged
    elif live:
        rejected: list[Row] = []
        save_rows(extra, live_candidates(run, live, rejected))
        save_rows(directory / "live_rejected.jsonl", rejected)
    prior = [
        j
        for j in records
        if j["split"] == "train" and j["variant"] == "A" and j["shell"] == "small"
    ]
    pool = training_pool(run, prior, extra if live else None)
    request = {"members": hashes, "pool": digest(pool), "data": digest(records)}
    if live:
        request["live"] = live
    panel = directory / "panel.jsonl"
    if not acquiring:
        receipt = save_rows(panel, inputs(run, pool, live))
        save(path, {**request, "panel": receipt["sha256"]})
        cmds = [
            ["python", "-m", "protein_polar.explore", str(directory), m]
            for m in members
        ]
        return batch(run, f"rescore_{round_id}", cmds, submit)
    if submit or read(path) != {**request, "panel": checksum(panel)}:
        raise ValueError("Cannot acquire with a changed panel or submission request")
    rank(directory, request, pool, run)
    chosen = acquire(run, pool, prior, round_id)
    scores = directory / "scores.jsonl"
    save_rows(scores, pool)
    save_rows(selection, chosen)
    evidence = [path, panel, scores, directory / "calibration.json"]
    run.seal(directory.name, [selection, *evidence, *([extra] if live else [])])
    return {"round": round_id, "families": len(chosen), "labels": len(chosen) * 4}


if __name__ == "__main__":
    predict(Path(sys.argv[1]), sys.argv[2])
