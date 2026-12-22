"""Prevent leakage and select whole families within fixed replica quotas."""

from collections import Counter, defaultdict

import numpy as np

from .fragment import samples
from .geometry import Array, rmsd
from .storage import Row, Run, rows, save, save_rows


def deduplicate(run: Run, pool: list[Row]) -> list[Row]:
    """Reject cross-split parents and aligned near copies before model selection."""
    parents: dict[str, str] = {}
    seen: dict[tuple[str, ...], list[tuple[str, Array]]] = defaultdict(list)
    keep = []
    for item in pool:
        split = item["split"]
        if (
            parents.setdefault(item["frame_id"], split) != split
            or run.cfg.sampling.split(item["replica"]) != split
        ):
            raise ValueError("Parent crosses splits")
        new = []
        duplicate = False
        for sample in samples(run, item):
            key = tuple(sample["species"])
            pos = np.array(sample["pos"])
            for other, coords in seen[key]:
                if rmsd(pos, coords) <= run.cfg.fragments.duplicate_rmsd:
                    if other != split:
                        raise ValueError("Near duplicate across splits")
                    duplicate = True
            new.append((key, pos))
        if not duplicate:
            keep.append(item)
            for key, pos in new:
                seen[key].append((split, pos))
    return keep


def standardize(pool: list[Row]) -> Row:
    """Learn the descriptor transform strictly from training candidates."""
    train = np.array([r["descriptor"] for r in pool if r["split"] == "train"])
    if not len(train) or not np.isfinite(train).all():
        raise ValueError("Expected finite training descriptors")
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-10] = 1
    for r in pool:
        r["features"] = ((np.asarray(r["descriptor"]) - mean) / scale).tolist()
    return {"mean": mean.tolist(), "scale": scale.tolist()}


def farthest(pool: list[Row], count: int, rng: np.random.Generator) -> list[Row]:
    """Seed a representative, then maximize minimum standardized distance."""
    if len(pool) < count:
        raise ValueError(
            f"Insufficient candidates for quota {count} (found {len(pool)})"
        )
    vectors = np.array([r["features"] for r in pool])
    distances = np.full(len(pool), np.inf)
    chosen = []
    random_set = set(rng.choice(len(pool), count, replace=False))
    for i, item in enumerate(pool):
        item["random_comparator"] = i in random_set
    idx = int(rng.integers(len(pool)))
    for _ in range(count):
        chosen.append(pool[idx])
        pool[idx]["selection_score"] = float(distances[idx]) if len(chosen) > 1 else 0.0
        distances = np.minimum(
            distances, np.linalg.norm(vectors - vectors[idx], axis=1)
        )
        distances[idx] = -1
        idx = int(np.argmax(distances))
    for i, distance in enumerate(distances):
        if distance >= 0:
            pool[i]["selection_score"] = float(distance)
    return chosen


def select(run: Run) -> Row:
    """Apply per-class quotas independently and record every decision."""
    candidates = list(rows(run.out / "fragments/index.jsonl"))
    pool = deduplicate(run, candidates)
    output = run.out / "selection"
    cfg = run.cfg.fragments
    availability = {}
    for replica in run.cfg.sampling.seeds:
        counts = Counter(r["fragment_class"] for r in pool if r["replica"] == replica)
        availability[str(replica)] = {
            "available": dict(counts),
            "shortfall": {
                k: n - counts[k] for k, n in cfg.quotas.items() if counts[k] < n
            },
            "policy": cfg.shortfall,
        }
    save(output / "availability.json", availability)
    save(output / "scaling.json", standardize(pool))
    selected: list[Row] = []
    for replica in run.cfg.sampling.seeds:
        start = len(selected)
        for category, quota in cfg.quotas.items():
            count = quota
            local = [
                r
                for r in pool
                if r["replica"] == replica and r["fragment_class"] == category
            ]
            rng = np.random.default_rng([run.seed, replica, len(selected)])
            if cfg.shortfall == "redistribute":
                count = min(count, len(local))
                if not count:
                    continue
            try:
                selected.extend(farthest(local, count, rng))
            except ValueError as error:
                raise ValueError(f"{replica}/{category}: {error}") from error
        extra = cfg.pilot_families_per_replica - (len(selected) - start)
        if extra:
            used = {r["family_id"] for r in selected[start:]}
            options = [
                r
                for r in pool
                if r["replica"] == replica and r["family_id"] not in used
            ]
            selected.extend(
                farthest(
                    options, extra, np.random.default_rng([run.seed, replica, start])
                )
            )
    save_rows(output / "round_00.jsonl", selected)
    save_rows(
        output / "train_pool.jsonl",
        (
            r
            for r in pool
            if r["split"] == "train"
            and (cfg.shortfall == "redistribute" or r["fragment_class"] in cfg.quotas)
        ),
    )
    chosen = {r["family_id"] for r in selected}
    unique = {id(r) for r in pool}
    save_rows(
        output / "audit.jsonl",
        (
            {
                **r,
                "selected": r["family_id"] in chosen and id(r) in unique,
                "duplicate": id(r) not in unique,
            }
            for r in candidates
        ),
    )
    return {"families": len(selected), "labels": 4 * len(selected)}
