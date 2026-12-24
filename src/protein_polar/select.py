"""Prevent leakage and select whole families within fixed replica quotas."""

from collections import Counter, defaultdict

import numpy as np

from .fragment import DESCRIPTOR, DESCRIPTOR_VERSION, check_descriptors, samples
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


def _controls(pool: list[Row], count: int, rng: np.random.Generator) -> None:
    """Mark a uniformly sampled comparator of the requested size."""
    indices = set(rng.choice(len(pool), count, replace=False))
    for i, item in enumerate(pool):
        item["random_comparator"] = i in indices


def farthest(pool: list[Row], count: int, rng: np.random.Generator) -> list[Row]:
    """Seed a representative, then maximize minimum standardized distance."""
    if len(pool) < count:
        raise ValueError(
            f"Insufficient candidates for quota {count} (found {len(pool)})"
        )
    vectors = np.array([r["features"] for r in pool])
    distances = np.full(len(pool), np.inf)
    chosen = []
    _controls(pool, count, rng)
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


def _select_replica(run: Run, replica: int, pool: list[Row]) -> list[Row]:
    """Draw each class independently, then match controls to the final counts."""
    cfg = run.cfg.fragments
    groups: dict[str, list[Row]] = defaultdict(list)
    for item in pool:
        groups[item["fragment_class"]].append(item)

    # Key streams by class name so YAML ordering and other classes' shortfalls
    # cannot change the random start or comparator for this class.
    streams = {
        key: np.random.default_rng([run.seed, replica, *key.encode()])
        for key in groups.keys() | cfg.quotas.keys()
    }
    selected = []
    for category, quota in sorted(cfg.quotas.items()):
        local = groups.get(category, [])
        count = min(quota, len(local)) if cfg.shortfall == "redistribute" else quota
        if not count:
            continue
        try:
            selected.extend(farthest(local, count, streams[category]))
        except ValueError as error:
            raise ValueError(f"{replica}/{category}: {error}") from error

    extra = cfg.pilot_families_per_replica - len(selected)
    if extra:
        used = {r["family_id"] for r in selected}
        options = [r for r in pool if r["family_id"] not in used]
        selected.extend(
            farthest(options, extra, np.random.default_rng([run.seed, replica]))
        )

        # Drawing from the remaining pool invalidates the original class controls.
        # Resample from the full groups using the realized counts.
        counts = Counter(item["fragment_class"] for item in selected)
        for key, items in groups.items():
            _controls(items, counts[key], streams[key])
    return selected


def select(run: Run) -> Row:
    """Apply per-class quotas independently and record every decision."""
    candidates = list(rows(run.out / "fragments/index.jsonl"))
    check_descriptors(candidates)
    pool = deduplicate(run, candidates)
    output = run.out / "selection"
    cfg = run.cfg.fragments
    by_replica: dict[int, list[Row]] = defaultdict(list)
    for item in pool:
        by_replica[item["replica"]].append(item)
    availability = {}
    for replica in run.cfg.sampling.seeds:
        counts = Counter(r["fragment_class"] for r in by_replica[replica])
        availability[str(replica)] = {
            "available": dict(counts),
            "shortfall": {
                k: n - counts[k] for k, n in cfg.quotas.items() if counts[k] < n
            },
            "policy": cfg.shortfall,
        }
    save(output / "availability.json", availability)
    save(
        output / "scaling.json",
        {
            "descriptor_version": DESCRIPTOR_VERSION,
            "names": DESCRIPTOR,
            **standardize(pool),
        },
    )
    selected = [
        item
        for replica in run.cfg.sampling.seeds
        for item in _select_replica(run, replica, by_replica[replica])
    ]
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
