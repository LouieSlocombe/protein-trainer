"""Matched development errors. No loader in this module accepts blind labels."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .storage import Row, Run, checksum, digest, rows, save, save_rows
from .workflow import batch

EV_KCAL_MOL = 23.06054783


def development(run: Run) -> list[Row]:
    """Require complete and correctly partitioned development labels."""
    records = list(rows(run.out / "data/manifest.jsonl"))
    for job in records:
        if (
            job["split"] not in {"train", "validation"}
            or run.cfg.sampling.split(job["replica"]) != job["split"]
            or job["fixture"] != run.cfg.fixture
            or (job["round"] and job["split"] != "train")
        ):
            raise ValueError("Development partition mismatch")
        if not job["complete_family"] or job["status"] != "accepted":
            raise ValueError("Incomplete development labels")
    expected = run.cfg.labels - 4 * run.cfg.fragments.pilot_families_per_replica * len(
        run.cfg.sampling.split_by_replica["blind_test"]
    )
    if sum(j["round"] == 0 for j in records) != expected:
        raise ValueError("Complete the expanded development pilot first")
    return records


def aligned(records: list[Row], predictions: list[Row]) -> dict[str, Row]:
    """Enforce a bijective join by ID, geometry, units and ordered atom count."""
    lookup = {p["sample_id"]: p for p in predictions}
    if len(lookup) != len(predictions) or lookup.keys() != {
        j["sample_id"] for j in records
    }:
        raise ValueError("Predictions must cover exactly the development sample IDs")
    for job in records:
        pred = lookup[job["sample_id"]]
        forces = np.asarray(pred["forces_eV_A"], dtype=float)
        if (
            pred["geometry_hash"] != job["geometry_hash"]
            or forces.shape != (len(job["species"]), 3)
            or not np.isfinite(forces).all()
            or not np.isfinite(pred["energy_eV"])
        ):
            raise ValueError("Misaligned or nonfinite prediction")
    return lookup


def errors(group: list[Row], pred: dict[str, Row]) -> Row:
    """Subtract like compositions only, retaining signed paired residuals."""
    samples = {(j["shell"], j["variant"]): j for j in group}
    if (
        len(group) != 4
        or len(samples) != 4
        or len({j["protocol_id"] for j in group}) != 1
    ):
        raise ValueError("Expected a complete single-protocol family")
    gaps = []
    core = []
    caps = []
    shifts = {}
    for shell in ("small", "large"):
        a, b = (samples[shell, v] for v in ("A", "B"))
        if any(
            a[k] != b[k]
            for k in (
                "species",
                "charge",
                "spin",
                "source_atom_indices",
                "core_indices",
            )
        ):
            raise ValueError("A/B composition mismatch")
        residual = []
        for j in (a, b):
            p = pred[j["sample_id"]]
            residual.append(p["energy_eV"] - j["REF_energy"])
            delta = np.asarray(p["forces_eV_A"]) - j["REF_forces"]
            core.append(delta[j["core_indices"]])
            caps.extend(delta[j["cap_indices"]].ravel().tolist())
            shifts[shell, j["variant"]] = delta[j["core_indices"]]
        gaps.append(float((residual[1] - residual[0]) * EV_KCAL_MOL))
    for v in ("A", "B"):
        s, large = samples["small", v], samples["large", v]
        for key in ("source_atom_indices", "pos"):
            if [s[key][i] for i in s["core_indices"]] != [
                large[key][i] for i in large["core_indices"]
            ]:
                raise ValueError("Mismatched common core")
    change = [shifts["large", v] - shifts["small", v] for v in ("A", "B")]
    return {
        "family_id": group[0]["family_id"],
        "frame_id": group[0]["frame_id"],
        "fragment_class": group[0]["fragment_class"],
        "split": group[0]["split"],
        "gaps": gaps,
        "shift": gaps[1] - gaps[0],
        "core": np.array(core).ravel().tolist(),
        "caps": caps,
        "force_change": np.array(change).ravel().tolist(),
    }


def summarize(records: list[Row]) -> Row:
    """Pool component errors and retain tails and signed means."""
    result: Row = {"families": len(records)}
    for key in ("gaps", "shift", "core", "caps", "force_change"):
        values = np.array([v for r in records for v in np.atleast_1d(r[key])])
        if values.size:
            result[key] = {
                "mae": float(np.mean(np.abs(values))),
                "signed": float(values.mean()),
                "p95": float(np.percentile(np.abs(values), 95)),
            }
    return result


def score(run: Run, model: str, predictions: list[Row]) -> Row:
    """Compute training and validation metrics and per-class diagnostics."""
    records = development(run)
    lookup = aligned(records, predictions)
    families: dict[str, list[Row]] = defaultdict(list)
    for j in records:
        families[j["family_id"]].append(j)
    residuals = [errors(group, lookup) for group in families.values()]
    dest = run.out / "runs" / model
    result: Row = {
        "model": model,
        "fixture": run.cfg.fixture,
        "data_hash": digest(records),
        "prediction_hash": digest(predictions),
        "errors_hash": digest(residuals),
    }
    for split in ("train", "validation"):
        data = [r for r in residuals if r["split"] == split]
        by_class = {
            c: summarize([r for r in data if r["fragment_class"] == c])
            for c in sorted({r["fragment_class"] for r in data})
        }
        result[split] = {**summarize(data), "by_class": by_class}
    save_rows(dest / "predictions.jsonl", predictions)
    save_rows(dest / "errors.jsonl", residuals)
    save(dest / "metrics.json", result)
    return result


def benchmark(
    run: Run,
    model: str,
    predictions: Path | None,
    checkpoint: Path | None,
    submit: bool,
    head: str | None,
) -> Row:
    """Import checked predictions or prepare an independent inference job."""
    if predictions:
        if submit:
            raise ValueError("Cannot submit an imported prediction file")
        path = (run.root / predictions).resolve()
        if path.is_relative_to(run.out / "reserved"):
            raise ValueError("Reserved inputs are not development predictions")
        return score(run, model, list(rows(path)))
    records = development(run)
    if not checkpoint and model not in ("F0", "F0-L"):
        raise ValueError("Refined predictions require --checkpoint")
    foundation = (
        run.cfg.fit.compare_foundation if model == "F0-L" else run.cfg.fit.foundation
    )
    source = str((run.root / checkpoint).resolve()) if checkpoint else foundation
    dest = run.out / "runs" / model
    request = {
        "checkpoint": source,
        "sha256": checksum(Path(source)) if checkpoint else None,
        "head": head,
        "data_hash": digest(records),
    }
    save(dest / "inference.json", request)
    command = ["python", "-m", "protein_polar.inference", str(run.out), model]
    return batch(run, f"predict_{model}_{digest(request)[:12]}", [command], submit)
