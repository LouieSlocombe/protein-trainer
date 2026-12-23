"""Collect verified ORCA labels, report failures and isolate blind data."""

from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write as write_ase

from .jobs import jobs, preflight, round_manifest, staged_jobs
from .orca import parse
from .storage import Row, Run, checksum, digest, read, save, save_rows, write


def fingerprint(species: list[str], pos: list[list[float]]) -> str:
    """Record a rigid-motion invariant exclusion token without storing labels."""
    xyz = np.array(pos)
    centred = xyz - xyz.mean(axis=0)
    return digest(
        sorted(
            zip(species, np.linalg.norm(centred, axis=1).round(5).tolist(), strict=True)
        )
    )


def extxyz(job: Row) -> str:
    """Serialize a single finite cluster using the MACE energy and force keys."""
    atoms = Atoms(
        job["species"],
        positions=job["pos"],
        pbc=False,
        info={k: job[k] for k in ("charge", "spin", "sample_id", "REF_energy")},
    )
    atoms.new_array("REF_forces", np.asarray(job["REF_forces"], dtype=float))
    stream = StringIO()
    write_ase(stream, atoms, format="extxyz")
    return stream.getvalue()


def _verified_result(job: Row, attempt: Path, expected: Row | None) -> Row:
    """Seal raw files on first acceptance and reject edits, even if still valid."""
    data = parse(job, attempt)
    hashes = {
        "geometry.xyz": checksum(attempt / "geometry.xyz"),
        "orca.inp": checksum(attempt / "orca.inp"),
        "orca.out": data["output_hash"],
        "orca.engrad": data["gradient_hash"],
    }
    if expected is None:
        hashes["status.json"] = checksum(attempt / "status.json")
        save(attempt / "accepted.json", hashes)
    else:
        for name, value in hashes.items():
            if expected.get(name) != value:
                raise ValueError(f"Archived {name} changed after acceptance")
    return data


def inspect_job(run: Run, job: Row, failures: list[Row]) -> Row:
    """Preserve all attempts and quarantine failures with specific reasons."""
    directory = run.out / "qm" / job["job_id"]
    total = 0.0
    unknown = False
    result: Row = {"status": "pending"}
    for attempt in sorted(directory.glob("attempt_*")):
        status = attempt / "status.json"
        receipt = attempt / "accepted.json"
        try:
            expected = read(receipt) if receipt.exists() else None
            if expected is None and not status.is_file():
                break
            if expected is not None and (
                not status.is_file() or checksum(status) != expected.get("status.json")
            ):
                unknown = True
                raise ValueError("Archived status.json changed after acceptance")
            timing = read(status)
            unknown |= timing.get("timing_unknown", False)
            hours = timing["cores"] * timing["elapsed_s"] / 3600
            if not np.isfinite(hours) or hours < 0:
                raise ValueError("Invalid core-hours")
            total += hours
            data = _verified_result(job, attempt, expected)
        except (ValueError, OSError, KeyError, TypeError) as error:
            failures.append(
                {"job_id": job["job_id"], "attempt": str(attempt), "reason": str(error)}
            )
            result = {"status": "quarantined"}
        else:
            result = {
                "status": "accepted",
                "raw_output_path": str(attempt / "orca.out"),
                **data,
            }
            break
    return {**job, **result, "core_hours": total, "timing_unknown": unknown}


def account(run: Run, results: list[Row], *, pilot: list[Row] | None = None) -> Row:
    """Estimate total pilot cost by atom-count bins, including failed attempts."""
    if pilot is None:
        pilot = jobs(run)
    check = {j["job_id"] for j in preflight(pilot)}
    measured = [j for j in results if not j["round"]]
    accepted = {j["job_id"] for j in measured if j["status"] == "accepted"}
    elapsed = sum(j["core_hours"] for j in measured)
    bins: dict[int, list[float]] = defaultdict(list)
    for job in measured:
        if job["status"] == "accepted":
            bins[len(job["species"]) // 50].append(job["core_hours"])
    mean = elapsed / max(1, len(accepted))
    rate = {k: sum(values) / len(values) for k, values in bins.items()}
    remaining = sum(
        rate.get(len(j["species"]) // 50, mean)
        for j in pilot
        if j["job_id"] not in accepted
    )
    return {
        "preflight_complete": check <= accepted,
        "pilot_spent_core_hours": elapsed,
        "jobs_with_unknown_timing": sum(j["timing_unknown"] for j in measured),
        "mean_core_hours": mean,
        "bin_means": rate,
        "forecast_core_hours": elapsed + remaining,
        "extrapolated_bins": sorted(
            {len(j["species"]) // 50 for j in pilot} - rate.keys()
        ),
        "total_core_hours": sum(j["core_hours"] for j in results),
    }


def write_partition(
    directory: Path, records: list[Row], splits: dict[str, str]
) -> None:
    """Only publish complete matched families to the training and evaluation files."""
    save_rows(directory / "manifest.jsonl", records)
    for split, name in splits.items():
        write(
            directory / f"{name}.xyz",
            (
                extxyz(j)
                for j in records
                if j["split"] == split and j["complete_family"]
            ),
        )


def collect(run: Run) -> Row:
    """Rebuild cumulative partitions from the verified archive."""
    root = run.out / "qm"
    failures: list[Row] = []
    records = []
    for path in sorted(root.glob("round_*.jsonl")):
        round_id = int(path.stem.removeprefix("round_"))
        if round_id < 0 or path != round_manifest(run, round_id):
            raise ValueError(f"Unexpected round manifest name: {path.name}")
        expected = jobs(run, round_id)
        for job in staged_jobs(run, round_id, expected):
            if run.cfg.sampling.split(job["replica"]) != job["split"]:
                raise ValueError("Replica split mismatch in job manifest")
            records.append(inspect_job(run, job, failures))
    if not records:
        raise ValueError("Run label before collect")
    tokens = {fingerprint(j["species"], j["pos"]) for j in records}
    tokens.update(
        digest(j[k]) for j in records for k in ("frame_id", "family_id", "sample_id")
    )
    save(run.out / "data/exclusions.json", {"tokens": sorted(tokens)})
    counts = Counter(j["family_id"] for j in records if j["status"] == "accepted")
    for job in records:
        job["complete_family"] = counts[job["family_id"]] == 4
    write_partition(
        run.out / "data",
        [j for j in records if j["split"] != "blind_test"],
        {"train": "train", "validation": "valid"},
    )
    write_partition(
        run.out / "reserved",
        [j for j in records if j["split"] == "blind_test"],
        {"blind_test": "blind"},
    )
    save_rows(root / "quarantine.jsonl", failures)
    cost = account(run, records)
    save(root / "cost.json", cost)
    return {
        "accepted": sum(counts.values()),
        "complete_families": sum(n == 4 for n in counts.values()),
        "failed_attempts": len(failures),
        "cost": cost,
    }
