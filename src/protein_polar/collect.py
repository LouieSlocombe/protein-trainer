"""Collect verified ORCA labels, report failures and isolate blind data."""

from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write as write_ase

from . import archive
from .boundary import sensitivity
from .jobs import (
    jobs,
    preflight,
    retired_jobs,
    round_manifest,
    size_bin,
    staged_jobs,
)
from .orca import parse
from .storage import Row, Run, digest, read, save, save_rows, write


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


def inspect_job(run: Run, job: Row, failures: list[Row]) -> Row:
    """Preserve all attempts and quarantine failures with specific reasons."""
    directory = run.out / "qm" / job["job_id"]
    total = 0.0
    unknown = False
    result: Row = {"status": "pending"}
    for attempt in sorted(directory.glob("attempt_*")):
        if not archive.finished(attempt):
            break
        try:
            edited = archive.changed(attempt)
            if "status.json" in edited:
                unknown = True
                raise ValueError("Archived status.json changed after completion")
            allocation = attempt / "allocation.json"
            timing = read(
                allocation if allocation.is_file() else attempt / "status.json"
            )
            unknown |= timing.get("timing_unknown", False)
            hours = timing["cores"] * timing["elapsed_s"] / 3600
            if not np.isfinite(hours) or hours < 0:
                raise ValueError("Invalid core-hours")
            total += hours
            if edited:
                names = ", ".join(edited)
                raise ValueError(f"Archived {names} changed after completion")
            data = parse(job, attempt)
            if archive.receipt(attempt) is None:
                archive.seal(attempt, archive.ACCEPTED)
        except (ValueError, OSError, KeyError, TypeError) as error:
            failures.append(
                {
                    **{k: job[k] for k in ("job_id", "family_id") if k in job},
                    "attempt": str(attempt),
                    "reason": str(error),
                }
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
    """Track the pilot and each acquisition round, including failed attempts.

    Pilot costs per atom-count bin supply the forecast for every remaining job.
    """
    if pilot is None:
        pilot = jobs(run)
    groups: dict[int, list[Row]] = defaultdict(list)
    for job in results:
        groups[job["round"]].append(job)
    retired: dict[int, list[Row]] = defaultdict(list)
    for job in retired_jobs(run):
        retired[job["round"]].append(inspect_job(run, job, []))
    accepted = {j["job_id"] for j in results if j["status"] == "accepted"}
    bins: dict[int, list[float]] = defaultdict(list)
    for job in groups[0]:
        if job["status"] == "accepted":
            bins[size_bin(job)].append(job["core_hours"])
    spent = sum(j["core_hours"] for j in groups[0] + retired[0])
    mean = spent / max(1, sum(map(len, bins.values())))
    rate = {k: sum(values) / len(values) for k, values in bins.items()}

    def budget(round_id: int, work: list[Row]) -> Row:
        measured = groups[round_id] + retired[round_id]
        used = sum(j["core_hours"] for j in measured)
        remaining = [j for j in work if j["job_id"] not in accepted]
        return {
            "spent_core_hours": used,
            "forecast_core_hours": used
            + sum(rate.get(size_bin(j), mean) for j in remaining),
            "jobs_with_unknown_timing": sum(j["timing_unknown"] for j in measured),
            "remaining_jobs": len(remaining),
            "retired_jobs": len(retired[round_id]),
        }

    total = budget(0, pilot)
    return {
        "preflight_complete": {j["job_id"] for j in preflight(run, pilot)} <= accepted,
        "pilot_spent_core_hours": total["spent_core_hours"],
        "jobs_with_unknown_timing": total["jobs_with_unknown_timing"],
        "mean_core_hours": mean,
        "bin_means": rate,
        "forecast_core_hours": total["forecast_core_hours"],
        "extrapolated_bins": sorted({size_bin(j) for j in pilot} - rate.keys()),
        "retired_jobs": total["retired_jobs"],
        "rounds": {str(k): budget(k, groups[k]) for k in sorted(groups) if k},
        "total_core_hours": sum(
            j["core_hours"]
            for work in (groups, retired)
            for measured in work.values()
            for j in measured
        ),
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
    # Retired families keep their history but leave the training and test data.
    retired = [inspect_job(run, job, failures) for job in retired_jobs(run)]
    archived = records + retired
    tokens = {fingerprint(j["species"], j["pos"]) for j in archived}
    tokens.update(
        digest(j[k]) for j in archived for k in ("frame_id", "family_id", "sample_id")
    )
    save(run.out / "data/exclusions.json", {"tokens": sorted(tokens)})
    counts = Counter(j["family_id"] for j in records if j["status"] == "accepted")
    for job in records:
        job["complete_family"] = counts[job["family_id"]] == 4
    development = [j for j in records if j["split"] != "blind_test"]
    write_partition(
        run.out / "data", development, {"train": "train", "validation": "valid"}
    )
    boundary = sensitivity(development, run.cfg.criteria)
    save(root / "boundary.json", boundary)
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
        "boundary_sensitive_families": boundary["sensitive"],
        "cost": cost,
    }
