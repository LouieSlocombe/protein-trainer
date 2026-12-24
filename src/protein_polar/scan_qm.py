"""Stage geodesic images and collect energy profiles outside the pilot archive."""

import csv
from collections import Counter
from dataclasses import replace
from io import StringIO
from pathlib import Path

from .collect import inspect_job
from .execution import recover
from .geometry import GEOMETRY_FIELDS, geometry_hash
from .jobs import protocol_id
from .label import stage_job
from .storage import Row, Run, digest, rows, save_rows, write
from .workflow import batch, orca_ranks


def _jobs(run: Run, images: list[Row]) -> dict[str, Row]:
    """Share calculations by geometry while binding every image to its path."""
    protocol = protocol_id(run)
    jobs: dict[str, Row] = {}
    sizes = Counter(image["scan_id"] for image in images)
    indices: Counter[str] = Counter()
    for image in images:
        scan = image["scan_id"]
        if image["images"] != sizes[scan] or image["image_index"] != indices[scan]:
            raise ValueError("Missing or out-of-order scan images")
        indices[scan] += 1
        if (
            image["split"] != "train"
            or run.cfg.sampling.split(image["replica"]) != "train"
            or image["fixture"] != run.cfg.fixture
            or image["orca_major"] != run.cfg.reference.orca_major
        ):
            raise ValueError("Invalid scan split or reference settings")
        key = geometry_hash(image)
        if key != image["geometry_hash"]:
            raise ValueError("Scan geometry changed")
        if key not in jobs:
            jobs[key] = {
                **{k: image[k] for k in GEOMETRY_FIELDS},
                "geometry_hash": key,
                "protocol_id": protocol,
                "job_id": digest([protocol, key]),
                "sample_id": image["sample_id"],
                "orca_major": image["orca_major"],
                "fixture": image["fixture"],
                "image_hashes": [],
            }
        jobs[key]["image_hashes"].append(digest(image))
    return jobs


def stage(run: Run, folder: Path, images: list[Row]) -> Row:
    """Prepare launchers for pending images without executing or submitting them."""
    scan = replace(run, out=folder.resolve())
    jobs = list(_jobs(run, images).values())
    manifest = scan.out / "qm/jobs.jsonl"
    if manifest.exists() and list(rows(manifest)) != jobs:
        raise ValueError("Scan jobs differ from the existing manifest")
    recover(scan, jobs)
    commands = [
        command
        for job in jobs
        if (command := stage_job(scan, job, context="scan")) is not None
    ]
    save_rows(manifest, jobs)
    launch: Row = {"tasks": 0}
    if not run.cfg.fixture:
        launch = batch(scan, "scan", commands, submit=False, mpi_ranks=orca_ranks())
    return {
        "images": len(images),
        "planned": len(jobs),
        "pending": len(commands),
        "batch": launch,
    }


def _table(records: list[Row]) -> str:
    """Keep missing or failed energies blank and retain their position in the scan."""
    fields = (
        "scan_id",
        "kind",
        "shell",
        "image_index",
        "path_fraction",
        "coordinate",
        "value",
        "status",
    )
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow([*fields, "energy_eV", "relative_energy_eV", "job_id"])
    for item in records:
        writer.writerow(
            [
                *(item.get(k) for k in fields),
                item.get("REF_energy"),
                item["relative_energy_eV"],
                item["job_id"],
            ]
        )
    return stream.getvalue()


def collect_scan(run: Run, folder: Path) -> Row:
    """Verify each unique calculation once and map energies back to ordered paths.

    Status counts refer to images. The nested job counts match the staged tasks,
    which are fewer when several images share a geometry.
    """
    images = list(rows(folder / "images.jsonl"))
    jobs = _jobs(run, images)
    root = folder / "qm"
    if list(rows(root / "jobs.jsonl")) != list(jobs.values()):
        raise ValueError("Scan job manifest differs from the images")
    scan = replace(run, out=folder.resolve())
    failures: list[Row] = []
    results = {}
    for key, job in jobs.items():
        result = inspect_job(scan, job, failures)
        # A shared geometry can have different sample IDs on different paths.
        del result["image_hashes"], result["sample_id"]
        results[key] = result
    records = []
    origins: dict[str, float] = {}
    incomplete = set()
    for image in images:
        item = {**image, **results[image["geometry_hash"]]}
        path = item["scan_id"]
        item["relative_energy_eV"] = None
        if item["status"] != "accepted":
            incomplete.add(path)
        else:
            if item["image_index"] == 0:
                origins[path] = item["REF_energy"]
            if path in origins:
                item["relative_energy_eV"] = item["REF_energy"] - origins[path]
        records.append(item)
    save_rows(root / "quarantine.jsonl", failures)
    output = folder / "results.jsonl"
    save_rows(output, records)
    write(folder / "energies.csv", [_table(records)])
    counts = Counter(item["status"] for item in records)
    unique = Counter(item["status"] for item in results.values())
    return {
        "images": len(records),
        "accepted": counts["accepted"],
        "pending": counts["pending"],
        "quarantined": counts["quarantined"],
        "jobs": {k: unique[k] for k in ("accepted", "pending", "quarantined")},
        "failed_attempts": len(failures),
        "complete_scans": len(origins.keys() - incomplete),
        "results": str(output),
    }
