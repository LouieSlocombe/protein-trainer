"""Verify archived reference forces against differences of reference energies."""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .benchmark import EV_KCAL_MOL
from .collect import inspect_job
from .execution import stage_queue
from .geometry import GEOMETRY_FIELDS, Array, geometry_hash
from .jobs import protocol_id
from .storage import Row, Run, digest, read, rows, save, save_rows

STEPS_A = (0.001, 0.0005)
# An arbitrary pose, so that no axis or integration grid keeps its orientation.
POSE = Rotation.from_rotvec(0.65 * np.array([1.0, 2.0, 3.0]) / np.sqrt(14))
SHIFT_A = np.array([1.7, -2.3, 0.9])


def source_job(run: Run, job_id: str | None) -> Row:
    """Take an accepted training calculation, by default the smallest one."""
    path = run.out / "data/manifest.jsonl"
    if not path.is_file():
        raise ValueError("Collect the preflight before checking its forces")
    accepted = [
        j for j in rows(path) if j["split"] == "train" and j["status"] == "accepted"
    ]
    if job_id:
        accepted = [j for j in accepted if j["job_id"] == job_id]
    if not accepted:
        raise ValueError("No accepted training calculation to check")
    # Check the archive again, since the manifest could predate a change.
    job = inspect_job(run, min(accepted, key=lambda j: len(j["species"])), [])
    if job["status"] != "accepted":
        raise ValueError(f"Reference job {job['job_id']} changed since collection")
    return job


def components(job: Row, count: int) -> list[tuple[int, int]]:
    """Take the largest force component of core atoms, one per element first."""
    forces = np.abs(job["REF_forces"])
    ranked = sorted(job["core_indices"], key=lambda i: -forces[i].max())
    if not 1 <= count <= len(ranked):
        raise ValueError(f"Choose between 1 and {len(ranked)} core atoms")
    first = {job["species"][i]: i for i in reversed(ranked)}.values()
    order = sorted(ranked, key=lambda i: i not in first)
    return [(i, int(np.argmax(forces[i]))) for i in order[:count]]


def displaced(run: Run, job: Row, count: int) -> list[Row]:
    """Build central differences at two steps and one rigidly moved copy."""
    pos = np.asarray(job["pos"], dtype=float)
    cases: list[tuple[Row, Array]] = []
    for atom, axis in components(job, count):
        for step in STEPS_A:
            for sign in (1, -1):
                moved = pos.copy()
                moved[atom, axis] += sign * step
                case = {"atom": atom, "axis": axis, "step_A": step, "sign": sign}
                cases.append((case, moved))
    cases.append(({"pose": True}, POSE.apply(pos) + SHIFT_A))
    protocol = protocol_id(run)
    if job["protocol_id"] != protocol:
        raise ValueError("Reference protocol differs from the checked job")
    result = []
    for case, moved in cases:
        geometry = {
            **{k: job[k] for k in GEOMETRY_FIELDS},
            "pos": moved.round(8).tolist(),
        }
        key = geometry_hash(geometry)
        job_id = digest([protocol, key])
        result.append(
            {
                **geometry,
                "case": case,
                "geometry_hash": key,
                "protocol_id": protocol,
                "job_id": job_id,
                "sample_id": "check_" + digest([job["job_id"], job_id]),
                "orca_major": run.cfg.reference.orca_major,
                "fixture": run.cfg.fixture,
            }
        )
    return result


def compare(run: Run, job: Row, results: list[Row]) -> Row:
    """Test every difference against a tenth of the development targets."""
    limits = run.cfg.criteria
    force_limit = limits.core_force_mae / 10
    energy_limit = limits.gap_mae_kcal_mol / EV_KCAL_MOL / 10
    energies = {
        (c["atom"], c["axis"], c["step_A"], c["sign"]): r["REF_energy"]
        for r in results
        if "atom" in (c := r["case"])
    }
    checks = []
    for atom, axis in dict.fromkeys(key[:2] for key in energies):
        archived = job["REF_forces"][atom][axis]
        slopes = [
            (energies[atom, axis, h, -1] - energies[atom, axis, h, 1]) / (2 * h)
            for h in STEPS_A
        ]
        checks.append(
            {
                "atom": atom,
                "element": job["species"][atom],
                "axis": "xyz"[axis],
                "force_eV_A": archived,
                "differences_eV_A": dict(zip(map(str, STEPS_A), slopes, strict=True)),
                "error_eV_A": max(abs(slope - archived) for slope in slopes),
                "step_sensitivity_eV_A": abs(slopes[0] - slopes[1]),
            }
        )
    moved = next(r for r in results if "pose" in r["case"])
    rotated = POSE.apply(np.asarray(job["REF_forces"], dtype=float))
    pose = {
        "energy_error_eV": abs(moved["REF_energy"] - job["REF_energy"]),
        "force_error_eV_A": float(np.abs(rotated - moved["REF_forces"]).max()),
    }
    worst = max(pose["force_error_eV_A"], *(c["error_eV_A"] for c in checks))
    return {
        "job_id": job["job_id"],
        "orca_version": job["orca_version"],
        "atoms": len(job["species"]),
        "limits": {"force_eV_A": force_limit, "energy_eV": energy_limit},
        "components": checks,
        "pose": pose,
        "core_hours": sum(r["core_hours"] for r in results),
        "passed": bool(
            worst <= force_limit and pose["energy_error_eV"] <= energy_limit
        ),
    }


def check_forces(run: Run, job_id: str | None = None, atoms: int = 3) -> Row:
    """Stage missing calculations, or compare them once all are accepted."""
    job = source_job(run, job_id)
    folder = run.out / "force-check" / job["job_id"][:16]
    work = displaced(run, job, atoms)
    launch = stage_queue(run, folder, "forces", work, context="force check")
    queue = replace(run, out=folder.resolve())
    failures: list[Row] = []
    results = [inspect_job(queue, j, failures) for j in work]
    save_rows(folder / "qm/quarantine.jsonl", failures)
    summary = {
        "job_id": job["job_id"],
        "planned": len(work),
        "accepted": sum(r["status"] == "accepted" for r in results),
        **launch,
    }
    if summary["accepted"] < len(work):
        return summary
    report = compare(run, job, results)
    save(folder / "report.json", report)
    return {
        **summary,
        "passed": report["passed"],
        "report": str(folder / "report.json"),
    }


def force_checks(run: Run) -> list[Row]:
    """List completed checks for the development report."""
    return [read(p) for p in sorted((run.out / "force-check").glob("*/report.json"))]
