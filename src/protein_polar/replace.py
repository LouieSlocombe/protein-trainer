"""Retire reference families whose calculations cannot be completed."""

from datetime import UTC, datetime

import numpy as np

from . import archive
from .execution import status
from .jobs import jobs, replacements, round_manifest
from .storage import Row, Run, exclusive, rows, save_rows


def substitute(run: Run, retired: Row, active: list[Row]) -> Row:
    """Take the unused candidate farthest from the families that remain.

    The same replica and class keep the split, the quotas and the label count.
    """
    taken = {
        r["family_id"]
        for path in (run.out / "selection").glob("round_*.jsonl")
        for r in rows(path)
    }
    for entry in replacements(run):
        taken.update((entry["retired"], entry["replacement"]))

    def similar(item: Row) -> bool:
        return all(item[k] == retired[k] for k in ("replica", "fragment_class"))

    options = [
        r
        for r in rows(run.out / "selection/audit.jsonl")
        if similar(r) and not r["duplicate"] and r["family_id"] not in taken
    ]
    if not options:
        raise ValueError(
            f"No unused {retired['fragment_class']} candidates in replica "
            f"{retired['replica']}. Extend its sampling in a new run"
        )
    kept = [r["features"] for r in active if similar(r)]
    if not kept:
        return options[0]
    vectors = np.array([r["features"] for r in options])[:, None]
    distances = np.linalg.norm(vectors - np.array(kept), axis=2).min(axis=1)
    return options[int(np.argmax(distances))]


def restage(run: Run, round_id: int) -> None:
    """Exchange retired families in the manifest without staging any others."""
    manifest = round_manifest(run, round_id)
    staged = {j["family_id"] for j in rows(manifest)}
    save_rows(
        manifest,
        [
            j
            for j in jobs(run, round_id)
            if staged & {j["family_id"], *j.get("replaces", [])}
        ],
    )


def replace(run: Run, family_id: str, reason: str, *, round_id: int = 0) -> Row:
    """Substitute one exhausted family, keeping its attempts, costs and history."""
    if not family_id or not reason.strip():
        raise ValueError("Supply the exhausted --family and a --reason")
    with exclusive(run.out / "workflow/orca.lock"):
        if not round_manifest(run, round_id).is_file():
            raise ValueError("Run label before replacing a family")
        entry = next((e for e in replacements(run) if e["retired"] == family_id), None)
        if entry is None:
            work = jobs(run, round_id)
            family = [j for j in work if j["family_id"] == family_id]
            if not family:
                raise ValueError(f"Family {family_id} is not in round {round_id}")
            attempts = [
                attempt
                for j in family
                for attempt in (run.out / "qm" / j["job_id"]).glob("attempt_*")
            ]
            if not all(map(archive.finished, attempts)):
                raise ValueError("The family still has an unfinished attempt")
            if "quarantined" not in {status(run, j) for j in family}:
                raise ValueError(
                    "Only a family with exhausted or rejected attempts can be replaced"
                )
            active = [j for j in work if j["family_id"] != family_id]
            entry = {
                "round": round_id,
                "retired": family_id,
                "replacement": substitute(run, family[0], active)["family_id"],
                "reason": reason.strip(),
                "created": datetime.now(UTC).isoformat(),
            }
            save_rows(
                run.out / "selection/replacements.jsonl", [*replacements(run), entry]
            )
        # An interrupted command can leave the previous manifest. Repeat this step.
        restage(run, entry["round"])
    return entry
