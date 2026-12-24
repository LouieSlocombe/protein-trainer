"""Prepare the ORCA preflight, cost-gated expansion and bounded retries."""

import math
from collections import defaultdict
from pathlib import Path

from . import archive
from .collect import account, inspect_job
from .jobs import jobs, preflight, round_manifest, staged_jobs
from .orca import parse, render, xyz
from .storage import Row, Run, read, save_rows, write
from .workflow import batch, orca_ranks


def retryable(attempt: Path, error: Exception) -> bool:
    """Retry interrupted, missing or truncated outputs, never a scientific mismatch."""
    status = read(attempt / "status.json")
    if status.get("exit_code"):
        out = attempt / "orca.out"
        text = out.read_text(errors="replace").upper() if out.exists() else ""
        return (
            not any(
                reason in text
                for reason in (
                    "NOT CONVERGED",
                    "DID NOT CONVERGE",
                    "OUT OF MEMORY",
                    "INPUT ERROR",
                )
            )
            and status.get("retryable", True) is True
        )
    return isinstance(error, FileNotFoundError) or "truncated data" in str(error)


def attempt_number(run: Run, job: Row) -> int | None:
    """Skip active jobs, verified results and exhausted retry budgets."""
    directory = run.out / "qm" / job["job_id"]
    for index in range(run.cfg.reference.max_retries + 1):
        attempt = directory / f"attempt_{index:02d}"
        if not attempt.exists():
            return index
        if not archive.finished(attempt):
            return None
        if archive.changed(attempt):
            # Damage says nothing about the calculation. Repeat it separately and
            # keep the edited files as evidence.
            continue
        try:
            parse(job, attempt)
        except (OSError, ValueError, KeyError) as error:
            if not retryable(attempt, error):
                return None
            continue
        return None
    return None


def stage_job(run: Run, job: Row, *, context: str = "QM") -> list[str] | None:
    """Verify existing inputs and return a worker command for a pending attempt."""
    directory = run.out / "qm" / job["job_id"]
    for filename, content in (("geometry.xyz", xyz(job)), ("orca.inp", render(job))):
        path = directory / filename
        if not path.exists():
            write(path, [content])
        elif path.read_text() != content:
            raise ValueError(
                f"Existing {context} input differs from the manifest: {path}"
            )
    attempt = attempt_number(run, job)
    if attempt is None:
        return None
    return ["python", "-m", "protein_polar.workflow", str(directory), str(attempt)]


def _check_budget(
    run: Run, work: list[Row], round_id: int, budget: float | None
) -> None:
    """Recheck archived attempts before staging an expansion or round retry."""
    if budget is None or not math.isfinite(budget) or budget <= 0:
        raise ValueError("Supply a positive --budget-core-hours")
    if not (run.out / "qm/cost.json").is_file():
        raise ValueError("Collect the preflight before expanding")
    pilot = jobs(run) if round_id else work
    staged = staged_jobs(run, 0, pilot)
    results = [inspect_job(run, job, []) for job in staged]
    costs = account(run, results, pilot=pilot)
    if not costs["preflight_complete"]:
        raise ValueError("Complete the preflight before approving the expansion budget")
    estimate = costs["forecast_core_hours"]
    if round_id:
        current = [inspect_job(run, job, []) for job in work]
        spent = sum(job["core_hours"] for job in current)
        remaining = sum(job["status"] != "accepted" for job in current)
        estimate = spent + costs["mean_core_hours"] * remaining
    if estimate > budget:
        raise ValueError(
            f"Forecast of {estimate:g} core-hours exceeds --budget-core-hours"
        )


def label(
    run: Run,
    *,
    expand: bool = False,
    budget: float | None = None,
    submit: bool = False,
    round_id: int = 0,
) -> Row:
    """Stage inputs for preflight or an explicitly budgeted expansion."""
    if run.cfg.fixture and submit:
        raise ValueError("Fixture jobs cannot be submitted")
    if not 0 <= round_id <= run.cfg.exploration.max_rounds_before_review:
        raise ValueError("Round outside configured review window")
    work = jobs(run, round_id)
    manifest = round_manifest(run, round_id)
    if round_id or expand:
        if round_id and manifest.exists():
            staged_jobs(run, round_id, work)
        _check_budget(run, work, round_id, budget)
    else:
        initial = preflight(work)
        if manifest.exists() and staged_jobs(run, 0, work) != initial:
            raise ValueError("Pilot already expanded. Use --expand")
        work = initial
    queues: dict[str, list[list[str]]] = defaultdict(list)
    for job in work:
        command = stage_job(run, job)
        if command is not None:
            group = (
                "oversize" if job["oversize"] else f"size_{len(job['species']) // 50}"
            )
            queues[group].append(command)
    save_rows(manifest, work)
    if run.cfg.fixture:
        return {
            "planned": len(work),
            "pending": sum(map(len, queues.values())),
            "synthetic": True,
        }
    ranks = orca_ranks()
    launches = {
        k: batch(run, f"orca_{k}", v, submit, mpi_ranks=ranks)
        for k, v in queues.items()
    }
    return {
        "planned": len(work),
        "pending": sum(map(len, queues.values())),
        "batches": launches,
    }
