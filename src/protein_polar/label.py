"""Prepare the ORCA preflight, cost-gated expansion and bounded retries."""

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from . import archive
from .collect import account, inspect_job
from .jobs import coverage, jobs, preflight, round_manifest, size_bin, staged_jobs
from .orca import parse, render, xyz
from .storage import Row, Run, read, save, save_rows, write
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


@dataclass(frozen=True)
class Budget:
    """An approved ceiling for the pilot or for one acquisition round."""

    core_hours: float | None = None
    accept_unknown: bool = False

    def check(self, estimate: float, unknown: int) -> None:
        """Compare measured and projected work, never guessing at missing costs."""
        if unknown and not self.accept_unknown:
            raise ValueError(
                f"The cost of {unknown} jobs with interrupted attempts is unknown. "
                "Review qm/cost.json and the scheduler records, then approve the "
                "understated forecast with --accept-unknown-costs"
            )
        if self.core_hours is None or estimate > self.core_hours:
            raise ValueError(
                f"Forecast of {estimate:g} core-hours exceeds --budget-core-hours"
            )


def _check_budget(run: Run, work: list[Row], round_id: int, budget: Budget) -> None:
    """Recheck archived attempts before staging an expansion or round retry."""
    ceiling = budget.core_hours
    if ceiling is None or not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("Supply a positive --budget-core-hours")
    if not (run.out / "qm/cost.json").is_file():
        raise ValueError("Collect the preflight before expanding")
    pilot = jobs(run) if round_id else work
    staged = staged_jobs(run, 0, pilot)
    if round_id:
        staged.extend(work)
    costs = account(run, [inspect_job(run, job, []) for job in staged], pilot=pilot)
    if not costs["preflight_complete"]:
        raise ValueError(
            "Complete the preflight before approving more work. Run label without "
            "--expand to finish or repair it"
        )
    scope = costs["rounds"][str(round_id)] if round_id else costs
    budget.check(scope["forecast_core_hours"], scope["jobs_with_unknown_timing"])


def label(
    run: Run,
    *,
    expand: bool = False,
    budget: Budget | None = None,
    submit: bool = False,
    round_id: int = 0,
) -> Row:
    """Stage inputs for preflight or an explicitly budgeted expansion.

    Without expansion, an expanded pilot only accepts repairs to its preflight.
    """
    if run.cfg.fixture and submit:
        raise ValueError("Fixture jobs cannot be submitted")
    if not 0 <= round_id <= run.cfg.exploration.max_rounds_before_review:
        raise ValueError("Round outside configured review window")
    work = jobs(run, round_id)
    manifest = round_manifest(run, round_id)
    if round_id or expand:
        if round_id and manifest.exists():
            staged_jobs(run, round_id, work)
        _check_budget(run, work, round_id, budget or Budget())
        staged = work
    else:
        initial = preflight(run, work)
        if manifest.exists():
            staged = staged_jobs(run, 0, work)
        else:
            staged = initial
            save(run.out / "qm/preflight.json", coverage(run, work))
        if staged != initial and all(
            inspect_job(run, job, [])["status"] == "accepted" for job in initial
        ):
            raise ValueError("Pilot already expanded. Use --expand")
        work = initial
    queues: dict[str, list[list[str]]] = defaultdict(list)
    for job in work:
        command = stage_job(run, job)
        if command is not None:
            group = "oversize" if job["oversize"] else f"size_{size_bin(job)}"
            queues[group].append(command)
    save_rows(manifest, staged)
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
