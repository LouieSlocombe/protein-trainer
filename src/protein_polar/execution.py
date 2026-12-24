"""Reconcile ORCA workers, enforce pilot gates and collect verified results."""

import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from socket import gethostname

from .archive import finished, seal
from .collect import collect, inspect_job
from .jobs import jobs, preflight, round_manifest
from .label import Budget, attempt_number, label, stage_job
from .storage import Row, Run, encode, exclusive, read, rows, save, save_rows
from .workflow import (
    accounting,
    batch,
    orca_ranks,
    resources,
    run_orca,
    scheduler,
    wait_for_array,
)

SLURM_COMMANDS = ("sbatch", "squeue", "sacct")


@dataclass(frozen=True)
class Executor:
    """Runtime options outside the scientific configuration."""

    submit: bool = False
    workers: int = 1
    poll: float = 30.0

    def check(self, run: Run) -> None:
        """Fail early on fixture execution and unavailable executors."""
        if run.cfg.fixture:
            raise ValueError("Fixture jobs cannot be executed")
        if not 0 < self.poll < 86400:
            raise ValueError("Invalid polling interval")
        if self.submit:
            if self.workers != 1:
                raise ValueError("--workers applies only to local execution")
            for tool in SLURM_COMMANDS:
                if not shutil.which(tool):
                    raise ValueError(f"Slurm command unavailable: {tool}")
        # Each array task repeats allocation and scratch checks on its own node.
        resources(self.workers)


def allocate(attempt: Path, task: str, usage: Row | None) -> None:
    """Charge the scheduler's allocation, which includes time the worker missed."""
    path = attempt / "allocation.json"
    if usage is not None and not path.exists():
        save(path, {"slurm_task": task, **usage})


def interrupted(directory: Path, index: int, reason: str) -> None:
    """Archive lost attempts only when no worker or direct child owns the lock."""
    with exclusive(directory / "worker.lock"):
        attempt = directory / f"attempt_{index:02d}"
        attempt.mkdir(exist_ok=True)
        path = attempt / "status.json"
        if not finished(attempt):
            save(
                path,
                {
                    "job_id": directory.name,
                    "exit_code": -1,
                    "elapsed_s": 0.0,
                    "cores": 0,
                    "timing_unknown": True,
                    "reason": reason,
                    "retryable": reason
                    not in {"OUT_OF_MEMORY", "CANCELLED", "TIMEOUT"},
                },
            )
            seal(attempt)


def reconcile(run: Run, poll: float) -> None:
    """Revisit every prior ORCA array even if only part of a wave was submitted."""
    for folder in sorted((run.out / "workflow").glob("orca_*")):
        if not (folder / "submission.json").exists():
            if (folder / "submitting.json").exists():
                raise ValueError(
                    f"Unconfirmed Slurm submission in {folder}. Inspect the queue"
                )
            continue
        result = wait_for_array(folder, poll)
        number = result["slurm_id"].split(";")[0]
        for i, command in enumerate(read(folder / "commands.json")["commands"]):
            directory = Path(command[-2])
            if (
                directory.parent != run.out / "qm"
                or not (directory / "orca.inp").is_file()
            ):
                raise ValueError("Unexpected Slurm job directory")
            task = f"{number}_{i}"
            state = result["states"][task]
            index = int(command[-1])
            attempt = directory / f"attempt_{index:02d}"
            if not finished(attempt):
                reason = "Missing Slurm output" if state == "COMPLETED" else state
                interrupted(directory, index, reason)
            allocate(attempt, task, result.get("usage", {}).get(task))


def confirm_ended(attempt: Path) -> None:
    """Look beyond the file lock when the worker ran on another machine.

    Kernel locks settle the question on a single host. They may not cross a shared
    filesystem, so an attempt from elsewhere needs evidence from the scheduler.
    """
    record = attempt / "started.json"
    if not record.is_file():
        return
    worker = read(record)
    if worker["host"] == gethostname():
        return
    task = worker["slurm_task"]
    if task and shutil.which("squeue"):
        if scheduler(["squeue", "-h", "-j", task, "-o", "%T"]):
            raise ValueError(
                f"Slurm task {task} is still active for {attempt}. "
                "Wait for it to finish or cancel it before resuming"
            )
        # Only an array task maps to a single attempt. Other allocations can hold
        # several, so their totals cannot be assigned here.
        if "_" in task and shutil.which("sacct"):
            allocate(attempt, task, accounting(task)[1].get(task))
        return
    origin = f"Slurm task {task}" if task else f"process {worker['pid']}"
    raise ValueError(
        f"Cannot tell whether {origin} on {worker['host']} still owns {attempt}. "
        f"Confirm that it has ended, delete {record} and resume"
    )


def recover(run: Run, work: list[Row]) -> None:
    """Account for local launchers lost between starting and archiving."""
    for job in work:
        directory = run.out / "qm" / job["job_id"]
        for path in sorted(directory.glob("attempt_*")):
            if not finished(path):
                with exclusive(directory / "worker.lock"):
                    confirm_ended(path)
                interrupted(
                    directory, int(path.name.split("_")[1]), "Interrupted ORCA worker"
                )


def stage_queue(
    run: Run, folder: Path, name: str, work: list[Row], *, context: str
) -> Row:
    """Prepare launchers for calculations kept apart from the pilot archive.

    Pending work is never executed or submitted here.
    """
    queue = replace(run, out=folder.resolve())
    manifest = queue.out / "qm/jobs.jsonl"
    if manifest.exists() and list(rows(manifest)) != work:
        raise ValueError(
            f"{context.capitalize()} jobs differ from the existing manifest"
        )
    recover(queue, work)
    commands = [
        command
        for job in work
        if (command := stage_job(queue, job, context=context)) is not None
    ]
    save_rows(manifest, work)
    launch: Row = {"tasks": 0}
    if not run.cfg.fixture:
        launch = batch(queue, name, commands, submit=False, mpi_ranks=orca_ranks())
    return {"pending": len(commands), "batch": launch}


def progress(run: Run, states: dict[str, str], cost: Row | None = None) -> None:
    """Save a resumable summary without exposing any blind labels."""
    counts = dict(Counter(states.values()))
    save(run.out / "qm/progress.json", {"counts": counts, "jobs": states, "cost": cost})
    print(encode({"orca": counts, "cost": cost}), file=sys.stderr, flush=True)


def status(run: Run, job: Row) -> str:
    """Separate transient failures from quarantined or accepted output."""
    result = inspect_job(run, job, [])
    if result["status"] == "accepted":
        return "completed"
    if result["status"] == "pending":
        return "pending"
    return "failed" if attempt_number(run, job) is not None else "quarantined"


def local(
    run: Run, tasks: list[tuple[Row, int]], workers: int, states: dict[str, str]
) -> None:
    """Limit simultaneous processes and publish progress as each task finishes."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {
            pool.submit(run_orca, run.out / "qm" / j["job_id"], n): j for j, n in tasks
        }
        for task, job in pending.items():
            if task.running():
                states[job["job_id"]] = "running"
        progress(run, states)
        for future in as_completed(pending):
            item = pending[future]
            try:
                future.result()
            except ValueError:
                if not list(
                    (run.out / "qm" / item["job_id"]).glob("attempt_*/status.json")
                ):
                    raise
            states[item["job_id"]] = status(run, item)
            for task, job in pending.items():
                if task.running():
                    states[job["job_id"]] = "running"
            progress(run, states)


def wave(
    run: Run, executor: Executor, *, expand: bool, budget: Budget, round_id: int
) -> Row:
    """Retry eligible attempts only, keeping failed archives in the cost estimate."""
    for _ in range(run.cfg.reference.max_retries + 2):
        label(run, expand=expand, budget=budget, round_id=round_id)
        work = jobs(run, round_id)
        if not round_id and not expand:
            work = preflight(run, work)
        states = {j["job_id"]: status(run, j) for j in work}
        tasks = [(j, n) for j in work if (n := attempt_number(run, j)) is not None]
        progress(run, states)
        if tasks:
            if executor.submit:
                label(run, expand=expand, budget=budget, round_id=round_id, submit=True)
                reconcile(run, executor.poll)
            else:
                local(run, tasks, executor.workers, states)
        result = collect(run)
        states = {j["job_id"]: status(run, j) for j in work}
        progress(run, states, result["cost"])
        if set(states.values()) == {"completed"}:
            return result
        if "failed" not in states.values():
            break
    raise ValueError(
        f"Incomplete reference jobs. Inspect {run.out / 'qm/quarantine.jsonl'}"
    )


def execute_labels(
    run: Run,
    executor: Executor,
    *,
    expand: bool = False,
    budget: Budget | None = None,
    round_id: int = 0,
) -> Row:
    """Finish or repair the preflight before an explicitly budgeted expansion."""
    budget = budget or Budget()
    executor.check(run)
    with exclusive(run.out / "workflow/orca.lock"):
        reconcile(run, executor.poll)
        work = jobs(run, round_id)
        recover(run, work)
        manifest = round_manifest(run, 0)
        settled = False
        if manifest.exists():
            complete = collect(run)["cost"]["preflight_complete"]
            expanded = len(list(rows(manifest))) > len(preflight(run, work))
            settled = complete and expanded
        if not round_id and not settled:
            result = wave(run, executor, expand=False, budget=budget, round_id=0)
            if not expand:
                return result
        return wave(run, executor, expand=expand, budget=budget, round_id=round_id)
