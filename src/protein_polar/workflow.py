"""Write reviewable local and Slurm arrays. Only submit on explicit request."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path
from socket import gethostname
from tempfile import TemporaryDirectory, gettempdir
from time import monotonic, sleep

from .archive import seal
from .storage import Row, Run, digest, exclusive, read, save, write

# Accounting records can trail the queue by a few polls after an array finishes.
ACCOUNTING_POLLS = 3
TERMINAL = {
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "TIMEOUT",
    "BOOT_FAIL",
    "DEADLINE",
}


def batch_path(run: Run, name: str, commands: list[list[str]]) -> Path:
    """Locate the immutable batch by its ordered command list."""
    return run.out / "workflow" / (name + "-" + digest(commands)[:12])


def batch(
    run: Run,
    name: str,
    commands: list[list[str]],
    submit: bool,
    *,
    mpi_ranks: int | None = None,
) -> Row:
    """Generate immutable command lists with one local or Slurm array worker."""
    if not commands:
        return {"tasks": 0}
    folder = batch_path(run, name, commands)
    folder.mkdir(parents=True, exist_ok=True)
    local = folder / "local.sh"
    slurm = folder / "array.sh"
    lines = [shlex.join(cmd) + "\n" for cmd in commands]
    header = "#!/usr/bin/env bash\n"
    options = "set -euo pipefail\n"
    allocation = ""
    if mpi_ranks is not None:
        if mpi_ranks < 1:
            raise ValueError("Expected a positive number of MPI ranks")
        allocation = f"#SBATCH --nodes=1 --ntasks={mpi_ranks} --cpus-per-task=1\n"
    write(local, [header, options, *lines])
    cases = [f"  {i}) {line.rstrip()} ;;\n" for i, line in enumerate(lines)]
    write(
        slurm,
        [
            header,
            allocation,
            options,
            'case "$SLURM_ARRAY_TASK_ID" in\n',
            *cases,
            "  *) exit 2 ;;\nesac\n",
        ],
    )
    result: Row = {"tasks": len(lines), "local": str(local), "slurm": str(slurm)}
    if submit:
        if run.cfg.fixture:
            raise ValueError("Fixture jobs cannot be submitted")
        receipt = folder / "submission.json"
        if receipt.exists():
            raise ValueError(f"Batch already submitted. See {receipt}")
        pending = folder / "submitting.json"
        if pending.exists():
            raise ValueError(f"Unconfirmed submission. Check the queue and {pending}")
        save(folder / "commands.json", {"commands": commands})
        save(pending, result)
        cmd = ["sbatch", "--parsable", f"--array=0-{len(lines) - 1}", str(slurm)]
        try:
            answer = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
        except OSError:
            pending.unlink()
            raise
        if answer.returncode:
            pending.unlink()
            raise ValueError(f"sbatch failed: {answer.stderr.strip()}")
        result["slurm_id"] = answer.stdout.strip()
        save(receipt, result)
        pending.unlink()
    return result


def scheduler(command: list[str]) -> str:
    """Require positive scheduler feedback before changing an existing allocation."""
    result = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
    if (
        result.returncode
        and command[0] == "squeue"
        and "Invalid job id" in result.stderr
    ):
        return ""
    if result.returncode:
        raise ValueError(f"{command[0]} failed: {result.stderr.strip()}")
    return str(result.stdout).strip()


def accounting(job_id: str) -> tuple[dict[str, str], dict[str, Row]]:
    """Read task states, plus the allocation billed to each task where recorded."""
    fields = "--format=JobID,State,AllocCPUS,ElapsedRaw"
    states: dict[str, str] = {}
    usage: dict[str, Row] = {}
    lines = scheduler(["sacct", "-n", "-P", "-X", "-j", job_id, fields]).splitlines()
    for line in lines:
        task, status, *billed = line.split("|")
        # A cancelled task also names the user, as in "CANCELLED by 1000".
        states[task] = status.split()[0].rstrip("+")
        if len(billed) == 2 and all(value.isdigit() for value in billed):
            usage[task] = {"cores": int(billed[0]), "elapsed_s": int(billed[1])}
    return states, usage


def wait_for_array(folder: Path, poll: float) -> Row:
    """Reconcile a saved job ID, including array elements after controller restart."""
    done = folder / "finished.json"
    if done.exists():
        return read(done)
    job = read(folder / "submission.json")
    number = job["slurm_id"].split(";")[0]
    if not number.isdigit() or not 0 < poll < 86400:
        raise ValueError("Invalid Slurm ID or polling interval")
    while scheduler(["squeue", "-h", "-j", number, "-o", "%T"]):
        sleep(poll)
    expected = {f"{number}_{i}" for i in range(job["tasks"])}
    for remaining in reversed(range(ACCOUNTING_POLLS)):
        states, usage = accounting(number)
        if states.keys() == expected and set(states.values()) <= TERMINAL:
            result = {**job, "states": states, "usage": usage}
            save(done, result)
            return result
        if remaining:
            sleep(poll)
    raise ValueError(f"Unconfirmed Slurm accounting for {number}. Resume later")


def orca_ranks() -> int | None:
    """Return explicit MPI ranks, deferring allocation defaults to the worker."""
    ranks = os.getenv("ORCA_NPROCS")
    return int(ranks) if ranks is not None else None


def orca_executable() -> Path | None:
    """Resolve the configured executable without launching it or touching scratch."""
    exe = Path(os.getenv("ORCA_EXE", ""))
    if exe.is_absolute() and exe.is_file() and os.access(exe, os.X_OK):
        return exe
    return None


def resources(workers: int = 1) -> tuple[Path, int, int, Path]:
    """Check the local allocation and writable scratch before starting any jobs."""
    exe = orca_executable()
    if exe is None:
        raise ValueError("Set ORCA_EXE to an absolute executable path")
    cores = orca_ranks()
    if cores is None:
        cores = int(os.getenv("SLURM_CPUS_PER_TASK", "1"))
    memory = int(os.getenv("ORCA_MAXCORE_MB", "2000"))
    # ORCA can launch MPI ranks across the tasks of one Slurm allocation.
    # Never count ranks on other nodes towards this node's CPU or RAM budget.
    nodes = os.getenv("SLURM_JOB_NUM_NODES")
    default_cpus = 1 if nodes else os.cpu_count() or 1
    available = int(os.getenv("SLURM_CPUS_PER_TASK", str(default_cpus)))
    if nodes == "1":
        available *= int(os.getenv("SLURM_NTASKS", "1"))
    memory_limit = int(os.getenv("SLURM_MEM_PER_CPU", str(memory)))
    node_limit = int(os.getenv("SLURM_MEM_PER_NODE", str(memory * cores * workers)))
    if (
        min(cores, workers, memory) < 1
        or cores * workers > available
        or memory > memory_limit
        or memory * cores * workers > node_limit
    ):
        raise ValueError("Invalid ORCA resources for allocation")
    scratch = Path(os.getenv("SLURM_TMPDIR", gettempdir()))
    required = int(os.getenv("ORCA_MIN_SCRATCH_MB", "100"))
    if (
        not scratch.is_dir()
        or not os.access(scratch, os.W_OK)
        or required < 1
        or shutil.disk_usage(scratch).free < workers * required * 1024**2
    ):
        raise ValueError("Insufficient writable ORCA scratch space")
    return exe, cores, memory, scratch


def worker_identity() -> Row:
    """Say where an attempt runs so that a later controller can look for it."""
    job = os.getenv("SLURM_ARRAY_JOB_ID")
    task = f"{job}_{os.getenv('SLURM_ARRAY_TASK_ID')}" if job else None
    return {
        "host": gethostname(),
        "pid": os.getpid(),
        "slurm_task": task or os.getenv("SLURM_JOB_ID"),
    }


def run_orca(job_dir: Path, attempt: int) -> None:
    """Hold the worker lock in both the launcher and its direct child."""
    with exclusive(job_dir / "worker.lock") as lock:
        launch(job_dir, attempt, lock)


def launch(job_dir: Path, attempt: int, lock: int) -> None:
    """Launch a single ORCA process in private scratch and archive each attempt."""
    exe, cores, memory, scratch = resources()
    directory = job_dir / f"attempt_{attempt:02d}"
    directory.mkdir()
    save(directory / "started.json", worker_identity())
    header = f"%maxcore {memory}\n"
    if cores > 1:
        header += f"%pal nprocs {cores} end\n"
    with TemporaryDirectory(dir=scratch) as tmp:
        work = Path(tmp)
        shutil.copyfile(job_dir / "geometry.xyz", work / "geometry.xyz")
        write(work / "orca.inp", [header, (job_dir / "orca.inp").read_text()])
        start = monotonic()
        code = -1
        try:
            with (directory / "orca.out").open("w") as out:
                code = subprocess.run(  # noqa: S603
                    [str(exe), "orca.inp"],
                    cwd=work,
                    pass_fds=(lock,),
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode
        finally:
            for name in ("geometry.xyz", "orca.inp", "orca.engrad"):
                if (work / name).exists():
                    shutil.copyfile(work / name, directory / name)
            save(
                directory / "status.json",
                {
                    "job_id": job_dir.name,
                    "exit_code": code,
                    "elapsed_s": monotonic() - start,
                    "cores": cores,
                },
            )
            seal(directory)
        if code:
            raise ValueError(f"ORCA exited with {code}. See {directory}")


if __name__ == "__main__":
    import sys

    run_orca(Path(sys.argv[1]), int(sys.argv[2]))
