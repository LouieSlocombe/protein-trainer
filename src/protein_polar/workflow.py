"""Write reviewable local and Slurm arrays. Only submit on explicit request."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from .storage import Row, Run, digest, read, save, write


def batch_path(run: Run, name: str, commands: list[list[str]]) -> Path:
    """Locate the immutable batch by its ordered command list."""
    return run.out / "workflow" / (name + "-" + digest(commands)[:12])


def batch(run: Run, name: str, commands: list[list[str]], submit: bool) -> Row:
    """Generate immutable command lists with one local or Slurm array worker."""
    if not commands:
        return {"tasks": 0}
    folder = batch_path(run, name, commands)
    folder.mkdir(parents=True, exist_ok=True)
    local = folder / "local.sh"
    slurm = folder / "array.sh"
    lines = [shlex.join(cmd) + "\n" for cmd in commands]
    header = "#!/usr/bin/env bash\nset -euo pipefail\n"
    write(local, [header, *lines])
    cases = [f"  {i}) {line.rstrip()} ;;\n" for i, line in enumerate(lines)]
    write(
        slurm,
        [header, 'case "$SLURM_ARRAY_TASK_ID" in\n', *cases, "  *) exit 2 ;;\nesac\n"],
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
        save(pending, result)
        cmd = ["sbatch", "--parsable", f"--array=0-{len(lines) - 1}", str(slurm)]
        answer = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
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
    if result.returncode:
        raise ValueError(f"{command[0]} failed: {result.stderr.strip()}")
    return str(result.stdout).strip()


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
    lines = scheduler(["sacct", "-n", "-P", "-X", "-j", number, "--format=JobID,State"])
    states = {}
    for line in lines.splitlines():
        task, status, *_ = line.split("|")
        if task.startswith(number + "_"):
            states[task] = status.split()[0].rstrip("+")
    expected = {f"{number}_{i}" for i in range(job["tasks"])}
    terminal = {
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
    if states.keys() != expected or not set(states.values()) <= terminal:
        raise ValueError(f"Unconfirmed Slurm accounting for {number}. Resume later")
    result = {**job, "states": states}
    save(done, result)
    return result


def run_orca(job_dir: Path, attempt: int) -> None:
    """Launch a single ORCA process in private scratch and archive each attempt."""
    exe = Path(os.environ["ORCA_EXE"])
    if not exe.is_absolute() or not exe.is_file():
        raise ValueError("Set ORCA_EXE to an absolute executable path")
    cores = int(os.getenv("SLURM_CPUS_PER_TASK", os.getenv("ORCA_NPROCS", "1")))
    memory = int(os.getenv("ORCA_MAXCORE_MB", "2000"))
    if min(cores, memory) < 1 or memory > int(
        os.getenv("SLURM_MEM_PER_CPU", str(memory))
    ):
        raise ValueError("Invalid ORCA resources for allocation")
    directory = job_dir / f"attempt_{attempt:02d}"
    directory.mkdir()
    resources = f"%maxcore {memory}\n"
    if cores > 1:
        resources += f"%pal nprocs {cores} end\n"
    with TemporaryDirectory(dir=os.getenv("SLURM_TMPDIR")) as tmp:
        work = Path(tmp)
        shutil.copyfile(job_dir / "geometry.xyz", work / "geometry.xyz")
        write(work / "orca.inp", [resources, (job_dir / "orca.inp").read_text()])
        start = monotonic()
        code = -1
        try:
            with (directory / "orca.out").open("w") as out:
                code = subprocess.run(  # noqa: S603
                    [str(exe), "orca.inp"],
                    cwd=work,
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
        if code:
            raise ValueError(f"ORCA exited with {code}. See {directory}")


if __name__ == "__main__":
    import sys

    run_orca(Path(sys.argv[1]), int(sys.argv[2]))
