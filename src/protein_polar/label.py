"""Prepare the ORCA preflight, cost-gated expansion and bounded retries."""

import math
from collections import defaultdict
from pathlib import Path

from .fragment import samples
from .orca import PROTOCOL, parse, render, xyz
from .storage import Row, Run, digest, read, rows, save_rows, write
from .workflow import batch, orca_ranks


def protocol_id(run: Run) -> str:
    """Identify the reference method independently of the job queue."""
    major = run.cfg.reference.orca_major
    return digest(
        [
            major,
            PROTOCOL,
            run.cfg.reference.model_dump(
                exclude={"orca_major", "max_retries", "max_accepted_pilot_labels"}
            ),
        ]
    )


def jobs(run: Run, round_id: int = 0) -> list[Row]:
    """Bind selection, geometry and protocol to immutable calculation IDs."""
    major = run.cfg.reference.orca_major
    protocol = protocol_id(run)
    selected = list(rows(run.out / f"selection/round_{round_id:02d}.jsonl"))
    expected = run.cfg.exploration.labels_per_round if round_id else run.cfg.labels
    if 4 * len(selected) != expected or len({r["family_id"] for r in selected}) != len(
        selected
    ):
        raise ValueError("Selection and label budget differ")
    work = []
    for item in selected:
        if run.cfg.sampling.split(item["replica"]) != item["split"] or (
            round_id and item["split"] != "train"
        ):
            raise ValueError("Invalid acquisition or split")
        for sample in samples(run, item):
            job_id = digest([protocol, sample["geometry_hash"]])
            sample_id = "s_" + digest([item["family_id"], job_id])
            work.append(
                {
                    **item,
                    **sample,
                    "round": round_id,
                    "protocol_id": protocol,
                    # Existing ORCA 6 manifests must still match on resume.
                    **({"orca_major": major} if major != 6 else {}),
                    "job_id": job_id,
                    "sample_id": sample_id,
                    "fixture": run.cfg.fixture,
                }
            )
    if len({j["job_id"] for j in work}) != expected:
        raise ValueError("Duplicate geometry in selected labels")
    return work


def preflight(work: list[Row]) -> list[Row]:
    """Take one complete training family per replica first, up to three."""
    train = [j for j in work if j["split"] == "train"]
    first: dict[int, str] = {}
    for job in train:
        first.setdefault(job["replica"], job["family_id"])
    order = list(dict.fromkeys([*first.values(), *(j["family_id"] for j in train)]))
    return [j for j in train if j["family_id"] in order[:3]]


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
        if not (attempt / "status.json").exists():
            return None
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


def label(
    run: Run,
    *,
    expand: bool = False,
    budget: float | None = None,
    submit: bool = False,
    round_id: int = 0,
) -> Row:
    """Stage inputs for preflight or an explicitly budgeted expansion."""
    if not 0 <= round_id <= run.cfg.exploration.max_rounds_before_review:
        raise ValueError("Round outside configured review window")
    work = jobs(run, round_id)
    root = run.out / "qm"
    manifest = root / f"round_{round_id:02d}.jsonl"
    if round_id or expand:
        costs = read(root / "cost.json")
        estimate = (
            costs["forecast_core_hours"]
            if not round_id
            else costs["mean_core_hours"] * len(work)
        )
        if (
            not costs["preflight_complete"]
            or budget is None
            or not math.isfinite(budget)
            or budget <= 0
            or estimate > budget
        ):
            raise ValueError(
                "Complete the preflight and supply a sufficient --budget-core-hours"
            )
    else:
        work = preflight(work)
        if manifest.exists() and len(list(rows(manifest))) > len(work):
            raise ValueError("Pilot already expanded. Use --expand")
    queues: dict[str, list[list[str]]] = defaultdict(list)
    for job in work:
        command = stage_job(run, job)
        if command is not None:
            group = (
                "oversize" if job["oversize"] else f"size_{len(job['species']) // 50}"
            )
            queues[group].append(command)
    save_rows(manifest, work)
    if run.cfg.fixture and not submit:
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
