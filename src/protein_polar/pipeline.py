"""Run the complete structure-to-reference pipeline with stage receipts."""

import math
import sys

from .execution import Executor, execute_labels
from .fragment import fragment
from .prepare import prepare
from .sample import sample
from .select import select
from .solvate import solvate
from .source import ingest
from .storage import Row, Run, encode, exclusive, rows, save


def stage(run: Run, name: str) -> None:
    """Keep the latest stage visible on disk and off the CLI JSON stream."""
    info = {"stage": name, "run_dir": str(run.out)}
    save(run.out / "progress.json", info)
    print(encode(info), file=sys.stderr, flush=True)


def extract(run: Run) -> None:
    """Allow safe, independent restarts of expensive extraction and selection."""
    stage(run, "fragment")
    if not run.complete("fragment"):
        fragment(run)
        folder = run.out / "fragments"
        index = folder / "index.jsonl"
        run.seal(
            "fragment",
            [
                index,
                folder / "rejected.jsonl",
                *(folder / (item["family_id"] + ".json") for item in rows(index)),
            ],
        )
    stage(run, "select")
    if not run.complete("selection"):
        select(run)
        run.seal(
            "selection",
            [
                run.out / "selection" / name
                for name in (
                    "scaling.json",
                    "availability.json",
                    "round_00.jsonl",
                    "train_pool.jsonl",
                    "audit.jsonl",
                )
            ],
        )


def pipeline(
    run: Run, executor: Executor, *, expand: bool, budget: float | None
) -> Row:
    """Accept raw or previously mapped systems, keeping blind labels separate."""
    if expand and (budget is None or not math.isfinite(budget) or budget <= 0):
        raise ValueError("Expansion requires a positive --budget-core-hours")
    executor.check(run)
    if run.cfg.source:
        run.cfg.sampling.schedule()
    with exclusive(run.out / "workflow/pipeline.lock"):
        if run.cfg.source:
            stage(run, "source")
            ingest(run)
            stage(run, "prepare")
            solvate(run)
        else:
            stage(run, "import")
            run.initialize()
            if not run.complete("prepared"):
                prepare(run)
                run.seal("prepared", [run.out / "system/state.json"])
        stage(run, "sample")
        sample(run, submit=executor.submit and bool(run.cfg.source), poll=executor.poll)
        extract(run)
        stage(run, "label")
        result = execute_labels(run, executor, expand=expand, budget=budget)
        stage(run, "complete")
        return {
            "run_dir": str(run.out),
            "expanded": expand,
            "blind_evaluated": False,
            "manifest": str(run.out / "data/manifest.jsonl"),
            **result,
        }
