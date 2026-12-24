"""Run the complete structure-to-reference pipeline with stage receipts."""

import math
import sys

from .execution import Executor, execute_labels
from .fragment import fragment
from .jobs import jobs
from .label import Budget
from .prepare import prepare, prepared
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


def initialize(run: Run, command: str) -> None:
    """Check the run identity and the existing receipts used by this command."""
    if run.cfg.source or command == "repair":
        ingest(run)
    else:
        run.initialize()

    # Legacy standalone runs can lack receipts. Only producers seal new files.
    # The full pipeline verifies each stage as it reaches it.
    selection = command in {
        "label",
        "check-forces",
        "replace",
        "collect",
        "explore",
        "evaluate",
    }
    fragments = selection or command == "select"
    if (
        fragments
        or command in {"fragment", "scan", "export", "dynamics", "observe"}
        or (command == "sample" and not run.cfg.source)
    ):
        run.complete("solvation" if run.cfg.source else "prepared")
    if fragments:
        run.complete("fragment")
    if selection:
        run.complete("selection")
        for receipt in sorted((run.out / "checks").glob("round_*.json")):
            run.complete(receipt.stem)


def prepare_system(run: Run) -> Row:
    """Prepare the selected input route or reuse the verified state."""
    if run.cfg.source:
        return solvate(run)
    if run.complete("prepared"):
        state = prepared(run)
        return {"map_hash": state["map_hash"], "atoms": len(state["elements"])}
    result = prepare(run)
    run.seal("prepared", [run.out / "system/state.json"])
    return result


def extract_fragments(run: Run) -> Row:
    """Seal the candidate index, rejections and every indexed family together."""
    folder = run.out / "fragments"
    index = folder / "index.jsonl"
    rejected = folder / "rejected.jsonl"
    if run.complete("fragment"):
        return {
            "families": sum(1 for _ in rows(index)),
            "rejected": sum(1 for _ in rows(rejected)),
        }
    result = fragment(run)
    run.seal(
        "fragment",
        [
            index,
            rejected,
            folder / "decorrelation.json",
            *(folder / (item["family_id"] + ".json") for item in rows(index)),
        ],
    )
    return result


def select_families(run: Run) -> Row:
    """Keep selection decisions, training pool and audit data under one receipt."""
    if run.complete("selection"):
        # Check an unstaged pilot before its families are used.
        jobs(run)
        labels = run.cfg.labels
        families = labels // run.cfg.fragments.structures_per_family
        return {"families": families, "labels": labels}
    result = select(run)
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
    return result


def pipeline(run: Run, executor: Executor, *, expand: bool, budget: Budget) -> Row:
    """Accept raw or previously mapped systems, keeping blind labels separate."""
    ceiling = budget.core_hours
    if expand and (ceiling is None or not math.isfinite(ceiling) or ceiling <= 0):
        raise ValueError("Expansion requires a positive --budget-core-hours")
    executor.check(run)
    if run.cfg.source:
        run.cfg.sampling.schedule()
    with exclusive(run.out / "workflow/pipeline.lock"):
        stage(run, "source" if run.cfg.source else "import")
        initialize(run, "run")
        if run.cfg.source:
            stage(run, "prepare")
        prepare_system(run)
        stage(run, "sample")
        sample(run, submit=executor.submit and bool(run.cfg.source), poll=executor.poll)
        stage(run, "fragment")
        extract_fragments(run)
        stage(run, "select")
        select_families(run)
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
