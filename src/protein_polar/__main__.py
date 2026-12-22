"""Stage-oriented interface to a reproducible run directory."""

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

from . import __version__
from .benchmark import benchmark
from .collect import collect
from .demo import demo
from .explore import explore
from .export import export
from .fit import fit
from .fragment import fragment
from .label import label
from .prepare import prepare
from .sample import sample
from .select import select
from .storage import Row, Run

STAGES = {
    "prepare": ("inputs", "system/state.json"),
    "sample": ("prepare", "trajectories/"),
    "fragment": ("sample", "fragments/index.jsonl"),
    "select": ("fragment", "selection/round_00.jsonl"),
    "label": ("select", "qm/"),
    "collect": ("label", "data/manifest.jsonl"),
    "benchmark": ("collect", "runs/"),
    "fit": ("benchmark", "runs/"),
    "export": ("fit", "models/"),
    "explore": ("export", "rounds/"),
    "validate": ("benchmark", "reports/decision.md"),
    "demo": ("bundled fixtures", "reports/decision.md"),
}


def parser() -> argparse.ArgumentParser:
    """Build the common stage interface."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=STAGES)
    cli.add_argument("--config", type=Path)
    cli.add_argument("--run-dir", type=Path)
    cli.add_argument("--seed", type=int, default=101)
    cli.add_argument("--dry-run", action="store_true", help="Show a read-only plan")
    cli.add_argument("--version", action="version", version=__version__)
    cli.add_argument("--expand", action="store_true", help="Expand past the preflight")
    cli.add_argument("--budget-core-hours", type=float)
    cli.add_argument("--round", type=int, default=0)
    cli.add_argument(
        "--submit", action="store_true", help="Explicitly submit this batch to Slurm"
    )
    cli.add_argument(
        "--model", default="F0", help="Model identifier for development metrics"
    )
    cli.add_argument("--predictions", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--head")
    cli.add_argument(
        "--policy", choices=["target", "mixed", "multihead"], default="target"
    )
    cli.add_argument("--replay", type=Path)
    cli.add_argument("--committee", action="store_true")
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--confirm-e0s", action="store_true")
    cli.add_argument("--members", nargs="+", default=[])
    cli.add_argument("--acquire", action="store_true")
    cli.add_argument("--include-pair-repulsion", action="store_true")
    return cli


def plan(run: Run, stage: str) -> Row:
    """Describe work without creating artifacts or loading trajectory data."""
    dependency, output = STAGES[stage]
    return {
        "stage": stage,
        "depends_on": dependency,
        "seed": run.seed,
        "inputs": {name: str(path) for name, path in run.inputs.items()},
        "missing": [key for key, path in run.inputs.items() if not path.is_file()],
        "preflight_jobs": min(
            12,
            len(run.cfg.sampling.split_by_replica["train"])
            * run.cfg.fragments.pilot_families_per_replica
            * 4,
        ),
        "pilot_jobs": run.cfg.labels,
        "labels_by_split": {
            k: len(v) * run.cfg.fragments.pilot_families_per_replica * 4
            for k, v in run.cfg.sampling.split_by_replica.items()
        },
        "output": str(run.out / output),
    }


def execute(run: Run, args: argparse.Namespace) -> Row:
    """Dispatch a stage after validating immutable run inputs."""
    if args.dry_run:
        return plan(run, args.stage)
    if args.submit and args.stage not in {
        "label",
        "fit",
        "benchmark",
        "export",
        "explore",
    }:
        raise ValueError("--submit is only valid for job stages")
    run.initialize()
    local = {
        "prepare": prepare,
        "sample": sample,
        "fragment": fragment,
        "select": select,
        "collect": collect,
        "demo": demo,
    }
    if args.stage in local:
        return local[args.stage](run)
    if args.stage == "label":
        return label(
            run,
            expand=args.expand,
            budget=args.budget_core_hours,
            submit=args.submit,
            round_id=args.round,
        )
    if any(
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
        for name in [args.model, *args.members]
    ):
        raise ValueError("Invalid model identifier")
    if args.stage == "benchmark":
        return benchmark(
            run, args.model, args.predictions, args.checkpoint, args.submit, args.head
        )
    if args.stage == "fit":
        return fit(
            run,
            args.policy,
            args.replay,
            committee=args.committee,
            smoke=args.smoke,
            submit=args.submit,
            confirmed=args.confirm_e0s,
        )
    if args.stage == "export":
        return export(
            run,
            args.model,
            args.checkpoint,
            args.head,
            args.include_pair_repulsion,
            args.submit,
        )
    if args.stage == "explore":
        return explore(
            run, args.round, args.members, acquiring=args.acquire, submit=args.submit
        )
    raise ValueError(f"Stage {args.stage} has no runner yet")


def main(argv: Sequence[str] | None = None) -> int:
    """Parse options, print a machine-readable summary and return a process code."""
    args = parser().parse_args(argv)
    demo = args.stage == "demo"
    config = args.config or Path("config/demo.yaml" if demo else "config/protein.yaml")
    out = args.run_dir or Path("work/demo" if demo else "work/pilot")
    try:
        run = Run.open(config, out, args.seed)
        print(json.dumps(execute(run, args), indent=2, allow_nan=False))
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"protein-polar: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
