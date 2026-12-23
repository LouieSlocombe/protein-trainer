"""Stage-oriented interface to a reproducible run directory."""

import argparse
import json
import os
import re
import shutil
import sys
from collections.abc import Callable, Sequence
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path

import yaml
from openmm import OpenMMException

from . import __version__
from .benchmark import benchmark
from .collect import collect
from .config import Source
from .demo import demo
from .execution import Executor, execute_labels
from .explore import explore
from .export import export
from .fit import fit
from .fragment import fragment
from .label import label
from .pipeline import pipeline
from .prepare import prepare
from .repair import repair
from .sample import sample
from .scan import KINDS, ScanOptions, scan, scan_plan
from .scan_qm import collect_scan
from .select import select
from .solvate import solvate
from .source import ingest, location
from .storage import Row, Run
from .validate import validate

STAGES = {
    "run": ("structure or prepared inputs", "data/manifest.jsonl"),
    "source": ("structure", "source/selected.cif"),
    "repair": ("source", "system/protein.cif"),
    "prepare": ("inputs", "system/state.json"),
    "sample": ("prepare", "trajectories/"),
    "fragment": ("sample", "fragments/index.jsonl"),
    "select": ("fragment", "selection/round_00.jsonl"),
    "scan": ("fragment", "scans/"),
    "collect-scan": ("scan", "scans/"),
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
    origin = cli.add_mutually_exclusive_group()
    origin.add_argument("--pdb", type=str, help="Local PDB or mmCIF file")
    origin.add_argument("--pdb-id", help="RCSB accession")
    cli.add_argument("--assembly")
    cli.add_argument("--structure-model", type=int)
    cli.add_argument("--chain", action="append", default=[])
    cli.add_argument("--run-dir", type=Path)
    cli.add_argument("--seed", type=int, default=101)
    cli.add_argument("--dry-run", action="store_true", help="Show a read-only plan")
    cli.add_argument("--version", action="version", version=__version__)
    cli.add_argument("--expand", action="store_true", help="Expand past the preflight")
    cli.add_argument("--budget-core-hours", type=float)
    cli.add_argument("--poll-seconds", type=float, default=30.0)
    cli.add_argument("--round", type=int, default=0)
    cli.add_argument("--scan-name", default="geodesic", help="Isolated scan directory")
    cli.add_argument(
        "--scan-kind", action="append", choices=[*KINDS.values(), "custom"]
    )
    cli.add_argument("--site", action="append", help="Restrict scans to a site name")
    cli.add_argument("--images", type=int, default=5, help="Images including A and B")
    cli.add_argument("--per-kind", type=int, default=1, help="Paths per scan kind")
    cli.add_argument("--shell", choices=["small", "large"], default="small")
    cli.add_argument(
        "--workers", type=int, default=1, help="Maximum concurrent local ORCA processes"
    )
    execution = cli.add_mutually_exclusive_group()
    execution.add_argument(
        "--execute-local", action="store_true", help="Run and collect local ORCA jobs"
    )
    execution.add_argument(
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


def pipeline_plan(run: Run, args: argparse.Namespace, missing: list[str]) -> Row:
    """Describe both input routes without touching the network or scratch."""
    executor = "slurm" if args.submit else "local" if args.execute_local else None
    if not executor:
        missing.append("--execute-local or --submit")
    exe = Path(os.getenv("ORCA_EXE", ""))
    if not exe.is_absolute() or not exe.is_file() or not os.access(exe, os.X_OK):
        missing.append("ORCA_EXE")
    if args.submit:
        missing.extend(
            name for name in ("sbatch", "squeue", "sacct") if not shutil.which(name)
        )
    if args.expand and not args.budget_core_hours:
        missing.append("--budget-core-hours")
    cfg = run.cfg
    info: Row = {
        "executor": executor,
        "blind_evaluated": False,
        "mode": "raw" if cfg.source else "prepared",
        "outputs": {
            name: str(run.out / name)
            for name in (
                "system",
                "trajectories",
                "fragments",
                "selection",
                "qm",
                "data",
                "reserved",
            )
        },
        "reference": cfg.reference.model_dump(),
        "automatic_sites": not cfg.fragments.sites if cfg.source else "when unmapped",
        "quota_policy": cfg.fragments.shortfall,
    }
    if cfg.source:
        info.update(
            structure=cfg.source.model_dump(),
            preparation=cfg.preparation.model_dump(),
            conditions=cfg.conditions.model_dump(by_alias=True),
            solvent=cfg.solvent.model_dump(),
            sampling=cfg.sampling.model_dump(),
            frames_per_replica=cfg.sampling.schedule()[1],
        )
    return info


def plan(run: Run, args: argparse.Namespace) -> Row:
    """Describe work without creating artifacts or loading trajectory data."""
    stage = args.stage
    dependency, output = STAGES[stage]
    preflight = min(
        12,
        len(run.cfg.sampling.split_by_replica["train"])
        * run.cfg.fragments.pilot_families_per_replica
        * 4,
    )
    target = run.cfg.labels if args.expand else preflight
    estimates = {
        "run": target,
        "sample": len(run.cfg.sampling.seeds) if run.cfg.source else 0,
        "label": run.cfg.exploration.labels_per_round if args.round else target,
        "fit": len(run.cfg.fit.member_seeds) if args.committee else 1,
        "benchmark": int(not args.predictions),
        "export": 1,
        "explore": 0 if args.acquire else len(args.members),
    }

    inputs = {name: str(path) for name, path in run.inputs.items()}
    missing = [key for key, path in run.inputs.items() if not path.is_file()]
    if run.cfg.source:
        src = run.cfg.source
        inputs = {"structure": location(run.root, src)}
        missing = (
            ["structure"] if src.file and not (run.root / src.file).is_file() else []
        )
    details = pipeline_plan(run, args, missing) if stage == "run" else {}
    return {
        **details,
        "stage": stage,
        "depends_on": dependency,
        "seed": run.seed,
        "inputs": inputs,
        "missing": missing,
        "preflight_jobs": preflight,
        "estimated_stage_jobs": estimates.get(stage, 0),
        "submit": False,
        "pilot_jobs": run.cfg.labels,
        "labels_by_split": {
            k: len(v) * run.cfg.fragments.pilot_families_per_replica * 4
            for k, v in run.cfg.sampling.split_by_replica.items()
        },
        "output": str(run.out / output),
    }


def reference(run: Run, args: argparse.Namespace) -> Row:
    """Keep input generation the default until an executor is selected."""
    if args.submit or args.execute_local:
        return execute_labels(
            run,
            Executor(args.submit, args.workers, args.poll_seconds),
            expand=args.expand,
            budget=args.budget_core_hours,
            round_id=args.round,
        )
    return label(
        run, expand=args.expand, budget=args.budget_core_hours, round_id=args.round
    )


def scan_stage(run: Run, args: argparse.Namespace) -> Row:
    """Keep scans independent of the pilot's four-label families and budget."""
    options = ScanOptions(
        name=args.scan_name,
        kinds=args.scan_kind or [],
        sites=args.site or [],
        shell=args.shell,
        images=args.images,
        per_kind=args.per_kind,
    )
    folder = run.out / "scans" / options.name
    if args.submit or args.execute_local or args.expand:
        raise ValueError("Scans stage launchers only. Review the pending jobs first")
    if args.dry_run:
        if args.stage == "scan":
            return scan_plan(run, options)
        manifest = folder / "qm/jobs.jsonl"
        return {
            "stage": args.stage,
            "output": str(folder / "energies.csv"),
            "missing": [] if manifest.is_file() else [str(manifest)],
            "submit": False,
        }
    if not (run.out / "run.json").is_file():
        raise ValueError("Scan requires an existing run. Run fragment first")
    if run.cfg.source:
        ingest(run)
    else:
        run.initialize()
    if args.stage == "scan":
        return scan(run, options)
    return collect_scan(run, folder)


def execute(run: Run, args: argparse.Namespace) -> Row:
    """Dispatch a stage after validating immutable run inputs."""
    if run.seed < 0:
        raise ValueError("Seed must be nonnegative")
    if args.stage in {"scan", "collect-scan"}:
        return scan_stage(run, args)
    if args.dry_run:
        return plan(run, args)
    if args.stage == "run":
        if args.round or not (args.execute_local or args.submit):
            raise ValueError("Choose --execute-local or --submit for the pilot")
        return pipeline(
            run,
            Executor(args.submit, args.workers, args.poll_seconds),
            expand=args.expand,
            budget=args.budget_core_hours,
        )
    if args.execute_local and args.stage != "label":
        raise ValueError("--execute-local requires label")
    if args.submit and args.stage not in {
        "label",
        "sample",
        "fit",
        "benchmark",
        "export",
        "explore",
    }:
        raise ValueError("--submit is only valid for job stages")
    if args.stage == "source":
        return ingest(run)
    if args.stage == "repair" or run.cfg.source:
        ingest(run)
    else:
        run.initialize()
    local: dict[str, Callable[[Run], Row]] = {
        "prepare": solvate if run.cfg.source else prepare,
        "repair": repair,
        "sample": partial(sample, submit=args.submit, poll=args.poll_seconds),
        "fragment": fragment,
        "select": select,
        "collect": collect,
        "demo": demo,
        "validate": validate,
    }
    if args.stage in local:
        return local[args.stage](run)
    if args.stage == "label":
        return reference(run, args)
    return model_stage(run, args)


def model_stage(run: Run, args: argparse.Namespace) -> Row:
    """Dispatch independent benchmarking and training stages."""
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
    raise ValueError(f"Unknown stage {args.stage}")


def source_options(run: Run, args: argparse.Namespace) -> None:
    """Validate raw source overrides even when restoring an existing run."""
    if args.pdb or args.pdb_id:
        run.set_source(Source(file=args.pdb, pdb_id=args.pdb_id))
    else:
        run.set_source(None)
    if args.assembly or args.structure_model is not None or args.chain:
        if not run.cfg.source:
            raise ValueError("Source selection requires --pdb or --pdb-id")
        selection = run.cfg.source.model_dump()
        if args.assembly:
            selection["assembly"] = args.assembly
        if args.structure_model is not None:
            selection["model"] = args.structure_model
        if args.chain:
            selection["chains"] = args.chain
        run.set_source(Source.model_validate(selection))


def main(argv: Sequence[str] | None = None) -> int:
    """Parse options, print a machine-readable summary and return a process code."""
    args = parser().parse_args(argv)
    demo = args.stage == "demo"
    config = args.config or Path("config/demo.yaml" if demo else "config/protein.yaml")
    out = args.run_dir or Path("work/demo" if demo else "work/pilot")
    installed = not args.config and not config.is_file()
    if installed:
        config = Path(sys.prefix) / "share/protein-polar" / config
        out = out.resolve()
    try:
        run = Run.open(config, out, args.seed)
        if installed and not demo:
            run = Run(run.cfg, Path.cwd(), run.out, run.seed)
        source_options(run, args)
        print(json.dumps(execute(run, args), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, OpenMMException, yaml.YAMLError) as error:
        print(f"protein-polar: {error}", file=sys.stderr)
        return 1
    return 0


def cli() -> int:
    """Keep native DCD diagnostics off the JSON stream in the CLI process."""
    # MDTraj writes buffered C printf diagnostics even after Python has exited.
    # Reserve the original stream for Python and leave fd 1 on stderr until exit.
    with os.fdopen(os.dup(1), "w") as output, redirect_stdout(output):
        os.dup2(2, 1)
        return main()


if __name__ == "__main__":
    raise SystemExit(cli())
