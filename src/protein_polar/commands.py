"""Plan and execute one command after parsing the lightweight CLI."""

import argparse
import json
import math
import re
import shutil
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

import yaml
from openmm import OpenMMException

from .benchmark import benchmark
from .bundle import pack
from .collect import collect
from .config import NAME_PATTERN, Source
from .demo import demo
from .dynamics import dynamics
from .ensemble import observe
from .evaluate import evaluate
from .execution import SLURM_COMMANDS, Executor, execute_labels
from .explore import explore
from .export import export
from .fit import fit
from .forces import STEPS_A, check_forces
from .jobs import PREFLIGHT_FAMILIES
from .label import Budget, label
from .pipeline import (
    extract_fragments,
    initialize,
    pipeline,
    prepare_system,
    select_families,
)
from .repair import repair
from .replace import replace
from .sample import sample
from .scan import ScanOptions, scan, scan_plan
from .scan_qm import collect_scan
from .source import ingest, location
from .stages import JOB_STAGES, STAGES
from .storage import Row, Run
from .validate import validate
from .workflow import orca_executable


def pipeline_plan(run: Run, args: argparse.Namespace, missing: list[str]) -> Row:
    """Describe both input routes without touching the network or scratch."""
    executor = "slurm" if args.submit else "local" if args.execute_local else None
    if not executor:
        missing.append("--execute-local or --submit")
    if orca_executable() is None:
        missing.append("ORCA_EXE")
    if args.submit:
        missing.extend(name for name in SLURM_COMMANDS if not shutil.which(name))
    if args.expand and args.budget_core_hours is None:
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
    spec = STAGES[stage]
    counts = run.cfg.labels_by_split
    preflight = min(
        PREFLIGHT_FAMILIES * run.cfg.fragments.structures_per_family, counts["train"]
    )
    target = run.cfg.labels if args.expand else preflight
    estimates = {
        "run": target,
        "sample": len(run.cfg.sampling.seeds) if run.cfg.source else 0,
        "label": run.cfg.exploration.labels_per_round if args.round else target,
        "fit": len(run.cfg.fit.member_seeds) if args.committee else 1,
        "benchmark": int(not args.predictions),
        "export": 1,
        "check-forces": 2 * len(STEPS_A) * args.atoms + 1,
        "dynamics": counts["train"] and len(run.cfg.sampling.split_by_replica["train"]),
        "evaluate": 2,
        "explore": 0 if args.acquire else len(args.members),
    }

    if run.cfg.source:
        src = run.cfg.source
        inputs = {"structure": location(run.root, src)}
        missing = (
            ["structure"] if src.file and not (run.root / src.file).is_file() else []
        )
    else:
        paths = run.inputs
        inputs = {name: str(path) for name, path in paths.items()}
        missing = [key for key, path in paths.items() if not path.is_file()]
    details = pipeline_plan(run, args, missing) if stage == "run" else {}
    return {
        **details,
        "stage": stage,
        "depends_on": spec.dependency,
        "seed": run.seed,
        "inputs": inputs,
        "missing": missing,
        "preflight_jobs": preflight,
        "estimated_stage_jobs": estimates.get(stage, 0),
        "submit": False,
        "pilot_jobs": run.cfg.labels,
        "labels_by_split": counts,
        "output": str(run.out / spec.output),
    }


def budget_options(args: argparse.Namespace) -> Budget:
    """Combine the approved ceiling with any explicit review of missing costs."""
    return Budget(args.budget_core_hours, args.accept_unknown_costs)


def reference(run: Run, args: argparse.Namespace) -> Row:
    """Keep input generation the default until an executor is selected."""
    if args.submit or args.execute_local:
        return execute_labels(
            run,
            Executor(args.submit, args.workers, args.poll_seconds),
            expand=args.expand,
            budget=budget_options(args),
            round_id=args.round,
        )
    return label(
        run, expand=args.expand, budget=budget_options(args), round_id=args.round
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
    initialize(run, args.stage)
    if args.stage == "scan":
        return scan(run, options)
    return collect_scan(run, folder)


def validate_options(run: Run, args: argparse.Namespace) -> None:
    """Reject conflicting options before planning, downloading or writing files."""
    if run.seed < 0:
        raise ValueError("Seed must be nonnegative")
    if args.submit and args.stage not in JOB_STAGES:
        raise ValueError("--submit is only valid for job stages")
    for given, names, stages in (
        (args.execute_local, "--execute-local requires", ("run", "label")),
        (args.expand, "--expand requires", ("run", "label")),
        (args.round, "--round requires", ("label", "replace", "explore")),
        (args.family or args.reason, "--family and --reason require", ("replace",)),
        (args.job, "--job requires", ("check-forces",)),
        (args.terms, "--terms requires", ("bundle",)),
        (
            args.plan or args.open_blind_set,
            "--plan and --open-blind-set require",
            ("evaluate",),
        ),
    ):
        if given and args.stage not in stages:
            raise ValueError(f"{names} {' or '.join(stages)}")
    if args.accept_unknown_costs and args.budget_core_hours is None:
        raise ValueError("--accept-unknown-costs requires --budget-core-hours")
    if args.stage == "evaluate" and not (args.plan or args.dry_run):
        raise ValueError("evaluate requires --plan")
    if args.stage == "bundle" and not (args.terms or args.dry_run):
        raise ValueError("bundle requires --terms")
    if not 0 <= args.round <= run.cfg.exploration.max_rounds_before_review:
        raise ValueError("Round outside configured review window")
    if args.workers < 1 or (args.submit and args.workers != 1):
        raise ValueError(
            "--workers must be positive and applies only to local execution"
        )
    if not 0 < args.poll_seconds < 86400:
        raise ValueError("Invalid polling interval")
    budget = args.budget_core_hours
    if budget is not None and (not math.isfinite(budget) or budget <= 0):
        raise ValueError("--budget-core-hours must be finite and positive")
    models = [args.model, args.ensemble, *args.members]
    if not all(re.fullmatch(NAME_PATTERN, name) for name in models):
        raise ValueError("Invalid model identifier")
    if args.submit and (args.predictions or args.acquire):
        raise ValueError("--submit cannot be combined with --predictions or --acquire")


def execute(run: Run, args: argparse.Namespace) -> Row:
    """Dispatch a stage after validating immutable run inputs."""
    validate_options(run, args)
    if args.stage in {"scan", "collect-scan"}:
        return scan_stage(run, args)
    if args.dry_run:
        return plan(run, args)
    if args.stage == "run":
        if not (args.execute_local or args.submit):
            raise ValueError("Choose --execute-local or --submit for the pilot")
        return pipeline(
            run,
            Executor(args.submit, args.workers, args.poll_seconds),
            expand=args.expand,
            budget=budget_options(args),
        )
    if args.stage == "source":
        return ingest(run)
    if args.stage == "demo":
        return demo(run)
    initialize(run, args.stage)
    local: dict[str, Callable[[Run], Row]] = {
        "prepare": prepare_system,
        "repair": repair,
        "sample": partial(sample, submit=args.submit, poll=args.poll_seconds),
        "fragment": extract_fragments,
        "select": select_families,
        "replace": partial(
            replace, family_id=args.family, reason=args.reason, round_id=args.round
        ),
        "check-forces": partial(check_forces, job_id=args.job, atoms=args.atoms),
        "observe": partial(observe, name=args.ensemble),
        "bundle": partial(pack, model=args.model, terms_path=args.terms),
        "collect": collect,
        "validate": validate,
    }
    if args.stage in local:
        return local[args.stage](run)
    if args.stage == "label":
        return reference(run, args)
    return model_stage(run, args)


def model_stage(run: Run, args: argparse.Namespace) -> Row:
    """Dispatch independent benchmarking and training stages."""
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
    if args.stage == "dynamics":
        return dynamics(run, args.model, args.submit)
    if args.stage == "evaluate":
        return evaluate(run, args.plan, args.open_blind_set, args.submit)
    if args.stage == "explore":
        return explore(
            run,
            args.round,
            args.members,
            acquiring=args.acquire,
            submit=args.submit,
            live=args.live,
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


def run_command(args: argparse.Namespace) -> int:
    """Print one machine-readable result or a diagnostic on stderr."""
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
