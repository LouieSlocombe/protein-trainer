"""Run a protein-polar workflow or an individual stage."""

import argparse
import os
from collections.abc import Sequence
from contextlib import redirect_stdout
from pathlib import Path
from typing import override

from . import __version__
from .stages import JOB_STAGES, SCAN_KINDS, STAGES

__all__ = ["STAGES", "cli", "main", "parser"]


class _Help(argparse.Action):
    """Show focused stage help while accepting options on either side of STAGE."""

    @override
    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        if namespace.stage:
            _stage_help(parser.prog, namespace.stage).print_help()
        else:
            parser.print_help()
        parser.exit()


def _common(cli: argparse.ArgumentParser) -> None:
    cli.add_argument("--config", type=Path, help="Experiment YAML file")
    cli.add_argument("--run-dir", type=Path, help="Directory for results and restarts")
    cli.add_argument("--seed", type=int, default=101, help="Run seed (default 101)")
    cli.add_argument(
        "--dry-run", action="store_true", help="Print a read-only JSON plan"
    )
    cli.add_argument("--version", action="version", version=__version__)
    source = cli.add_argument_group("structure selection")
    origin = source.add_mutually_exclusive_group()
    origin.add_argument("--pdb", help="Local PDB or mmCIF file")
    origin.add_argument("--pdb-id", help="RCSB accession")
    source.add_argument("--assembly", help="Assembly ID, auto or deposited")
    source.add_argument("--structure-model", type=int, help="Model number in the input")
    source.add_argument(
        "--chain", action="append", default=[], help="Chain to keep (repeatable)"
    )


def _execution(cli: argparse.ArgumentParser, stage: str | None) -> None:
    group = cli.add_argument_group("execution and budget")
    execution = group.add_mutually_exclusive_group()
    if stage in {None, "run", "label"}:
        execution.add_argument(
            "--execute-local",
            action="store_true",
            help="Run and collect local ORCA jobs",
        )
        group.add_argument(
            "--workers",
            type=int,
            default=1,
            help="Concurrent local ORCA processes (default 1)",
        )
        group.add_argument(
            "--expand", action="store_true", help="Expand the pilot past the preflight"
        )
        group.add_argument(
            "--budget-core-hours",
            type=float,
            help="Approved total core-hours for expansion or acquisition",
        )
        group.add_argument(
            "--accept-unknown-costs",
            action="store_true",
            help="Approve a forecast that omits attempts with no recorded timing",
        )
    execution.add_argument("--submit", action="store_true", help="Submit jobs to Slurm")
    if stage in {None, "run", "sample", "label"}:
        group.add_argument(
            "--poll-seconds",
            type=float,
            default=30.0,
            help="Slurm polling interval (default 30)",
        )
    if stage in {None, "label", "explore"}:
        group.add_argument(
            "--round",
            type=int,
            default=0,
            help="Acquisition round (0 selects the pilot for label)",
        )


def _replacement(cli: argparse.ArgumentParser, stage: str | None) -> None:
    group = cli.add_argument_group("family replacement")
    group.add_argument("--family", default="", help="Exhausted family identifier")
    group.add_argument("--reason", default="", help="Reason to record")
    if stage:
        group.add_argument(
            "--round",
            type=int,
            default=0,
            help="Round that contains the family (default 0, the pilot)",
        )


def _force_check(cli: argparse.ArgumentParser) -> None:
    group = cli.add_argument_group("force check")
    group.add_argument(
        "--job", help="Accepted training job (default is the smallest one)"
    )
    group.add_argument(
        "--atoms", type=int, default=3, help="Core atoms to displace (default 3)"
    )


def _observables(cli: argparse.ArgumentParser) -> None:
    group = cli.add_argument_group("observables")
    group.add_argument(
        "--ensemble",
        default="classical",
        help="Model with finished trials (default classical for the replicas)",
    )


def _evaluation(cli: argparse.ArgumentParser) -> None:
    group = cli.add_argument_group("final evaluation")
    group.add_argument(
        "--plan", type=Path, help="Completed copy of config/evaluation.yaml"
    )
    group.add_argument(
        "--open-blind-set",
        metavar="FROZEN_ID",
        help="Authorize the single use of the reserved labels for this frozen plan",
    )


def _scans(cli: argparse.ArgumentParser, stage: str | None) -> None:
    group = cli.add_argument_group("geodesic scans")
    group.add_argument(
        "--scan-name", default="geodesic", help="Scan directory name (default geodesic)"
    )
    if stage == "collect-scan":
        return
    group.add_argument(
        "--scan-kind",
        action="append",
        choices=[*SCAN_KINDS.values(), "custom"],
        help="Coordinate kind to include (repeatable)",
    )
    group.add_argument("--site", action="append", help="Exact site name (repeatable)")
    group.add_argument(
        "--images",
        type=int,
        default=5,
        help="Images including both endpoints (default 5)",
    )
    group.add_argument(
        "--per-kind", type=int, default=1, help="Paths per scan kind (default 1)"
    )
    group.add_argument(
        "--shell",
        choices=["small", "large"],
        default="small",
        help="Fragment shell (default small)",
    )


def _models(cli: argparse.ArgumentParser, stage: str | None) -> None:
    group = cli.add_argument_group("models and training")
    if stage in {None, "benchmark", "export", "dynamics", "bundle"}:
        group.add_argument(
            "--model", default="F0", help="Model identifier (default F0)"
        )
    if stage in {None, "benchmark", "export"}:
        group.add_argument(
            "--checkpoint",
            type=Path,
            help="Trusted checkpoint (default is the training run named --model)",
        )
        group.add_argument("--head", help="Target head for a multihead checkpoint")
    if stage in {None, "benchmark"}:
        group.add_argument(
            "--predictions", type=Path, help="Import predictions from JSON Lines"
        )
    if stage in {None, "export"}:
        group.add_argument(
            "--include-pair-repulsion",
            action="store_true",
            help="Include pair repulsion in the export",
        )
    if stage in {None, "bundle"}:
        group.add_argument(
            "--terms", type=Path, help="Completed copy of config/release.yaml"
        )
    if stage in {None, "fit"}:
        group.add_argument(
            "--policy",
            choices=["target", "mixed", "multihead"],
            default="target",
            help="Training policy (default target)",
        )
        group.add_argument(
            "--replay", type=Path, help="Independent replay data in extended XYZ"
        )
        group.add_argument(
            "--committee",
            action="store_true",
            help="Train all configured committee seeds",
        )
        group.add_argument(
            "--smoke", action="store_true", help="Limit training to two epochs"
        )
        group.add_argument(
            "--confirm-e0s",
            action="store_true",
            help="Confirm atomic reference energies were checked",
        )
    if stage in {None, "explore"}:
        group.add_argument(
            "--members",
            nargs="+",
            default=[],
            help="Distinct exported model identifiers",
        )
        group.add_argument(
            "--acquire",
            action="store_true",
            help="Select families from completed scores",
        )
        group.add_argument(
            "--live", help="Add candidates from the finished trials of this model"
        )


def _options(cli: argparse.ArgumentParser, stage: str | None = None) -> None:
    _common(cli)
    if stage is None or stage in JOB_STAGES:
        _execution(cli, stage)
    if stage in {None, "replace"}:
        _replacement(cli, stage)
    if stage in {None, "check-forces"}:
        _force_check(cli)
    if stage in {None, "observe"}:
        _observables(cli)
    if stage in {None, "evaluate"}:
        _evaluation(cli)
    if stage in {None, "scan", "collect-scan"}:
        _scans(cli, stage)
    if stage in {
        None,
        "benchmark",
        "fit",
        "export",
        "dynamics",
        "explore",
        "bundle",
    }:
        _models(cli, stage)


def _stage_help(prog: str, stage: str) -> argparse.ArgumentParser:
    spec = STAGES[stage]
    cli = argparse.ArgumentParser(
        prog=f"{prog} {stage}",
        description=spec.summary,
        epilog=f"Requires {spec.dependency}. Writes to {spec.output}",
    )
    _options(cli, stage)
    return cli


def parser() -> argparse.ArgumentParser:
    """Build the stage interface without loading simulation or modelling packages."""
    listing = "\n".join(f"  {name:14} {spec.summary}" for name, spec in STAGES.items())
    cli = argparse.ArgumentParser(
        prog="protein-polar",
        description=f"{__doc__}\n\nStages\n{listing}",
        usage="%(prog)s STAGE [options]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
    )
    cli.add_argument(
        "stage",
        choices=STAGES,
        metavar="STAGE",
        help="Run %(prog)s STAGE --help for stage options",
    )
    cli.add_argument(
        "-h", "--help", action=_Help, nargs=0, help="Show this help message and exit"
    )
    _options(cli)
    return cli


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI options before loading the computational dependencies."""
    args = parser().parse_args(argv)
    from .commands import run_command  # noqa: PLC0415

    return run_command(args)


def cli() -> int:
    """Keep native DCD diagnostics off the JSON stream in the CLI process."""
    # MDTraj writes buffered C printf diagnostics even after Python has exited.
    # Reserve the original stream for Python and leave fd 1 on stderr until exit.
    with os.fdopen(os.dup(1), "w") as output, redirect_stdout(output):
        os.dup2(2, 1)
        return main()


if __name__ == "__main__":
    raise SystemExit(cli())
