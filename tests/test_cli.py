import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from protein_polar import __version__
from protein_polar.__main__ import STAGES, main
from protein_polar.storage import Run


def test_read_only_stages(run: Run) -> None:
    for stage in STAGES:
        assert main([stage, "--run-dir", str(run.out), "--dry-run"]) == 0
    assert not run.out.exists()


def test_cli_streams_are_separate(tmp_path: Path) -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "protein_polar", "demo", "--run-dir", str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["accepted"] == 20


def test_read_only(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["label", "--run-dir", str(run.out), "--dry-run"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["preflight_jobs"] == 12
    assert info["labels_by_split"] == {"train": 144, "validation": 48, "blind_test": 48}
    assert not run.out.exists()


@pytest.mark.parametrize(
    ("stage", "visible", "hidden"),
    [
        ("run", "--execute-local", "--scan-kind"),
        ("scan", "--images", "--submit"),
        ("collect-scan", "--scan-name", "--images"),
        ("fit", "--policy", "--checkpoint"),
        ("export", "--checkpoint", "--committee"),
        ("explore", "--members", "--policy"),
    ],
)
def test_stage_help(
    stage: str, visible: str, hidden: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stop:
        main([stage, "--help"])
    assert stop.value.code == 0
    help_text = capsys.readouterr().out
    assert f"protein-polar {stage}" in help_text
    assert visible in help_text
    assert hidden not in help_text


@pytest.mark.parametrize(
    ("option", "expected"), [("--help", "collect-scan"), ("--version", __version__)]
)
def test_lightweight_cli(option: str, expected: str) -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-X", "importtime", "-m", "protein_polar", option],
        capture_output=True,
        text=True,
        check=True,
    )
    assert expected in result.stdout
    for package in ("numpy", "openmm", "mdtraj", "scipy"):
        assert package not in result.stderr


@pytest.mark.parametrize(
    "args",
    [
        ["validate", "--submit"],
        ["fit", "--execute-local"],
        ["benchmark", "--model", "../escape"],
        ["benchmark", "--predictions", "input.jsonl", "--submit"],
        ["run", "--round", "1"],
        ["run", "--expand", "--budget-core-hours", "nan"],
        ["label", "--workers", "2", "--submit"],
        ["label", "--poll-seconds", "0"],
    ],
)
def test_invalid_options_have_no_side_effects(tmp_path: Path, args: list[str]) -> None:
    out = tmp_path / "invalid"
    command = ["--run-dir", str(out), *args, "--pdb-id", "1ABC"]
    with patch("protein_polar.source.urlopen") as fetch:
        assert main([*command, "--dry-run"]) == 1
        assert main(command) == 1
        fetch.assert_not_called()
    assert not out.exists()
