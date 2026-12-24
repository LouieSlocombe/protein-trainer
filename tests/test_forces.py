import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from protein_polar.__main__ import main
from protein_polar.demo import demo, fixture_output
from protein_polar.forces import STEPS_A, check_forces, components, source_job
from protein_polar.storage import Run, read, rows, save, save_rows
from protein_polar.validate import validate


def finish(run: Run, folder: Path) -> None:
    """Answer the staged calculations with the analytical reference."""
    queue = replace(run, out=folder)
    for job in rows(folder / "qm/jobs.jsonl"):
        fixture_output(queue, job)


@pytest.fixture
def pilot(run: Run) -> Run:
    demo(run)
    return run


def test_consistent_reference_passes(
    pilot: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["check-forces", "--config", "config/demo.yaml", "--run-dir", str(pilot.out)]
    assert main([*args, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["estimated_stage_jobs"] == 13
    before = read(pilot.out / "qm/cost.json")
    assert main(args) == 0
    staged = json.loads(capsys.readouterr().out)
    assert (staged["planned"], staged["pending"], staged["accepted"]) == (13, 13, 0)
    assert "have not been compared" in report_text(pilot)

    folder = next((pilot.out / "force-check").iterdir())
    finish(pilot, folder)
    result = check_forces(pilot)
    report = read(folder / "report.json")
    assert result["passed"]
    assert len(report["components"]) == 3
    assert len({c["element"] for c in report["components"]}) > 1
    assert max(c["error_eV_A"] for c in report["components"]) < 1e-6
    assert max(report["pose"].values()) < 1e-6
    assert "have not been compared" not in report_text(pilot)
    assert read(pilot.out / "qm/cost.json") == before


def report_text(run: Run) -> str:
    validate(run)
    return (run.out / "reports/decision.md").read_text()


@pytest.mark.parametrize("mistake", ["sign", "bohr"])
def test_wrong_gradient_convention_fails(pilot: Run, mistake: str) -> None:
    job = source_job(pilot, None)
    check_forces(pilot, job["job_id"])
    folder = pilot.out / "force-check" / job["job_id"][:16]
    finish(pilot, folder)
    # Every gradient is wrong in the same way, as with a parser or unit error.
    factor = {"sign": -1.0, "bohr": 0.529}[mistake]
    paths = [
        *(folder / "qm").glob("*/attempt_00/orca.engrad"),
        pilot.out / "qm" / job["job_id"] / "attempt_00/orca.engrad",
    ]
    for path in paths:
        lines = path.read_text().splitlines()
        for i in range(4, 4 + 3 * len(job["species"])):
            lines[i] = str(factor * float(lines[i]))
        path.write_text("\n".join(lines) + "\n")
        for receipt in ("completed.json", "accepted.json"):
            (path.parent / receipt).unlink(missing_ok=True)
    pilot.cfg.criteria.core_force_mae = 1e-5
    result = check_forces(pilot, job["job_id"])
    report = read(folder / "report.json")
    assert not result["passed"]
    # A rigid motion cannot reveal a wrong but consistent convention.
    assert report["pose"]["force_error_eV_A"] < 1e-6
    assert "disagree with energy differences" in report_text(pilot)


def test_only_accepted_training_jobs_are_checked(pilot: Run) -> None:
    manifest = pilot.out / "data/manifest.jsonl"
    held_out = next(j for j in rows(manifest) if j["split"] == "validation")
    blind = next(rows(pilot.out / "reserved/manifest.jsonl"))
    for job in (held_out, blind):
        with pytest.raises(ValueError, match="No accepted training"):
            check_forces(pilot, job["job_id"])
    job = source_job(pilot, None)
    for count in (0, len(job["core_indices"]) + 1):
        with pytest.raises(ValueError, match="Choose between"):
            components(job, count)
    check_forces(pilot)
    with pytest.raises(ValueError, match="differ from the existing manifest"):
        check_forces(pilot, atoms=1)
    output = pilot.out / "qm" / job["job_id"] / "attempt_00/orca.out"
    output.write_text(output.read_text() + " ")
    with pytest.raises(ValueError, match="changed since collection"):
        check_forces(pilot)


def test_real_worker_runs_the_queue(pilot: Run, stub: Path) -> None:
    """Use the production launcher and worker with the ORCA stand-in."""
    pilot.cfg.fixture = False
    for path in (pilot.out / "qm").glob("*/attempt_00/status.json"):
        save(path, {k: v for k, v in read(path).items() if k != "synthetic"})
        (path.parent / "accepted.json").unlink(missing_ok=True)
    manifest = pilot.out / "data/manifest.jsonl"
    save_rows(manifest, [{**j, "fixture": False} for j in list(rows(manifest))])
    result = check_forces(pilot)
    assert result["batch"]["tasks"] == 2 * len(STEPS_A) * 3 + 1
    subprocess.run(  # noqa: S603
        ["bash", result["batch"]["local"]],  # noqa: S607
        check=True,
        env={**os.environ, "ORCA_EXE": str(stub)},
    )
    result = check_forces(pilot)
    # The stand-in has constant energies and no gradient, unlike the fixture.
    assert result["accepted"] == result["planned"]
    assert result["pending"] == 0
    assert not result["passed"]
