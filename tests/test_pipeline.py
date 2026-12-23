import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import gemmi
import pytest
import yaml

from protein_polar.__main__ import main
from protein_polar.simulate import simulate as run_replica
from protein_polar.storage import Run, read, rows, save
from protein_polar.workflow import run_orca

PEPTIDE = "tests/fixtures/peptide.pdb"


def test_plan_is_read_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "read-only"
    monkeypatch.delenv("ORCA_EXE", raising=False)
    args = ["run", "--pdb-id", "1ABC", "--run-dir", str(folder)]
    with patch("protein_polar.source.urlopen") as fetch:
        assert main([*args, "--dry-run"]) == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["frames_per_replica"] == 500
        assert plan["labels_by_split"] == {
            "train": 144,
            "validation": 48,
            "blind_test": 48,
        }
        assert plan["estimated_stage_jobs"] == 12
        assert "ORCA_EXE" in plan["missing"]
        assert main(args) == 1
        assert main([*args, "--execute-local", "--expand"]) == 1
        assert main([*args, "--execute-local"]) == 1
        fetch.assert_not_called()
    assert not folder.exists()


def simulate_slurm(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Run submitted task lists in process and return realistic accounting records."""
    submitted: list[str] = []
    accounting: dict[str, str] = {}
    real_run = subprocess.run

    def dispatch(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "sbatch":
            folder = Path(cmd[-1]).parent
            submitted.append(folder.name)
            identifier = str(1000 + len(submitted))
            records = []
            for i, task in enumerate(read(folder / "commands.json")["commands"]):
                if task[2] == "protein_polar.simulate":
                    worker = Run.open(Path("config/smoke.yaml"), Path(task[3]), 101)
                    worker.set_source(None)
                    run_replica(worker, int(task[4]))
                else:
                    assert task[2] == "protein_polar.workflow"
                    run_orca(Path(task[3]), int(task[4]))
                records.append(f"{identifier}_{i}|COMPLETED")
            accounting[identifier] = "\n".join(records)
            return subprocess.CompletedProcess(cmd, 0, identifier, "")
        if cmd[0] == "squeue":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[0] == "sacct":
            return subprocess.CompletedProcess(
                cmd, 0, accounting[cmd[cmd.index("-j") + 1]], ""
            )
        return real_run(cmd, **kwargs)

    monkeypatch.setattr("protein_polar.execution.shutil.which", lambda name: name)
    monkeypatch.setattr("protein_polar.workflow.subprocess.run", dispatch)
    return submitted


@pytest.mark.parametrize("remote", [False, True])
def test_raw_to_labels_and_restart(
    tmp_path: Path, stub: Path, remote: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert stub.is_file()
    submitted = simulate_slurm(monkeypatch) if remote else []
    folder = tmp_path / "pilot"
    base = [
        "run",
        "--run-dir",
        str(folder),
        "--config",
        "config/smoke.yaml",
        "--submit" if remote else "--execute-local",
    ]
    source = ["--pdb-id", "1ABC"] if remote else ["--pdb", PEPTIDE]
    structure = gemmi.read_structure(PEPTIDE)
    structure.setup_entities()
    with patch("protein_polar.source.urlopen") as fetch:
        fetch.return_value.__enter__.return_value.read.return_value = (
            structure.make_mmcif_document().as_string().encode()
        )
        with patch(
            "protein_polar.pipeline.execute_labels",
            side_effect=InterruptedError("controller stopped"),
        ):
            assert main([*base, *source]) == 1
        assert read(folder / "progress.json")["stage"] == "label"
        with (
            patch("protein_polar.sample.simulate") as simulate,
            patch("protein_polar.pipeline.fragment") as extract,
        ):
            assert main(base) == 0
            assert len(list(rows(folder / "data/manifest.jsonl"))) == 12
            assert read(folder / "qm/cost.json")["preflight_complete"] is True
            assert main([*base, "--expand", "--budget-core-hours", "10"]) == 0
            simulate.assert_not_called()
            extract.assert_not_called()
        assert fetch.call_count == int(remote)
        if remote:
            assert sum(n.startswith("sampling-") for n in submitted) == 1
            assert sum(n.startswith("orca_") for n in submitted) >= 2
            assert len(submitted) == len(set(submitted))
    assert read(folder / "progress.json")["stage"] == "complete"
    assert len(list(rows(folder / "data/manifest.jsonl"))) == 16
    assert {j["split"] for j in rows(folder / "reserved/manifest.jsonl")} == {
        "blind_test"
    }
    assert len(list((folder / "qm").glob("*/attempt_*"))) == 20
    assert not (folder / "reports").exists()
    (folder / "selection/round_00.jsonl").write_text("tamper")
    assert main([*base, "--expand", "--budget-core-hours", "10"]) == 1


@pytest.mark.parametrize("resume", [False, True])
def test_prepared_pipeline(tmp_path: Path, stub: Path, *, resume: bool) -> None:
    assert stub.is_file()
    config = yaml.safe_load(Path("config/demo.yaml").read_text())
    config["fixture"] = False
    for key in ("input", "state_file"):
        config[key] = str(Path(config[key]).resolve())
    config["sampling"]["trajectory"] = str(
        Path(config["sampling"]["trajectory"]).resolve()
    )
    path = tmp_path / "prepared.yaml"
    path.write_text(yaml.safe_dump(config))
    args = ["--run-dir", "work", "--config", str(path)]
    if resume:
        for stage in ("prepare", "sample", "fragment", "select"):
            assert main([stage, *args]) == 0
        with (
            patch("protein_polar.pipeline.prepare") as prepare,
            patch("protein_polar.pipeline.fragment") as fragment,
            patch("protein_polar.pipeline.select") as select,
        ):
            assert main(["run", *args, "--execute-local"]) == 0
            prepare.assert_not_called()
            fragment.assert_not_called()
            select.assert_not_called()
    else:
        assert main(["run", *args, "--execute-local"]) == 0
    assert read(tmp_path / "work/qm/cost.json")["preflight_complete"]


def test_standalone_receipts(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--config", "config/demo.yaml", "--run-dir", str(run.out)]
    for stage in ("prepare", "sample", "fragment", "select"):
        assert main([stage, *args]) == 0
        result = json.loads(capsys.readouterr().out)
        assert main([stage, *args]) == 0
        assert json.loads(capsys.readouterr().out) == result

    assert main(["scan", *args]) == 0
    first = next(rows(run.out / "selection/round_00.jsonl"))
    path = run.out / "fragments" / (first["family_id"] + ".json")
    data = read(path)
    data["samples"][0]["core_indices"] = [0]
    save(path, data)
    assert main(["label", *args, "--dry-run"]) == 0
    for stage in ("fragment", "select", "scan", "label"):
        assert main([stage, *args]) == 1
        assert "Changed fragment output" in capsys.readouterr().err
    assert not (run.out / "qm").exists()


@pytest.mark.parametrize(
    ("receipt", "filename"),
    [
        ("prepared", "system/state.json"),
        ("fragment", "fragments/index.jsonl"),
        ("selection", "selection/round_00.jsonl"),
        ("selection", "selection/audit.jsonl"),
    ],
)
def test_standalone_label_checks_inputs(
    run: Run, receipt: str, filename: str, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--config", "config/demo.yaml", "--run-dir", str(run.out)]
    for stage in ("prepare", "sample", "fragment", "select"):
        assert main([stage, *args]) == 0
    path = run.out / filename
    path.write_text(" " + path.read_text())
    assert main(["label", *args]) == 1
    assert f"Changed {receipt} output {filename}" in capsys.readouterr().err
    assert not (run.out / "qm").exists()


def test_legacy_standalone_run(pool: Run) -> None:
    args = ["--config", "config/demo.yaml", "--run-dir", str(pool.out)]
    assert main(["label", *args]) == 0
    assert not (pool.out / "checks").exists()
