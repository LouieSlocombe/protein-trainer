import csv
from pathlib import Path

import pytest

from protein_polar.orca import HARTREE_EV
from protein_polar.scan_qm import collect_scan, stage
from protein_polar.storage import (
    Row,
    Run,
    digest,
    exclusive,
    read,
    rows,
    save,
    save_rows,
)
from protein_polar.workflow import run_orca


def paths(run: Run) -> list[Row]:
    images = []
    for scan, distances in (("a", [0.9, 1.0, 1.1]), ("b", [1.1, 1.0, 0.9])):
        for index, d in enumerate(distances):
            species = ["O", "H", "H"]
            pos = [[0, 0, 0], [1, 0, 0], [0, d, 0]]
            images.append(
                {
                    "species": species,
                    "pos": pos,
                    "geometry_hash": digest([species, pos, 0, 1]),
                    "charge": 0,
                    "spin": 1,
                    "sample_id": f"{scan}-{index}",
                    "fixture": run.cfg.fixture,
                    "orca_major": 6,
                    "split": "train",
                    "replica": 101,
                    "kind": "water",
                    "shell": "small",
                    "scan_id": scan,
                    "image_index": index,
                    "images": 3,
                    "path_fraction": index / 2,
                    "coordinate": "distance_A",
                    "value": d,
                }
            )
    return images


@pytest.mark.usefixtures("stub")
def test_collect_shared_images(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    run.cfg.fixture = False
    folder = run.out / "scans"
    images = paths(run)
    save_rows(folder / "images.jsonl", images)
    monkeypatch.setenv("ORCA_NPROCS", "2")
    launch = stage(run, folder, images)
    assert launch["pending"] == launch["planned"] == launch["batch"]["tasks"] == 3
    assert "--ntasks=2" in Path(launch["batch"]["slurm"]).read_text()
    root = folder / "qm"
    first, middle, last = [root / job["job_id"] for job in rows(root / "jobs.jsonl")]
    run_orca(last, 0)
    assert stage(run, folder, images)["pending"] == 2
    assert collect_scan(run, folder)["pending"] == 4
    records = list(rows(folder / "results.jsonl"))
    assert records[2]["relative_energy_eV"] is None
    assert records[3]["relative_energy_eV"] == 0

    run_orca(middle, 0)
    # A nonzero offset distinguishes the two paths' opposite energy references.
    monkeypatch.setenv("STANDIN_ENERGY", "-1.0")
    run_orca(first, 0)
    grad = first / "attempt_00/orca.engrad"
    summary = collect_scan(run, folder)
    assert summary["accepted"] == summary["images"] == 6
    assert summary["jobs"] == {"accepted": 3, "pending": 0, "quarantined": 0}
    assert summary["complete_scans"] == 2
    assert collect_scan(run, folder) == summary
    assert stage(run, folder, images)["batch"] == {"tasks": 0}
    with (folder / "energies.csv").open() as stream:
        profile = list(csv.DictReader(stream))
    assert float(profile[2]["relative_energy_eV"]) == pytest.approx(HARTREE_EV)
    assert float(profile[5]["relative_energy_eV"]) == pytest.approx(-HARTREE_EV)
    assert profile[2]["coordinate"] == "distance_A"
    assert profile[2]["value"] == "1.1"
    assert [r["sample_id"] for r in rows(folder / "results.jsonl")] == [
        i["sample_id"] for i in images
    ]
    assert not (run.out / "qm").exists()
    assert not (run.out / "data").exists()
    grad.write_text(grad.read_text() + "# extra comment\n")
    assert collect_scan(run, folder)["quarantined"] == 2
    grad.write_text("invalid")
    report = collect_scan(run, folder)
    assert report["quarantined"] == 2
    assert report["failed_attempts"] == 1
    assert report["complete_scans"] == 0
    assert next(rows(root / "quarantine.jsonl"))["job_id"] == first.name


@pytest.mark.usefixtures("stub")
def test_scan_recovers_only_after_worker_exits(run: Run) -> None:
    run.cfg.fixture = False
    folder = run.out / "scans"
    images = paths(run)
    save_rows(folder / "images.jsonl", images)
    stage(run, folder, images)
    job = next(rows(folder / "qm/jobs.jsonl"))
    directory = folder / "qm" / job["job_id"]
    attempt = directory / "attempt_00"
    with exclusive(directory / "worker.lock"):
        attempt.mkdir()
        with pytest.raises(ValueError, match="already active"):
            stage(run, folder, images)
        assert not (attempt / "status.json").exists()

    launch = stage(run, folder, images)
    assert launch["pending"] == launch["batch"]["tasks"] == 3
    assert read(attempt / "status.json")["timing_unknown"]
    run_orca(directory, 1)
    result = collect_scan(run, folder)
    assert result["failed_attempts"] == 1
    assert result["accepted"] == 2
    assert stage(run, folder, images)["pending"] == 2

    # A missing status after acceptance indicates damage, not a lost worker.
    status = directory / "attempt_01/status.json"
    status.unlink()
    stage(run, folder, images)
    assert not status.exists()
    assert collect_scan(run, folder)["quarantined"] == 2


@pytest.mark.usefixtures("stub")
def test_lost_scan_workers_exhaust_their_retries(run: Run) -> None:
    run.cfg.fixture = False
    folder = run.out / "scans"
    images = paths(run)
    save_rows(folder / "images.jsonl", images)
    assert stage(run, folder, images)["pending"] == 3
    root = folder / "qm"
    directories = [root / job["job_id"] for job in rows(root / "jobs.jsonl")]
    assert run.cfg.reference.max_retries == 1
    for name, retries in (("attempt_00", 3), ("attempt_01", 0)):
        for directory in directories:
            (directory / name).mkdir()
            (directory / name / "orca.out").write_text("partial")
        launch = stage(run, folder, images)
        assert (launch["planned"], launch["pending"]) == (3, retries)
    result = collect_scan(run, folder)
    assert result["quarantined"] == result["images"] == 6
    assert result["jobs"] == {"accepted": 0, "pending": 0, "quarantined": 3}
    assert result["failed_attempts"] == 6
    assert (directories[0] / "attempt_00/orca.out").read_text() == "partial"
    assert not (run.out / "qm").exists()


@pytest.mark.usefixtures("stub")
@pytest.mark.parametrize("task", ["77_0", None])
def test_scan_recovery_needs_evidence_from_other_hosts(
    run: Run, monkeypatch: pytest.MonkeyPatch, task: str | None
) -> None:
    run.cfg.fixture = False
    folder = run.out / "scans"
    images = paths(run)
    stage(run, folder, images)
    job = next(rows(folder / "qm/jobs.jsonl"))
    attempt = folder / "qm" / job["job_id"] / "attempt_00"
    started = attempt / "started.json"
    save(started, {"host": "elsewhere", "pid": 1, "slurm_task": task})
    queue = ["RUNNING", ""]
    monkeypatch.setattr("protein_polar.execution.scheduler", lambda _: queue.pop(0))
    monkeypatch.setattr("protein_polar.execution.shutil.which", lambda _: None)
    with pytest.raises(ValueError, match="Cannot tell whether"):
        stage(run, folder, images)
    if task:
        monkeypatch.setattr("protein_polar.execution.shutil.which", lambda name: name)
        usage = {task: {"cores": 2, "elapsed_s": 1800}}
        monkeypatch.setattr(
            "protein_polar.execution.accounting", lambda _: ({task: "TIMEOUT"}, usage)
        )
        with pytest.raises(ValueError, match="77_0 is still active"):
            stage(run, folder, images)
    else:
        started.unlink()
    assert not (attempt / "status.json").exists()
    assert stage(run, folder, images)["pending"] == 3
    assert read(attempt / "status.json")["reason"] == "Interrupted ORCA worker"
    save_rows(folder / "images.jsonl", images)
    collect_scan(run, folder)
    image = next(rows(folder / "results.jsonl"))
    assert image["timing_unknown"] is (task is None)
    assert image["core_hours"] == (1 if task else 0)


def test_scan_rejects_changed_input(run: Run) -> None:
    folder = run.out / "scans"
    images = paths(run)
    stage(run, folder, images)
    job = next(rows(folder / "qm/jobs.jsonl"))
    geometry = folder / "qm" / job["job_id"] / "geometry.xyz"
    geometry.write_text("changed")
    with pytest.raises(ValueError, match="Existing scan input differs"):
        stage(run, folder, images)
    assert geometry.read_text() == "changed"


def test_scan_manifest_guards(run: Run) -> None:
    folder = run.out / "scans"
    images = paths(run)
    save_rows(folder / "images.jsonl", images)
    assert stage(run, folder, images)["batch"] == {"tasks": 0}
    assert not (folder / "workflow").exists()
    with pytest.raises(ValueError, match="out-of-order"):
        stage(run, folder, images[1:])
    images[0]["replica"] = 505
    with pytest.raises(ValueError, match="split"):
        stage(run, folder, images)
    images[0]["replica"] = 101
    images[0]["site"] = "changed"
    save_rows(folder / "images.jsonl", images)
    with pytest.raises(ValueError, match="manifest"):
        collect_scan(run, folder)
    with pytest.raises(ValueError, match="manifest"):
        stage(run, folder, images)
    images[0]["charge"] = 1
    with pytest.raises(ValueError, match="geometry"):
        stage(run, folder, images)
