import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from protein_polar.collect import collect
from protein_polar.execution import Executor, execute_labels
from protein_polar.jobs import jobs
from protein_polar.label import Budget, label
from protein_polar.storage import Run, read, rows
from protein_polar.workflow import resources, run_orca


@pytest.fixture
def active(pool: Run, stub: Path) -> Run:
    assert stub.is_file()
    pool.cfg.fixture = False
    return pool


def test_local_recovery(active: Run) -> None:
    label(active)
    directory = active.out / "qm" / jobs(active)[0]["job_id"]
    (directory / "attempt_00").mkdir()
    result = execute_labels(active, Executor(workers=1))
    assert result["accepted"] == 12
    assert result["cost"]["jobs_with_unknown_timing"] == 1
    assert result["cost"]["preflight_complete"]
    assert result["cost"]["pilot_spent_core_hours"] > 0
    assert result["failed_attempts"] == 1
    assert (directory / "attempt_01/orca.out").exists()
    with patch("protein_polar.execution.run_orca") as launch:
        assert result == execute_labels(active, Executor())
        with pytest.raises(ValueError, match="1 jobs with interrupted attempts"):
            execute_labels(active, Executor(), expand=True, budget=Budget(10))
        with pytest.raises(ValueError, match="exceeds --budget-core-hours"):
            execute_labels(active, Executor(), expand=True, budget=Budget(1e-9, True))
        launch.assert_not_called()
    result = execute_labels(active, Executor(), expand=True, budget=Budget(10, True))
    assert result["accepted"] == 20
    assert len(list(rows(active.out / "reserved/manifest.jsonl"))) == 4
    assert read(active.out / "qm/progress.json")["counts"] == {"completed": 20}


@pytest.mark.parametrize(
    ("mode", "reason", "tries"),
    [
        ("scf", "SCF failed", 1),
        ("stale", "Coordinate mismatch", 1),
        ("fail", "Failed ORCA", 2),
    ],
)
def test_quarantine(
    active: Run, monkeypatch: pytest.MonkeyPatch, mode: str, reason: str, tries: int
) -> None:
    monkeypatch.setenv("STANDIN_MODE", mode)
    with pytest.raises(ValueError, match="Incomplete reference"):
        execute_labels(active, Executor())
    failures = list(rows(active.out / "qm/quarantine.jsonl"))
    assert len(failures) == 12 * tries
    assert reason in failures[0]["reason"]
    assert not read(active.out / "qm/cost.json")["preflight_complete"]
    assert (active.out / "data/train.xyz").read_text() == ""


def test_resource_guards(monkeypatch: pytest.MonkeyPatch, stub: Path) -> None:
    assert resources()[0] == stub
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    with pytest.raises(ValueError, match="allocation"):
        resources(2)
    monkeypatch.setenv("ORCA_MIN_SCRATCH_MB", "9999999999")
    with pytest.raises(ValueError, match="scratch"):
        resources()
    monkeypatch.delenv("ORCA_EXE")
    with pytest.raises(ValueError, match="executable"):
        resources()


def test_orca_array_requests_mpi_tasks(
    monkeypatch: pytest.MonkeyPatch, active: Run
) -> None:
    monkeypatch.setenv("ORCA_NPROCS", "4")
    launch = label(active)["batches"]["size_0"]
    assert Path(launch["slurm"]).read_text().splitlines()[1] == (
        "#SBATCH --nodes=1 --ntasks=4 --cpus-per-task=1"
    )
    assert "#SBATCH" not in Path(launch["local"]).read_text()


def test_single_node_mpi_resources(monkeypatch: pytest.MonkeyPatch, stub: Path) -> None:
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    monkeypatch.setenv("SLURM_NTASKS", "4")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "20000")
    assert resources()[:2] == (stub, 1)
    monkeypatch.setenv("ORCA_NPROCS", "4")
    assert resources()[:2] == (stub, 4)
    with pytest.raises(ValueError, match="allocation"):
        resources(2)
    monkeypatch.setenv("ORCA_NPROCS", "5")
    with pytest.raises(ValueError, match="allocation"):
        resources()
    monkeypatch.setenv("ORCA_NPROCS", "4")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "6000")
    with pytest.raises(ValueError, match="allocation"):
        resources()
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "10000")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "2")
    with pytest.raises(ValueError, match="allocation"):
        resources()


def test_restart_after_submission(active: Run) -> None:
    with patch(
        "protein_polar.workflow.subprocess.run",
        return_value=subprocess.CompletedProcess([], 0, "999", ""),
    ) as submit:
        label(active, submit=True)
        assert submit.call_count == 1
    # A controller restart while the array is running must not resubmit it.
    work = list(rows(active.out / "qm/round_00.jsonl"))
    for job in work[1:]:
        run_orca(active.out / "qm" / job["job_id"], 0)
    report = "999_0|PREEMPTED\n" + "\n".join(f"999_{i}|COMPLETED" for i in range(1, 12))
    with (
        patch("protein_polar.workflow.scheduler", side_effect=["RUNNING", "", report]),
        patch("protein_polar.execution.run_orca", wraps=run_orca) as launch,
    ):
        result = execute_labels(active, Executor(poll=0.001))
        launch.assert_called_once_with(active.out / "qm" / work[0]["job_id"], 1)
    assert result["accepted"] == 12
    assert result["failed_attempts"] == 1


def test_damaged_preflight_is_repaired_after_expansion(active: Run) -> None:
    execute_labels(active, Executor(), expand=True, budget=Budget(10))
    manifest = active.out / "qm/round_00.jsonl"
    original = manifest.read_bytes()
    with pytest.raises(ValueError, match="already expanded"):
        label(active)

    work = list(rows(manifest))
    damaged = work[0]
    other = next(j for j in work if j["split"] == "validation")
    for job in (damaged, other):
        gradient = active.out / "qm" / job["job_id"] / "attempt_00/orca.engrad"
        gradient.write_text("# truncated")
    with pytest.raises(ValueError, match="without --expand"):
        label(active, expand=True, budget=Budget(10))
    assert label(active)["pending"] == 1
    with patch("protein_polar.execution.run_orca", wraps=run_orca) as launch:
        result = execute_labels(active, Executor())
        launch.assert_called_once_with(active.out / "qm" / damaged["job_id"], 1)
        assert result["cost"]["preflight_complete"]
        assert result["accepted"] == 19
        assert manifest.read_bytes() == original
        assert (
            execute_labels(active, Executor(), expand=True, budget=Budget(10))[
                "accepted"
            ]
            == 20
        )
        assert launch.call_count == 2


def test_slurm_allocation_is_charged_once(active: Run) -> None:
    with patch(
        "protein_polar.workflow.subprocess.run",
        return_value=subprocess.CompletedProcess([], 0, "55", ""),
    ):
        label(active, submit=True)
    work = list(rows(active.out / "qm/round_00.jsonl"))
    for job in work[1:]:
        run_orca(active.out / "qm" / job["job_id"], 0)
    # The first task timed out before its worker could write a status. Slurm also
    # bills the time that the other workers spent outside ORCA.
    report = "55_0|TIMEOUT|16|900\n" + "\n".join(
        f"55_{i}|COMPLETED|16|225" for i in range(1, 12)
    )
    expected = 4 + 11
    with patch("protein_polar.workflow.scheduler", side_effect=["", report]):
        with pytest.raises(ValueError, match="Incomplete reference jobs"):
            execute_labels(active, Executor(poll=0.001))
        for _ in range(2):
            cost = collect(active)["cost"]
            assert cost["pilot_spent_core_hours"] == pytest.approx(expected)
            assert cost["jobs_with_unknown_timing"] == 0
