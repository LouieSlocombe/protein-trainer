from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from protein_polar.prepare import prepared
from protein_polar.sample import frames, sample
from protein_polar.simulate import checkpoint, simulate
from protein_polar.storage import Run, read, save
from protein_polar.workflow import ACCOUNTING_POLLS, wait_for_array


def test_cpu_restart(smoke: Run) -> None:
    def interrupt(*args: Any) -> None:
        if args[-1]["frames"] == 2:
            raise InterruptedError
        checkpoint(*args)

    with (
        patch("protein_polar.simulate.checkpoint", side_effect=interrupt),
        pytest.raises(InterruptedError),
    ):
        simulate(smoke, 101)
    assert not smoke.complete("simulation_101")
    data = prepared(smoke)
    first = next(frames(smoke, data, 101))
    report = simulate(smoke, 101)
    assert report == simulate(smoke, 101)
    assert report["map_hash"] == data["map_hash"]
    assert report["time_ps"] == pytest.approx(0.008)
    assert report["equilibration"][-1]["phase"] == "equilibrate"
    restored = list(frames(smoke, data, 101))
    assert restored[0] == first
    assert [r["time_ps"] for r in restored] == [0.004, 0.008]
    assert np.asarray(first["cell"]) == pytest.approx(
        np.asarray(read(smoke.out / "system/coordinates.json")["box_nm"]) * 10
    )
    water = next(g["atoms"] for g in data["groups"] if g["kind"] == "water")
    xyz = np.asarray(first["pos"])
    assert np.linalg.norm(xyz[water["O"]] - xyz[water["H1"]]) == pytest.approx(
        0.872433, abs=1e-4
    )
    counts = sample(smoke)
    assert counts == sample(smoke)
    assert counts["frames"] == {str(s): 2 for s in smoke.cfg.sampling.seeds}
    assert {
        next(frames(smoke, data, s))["split"] for s in smoke.cfg.sampling.seeds
    } == {"train", "validation", "blind_test"}
    assert (
        len(
            {next(frames(smoke, data, s))["frame_id"] for s in smoke.cfg.sampling.seeds}
        )
        == 5
    )


def test_schedule(raw: Run) -> None:
    cfg = raw.cfg.sampling
    assert cfg.schedule() == (5000, 500)
    cfg.timestep_fs = 3
    with pytest.raises(ValueError, match="integral steps"):
        cfg.schedule()


def test_reconcile_scheduler(tmp_path: Path) -> None:
    save(tmp_path / "submission.json", {"slurm_id": "123;cluster", "tasks": 2})
    with (
        patch(
            "protein_polar.workflow.scheduler",
            side_effect=["", *["123_0|COMPLETED"] * ACCOUNTING_POLLS],
        ),
        pytest.raises(ValueError, match="Unconfirmed"),
    ):
        wait_for_array(tmp_path, 0.001)
    assert not (tmp_path / "finished.json").exists()
    late = "123_0|COMPLETED|4|900\n123_1|CANCELLED by 1000||"
    with patch(
        "protein_polar.workflow.scheduler",
        side_effect=["RUNNING", "", "123_0|COMPLETED|4|900\n123_1|RUNNING|4|5", late],
    ) as query:
        result = wait_for_array(tmp_path, 0.001)
        assert result["states"]["123_1"] == "CANCELLED"
        assert result["usage"] == {"123_0": {"cores": 4, "elapsed_s": 900}}
        assert wait_for_array(tmp_path, 0.001) == result
        assert query.call_count == 4
