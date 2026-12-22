from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from ase.io import iread
from ase.io import write as write_xyz

from protein_polar.benchmark import EV_KCAL_MOL, benchmark, development, score
from protein_polar.demo import demo, mock_predictions
from protein_polar.fit import fit, replay_data
from protein_polar.inference import infer
from protein_polar.storage import Run, read, save_rows


@pytest.fixture
def pilot(run: Run) -> Run:
    demo(run)
    return run


def test_matched_errors(pilot: Run) -> None:
    pred = mock_predictions(pilot, 0.02)
    for i, p in enumerate(pred):
        if i % 4 == 3:
            p["energy_eV"] += 0.01
    result = score(pilot, "custom", pred)["validation"]
    assert result["gaps"]["mae"] == pytest.approx(0.025 * EV_KCAL_MOL)
    assert result["shift"]["signed"] == pytest.approx(0.01 * EV_KCAL_MOL)
    assert result["core"]["mae"] == pytest.approx(0.02)
    assert result["caps"]["p95"] == pytest.approx(0.02)
    assert result["force_change"]["mae"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="exactly"):
        score(pilot, "bad", pred[:-1])
    pred[0]["geometry_hash"] = "different"
    with pytest.raises(ValueError, match="Misaligned"):
        score(pilot, "bad", pred)
    items = development(pilot)
    items[0]["split"] = "blind_test"
    save_rows(pilot.out / "data/manifest.jsonl", items)
    with pytest.raises(ValueError, match="partition"):
        development(pilot)


def test_inference_and_import(pilot: Run) -> None:
    with pytest.raises(ValueError, match="checkpoint"):
        benchmark(pilot, "F1", None, None, False, None)
    dest = pilot.out / "runs/F0-L"
    assert benchmark(pilot, "F0-L", None, None, False, None)["tasks"] == 1
    assert read(dest / "inference.json")["checkpoint"] == "polar-1-l"
    with (
        patch("protein_polar.inference.import_module") as loader,
        patch("protein_polar.inference.version", return_value="fixture"),
    ):
        calc = loader.return_value.mace_polar.return_value
        calc.get_potential_energy.return_value = 0.0
        calc.get_forces.side_effect = lambda atoms: np.zeros_like(atoms.positions)
        infer(pilot.out, "F0-L")
        assert calc.get_forces.call_count == 16
    result = benchmark(pilot, "new", dest / "predictions.jsonl", None, False, None)
    assert result["validation"]["families"] == 1


def test_replay_and_training(pilot: Run) -> None:
    train = development(pilot)
    protocol = train[0]["protocol_id"]
    replay = pilot.out / "independent.xyz"
    records = []
    for i in range(4):
        info = {
            "charge": 0,
            "spin": 1,
            "sample_id": f"r_{i}",
            "family_id": f"rf_{i}",
            "frame_id": f"rx_{i}",
            "split": "replay",
            "protocol_id": protocol,
            "REF_energy": -1.0,
        }
        atoms = Atoms(
            "HH", positions=[[0.0, 0, 0], [0.7 + 0.05 * i, 0.0, 0.0]], info=info
        )
        atoms.new_array("REF_forces", np.zeros((2, 3)))
        records.append(atoms)
    write_xyz(replay, records, format="extxyz")
    base = fit(pilot, "target", None, committee=True, smoke=True)
    assert len(base["commands"]) == 4
    assert "--max_num_epochs=2" in base["commands"][0]
    mixed = fit(pilot, "mixed", replay)["commands"][0]
    multi = fit(pilot, "multihead", replay)["commands"][0]
    assert "--multiheads_finetuning=True" in multi
    assert "--multiheads_finetuning=False" in mixed
    assert "--lr=0.0001" in mixed
    files = []
    for cmd, count in ((mixed, 16), (multi, 12)):
        folder = Path(
            next(a.split("=", 1)[1] for a in cmd if a.startswith("--work_dir"))
        )
        assert len(list(iread(folder / "train.xyz"))) == count
        files.append((folder / "valid.xyz").read_bytes())
        assert "blind" not in " ".join(cmd)
    assert files[0] == files[1]
    assert any(a.startswith("--pt_train_file=") for a in multi)
    records[0].info["frame_id"] = train[0]["frame_id"]
    write_xyz(replay, records)
    with pytest.raises(ValueError, match="overlap"):
        replay_data(pilot, replay, protocol)
    with pytest.raises(ValueError, match="replay"):
        fit(pilot, "mixed", None)
