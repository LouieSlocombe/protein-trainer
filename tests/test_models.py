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
from protein_polar.fragment import samples
from protein_polar.inference import infer
from protein_polar.jobs import protocol_id
from protein_polar.storage import Run, digest, read, rows, save, save_rows
from protein_polar.validate import validate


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
    metrics = read(dest / "metrics.json")
    assert metrics["request_hash"] == digest(read(dest / "inference.json"))
    result = benchmark(pilot, "new", dest / "predictions.jsonl", None, False, None)
    assert result["validation"]["families"] == 1


def test_checkpoint_and_worker_identity(pilot: Run) -> None:
    dest = pilot.out / "runs/F1"
    checkpoint = pilot.out / "candidate.model"
    checkpoint.write_text("first")
    launch = benchmark(pilot, "F1", None, checkpoint, False, "target")
    request = read(dest / "inference.json")
    key = digest(request)
    assert read(dest / f"requests/{key}.json") == request
    assert Path(launch["local"]).read_text().strip().endswith(key)
    assert validate(pilot)["stale"] == ["F1"]
    predictions = mock_predictions(pilot, 0.02)
    score(pilot, "F1", predictions, request_hash=key)
    assert validate(pilot)["stale"] == []

    checkpoint.write_text("second")
    with pytest.raises(ValueError, match="changed"):
        validate(pilot)
    benchmark(pilot, "F1", None, checkpoint, False, "target")
    assert validate(pilot)["stale"] == ["F1"]
    with patch("protein_polar.inference.import_module") as loader:
        with pytest.raises(ValueError, match="changed"):
            infer(pilot.out, "F1", key)
        loader.assert_not_called()
    with pytest.raises(ValueError, match="changed"):
        score(pilot, "F1", predictions, request_hash=key)


def test_baseline_gate_and_import(pilot: Run) -> None:
    dest = pilot.out / "runs/F0"
    benchmark(pilot, "F0", None, None, False, None)
    key = digest(read(dest / "inference.json"))
    score(pilot, "F0", mock_predictions(pilot, 0.02), request_hash=key)
    assert fit(pilot, "target", None)["synthetic"]
    benchmark(pilot, "F0", None, None, False, "other-head")
    key = digest(read(dest / "inference.json"))
    with pytest.raises(ValueError, match="Rebenchmark F0"):
        fit(pilot, "target", None)
    result = benchmark(pilot, "F0", dest / "predictions.jsonl", None, False, None)
    assert "request_hash" not in result
    assert fit(pilot, "target", None)["synthetic"]
    with pytest.raises(ValueError, match="no longer active"):
        infer(pilot.out, "F0", key)


@pytest.mark.parametrize(
    "filename", ["metrics.json", "predictions.jsonl", "errors.jsonl"]
)
def test_benchmark_integrity(pilot: Run, filename: str) -> None:
    path = pilot.out / "runs/F0" / filename
    if filename == "metrics.json":
        metrics = read(path)
        metrics["validation"]["core"]["mae"] = 100.0
        save(path, metrics)
    else:
        path.write_text("")
    with pytest.raises(ValueError, match="changed"):
        validate(pilot)
    with pytest.raises(ValueError, match="changed"):
        fit(pilot, "target", None)


@pytest.mark.parametrize("overlap", ["frame_id", "family_id", "geometry"])
def test_replay_excludes_unselected_held_out_candidates(run: Run, overlap: str) -> None:
    run.cfg.sampling.split_by_replica = {
        "train": [505, 202, 303],
        "validation": [404],
        "blind_test": [101],
    }
    demo(run)
    (run.out / "reserved").rename(run.out / "offline")
    parent = next(
        r
        for r in rows(run.out / "selection/audit.jsonl")
        if r["split"] == "blind_test" and not r["selected"]
    )
    sample = samples(run, parent)[0]
    atoms = Atoms(sample["species"], positions=sample["pos"])
    atoms.info.update(
        split="replay",
        protocol_id=protocol_id(run),
        REF_energy=-1.0,
        frame_id="other_frame",
        family_id="other_family",
        sample_id="other_sample",
        charge=sample["charge"],
        spin=sample["spin"],
    )
    if overlap != "geometry":
        atoms.positions[0, 0] += 0.1
        atoms.info[overlap] = parent[overlap]
    atoms.new_array("REF_forces", np.zeros_like(atoms.positions))
    path = run.out / "replay.xyz"
    write_xyz(path, atoms, format="extxyz")
    with pytest.raises(ValueError, match="Replay overlap"):
        replay_data(run, path, protocol_id(run))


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
        sources = read(folder / "training.json")["replay_sources"]
        assert {item["frame_id"] for item in sources} == {f"rx_{i}" for i in range(4)}
        assert {item["family_id"] for item in sources} == {f"rf_{i}" for i in range(4)}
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
