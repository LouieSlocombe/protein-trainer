from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from protein_polar.benchmark import score
from protein_polar.demo import demo, fixture_batch, mock_predictions
from protein_polar.explore import acquire, explore, force_disagreement, predict, quotas
from protein_polar.export import (
    agreement,
    comparison_panel,
    export,
    verified_model,
    worker,
)
from protein_polar.fit import fit
from protein_polar.label import Budget, label
from protein_polar.pipeline import initialize
from protein_polar.storage import Run, read, rows, save_rows


def test_known_disagreement_and_quotas(run: Run) -> None:
    np.testing.assert_allclose(force_disagreement([[[1, 0, 0]], [[1, 6, 8]]]), [5])
    with pytest.raises(ValueError, match="two aligned"):
        force_disagreement(np.ones((1, 2, 3)))
    with pytest.raises(ValueError, match="finite"):
        force_disagreement(np.full((2, 2, 3), np.nan))
    fractions = {str(k): v for k, v in run.cfg.exploration.selection_fraction.items()}
    assert quotas(fractions, 25, 1) == {"disagreement": 13, "diversity": 7, "random": 5}
    assert quotas(fractions, 25, 2) == {"disagreement": 12, "diversity": 8, "random": 5}
    run.cfg.exploration.labels_per_round = 100
    chosen = acquire(
        run,
        [
            {"features": [i], "fragment_class": "hydration", "disagreement": i}
            for i in range(30)
        ],
        [{"features": [0]}],
        1,
    )
    assert chosen[0]["features"] == [29]
    assert len({r["disagreement"] for r in chosen}) == 25


def mock_export(run: Run, name: str) -> Path:
    directory = run.out / "models" / name
    checkpoint = run.out / f"{name}.model"
    checkpoint.write_text(name)
    export(run, name, checkpoint, "target", True, False)
    request = read(directory / "request.json")
    assert "--head" in request["command"]
    assert "--polar-pair-repulsion" in request["command"]
    assert 31 not in request["panel"][-1]["source_atom_indices"]
    with (
        patch("protein_polar.export.subprocess.run"),
        patch("protein_polar.export.import_module"),
        patch("protein_polar.export.version", return_value="fixture"),
        patch("protein_polar.export.agreement", return_value={"passed": True}),
    ):
        (directory / "model.tmace").write_text(name)
        worker(directory)
    assert verified_model(directory).name == "model.tmace"
    return directory


def test_export_checks(run: Run) -> None:
    demo(run)
    panel = comparison_panel(run)
    a, b = MagicMock(), MagicMock()
    a.get_forces.side_effect = lambda atoms: np.zeros_like(atoms.positions)
    a.get_potential_energy.return_value = 0.0
    charges = [{"charges": [p["charge"]]} for p in panel]
    b.compute.side_effect = lambda atoms, **_: {
        "energy": 0.0,
        "forces": np.zeros_like(atoms.positions),
        "charges": [atoms.info["charge"]],
    }
    a.results = {"charges": [0.0]}
    assert not agreement(a, b, panel)["passed"]
    for p, c in zip(panel, charges, strict=True):
        p["charge"] = 0
        assert c["charges"][0] in (0, 1)
    assert agreement(a, b, panel)["passed"]
    path = mock_export(run, "one")
    (path / "model.tmace").write_text("modified")
    with pytest.raises(ValueError, match="modified"):
        verified_model(path)


def test_acquire_label_refit(run: Run) -> None:
    demo(run)
    valid = (run.out / "data/valid.xyz").read_bytes()
    reserved = (run.out / "reserved/blind.xyz").read_bytes()
    names = ["one", "two"]
    for name in names:
        mock_export(run, name)
    assert explore(run, 1, names)["tasks"] == 2
    directory = run.out / "rounds/round_01"
    with patch("protein_polar.explore.load_model") as load:
        for name in names:
            load.return_value.compute.side_effect = lambda atoms, **_: np_result(
                atoms.positions
            )
            predict(directory, name)
    path = directory / "one.forces.jsonl"
    forces = list(rows(path))
    original = forces[0]["map_hash"]
    forces[0]["map_hash"] = "wrong"
    save_rows(path, forces)
    with pytest.raises(ValueError, match="mismatch"):
        explore(run, 1, names, acquiring=True)
    forces[0]["map_hash"] = original
    for item in forces:
        item["forces"] = (np.array(item["forces"]) + 0.01).tolist()
    save_rows(path, forces)
    assert explore(run, 1, names, acquiring=True)["labels"] == 4
    assert (directory / "calibration.json").is_file()
    initialize(run, "label")
    selected = run.out / "selection/round_01.jsonl"
    original = selected.read_text()
    selected.write_text(original.replace('"features"', '"renamed"', 1) + " ")
    with pytest.raises(ValueError, match="Changed round_01 output"):
        initialize(run, "label")
    selected.write_text(original)
    with pytest.raises(ValueError, match="already acquired"):
        explore(run, 1, names, acquiring=True)
    assert label(run, round_id=1, budget=Budget(1))["pending"] == 4
    assert fixture_batch(run, 1)["accepted"] == 24
    with pytest.raises(ValueError, match="Rebenchmark"):
        fit(run, "target", None)
    score(run, "F0", mock_predictions(run, 0.03), source={"kind": "synthetic"})
    assert fit(run, "target", None)["variant"] == "F1"
    assert (run.out / "data/valid.xyz").read_bytes() == valid
    assert (run.out / "reserved/blind.xyz").read_bytes() == reserved
    assert all(
        r["split"] == "train" for r in rows(run.out / "selection/round_01.jsonl")
    )


def np_result(pos: object) -> dict[str, object]:
    return {"forces": np.zeros_like(np.array(pos))}
