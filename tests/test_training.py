from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import write as write_xyz

from protein_polar.benchmark import benchmark, score
from protein_polar.demo import demo, mock_predictions
from protein_polar.export import export
from protein_polar.fit import fit
from protein_polar.jobs import protocol_id
from protein_polar.storage import Row, Run, checksum, digest, read
from protein_polar.training import LOSSES, START, options, outcome, trained
from protein_polar.validate import validate

# Shortened from a two-epoch run of mace-torch 0.3.17.
LOG = """INFO: {start}
INFO: MACE version: 0.3.17
INFO: Using heads: ['Default']
INFO: Batch size: 2
INFO: Using Exponential Moving Average with decay: 0.999
INFO: Number of gradient updates: 12
INFO: Learning rate: {lr}, weight decay: 0.0
INFO: {loss}(energy_weight=10.000, forces_weight=10.000, magforces_weight=100.000)
INFO: Initial: head: pt_head, loss=0.1, RMSE_E_per_atom= 1.0 meV, RMSE_F= 1.0 meV / A
INFO: Initial: head: Default, loss=3.5, RMSE_E_per_atom=78.7 meV, RMSE_F=  81.6 meV / A
INFO: Epoch 0: head: Default, loss={first}, RMSE_E_per_atom=9.2 meV, RMSE_F=96.5 meV / A
INFO: Epoch 1: head: Default, loss=9.8, RMSE_E_per_atom=99.0 meV, RMSE_F=356.0 meV / A
INFO: Training complete
INFO: Loaded Stage one model from epoch 0 for evaluation
"""


def finish(run: Run, name: str, **changes: str) -> Path:
    """Leave the files of a completed MACE run beside its staged command."""
    folder = run.out / "runs" / name
    staged = options(read(folder / "training.json")["command"])
    values = {
        "start": START,
        "lr": staged["lr"],
        "loss": LOSSES[staged["loss"]],
        "first": "2.1",
    }
    log = folder / "logs" / f"{name}_run-{staged['seed']}.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("a") as stream:
        stream.write(LOG.format(**{**values, **changes}))
    (folder / "models" / f"{name}.model").write_text(name)
    return folder


@pytest.fixture
def target(run: Run) -> Row:
    demo(run)
    return {"name": fit(run, "target", None)["models"][0], "run": run}


def test_finished_run_is_benchmarked_by_name(target: Row) -> None:
    run, name = target["run"], target["name"]
    with pytest.raises(ValueError, match="not finished"):
        benchmark(run, name, None, None, False, None)
    with pytest.raises(ValueError, match="not finished"):
        export(run, name, None, None, False, False)
    folder = finish(run, name)
    benchmark(run, name, None, None, False, None)
    record = read(folder / "trained.json")
    assert record["settings"]["lr"] == pytest.approx(0.001)
    assert record["selected_epoch"] == 0
    assert record["epochs"] == 2
    assert record["foundation_validation"]["force_rmse_meV_A"] == pytest.approx(81.6)
    assert record["worse_than_foundation"] == ["force_rmse_meV_A"]
    weights = checksum(folder / "models" / f"{name}.model")
    request = read(folder / "inference.json")
    assert request["sha256"] == record["model_sha256"] == weights

    source = {"kind": "inference", "weights_sha256": weights}
    predictions = mock_predictions(run, 0.02)
    score(run, name, predictions, source=source, request_hash=digest(request))
    assert validate(run)["stale"] == []
    models = read(run.out / "reports/metrics.json")["models"]
    assert models[name]["training"]["run"] == name
    assert "training" not in models["F0"]
    export(run, name, None, None, False, False)
    assert read(run.out / f"models/{name}/request.json")["checkpoint_hash"] == weights


def test_changed_settings_and_files_are_refused(target: Row) -> None:
    run, name = target["run"], target["name"]
    folder = finish(run, name, lr="0.0001")
    with pytest.raises(ValueError, match=r"lr 0\.0001 instead of 0\.001"):
        outcome(folder)
    # Only the latest of several appended runs describes the current weights.
    finish(run, name)
    assert outcome(folder)["settings"]["lr"] == pytest.approx(0.001)
    finish(run, name, loss="UniversalLoss")
    with pytest.raises(ValueError, match="instead of weighted"):
        outcome(folder)
    finish(run, name, first="nan")
    with pytest.raises(ValueError, match="nonfinite"):
        outcome(folder)
    log = next((folder / "logs").iterdir())
    log.write_text(log.read_text().rpartition("INFO: Training complete")[0])
    with pytest.raises(ValueError, match="Unfinished"):
        outcome(folder)
    finish(run, name)
    (folder / "train.xyz").write_text("")
    with pytest.raises(ValueError, match=r"train\.xyz changed"):
        outcome(folder)


def test_multihead_run_selects_the_target_head(target: Row) -> None:
    run = target["run"]
    atoms = Atoms("HH", positions=[[0.0, 0, 0], [0.7, 0, 0]])
    atoms.info.update(
        charge=0,
        spin=1,
        split="replay",
        protocol_id=protocol_id(run),
        REF_energy=-1.0,
        **{f"{key}_id": f"replay_{key}" for key in ("sample", "frame", "family")},
    )
    atoms.new_array("REF_forces", np.zeros((2, 3)))
    replay = run.out / "replay.xyz"
    write_xyz(replay, atoms, format="extxyz")
    name = fit(run, "multihead", replay)["models"][0]
    folder = finish(run, name)
    assert trained(run, name) == (folder / f"models/{name}.model", "Default")
    benchmark(run, name, None, None, False, None)
    assert read(folder / "inference.json")["head"] == "Default"
    assert trained(run, "F0") is None
