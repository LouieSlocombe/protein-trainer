import json
from pathlib import Path

import pytest
import yaml
from ase import Atoms
from ase.io import read as read_xyz

from protein_polar.__main__ import main
from protein_polar.config import Experiment
from protein_polar.prepare import State, electrons, prepare, prepared, verify
from protein_polar.storage import Run, read, rows, save_rows


def test_read_only(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["label", "--run-dir", str(run.out), "--dry-run"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["preflight_jobs"] == 12
    assert info["labels_by_split"] == {"train": 144, "validation": 48, "blind_test": 48}
    assert not run.out.exists()


def test_run(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["prepare", "--config", "config/demo.yaml", "--run-dir", str(run.out)]
    assert main(args) == 0
    assert main(args) == 0
    assert len(read(run.out / "run.json")["identity"]["inputs"]) == 7
    assert prepared(run)["virtual_sites"] == [31]
    assert main([*args, "--seed", "202"]) == 1
    assert "inputs changed" in capsys.readouterr().err


def test_config(run: Run) -> None:
    s = run.cfg.model_dump(by_alias=True)
    assert run.cfg.sampling.split(101) == "train"
    with pytest.raises(ValueError, match="Unknown replica"):
        run.cfg.sampling.split(1)
    s["sampling"]["split_by_replica"]["train"].append(505)
    s["fragments"]["heavy_atom_cutoffs_A"].reverse()
    s["fit"]["member_seeds"] = [1, 1]
    s["exploration"]["selection_fraction"]["random"] = 0.8
    with pytest.raises(ValueError, match="partition") as errors:
        Experiment.model_validate(s)
    assert "radii" in str(errors.value)
    assert "fractions" in str(errors.value)
    s = run.cfg.model_dump(by_alias=True)
    s["fragments"]["quotas"]["backbone"] = 1
    with pytest.raises(ValueError, match="quotas"):
        Experiment.model_validate(s)
    s = run.cfg.model_dump(by_alias=True)
    s["reference"]["max_accepted_pilot_labels"] = 19
    with pytest.raises(ValueError, match="budget"):
        Experiment.model_validate(s)
    s["reference"]["max_accepted_pilot_labels"] = 20
    s["fit"]["member_seeds"] = [1, 1]
    with pytest.raises(ValueError, match="distinct"):
        Experiment.model_validate(s)


def test_map(run: Run) -> None:
    prepare(run)
    state = State.model_validate(yaml.safe_load(run.inputs["state"].read_text()))
    for key, value, match in [
        ("virtual_sites", [], "Virtual"),
        ("charge", 0, "charges"),
        ("groups", [], "residue"),
        ("topology_sha256", "wrong", "hash"),
        ("protected", [[0, 10]], "protected"),
        ("sites", state.sites * 2, "Duplicate"),
    ]:
        bad = state.model_copy(update={key: value})
        with pytest.raises(ValueError, match=match):
            verify(bad, run.inputs["topology"])
    state.sites[0].moving = [31]
    with pytest.raises(ValueError, match="core"):
        verify(state, run.inputs["topology"])
    state.groups[1].atoms["CA"] = 2
    with pytest.raises(ValueError, match="Atom map"):
        verify(state, run.inputs["topology"])


def test_charged_round_trip(tmp_path: Path) -> None:
    ion = Atoms("Na", info={"charge": 1, "spin": 1, "sample_id": "charged"})
    path = tmp_path / "ion.xyz"
    ion.write(path, format="extxyz")
    atoms = read_xyz(path)
    assert isinstance(atoms, Atoms)
    assert atoms.info == ion.info
    assert not atoms.pbc.any()
    assert electrons(["Na"], 1, 1) == 10
    with pytest.raises(ValueError, match="electron"):
        electrons(["Na"], 0, 1)


def test_atomic_rows(tmp_path: Path) -> None:
    path = tmp_path / "test.jsonl"
    save_rows(path, [{"a": 1}])
    with pytest.raises(ValueError, match="JSON"):
        save_rows(path, [{"a": 2}, {"b": float("inf")}])
    assert list(rows(path)) == [{"a": 1}]
    path.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        list(rows(path))
