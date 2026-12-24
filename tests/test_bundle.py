import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

from protein_polar.__main__ import main
from protein_polar.bundle import pack, verify
from protein_polar.config import Experiment
from protein_polar.evaluate import blind_records, evaluate, worker
from protein_polar.storage import Run, checksum, read, rows

TERMS = {
    "schema_version": 1,
    "weights_source": "A placeholder checkpoint",
    "weights_license": "None",
    "data_license": "None",
    "limitations": "Synthetic",
    "include_weights": True,
}


def terms(run: Run, *, include: bool = True) -> Path:
    path = run.out / "terms.yaml"
    path.write_text(yaml.safe_dump({**TERMS, "include_weights": include}))
    return path


def unpack(archive: Path, destination: Path) -> Path:
    with tarfile.open(archive) as bundle:
        assert {(m.uid, m.gid, m.uname, m.mtime) for m in bundle} == {(0, 0, "", 0)}
        bundle.extractall(destination, filter="data")
    [folder] = destination.iterdir()
    return folder


def test_bundle_is_complete_without_the_run(
    study: Run, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    args = ["bundle", "--config", "config/demo.yaml", "--run-dir", str(study.out)]
    # The fixture shortens the trials, so the original settings no longer match.
    assert main([*args, "--model", "F1", "--terms", str(terms(study))]) == 1
    assert "Run inputs changed" in capsys.readouterr().err
    result = pack(study, "F1", terms(study))
    assert pack(study, "F1", terms(study))["sha256"] == result["sha256"]
    folder = unpack(Path(result["archive"]), tmp_path / "elsewhere")
    settings = Experiment.read(folder / "config/experiment.yaml")
    assert settings == study.cfg
    study.out.rename(tmp_path / "offline")

    checked = subprocess.run(
        [sys.executable, "-m", "protein_polar.bundle", "."],
        cwd=folder,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(checked.stdout)["weights_included"] is True
    subprocess.run(
        ["sha256sum", "--check", "--strict", "--quiet", "SHA256SUMS"],  # noqa: S607
        cwd=folder,
        check=True,
    )
    info = read(folder / "MANIFEST.json")
    assert info["evaluation"] is None
    assert checksum(folder / "weights/F1.model") == info["weights_sha256"]
    names = {
        "README.md",
        "run.json",
        "data/splits.json",
        "reports/decision.md",
        "models/F1/model.tmace",
        "observables/F1.json",
        "dynamics/F1/101/result.json",
    }
    assert names <= info["files"].keys()
    assert "No final evaluation exists" in (folder / "README.md").read_text()
    # Everything that mentions a local path is reported before sharing.
    assert "models/F1/request.json" in result["contain_local_paths"]
    assert "README.md" not in result["contain_local_paths"]


def test_reserved_labels_never_leave(study: Run, tmp_path: Path) -> None:
    plan = study.out / "plan.yaml"
    shutil.copy("tests/fixtures/plan.yaml", plan)
    evaluate(study, plan, evaluate(study, plan, None, False)["frozen_id"], False)
    for name in ("F0", "F1"):
        worker(study.out, name)
    evaluate(study, plan, None, False)
    blind = blind_records(study)
    folder = unpack(Path(pack(study, "F1", terms(study))["archive"]), tmp_path / "out")
    assert read(folder / "MANIFEST.json")["evaluation"]["candidate"] == "F1"
    text = "".join(p.read_text() for p in folder.rglob("*") if p.is_file())
    for job in blind:
        for key in ("sample_id", "job_id", "geometry_hash", "family_id"):
            assert job[key] not in text
        assert repr(job["REF_energy"]) not in text
    assert "blind_test" not in {
        r["split"] for r in rows(folder / "data/manifest.jsonl")
    }
    omitted = {o["name"] for o in read(folder / "MANIFEST.json")["omitted"]}
    assert {"reserved", "trajectories", "qm", "input topology"} <= omitted


def test_changes_are_detected(study: Run, tmp_path: Path) -> None:
    result = pack(study, "F1", terms(study, include=False))
    folder = unpack(Path(result["archive"]), tmp_path / "out")
    assert not (folder / "models/F1/model.tmace").exists()
    assert not (folder / "weights").exists()
    assert verify(folder)["weights_included"] is False
    extra = folder / "extra.txt"
    extra.write_text("")
    with pytest.raises(ValueError, match=r"unexpected extra\.txt"):
        verify(folder)
    extra.unlink()
    report = folder / "reports/decision.md"
    original = report.read_text()
    report.write_text(original + " ")
    with pytest.raises(ValueError, match=r"changed reports/decision\.md"):
        verify(folder)
    report.unlink()
    with pytest.raises(ValueError, match=r"missing reports/decision\.md"):
        verify(folder)
    report.write_text(original)
    # Rewriting one checksum is not enough to replace evidence.
    metrics = folder / "runs/F1/metrics.json"
    before = checksum(metrics)
    metrics.write_text(metrics.read_text().replace('"data_hash":"', '"data_hash":"0'))
    for name in ("MANIFEST.json", "SHA256SUMS"):
        path = folder / name
        path.write_text(path.read_text().replace(before, checksum(metrics)))
    with pytest.raises(ValueError, match="differs from MANIFEST"):
        verify(folder)


def test_only_current_evidence_is_released(study: Run) -> None:
    with pytest.raises(ValueError, match="Decide on data_license"):
        pack(study, "F1", Path("config/release.yaml"))
    weights = study.out / "F1.model"
    weights.write_text("other")
    with pytest.raises(ValueError, match="changed"):
        pack(study, "F1", terms(study))
    weights.write_text("F1")
    with pytest.raises(ValueError, match="Benchmark F2"):
        pack(study, "F2", terms(study))
    exported = study.out / "models/F1/model.tmace"
    exported.write_text("other")
    with pytest.raises(ValueError, match="modified TurboMACE"):
        pack(study, "F1", terms(study))
    exported.write_text("F1")
    index = study.out / "fragments/index.jsonl"
    index.write_text(index.read_text() + "\n")
    with pytest.raises(ValueError, match="Changed fragment output"):
        pack(study, "F1", terms(study))
