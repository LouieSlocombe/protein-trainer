from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest

from protein_polar.config import Source
from protein_polar.export import export, verified_model, worker
from protein_polar.fragment import fragment
from protein_polar.prepare import prepare
from protein_polar.sample import sample
from protein_polar.select import select
from protein_polar.solvate import solvate
from protein_polar.source import ingest
from protein_polar.storage import Run, read


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run.open(Path("config/demo.yaml"), tmp_path / "demo", 101)


@pytest.fixture
def pool(run: Run) -> Run:
    run.initialize()
    for stage in (prepare, sample, fragment, select):
        stage(run)
    return run


@pytest.fixture
def raw(tmp_path: Path) -> Run:
    run = Run.open(Path("config/protein.yaml"), tmp_path / "work", 101)
    run.set_source(Source(file="tests/fixtures/peptide.pdb"))
    return run


@pytest.fixture
def smoke(tmp_path: Path) -> Run:
    run = Run.open(Path("config/smoke.yaml"), tmp_path / "smoke", 101)
    run.set_source(Source(file="tests/fixtures/peptide.pdb"))
    ingest(run)
    solvate(run)
    return run


@pytest.fixture
def stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "standin"
    path.write_text(
        "#!/usr/bin/env python3\n" + Path("tests/fixtures/standin.py").read_text()
    )
    path.chmod(0o700)
    monkeypatch.setenv("ORCA_EXE", str(path))
    for name in (
        "SLURM_TMPDIR",
        "SLURM_JOB_NUM_NODES",
        "SLURM_NTASKS",
        "SLURM_CPUS_PER_TASK",
        "SLURM_MEM_PER_CPU",
        "SLURM_MEM_PER_NODE",
        "ORCA_NPROCS",
        "ORCA_MAXCORE_MB",
    ):
        monkeypatch.delenv(name, raising=False)
    return path


@pytest.fixture
def mock_export() -> Callable[[Run, str], Path]:
    """Pass a placeholder checkpoint through the real export worker."""

    def mocked(run: Run, name: str) -> Path:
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

    return mocked
