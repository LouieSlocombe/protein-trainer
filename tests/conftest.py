from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms

from protein_polar.benchmark import benchmark
from protein_polar.config import Source
from protein_polar.demo import demo
from protein_polar.dynamics import dynamics, simulate_trial, start_frame
from protein_polar.ensemble import observe
from protein_polar.export import export, periodic, verified_model, worker
from protein_polar.fragment import fragment
from protein_polar.inference import infer
from protein_polar.prepare import prepare, prepared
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


@pytest.fixture
def mace() -> Iterator[MagicMock]:
    """Answer inference with zeros in place of a real checkpoint."""
    with (
        patch("protein_polar.inference.import_module") as loader,
        patch("protein_polar.inference.version", return_value="fixture"),
    ):
        calc = loader.return_value.mace_polar.return_value
        calc.get_potential_energy.return_value = 0.0
        calc.get_forces.side_effect = lambda atoms: np.zeros_like(atoms.positions)
        yield calc


@pytest.fixture
def study(run: Run, mace: MagicMock, mock_export: Callable[[Run, str], Path]) -> Run:
    """Complete every development stage for a foundation and one candidate."""
    run.cfg.exploration.pilot_steps_per_replica = 80
    run.cfg.exploration.rescore_stride_steps = 20
    run.cfg.exploration.drift_steps = 20
    demo(run)

    def springs(origin: np.ndarray) -> MagicMock:
        def compute(atoms: Atoms, **_: bool) -> dict[str, Any]:
            delta = atoms.positions - origin
            return {"energy": 2.5 * np.sum(delta**2), "forces": -5 * delta}

        return MagicMock(**{"compute.side_effect": compute})

    for name in ("F0", "F1"):
        mock_export(run, name)
        benchmark(run, name, None, run.out / f"{name}.model", False, "target")
        infer(run.out, name)
        dynamics(run, name, False)
        for replica in run.cfg.sampling.split_by_replica["train"]:
            case = periodic(prepared(run), start_frame(run, replica))
            model = springs(np.array(case["pos"]))
            with patch("protein_polar.dynamics.load_model", return_value=model):
                simulate_trial(run, name, replica)
        observe(run, name)
    observe(run, "classical")
    mace.get_forces.reset_mock()
    return run
