from pathlib import Path

import pytest

from protein_polar.config import Source
from protein_polar.fragment import fragment
from protein_polar.prepare import prepare
from protein_polar.sample import sample
from protein_polar.select import select
from protein_polar.solvate import solvate
from protein_polar.source import ingest
from protein_polar.storage import Run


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
