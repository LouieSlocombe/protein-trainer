from pathlib import Path

import pytest

from protein_polar.fragment import fragment
from protein_polar.prepare import prepare
from protein_polar.sample import sample
from protein_polar.select import select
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
