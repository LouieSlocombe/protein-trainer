from pathlib import Path

import pytest

from protein_polar.storage import Run


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run.open(Path("config/demo.yaml"), tmp_path / "demo", 101)
