from pathlib import Path

import pytest

from protein_polar.config import Source
from protein_polar.repair import repair
from protein_polar.source import ingest
from protein_polar.storage import Run

PEPTIDE = Path("tests/fixtures/peptide.pdb").read_text()


def raw_run(tmp_path: Path, text: str = PEPTIDE) -> Run:
    path = tmp_path / "input.pdb"
    path.write_text(text)
    run = Run.open(Path("config/protein.yaml"), tmp_path / "work", 101)
    run.set_source(Source(file=str(path)))
    return run


def test_repair_missing(tmp_path: Path) -> None:
    text = "\n".join(line for line in PEPTIDE.splitlines() if " OG " not in line)
    run = raw_run(tmp_path, text)
    ingest(run)
    report = repair(run)
    assert report == repair(run)
    assert report["repaired"] == ["A:2/OG"]
    assert report["group_charges"] == [1, 0, -1]
    assert report["source_atom_indices"].count(None) == 14
    assert (run.out / "system/preparation.md").exists()


def test_disulfide(tmp_path: Path) -> None:
    run = raw_run(tmp_path, Path("tests/fixtures/disulfide.pdb").read_text())
    ingest(run)
    report = repair(run)
    assert set(report["disulfides"][0]) == {"A:2", "B:2"}
    assert report["templates"].count("CYX") == 2


def test_altloc_and_insertion(tmp_path: Path) -> None:
    line = next(line for line in PEPTIDE.splitlines() if " OG " in line)
    alt = (
        line.replace("OG  SER", "OG ASER").replace("1.00", "0.40")
        + "\n"
        + line.replace("OG  SER", "OG BSER").replace("1.00", "0.60")
    )
    run = raw_run(
        tmp_path, PEPTIDE.replace(line, alt).replace("SER A   2 ", "SER A   2A")
    )
    ingest(run)
    report = repair(run)
    assert report["altlocs"] == {"A:2A": "B"}
    assert "A:2A" in report["residues"]


@pytest.mark.parametrize(
    ("structure", "match"),
    [
        (PEPTIDE.replace("SER", "LIG"), "Unsupported LIG at A:2"),
        (PEPTIDE.replace("8.550", "5.550"), "Backbone gap"),
        (
            "\n".join(line for line in PEPTIDE.splitlines() if "CA  SER" not in line),
            "backbone",
        ),
        (Path("tests/fixtures/topology.pdb").read_text(), "Unsupported NA"),
    ],
)
def test_rejections(tmp_path: Path, structure: str, match: str) -> None:
    run = raw_run(tmp_path, structure)
    ingest(run)
    with pytest.raises(ValueError, match=match):
        repair(run)


def test_explicit_exclusion(tmp_path: Path) -> None:
    run = raw_run(tmp_path, Path("tests/fixtures/topology.pdb").read_text())
    run.cfg.preparation.remove_residues = ["A:5"]
    run.cfg.preparation.retain_waters = False
    ingest(run)
    result = repair(run)
    assert sorted(result["removed"]) == ["A:4 HOH", "A:5 NA"]
    assert result["waters"] == 0
