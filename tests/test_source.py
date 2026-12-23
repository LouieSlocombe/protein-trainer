from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import gemmi
import pytest

from protein_polar.__main__ import main
from protein_polar.config import Source
from protein_polar.source import choose, ingest, obtain
from protein_polar.storage import Run, read

PEPTIDE = Path("tests/fixtures/peptide.pdb")


def test_source_equivalence_and_resume(tmp_path: Path) -> None:
    local, remote = tmp_path / "from_file", tmp_path / "from_rcsb"
    cfg = ["source", "--run-dir", str(remote)]
    assert main(["source", "--pdb", str(PEPTIDE), "--run-dir", str(local)]) == 0
    data = gemmi.read_structure(str(PEPTIDE))
    data.setup_entities()
    cif = data.make_mmcif_document().as_string().encode()
    with patch("protein_polar.source.urlopen") as fetch:
        fetch.return_value.__enter__.return_value.read.return_value = cif
        assert main([*cfg, "--pdb-id", "1ABC", "--dry-run"]) == 0
        assert not remote.exists()
        fetch.assert_not_called()
        assert main([*cfg, "--pdb-id", "1ABC"]) == 0
        assert main(cfg) == 0
        fetch.assert_called_once_with(
            "https://files.rcsb.org/download/1abc.cif", timeout=30
        )
    assert (remote / "source/original.cif").read_bytes() == cif
    assert read(remote / "source/origin.json")["model"] == 1
    positions = [
        [
            (a.atom.pos.x, a.atom.pos.y, a.atom.pos.z)
            for a in gemmi.read_structure(str(root / "source/selected.cif"))[0].all()
        ]
        for root in (remote, local)
    ]
    assert positions[0] == positions[1]
    assert main([*cfg, "--pdb-id", "1ABC", "--assembly", "deposited"]) == 1
    (remote / "source/original.cif").write_text("changed")
    assert main(cfg) == 1


def test_bad_sources(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="one local"):
        Source(pdb_id="1ABC", file="also.pdb")
    with pytest.raises(ValueError, match=r"coordinates|Malformed"):
        choose(b"not a protein", Source(file="bad.pdb"))
    with pytest.raises(ValueError, match="chain"):
        choose(PEPTIDE.read_bytes(), Source(file="a", chains=["Z"]))
    with pytest.raises(ValueError, match="assembly"):
        choose(PEPTIDE.read_bytes(), Source(file="a", assembly="42"))
    with pytest.raises(ValueError, match="model"):
        choose(PEPTIDE.read_bytes(), Source(file="a", model=3))
    with pytest.raises(ValueError, match="Provide"):
        ingest(Run.open(Path("config/protein.yaml"), tmp_path, 1))
    for error in [
        HTTPError("url", 404, "missing", Message(), None),
        URLError("offline"),
    ]:
        with (
            patch("protein_polar.source.urlopen", side_effect=error),
            pytest.raises(ValueError, match="RCSB"),
        ):
            obtain(tmp_path, Source(pdb_id="1ABC"))
        if isinstance(error, HTTPError):
            assert error.closed


def test_assembly_and_model() -> None:
    data = PEPTIDE.read_bytes()
    models = (
        b"MODEL        1\n"
        + data[:-4]
        + b"ENDMDL\nMODEL        2\n"
        + data[:-4]
        + b"ENDMDL\nEND\n"
    )
    with pytest.raises(ValueError, match="structure-model"):
        choose(models, Source(file="a"))
    st, meta = choose(models, Source(file="a", model=2, chains=["A"]))
    assert len(st) == 1
    assert meta["model"] == 2
    header = b"""REMARK 350 BIOMOLECULE: 1
REMARK 350 APPLY THE FOLLOWING TO CHAINS: A
REMARK 350   BIOMT1   1  1.000000  0.000000  0.000000        5.00000
REMARK 350   BIOMT2   1  0.000000  1.000000  0.000000        0.00000
REMARK 350   BIOMT3   1  0.000000  0.000000  1.000000        0.00000
"""
    st, meta = choose(header + data, Source(file="a", assembly="1"))
    assert st[0][0][0][0].pos.x == pytest.approx(10.75)
