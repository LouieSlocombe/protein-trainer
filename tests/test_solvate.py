from pathlib import Path

import numpy as np
import pytest
from openmm import XmlSerializer, app

from protein_polar.config import Source
from protein_polar.prepare import prepared
from protein_polar.solvate import solvate
from protein_polar.source import ingest
from protein_polar.storage import Run, read


def test_opc_round_trip(raw: Run) -> None:
    ingest(raw)
    report = solvate(raw)
    assert report == solvate(raw)
    assert report["salt_pairs"] > 0
    assert report["salt_M"] == pytest.approx(
        report["salt_pairs"] / (0.602214076 * np.linalg.det(report["box_nm"]))
    )
    assert report["charge"] == report["solute_charge"] == 0
    assert report["waters"] == report["virtual_sites"] > 0
    folder = raw.out / "system"
    system = XmlSerializer.deserialize((folder / "system.xml").read_text())
    state = prepared(raw)
    assert state["sites"] == []
    assert state["map_hash"] == report["map_hash"]
    n = system.getNumParticles()
    assert n == app.PDBxFile(str(raw.inputs["topology"])).topology.getNumAtoms()
    assert n == len(state["elements"]) == len(state["source_indices"])
    assert [i for i in range(n) if system.isVirtualSite(i)] == state["virtual_sites"]
    pos = np.asarray(read(folder / "coordinates.json")["positions_nm"])
    for group in state["groups"]:
        if group["kind"] == "water":
            atoms = group["atoms"]
            for name in ("H1", "H2"):
                assert np.linalg.norm(
                    pos[atoms["O"]] - pos[atoms[name]]
                ) == pytest.approx(0.0872433, abs=1e-6)
    (folder / "system.xml").write_text("changed")
    with pytest.raises(ValueError, match="Changed solvation"):
        solvate(raw)


@pytest.mark.parametrize("neutralize", [True, False])
def test_charged_peptide(raw: Run, tmp_path: Path, neutralize: bool) -> None:
    peptide = Path("tests/fixtures/peptide.pdb").read_text()
    path = tmp_path / "acid.pdb"
    path.write_text(
        "\n".join(
            line.replace("SER", "ASP")
            for line in peptide.splitlines()
            if " OG " not in line
        )
    )
    raw.set_source(Source(file=str(path)))
    raw.cfg.solvent.neutralize = neutralize
    raw.cfg.solvent.water_xml = "amber19/tip3p.xml"
    raw.cfg.solvent.positive_ion = "K+"
    ingest(raw)
    result = solvate(raw)
    assert result["solute_charge"] == -1
    assert result["charge"] == -1 + int(neutralize)
    assert result["counterions"] == {"K+": int(neutralize), "Cl-": 0}
    assert not result["virtual_sites"]
    assert sum(g["charge"] for g in prepared(raw)["groups"]) == result["charge"]


def test_crystallographic_water_mapping(raw: Run, tmp_path: Path) -> None:
    path = tmp_path / "wet.pdb"
    peptide = Path("tests/fixtures/peptide.pdb").read_text()
    oxygen = (
        "HETATM   29  O   HOH B   4      10.100   9.850   0.250  1.00  0.00           O"
    )
    path.write_text(peptide.replace("END", oxygen + "\nEND"))
    raw.set_source(Source(file=str(path)))
    ingest(raw)
    solvate(raw)
    state = prepared(raw)
    water = state["groups"][3]["atoms"]
    assert state["residue_ids"][3] == "B:4"
    assert state["source_indices"][water["O"]] == 15
    assert water["M"] in state["virtual_sites"]
    assert state["source_indices"][water["M"]] is None
