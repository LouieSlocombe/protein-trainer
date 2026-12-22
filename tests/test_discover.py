import numpy as np
import pytest

from protein_polar.discover import Discovery
from protein_polar.fragment import check_bonds, family, samples
from protein_polar.geometry import image
from protein_polar.prepare import prepared
from protein_polar.select import select
from protein_polar.storage import Row, Run, read, rows


def test_automatic_sites(smoke: Run) -> None:
    state = prepared(smoke)
    coords = read(smoke.out / "system/coordinates.json")
    frame: Row = {
        "frame_id": "frame",
        "frame_index": 0,
        "replica": 101,
        "split": "train",
        "time_ps": 0,
        "pos": np.asarray(coords["positions_nm"]) * 10,
        "cell": np.asarray(coords["box_nm"]) * 10,
    }
    discover = Discovery(smoke, state)
    sites = list(discover.sites(frame))
    assert {"backbone", "packing", "hydration"} <= {s["category"] for s in sites}
    water = next(s for s in sites if s["name"].startswith("water-"))
    # Moving this molecule by a whole box must preserve its contact and geometry.
    before = image(frame, state, water["core"][0])
    frame["pos"][water["core"][1:]] += frame["cell"][0]
    assert water in list(discover.sites(frame))
    np.testing.assert_allclose(image(frame, state, water["core"][0]), before, atol=1e-8)
    first = family(smoke, state, frame, water)
    assert first == family(smoke, state, frame, water)
    for geom in first["samples"]:
        assert "X" not in geom["species"]
        assert len(geom["core_indices"]) == 4
    smoke.cfg.fragments.residues = ["A:2"]
    assert Discovery(smoke, state).centers == [1]
    smoke.cfg.fragments.residues = ["A:200"]
    with pytest.raises(ValueError, match="Unknown protein residue"):
        Discovery(smoke, state)


def test_salt_and_protected_contacts(run: Run) -> None:
    state: Row = {
        "groups": [
            {
                "kind": "peptide",
                "atoms": {"N": 0, "CA": 1, "C": 2, "O": 3, "CB": 4, "NZ": 5},
                "charge": 1,
            },
            {
                "kind": "peptide",
                "atoms": {"N": 6, "CA": 7, "C": 8, "O": 9, "CB": 10, "OD1": 11},
                "charge": -1,
            },
            {"kind": "ion", "atoms": {"CL": 12}, "charge": -1},
        ],
        "elements": ["N", "C", "C", "O", "C", "N", "N", "C", "C", "O", "C", "O", "Cl"],
        "bonds": [
            [0, 1],
            [1, 2],
            [2, 3],
            [1, 4],
            [4, 5],
            [6, 7],
            [7, 8],
            [8, 9],
            [7, 10],
            [10, 11],
        ],
        "protected": [],
    }
    xyz = np.zeros((13, 3))
    xyz[6:11] = [9, 0, 0]
    xyz[5], xyz[11], xyz[12] = [1, 1, 0], [4, 1, 0], [-2, 1, 0]
    sites = list(Discovery(run, state).contacts(0, xyz, np.eye(3) * 30))
    assert any(s["name"] == "salt-5-11" and s["moving"] == [5] for s in sites)
    assert any(s["moving"] == [12] and "translation" in s for s in sites)
    state["protected"] = [[0, 1]]
    assert all(s["category"] != "packing" for s in Discovery(run, state).torsions(0))
    state["bonds"].append([5, 0])
    assert not Discovery(run, state).branch(1, 4)


def test_hydrogen_bond_direction_and_chirality(run: Run) -> None:
    state: Row = {
        "groups": [
            {
                "kind": "peptide",
                "atoms": {"N": 0, "CA": 1, "C": 2, "CB": 3, "H": 4},
                "charge": 0,
            },
            {"kind": "peptide", "atoms": {"O": 5}, "charge": 0},
        ],
        "elements": ["N", "C", "C", "C", "H", "O"],
        "protected": [],
        "bonds": [[0, 1], [1, 2], [1, 3], [0, 4]],
    }
    discovery = Discovery(run, state)
    coords = np.array(
        [
            [1.4, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.4, 0.0],
            [0.0, 0.0, 1.5],
            [2.4, 0.0, 0.0],
            [4.4, 0.0, 0.0],
        ]
    )
    assert discovery.classify(0, 5, 3, coords) == "hbond"
    coords[5] = [1.4, 3.0, 0.0]
    assert discovery.classify(0, 5, 3, coords) is None
    reflected = coords.copy()
    reflected[3, 2] *= -1
    with pytest.raises(ValueError, match="chirality"):
        check_bonds(state, {0}, coords, reflected)
    reflected[3, 2] *= 2
    with pytest.raises(ValueError, match="stretches"):
        check_bonds(state, {0}, coords, reflected)
    state["bonds"].append([4, 2])
    with pytest.raises(ValueError, match="valence"):
        check_bonds(state, {0}, coords, coords)


def test_quota_reallocation(pool: Run) -> None:
    pool.cfg.fragments.quotas = {"target": 1}
    with pytest.raises(ValueError, match="Insufficient candidates"):
        select(pool)
    report = read(pool.out / "selection/availability.json")
    assert report["101"]["shortfall"] == {"target": 1}
    pool.cfg.fragments.shortfall = "redistribute"
    assert select(pool)["labels"] == 20
    selected = list(rows(pool.out / "selection/round_00.jsonl"))
    assert [item["replica"] for item in selected] == pool.cfg.sampling.seeds
    assert all(len(samples(pool, item)) == 4 for item in selected)
