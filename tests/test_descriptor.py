"""Check which local coordinates the selection descriptor responds to."""

from contextlib import suppress
from copy import deepcopy

import numpy as np
import pytest

from protein_polar.discover import Discovery
from protein_polar.fragment import DESCRIPTOR, descriptor, family
from protein_polar.geometry import Array, image, rotate, torsions
from protein_polar.jobs import jobs
from protein_polar.label import label
from protein_polar.pipeline import select_families
from protein_polar.prepare import prepared
from protein_polar.select import select
from protein_polar.storage import Row, Run, read, rows, save_rows


def named(values: list[float]) -> dict[str, float]:
    return dict(zip(DESCRIPTOR, values, strict=True))


@pytest.fixture
def frame(smoke: Run) -> Row:
    coords = read(smoke.out / "system/coordinates.json")
    return {
        "frame_id": "frame",
        "frame_index": 0,
        "replica": 101,
        "split": "train",
        "time_ps": 0,
        "pos": np.asarray(coords["positions_nm"]) * 10,
        "cell": np.asarray(coords["box_nm"]) * 10,
    }


@pytest.fixture
def sites(smoke: Run, frame: Row) -> dict[str, Row]:
    """Keep the first automatic site of each kind that yields a family."""
    state = prepared(smoke)
    found: dict[str, Row] = {}
    for site in Discovery(smoke, state).sites(frame):
        kind = site["name"].split("-")[0]
        if kind not in found:
            with suppress(ValueError):
                family(smoke, state, frame, site)
                found[kind] = site
    return found


def describe(run: Run, frame: Row, site: Row) -> dict[str, float]:
    return named(family(run, prepared(run), frame, site)["descriptor"])


def moved(state: Row, xyz: Array, site: Row) -> dict[str, float]:
    """Describe the coordinates of one site without a surrounding shell."""
    empty: Row = {"solvent_indices": [], "source_atom_indices": [], "species": []}
    return named(descriptor(state, xyz, site, {**empty, "charge": 0}))


def test_two_atom_contact_distance() -> None:
    state: Row = {
        "groups": [
            {"kind": "peptide", "atoms": {"O": 0}},
            {"kind": "ion", "atoms": {"NA": 1}},
            {"kind": "ion", "atoms": {"CL": 2}},
        ],
        "elements": ["O", "Na", "Cl"],
        "bonds": [],
    }
    large: Row = {
        "species": ["O", "Na"],
        "solvent_indices": [1],
        "source_atom_indices": [0, 1],
        "charge": 1,
    }
    # Discovery names the site, but custom sites can have any name.
    for name in ("ion-0-1", "custom"):
        site = {"name": name, "core": [0, 1]}
        for distance in (2.6, 3.6):
            xyz = np.array([[0.0, 0, 0], [distance, 0, 0], [0, 5.0, 0]])
            values = named(descriptor(state, xyz, site, large))
            assert values["contact"] == 1
            assert values["contact_distance"] == pytest.approx(distance)
            assert (values["solvent"], values["solvent_distance"]) == (0, 0)

    # A second ion is measured separately from the one in the core.
    xyz = np.array([[0.0, 0, 0], [2.6, 0, 0], [0, 5.0, 0]])
    large = {**large, "solvent_indices": [1, 2], "source_atom_indices": [0, 1, 2]}
    values = named(descriptor(state, xyz, {"name": "custom", "core": [0, 1]}, large))
    assert values["solvent"] == 1
    assert values["solvent_distance"] == pytest.approx(5)


def torsion(values: dict[str, float], name: str) -> float:
    """Decode an angle, requiring a complete or an absent encoding."""
    pair = values[f"{name}_sin"], values[f"{name}_cos"]
    assert np.hypot(*pair) in (0, pytest.approx(1))
    return float(np.degrees(np.arctan2(*pair)))


@pytest.mark.parametrize(
    ("kind", "names"), [("backbone", {"phi", "psi"}), ("chi1", {"chi1"})]
)
def test_torsions_follow_rotations(
    smoke: Run, frame: Row, sites: dict[str, Row], kind: str, names: set[str]
) -> None:
    state = prepared(smoke)
    site = sites[kind]
    xyz = image(frame, state, site["core"][0])
    before = moved(state, xyz, site)
    after = moved(state, rotate(xyz, {**site, "angle_deg": 20}), site)
    changed = {}
    for name in ("phi", "psi", "chi1"):
        difference = torsion(after, name) - torsion(before, name)
        angle = abs((difference + 180) % 360 - 180)
        if angle > 1e-6:
            changed[name] = angle
    assert changed.keys() <= names
    assert list(changed.values()) == pytest.approx([20])


def test_water_orientation(smoke: Run, frame: Row, sites: dict[str, Row]) -> None:
    state = prepared(smoke)
    site = sites["water"]
    xyz = image(frame, state, site["core"][0])
    oxygen, first, second = site["core"][1:]
    before = moved(state, xyz, site)
    assert 2 < before["contact_distance"] < 3.5
    shift = {"core": site["core"], "moving": [oxygen, first, second]}
    closer = moved(state, rotate(xyz, {**shift, "translation": 0.3}), site)
    assert closer["contact_distance"] == pytest.approx(before["contact_distance"] - 0.3)
    assert closer["water_dipole"] == pytest.approx(before["water_dipole"])
    turn = {"axis": [oxygen, first], "moving": [second], "angle_deg": 60}
    after = moved(state, rotate(xyz, turn), site)
    assert after["contact_distance"] == pytest.approx(before["contact_distance"])
    assert after["water_dipole"] != pytest.approx(before["water_dipole"], abs=1e-3)
    swapped = xyz.copy()
    swapped[[first, second]] = xyz[[second, first]]
    assert moved(state, swapped, site) == pytest.approx(before)


def test_periodic_images_and_translation(
    smoke: Run, frame: Row, sites: dict[str, Row]
) -> None:
    assert {"backbone", "chi1", "water"} <= sites.keys()
    before = {kind: describe(smoke, frame, site) for kind, site in sites.items()}
    assert len({len(values) for values in before.values()}) == 1
    shifted = deepcopy(frame)
    shifted["pos"] = frame["pos"] + [3.0, -7.0, 40.0]
    wrapped = deepcopy(frame)
    owner = sites["water"]["core"][1:]
    wrapped["pos"][owner] += frame["cell"][0]
    for kind, site in sites.items():
        for other in (shifted, wrapped):
            assert describe(smoke, other, site) == pytest.approx(before[kind], abs=1e-6)


def test_proline_phi_ignores_the_ring() -> None:
    atoms = {"N": 1, "CA": 2, "C": 3, "O": 4, "CB": 5, "CG": 6, "CD": 7}
    elements = ["C", "N", "C", "C", "O", "C", "C", "C", "N"]
    bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6), (6, 7), (7, 1), (3, 8)]
    expected = {"phi": [0, 1, 2, 3], "psi": [1, 2, 3, 8], "chi1": [1, 2, 5, 6]}
    assert torsions(atoms, bonds, elements) == expected
    assert torsions(atoms, bonds[::-1], elements) == expected
    assert torsions({"O": 0}, [], ["O"]) == {}


def test_stale_descriptors_are_not_reused(pool: Run) -> None:
    index = pool.out / "fragments/index.jsonl"
    selection = pool.out / "selection/round_00.jsonl"
    scaling = read(pool.out / "selection/scaling.json")
    assert len(scaling["names"]) == len(scaling["mean"])
    assert scaling["descriptor_version"] == next(rows(index))["descriptor_version"]

    current = list(rows(selection))
    label(pool)
    expected = jobs(pool)
    stale = [{**row, "descriptor_version": 1} for row in current]
    save_rows(selection, stale)
    # Labels that are already staged can still be finished and collected.
    assert len(jobs(pool)) == len(expected)
    (pool.out / "qm").rename(pool.out / "other")
    with pytest.raises(ValueError, match="another version"):
        label(pool)
    pool.seal("selection", [selection])
    with pytest.raises(ValueError, match="another version"):
        select_families(pool)
    for row in stale:
        del row["descriptor_version"]
    save_rows(index, stale)
    with pytest.raises(ValueError, match="another version"):
        select(pool)
