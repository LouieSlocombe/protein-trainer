import numpy as np
import pytest

from protein_polar.fragment import samples
from protein_polar.geometry import Array
from protein_polar.prepare import prepared
from protein_polar.scan_geometry import fragment_bonds, validate_path
from protein_polar.storage import Row, Run, rows


@pytest.fixture
def segment(pool: Run) -> tuple[Row, Row, Row, Array]:
    item = next(rows(pool.out / "selection/round_00.jsonl"))
    a, b = samples(pool, item)[:2]
    path = np.linspace(a["pos"], b["pos"], 3)
    return prepared(pool), a, b, path


def test_scan_arc_length(segment: tuple[Row, Row, Row, Array]) -> None:
    state, a, b, path = segment
    path[1] = 0.75 * path[0] + 0.25 * path[2]
    assert validate_path(state, a, b, path) == pytest.approx([0, 0.25, 1])
    for key, value in (("charge", 3), ("core_indices", []), ("shell", "large")):
        with pytest.raises(ValueError, match="Inconsistent"):
            validate_path(state, a, {**b, key: value}, path)
    state["spin"] = 3
    with pytest.raises(ValueError, match="atom map"):
        validate_path(state, a, b, path)


def test_invalid_images(segment: tuple[Row, Row, Row, Array]) -> None:
    state, a, b, path = segment
    for invalid in (path[::-1], path[:2], path[:, :-1], path * np.nan):
        with pytest.raises(ValueError, match="Invalid scan"):
            validate_path(state, a, b, invalid)
    path[1] = path[0]
    with pytest.raises(ValueError, match="Degenerate"):
        validate_path(state, a, b, path)
    path[1, 1] = path[1, 0]
    with pytest.raises(ValueError, match="collision"):
        validate_path(state, a, b, path)


def test_scan_bonds_and_chirality(segment: tuple[Row, Row, Row, Array]) -> None:
    state, a, b, path = segment
    for moved in ([0], a["cap_indices"][:6], a["cap_indices"][6:], [-1]):
        broken = path.copy()
        broken[1, moved, 2] += 20
        with pytest.raises(ValueError, match="bond"):
            validate_path(state, a, b, broken)
    path[1, :, 0] *= -1
    with pytest.raises(ValueError, match="chirality"):
        validate_path(state, a, b, path)


def test_scan_cap_order(segment: tuple[Row, Row, Row, Array]) -> None:
    state, a, _, _ = segment
    bonds = fragment_bonds(state, a)
    ace, nme = a["cap_indices"][::6]
    for atom, cap in (("N", ace), ("C", nme)):
        source = state["groups"][1]["atoms"][atom]
        assert (a["source_atom_indices"].index(source), cap) in bonds
    with pytest.raises(ValueError, match="mask"):
        fragment_bonds(state, {**a, "core_indices": [ace]})
    a["species"][ace] = "O"
    with pytest.raises(ValueError, match="cap"):
        fragment_bonds(state, a)
