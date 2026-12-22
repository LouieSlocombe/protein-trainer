from copy import deepcopy

import numpy as np
import pytest

from protein_polar.fragment import fragment, samples
from protein_polar.geometry import image, links, rmsd, shell
from protein_polar.prepare import prepare, prepared
from protein_polar.sample import sample
from protein_polar.select import deduplicate, farthest, select, standardize
from protein_polar.storage import Row, Run, rows


def test_periodic_import_resume(run: Run) -> None:
    prepare(run)
    result = sample(run)
    assert result["frames"]["101"] == 2
    path = run.out / "trajectories/101/frames.jsonl"
    first, second = rows(path)
    assert second["time_ps"] == 20
    xyz = image(first, prepared(run), 11)
    np.testing.assert_allclose(xyz[29], [10.8, 9.85, -0.41], atol=1e-5)
    np.testing.assert_allclose(first["cell"], np.eye(3) * 30)
    path.write_text("corrupt")
    with pytest.raises(ValueError, match="cache"):
        fragment(run)
    assert sample(run) == result
    assert next(rows(path)) == first
    first["pos"][1][2] += 5
    with pytest.raises(ValueError, match="bond length"):
        image(first, prepared(run), 11)


def test_family_masks_and_selection(pool: Run) -> None:
    run = pool
    index = run.out / "fragments/index.jsonl"
    saved = index.read_bytes()
    assert fragment(run) == {"families": 8, "rejected": 0}
    assert saved == index.read_bytes()
    small_a, small_b, large_a, large_b = samples(run, next(rows(index)))
    assert small_a["charge"] == 0
    assert large_a["charge"] == 1
    assert not large_a["cap_indices"]
    assert len(small_a["cap_indices"]) == 12
    assert small_a["species"][-12:] == list("COCHHHNHCHHH")
    assert all(
        small_a["source_atom_indices"][i] is None for i in small_a["cap_indices"]
    )
    assert len(large_a["solvent_indices"]) == 4
    for geom in (small_a, large_a):
        assert 31 not in geom["source_atom_indices"]
    for original, rotated in ((small_a, small_b), (large_a, large_b)):
        assert original["source_atom_indices"] == rotated["source_atom_indices"]
        assert original["pos"] != rotated["pos"]
    for small, large in ((small_a, large_a), (small_b, large_b)):
        assert [small["pos"][i] for i in small["core_indices"]] == [
            large["pos"][i] for i in large["core_indices"]
        ]
    selected = run.out / "selection/round_00.jsonl"
    before = selected.read_bytes()
    assert select(run)["labels"] == 20
    assert before == selected.read_bytes()
    assert [x["split"] for x in rows(selected)] == ["train"] * 3 + [
        "validation",
        "blind_test",
    ]


def test_disulfide_expands_segment() -> None:
    state: Row = {
        "elements": ["S", "S"],
        "bonds": [[0, 1]],
        "protected": [],
        "groups": [{"kind": "peptide", "atoms": {"SG": i}} for i in range(2)],
    }
    assert links(state) == ([], [(0, 1)])
    site = {"generator": "segment", "core": [0]}
    assert shell(state, site, np.array([[0.0, 0, 0], [2.05, 0, 0]]), 1.0) == {0, 1}


def test_no_leakage(pool: Run) -> None:
    first = next(rows(pool.out / "fragments/index.jsonl"))
    other = {**first, "split": "blind_test", "replica": 505}
    with pytest.raises(ValueError, match="Parent"):
        deduplicate(pool, [first, other])
    other["frame_id"] = "independent"
    with pytest.raises(ValueError, match="Near duplicate"):
        deduplicate(pool, [first, other])
    assert deduplicate(pool, [first, deepcopy(first)]) == [first]
    a = np.array([[0.0, 0, 0], [1, 2, 3], [0, 2, 0]])
    assert rmsd(a, a + 5) < 1e-12


def test_farthest_uses_training_scale() -> None:
    pool: list[Row] = [{"descriptor": [i], "split": "train"} for i in (0, 1, 2, 3, 4)]
    pool.append({"descriptor": [50], "split": "validation"})
    assert standardize(pool)["mean"] == [2.0]
    rng = np.random.default_rng(10)
    choices = farthest(pool[:5], 3, rng)
    assert {0, 4} <= {r["descriptor"][0] for r in choices}
    with pytest.raises(ValueError, match="Insufficient"):
        farthest(pool, 7, rng)
