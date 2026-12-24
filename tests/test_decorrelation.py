import numpy as np
import pytest
from ase import Atoms

from protein_polar.decorrelation import backbone, decorrelation, encode, inefficiency
from protein_polar.fragment import fragment
from protein_polar.geometry import dihedrals
from protein_polar.prepare import prepared
from protein_polar.storage import Row, Run, read


def test_known_correlation_time() -> None:
    rng = np.random.default_rng(3)
    noise = rng.normal(size=(20000, 2))
    assert inefficiency(noise) == pytest.approx(1, abs=0.1)
    memory = 0.8
    series = np.zeros_like(noise)
    for i in range(1, len(noise)):
        series[i] = memory * series[i - 1] + noise[i]
    expected = (1 + memory) / (1 - memory)
    assert inefficiency(series) == pytest.approx(expected, rel=0.15)
    summary = decorrelation(list(series), 10)
    assert summary["correlation_time_ps"] == pytest.approx(5 * expected, rel=0.15)
    assert summary["effective_frames"] == pytest.approx(20000 / expected, rel=0.15)


@pytest.mark.parametrize("series", [[], [np.ones(2)] * 2, [np.ones(2)] * 5])
def test_uninformative_series_stay_undefined(series: list[np.ndarray]) -> None:
    summary = decorrelation(series, 10)
    assert summary["frames"] == len(series)
    assert summary["effective_frames"] is None


def test_dihedral_sign_and_undefined_angles() -> None:
    points = np.random.default_rng(5).normal(size=(20, 4, 3))
    encoded = dihedrals(np.diff(points, axis=1))
    angles = np.degrees(np.arctan2(encoded[:, 1], encoded[:, 0])) % 360
    expected = [Atoms("H4", positions=p).get_dihedral(0, 1, 2, 3) for p in points]
    np.testing.assert_allclose(angles, expected, atol=1e-6)
    straight = np.array([[[1.0, 0, 0], [1, 0, 0], [0, 1, 0]]])
    np.testing.assert_array_equal(dihedrals(straight), [[0, 0]])


def test_backbone_encoding_ignores_periodic_images(smoke: Run) -> None:
    state = prepared(smoke)
    coords = read(smoke.out / "system/coordinates.json")
    frame: Row = {
        "pos": np.asarray(coords["positions_nm"]) * 10,
        "cell": np.asarray(coords["box_nm"]) * 10,
    }
    quartets = backbone(state)
    assert len(quartets) >= 2
    before = encode(frame, quartets)
    assert before.shape == (2 * len(quartets),)
    frame["pos"][quartets[0][0]] += frame["cell"][1]
    np.testing.assert_allclose(encode(frame, quartets), before, atol=1e-6)
    assert encode(frame, []).size == 0


def test_replicas_are_summarized(pool: Run) -> None:
    path = pool.out / "fragments/decorrelation.json"
    summary = read(path)
    assert set(summary) == {str(seed) for seed in pool.cfg.sampling.seeds}
    assert summary["101"]["frames"] == 2
    path.unlink()
    fragment(pool)
    assert read(path) == summary
