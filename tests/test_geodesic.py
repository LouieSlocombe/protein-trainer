from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms

from protein_polar.geodesic import interpolate


def test_geodesic_water_bend() -> None:
    # A Cartesian midpoint shortens the second OH bond by over 0.03 Å.
    start = np.array([[0.0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]])
    start += [12, -5, 6]
    end = start.copy()
    end[2] = start[0] + [-0.48, 0.48 * np.sqrt(3), 0]
    path = interpolate(["O", "H", "H"], start, end, 5, seed=17)
    assert path.shape == (5, 3, 3)
    np.testing.assert_array_equal(path[[0, -1]], [start, end])
    np.testing.assert_allclose(
        path.mean(axis=1), np.linspace(start, end, 5).mean(axis=1)
    )
    np.testing.assert_allclose(
        np.linalg.norm(path[:, 1:] - path[:, :1], axis=2), 0.96, atol=0.002
    )
    assert np.all(np.diff(np.linalg.norm(path[:, 1] - path[:, 2], axis=1)) > 0)
    np.testing.assert_allclose(path, interpolate(["O", "H", "H"], start, end, 5, 17))


def test_invalid_geodesic_endpoints() -> None:
    start = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    end = start * 1.1
    with pytest.raises(ValueError, match="three images"):
        interpolate(["H", "H"], start, end, 2, 1)
    with pytest.raises(ValueError, match="physical atoms"):
        interpolate(["H", "X"], start, end, 3, 1)
    with pytest.raises(ValueError, match="atom count"):
        interpolate(["O", "H", "H"], start, end, 3, 1)
    with pytest.raises(ValueError, match="finite"):
        interpolate(["H", "H"], start, end + np.nan, 3, 1)
    with pytest.raises(ValueError, match="Coincident"):
        interpolate(["H", "H"], start, end * 0, 3, 1)
    with pytest.raises(ValueError, match="internal displacement"):
        interpolate(["H", "H"], start, start + 5, 3, 1)


def test_geodesic_rejects_changed_endpoints() -> None:
    start = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    with patch("reactiontools.geodesic_interpolate") as backend:
        backend.return_value = [Atoms("HH", positions=start)] * 3
        with pytest.raises(ValueError, match="changed an endpoint"):
            interpolate(["H", "H"], start, start * 1.2, 3, 1)
