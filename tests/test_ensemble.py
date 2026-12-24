import json

import numpy as np
import pytest
from ase import units
from ase.geometry import find_mic
from scipy.spatial.transform import Rotation

from protein_polar.__main__ import main
from protein_polar.demo import demo
from protein_polar.ensemble import (
    MIN_EFFECTIVE,
    Observer,
    ensembles,
    one_hot,
    radial,
    rotamers,
    source_frames,
    summarize,
)
from protein_polar.prepare import prepared
from protein_polar.storage import Row, Run, read, rows


@pytest.fixture
def pilot(run: Run) -> Run:
    demo(run)
    return run


def turned(state: Row, frame: Row, degrees: float) -> Row:
    """Rotate the serine side chain about its CA-CB bond."""
    atoms = state["groups"][1]["atoms"]
    pos = np.array(frame["pos"])
    axis = pos[atoms["CB"]] - pos[atoms["CA"]]
    rotation = Rotation.from_rotvec(np.radians(degrees) * axis / np.linalg.norm(axis))
    moving = [atoms[name] for name in ("HB2", "HB3", "OG", "HG")]
    pos[moving] = rotation.apply(pos[moving] - pos[atoms["CB"]]) + pos[atoms["CB"]]
    return {**frame, "pos": pos.tolist()}


def test_observables_of_known_structures(pilot: Run) -> None:
    state = prepared(pilot)
    frame = next(pilot.frames(101))
    observer = Observer(state, frame)
    first = observer.measure(frame)
    [start] = first["chi1"]
    visited = [observer.measure(turned(state, frame, d))["chi1"][0] for d in (120, 240)]
    # The bins follow the sign convention of increasing angles.
    assert visited == [(start + 1) % 3, (start + 2) % 3]
    # One residue, glycine without a side chain, and an ion in a 30 A box.
    mass = observer.mass / units.mol * 1e24
    assert first["density_g_cm3"] == pytest.approx(mass / 30**3, rel=1e-3)
    assert observer.labels[1] == "SER2"

    # A rigid motion, and atoms moved to other periodic images, change nothing.
    shifted = np.array(frame["pos"])
    shifted[:20] += np.array(frame["cell"])[0]
    moved = {**frame, "pos": shifted.tolist()}
    assert observer.measure(moved) == first
    np.testing.assert_allclose(
        observer.aligned(moved), observer.reference[0], atol=1e-6
    )
    near, profile = observer.solvent(moved)
    assert near == observer.solvent(frame)[0]
    assert profile is None


def test_radial_distribution_of_an_ideal_gas(pilot: Run) -> None:
    state = prepared(pilot)
    observer = Observer(state, next(pilot.frames(101)))
    count = 1500
    observer.water = list(range(count))
    observer.polar = []
    rng = np.random.default_rng(4)
    frames = [
        {"pos": rng.uniform(0, 20, (count, 3)), "cell": np.eye(3) * 20.0}
        for _ in range(4)
    ]
    profiles = [
        profile for f in frames if (profile := observer.solvent(f)[1]) is not None
    ]
    result = radial(profiles)
    assert result is not None
    g = np.array(result["g"])
    assert g[20:].mean() == pytest.approx(1, abs=0.02)


def test_means_need_replicas_and_decorrelated_frames() -> None:
    result = summarize([1.0, 2.0, 3.0], [20.0, 20.0, 20.0])
    assert result["resolved"]
    # The 97.5% quantile of Student's t with two degrees of freedom is 4.303.
    assert result["half_width_95"] == pytest.approx(4.303 / np.sqrt(3), rel=1e-3)
    assert not summarize([1.0, 2.0], [20.0, 20.0])["resolved"]
    assert not summarize([1.0, 2.0, 3.0], [20.0, 20.0, MIN_EFFECTIVE - 1.0])["resolved"]
    assert not summarize([1.0, 2.0, 3.0], [20.0, 20.0, None])["resolved"]
    assert summarize([1.0])["half_width_95"] is None


def states(values: np.ndarray) -> list[Row]:
    return [{"chi1": [int(v)]} for v in values]


def test_rotamers_without_transitions_are_unresolved() -> None:
    rng = np.random.default_rng(2)
    mixing = {r: states(rng.integers(0, 3, 300)) for r in (1, 2, 3)}
    result = rotamers(mixing, ["A:1"])["residues"]["A:1"]
    assert result["resolved"]
    np.testing.assert_allclose(result["populations"], 1 / 3, atol=0.05)
    assert result["transitions"] > 400
    # Each replica stays where it started, so the populations mean nothing.
    frozen = {r: states(np.full(300, r % 3)) for r in (1, 2, 3)}
    result = rotamers(frozen, ["A:1"])["residues"]["A:1"]
    np.testing.assert_allclose(result["populations"], 1 / 3)
    assert not result["resolved"]
    assert result["transitions"] == 0
    assert one_hot(np.array([2.0])).tolist() == [[0, 0, 1]]


def test_command_excludes_the_blind_replica(
    pilot: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["observe", "--config", "config/demo.yaml", "--run-dir", str(pilot.out)]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["frames"].keys() == {"101", "202", "303", "404"}
    assert "density_g_cm3" in summary["inconclusive"]
    report = read(pilot.out / "observables/classical.json")
    assert report["chi1"]["residues"].keys() == {"SER2"}
    assert report["water_rdf"] is None
    assert report["rmsf_A"].keys() == {"GLY1", "SER2", "GLY3"}
    series = pilot.out / "observables/classical.frames.jsonl"
    assert {r["replica"] for r in rows(series)} == {101, 202, 303, 404}
    assert 505 not in source_frames(pilot, "classical")
    assert ensembles(pilot).keys() == {"classical"}
    # A report of other trajectories no longer counts.
    receipt = pilot.out / "trajectories/101/complete.json"
    receipt.write_text(receipt.read_text().replace('"sha256":"', '"sha256":"0'))
    assert not ensembles(pilot)


def test_large_solvated_system(smoke: Run) -> None:
    state = prepared(smoke)
    coords = read(smoke.out / "system/coordinates.json")
    frame: Row = {
        "pos": np.asarray(coords["positions_nm"]) * 10,
        "cell": np.asarray(coords["box_nm"]) * 10,
    }
    observer = Observer(state, frame)
    assert observer.labels[1] == "A:2"
    hydration, profile = observer.solvent(frame)
    assert hydration is not None
    pos, cell = frame["pos"], frame["cell"]
    vectors = (pos[observer.water][:, None] - pos[observer.polar]).reshape(-1, 3)
    distances = find_mic(vectors, cell)[1].reshape(len(observer.water), -1)
    assert hydration == np.count_nonzero((distances < 3.5).any(axis=1)) / 3
    result = radial([profile] if profile is not None else [])
    assert result is not None
    # Liquid water has its first oxygen peak near 2.8 A.
    assert 2.5 < result["peak_position_A"]["mean"] < 3.2
    assert result["peak_height"]["mean"] > 1.5
