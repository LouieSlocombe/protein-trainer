import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms, units

from protein_polar.__main__ import main
from protein_polar.demo import demo, fixture_batch
from protein_polar.discover import Discovery
from protein_polar.dynamics import (
    dynamics,
    expand,
    simulate_trial,
    stability,
    start_frame,
    trial_frames,
)
from protein_polar.explore import calibration, explore, predict
from protein_polar.export import periodic
from protein_polar.fragment import family
from protein_polar.geometry import Array
from protein_polar.integrate import Chemistry, UnstableError, Walker, conservation
from protein_polar.label import Budget, label
from protein_polar.live import live_candidates, sites
from protein_polar.prepare import prepared
from protein_polar.storage import Row, Run, read, rows
from protein_polar.validate import validate

SPRING = 5.0
SODIUM = 32


class Crystal:
    """Independent springs, for which every average is known exactly."""

    def __init__(self, origin: Array, hook: Callable[[int, Array], None]) -> None:
        self.origin = origin
        self.hook = hook
        self.calls = 0

    def compute(self, atoms: Atoms, **_: bool) -> dict[str, Any]:
        """Return the analytical energy and forces, altered by the hook."""
        delta = atoms.positions - self.origin
        forces = -SPRING * delta
        self.calls += 1
        self.hook(self.calls, forces)
        return {"energy": 0.5 * SPRING * np.sum(delta**2), "forces": forces}


def simulate(
    run: Run, replica: int, hook: Callable[[int, Array], None] = lambda *_: None
) -> Row:
    """Run the worker with springs in place of the exported model."""
    case = periodic(prepared(run), start_frame(run, replica))
    crystal = Crystal(np.array(case["pos"]), hook)
    with patch("protein_polar.dynamics.load_model", return_value=crystal):
        return simulate_trial(run, "one", replica)


@pytest.fixture
def trial(run: Run, mock_export: Callable[[Run, str], Path]) -> Run:
    run.cfg.exploration.pilot_steps_per_replica = 230
    run.cfg.exploration.rescore_stride_steps = 50
    run.cfg.exploration.drift_steps = 100
    demo(run)
    for name in ("one", "two"):
        mock_export(run, name)
    return run


def springs(count: int) -> tuple[Walker, Callable[[Array], tuple[float, Array]]]:
    def potential(pos: Array) -> tuple[float, Array]:
        return float(0.5 * SPRING * np.sum(pos**2)), -SPRING * pos

    rng = np.random.default_rng(3)
    start = Walker.start(["O"] * count, np.zeros((count, 3)), potential, 300, rng)
    return start, potential


def test_integrator_matches_analytical_averages() -> None:
    walker, potential = springs(400)
    assert np.abs((walker.masses * walker.vel).sum(axis=0)).max() < 1e-9
    rng = np.random.default_rng(5)
    thermal = units.kB * 300
    thermostat = (0.02 / units.fs, thermal, rng)
    widths = []
    for step in range(1500):
        walker = walker.step(potential, 2 * units.fs, thermostat=thermostat)
        if step >= 300:
            widths.append(np.mean(walker.pos**2))
    # This splitting has no timestep error in the positions of an oscillator.
    assert np.mean(widths) == pytest.approx(thermal / SPRING, rel=0.03)


def test_energy_conservation_detects_bad_forces() -> None:
    walker, potential = springs(50)
    full = conservation(walker, potential, 1.0 * units.fs, 1000, 100)
    half = conservation(walker, potential, 0.5 * units.fs, 2000, 100)
    ratio = full["fluctuation_meV_atom"] / half["fluctuation_meV_atom"]
    assert ratio == pytest.approx(4, rel=0.2)
    assert abs(half["drift_meV_atom_ps"]) < 0.01

    def rotational(pos: Array) -> tuple[float, Array]:
        energy, forces = potential(pos)
        return energy, forces + 0.2 * np.cross([0, 0, 1], pos)

    bad = conservation(walker, rotational, 0.5 * units.fs, 2000, 100)
    assert abs(bad["drift_meV_atom_ps"]) > 1


def test_chemistry_stops_unphysical_structures() -> None:
    # The bond crosses the boundary of the box.
    atoms = Atoms(
        "OHNe", [[0.1, 5, 5], [9.2, 5, 5], [5, 5, 5]], cell=[10] * 3, pbc=True
    )
    chemistry = Chemistry(atoms, [(0, 1)])
    np.testing.assert_allclose(chemistry.lengths, [0.9])
    mass = np.array([[16.0], [1.0], [20.0]])
    still = np.zeros((3, 3))

    def walker(pos: list[list[float]], vel: Array = still) -> Walker:
        return Walker(np.array(pos), vel, still, 0.0, mass)

    normal = [[0.1, 5.0, 5.0], [9.1, 5.0, 5.0], [5.0, 5.0, 5.0]]
    assert chemistry.check(walker(normal), 300)["largest_bond_stretch"] > 1
    cases: list[tuple[list[list[float]], str, set[int]]] = [
        ([[0.1, 5, 5], [8.6, 5, 5], [5, 5, 5]], "Bond changed", {0, 1}),
        # A contact through the boundary, after leaving the box.
        ([[0.1, 5, 5], [9.2, 5, 5], [-9.4, 5, 5]], "Unbonded atoms", {0, 2}),
    ]
    for pos, message, expected in cases:
        with pytest.raises(UnstableError, match=message) as error:
            chemistry.check(walker(pos), 300)
        assert set(error.value.atoms) == expected
    fast = still.copy()
    fast[1] = 1
    with pytest.raises(UnstableError, match="Temperature") as error:
        chemistry.check(walker(normal, fast), 300)
    assert error.value.atoms == [1]


def test_virtual_sites_do_not_change_fragments(run: Run) -> None:
    demo(run)
    state = prepared(run)
    frame = next(run.frames(101))
    case = periodic(state, frame)
    full = expand(state, case["source_atom_indices"], np.array(case["pos"]))
    assert full[31].tolist() == full[28].tolist()
    site = state["sites"][0]
    expected = family(run, state, frame, site)
    actual = family(run, state, {**frame, "pos": full.tolist()}, site)
    assert actual["samples"] == expected["samples"]


def test_interrupted_trial_repeats_exactly(trial: Run) -> None:
    staged = dynamics(trial, "one", False)
    assert staged["tasks"] == 3
    folder = trial.out / "dynamics/one/101"
    result = simulate(trial, 101)
    assert (result["status"], result["steps"], result["frames"]) == (
        "completed",
        230,
        5,
    )
    assert result["atoms_simulated"] == 32
    assert result["drift"]["converging"]
    reference = (folder / "frames.jsonl").read_bytes()
    frames = list(trial_frames(trial, "one", 101))
    assert [f["step"] for f in frames] == [50, 100, 150, 200, 230]
    assert len(frames[0]["pos"]) == 33
    # A finished trial is only read again.
    assert simulate(trial, 101) == result

    (trial.out / "checks/dynamics_one_101.json").unlink()
    for path in folder.iterdir():
        path.unlink()

    def kill(call: int, _: Array) -> None:
        if call == 130:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        simulate(trial, 101, kill)
    with (folder / "frames.jsonl").open("a") as stream:
        stream.write("partial line after the last commit")
    with pytest.raises(ValueError, match="Finish the one trial"):
        next(trial_frames(trial, "one", 101))
    assert simulate(trial, 101)["frames"] == 5
    assert (folder / "frames.jsonl").read_bytes() == reference
    summary = dynamics(trial, "one", False)
    assert summary["tasks"] == 2
    assert summary["starts"]["101"] == {
        "status": "completed",
        "steps": 230,
        "frames": 5,
    }

    (trial.out / "checks/dynamics_one_101.json").unlink()
    (folder / "frames.jsonl").write_bytes(reference.replace(b"1", b"2", 1))
    with pytest.raises(ValueError, match="changed before the last restart"):
        simulate(trial, 101)


def test_trials_refuse_other_settings_and_replicas(trial: Run) -> None:
    dynamics(trial, "one", False)
    with pytest.raises(ValueError, match="training replicas only"):
        simulate(trial, 404)
    request = trial.out / "dynamics/one/request.json"
    request.write_text(request.read_text().replace('"steps":230', '"steps":240'))
    with pytest.raises(ValueError, match="settings differ"):
        dynamics(trial, "one", False)


def fail_late(call: int, forces: Array) -> None:
    """Lose the force on the sodium ion, which follows a virtual site."""
    if call > 170:
        forces[SODIUM - 1] = np.nan


def test_instability_is_learned_from(trial: Run) -> None:
    dynamics(trial, "one", False)
    assert explore_error(trial) == "Finish the one trial from replica 101 first"
    simulate(trial, 101)
    simulate(trial, 202)
    stopped = simulate(trial, 303, fail_late)
    assert (stopped["status"], stopped["phase"]) == ("stopped", "thermostat")
    assert stopped["atoms"] == [SODIUM]
    assert stopped["steps"] == 150
    precursors = list(rows(trial.out / "dynamics/one/303/precursors.jsonl"))
    assert len(precursors) == 10
    assert precursors[-1]["step"] == 165
    assert len(stability(trial)["one"]) == 3
    validate(trial)
    decision = (trial.out / "reports/decision.md").read_text()
    assert "1 of 3 trials of one stopped" in decision

    names = ["one", "two"]
    explore(trial, 1, names, live="one")
    directory = trial.out / "rounds/round_01"
    live = list(rows(directory / "live.jsonl"))
    assert live
    assert any(r["precursor"] for r in live)
    assert {r["split"] for r in live} == {"train"}
    panel = {r["id"] for r in rows(directory / "panel.jsonl")}
    assert {r["frame_id"] for r in live} <= panel
    with patch("protein_polar.explore.load_model") as load:
        load.return_value.compute.side_effect = lambda atoms, **_: {
            "forces": np.zeros_like(atoms.positions)
        }
        for name in names:
            predict(directory, name)
    with pytest.raises(ValueError, match="staged with other trials"):
        explore(trial, 1, names, acquiring=True, live="two")
    explore(trial, 1, names, acquiring=True)
    chosen = list(rows(trial.out / "selection/round_01.jsonl"))
    assert [r["acquisition"] for r in chosen] == ["precursor"]
    assert chosen[0]["replica"] == 303
    assert label(trial, round_id=1, budget=Budget(1))["pending"] == 4
    assert fixture_batch(trial, 1)["accepted"] == 24

    # The labelled precursor is now known, so it cannot be selected again.
    rejected: list[Row] = []
    again = list(live_candidates(trial, "one", rejected))
    assert chosen[0]["family_id"] not in {r["family_id"] for r in again}
    assert any(r["reason"] == "Known geometry" for r in rejected)


def explore_error(run: Run) -> str:
    with pytest.raises(ValueError, match="trial") as error:
        explore(run, 1, ["one", "two"], live="one")
    return str(error.value)


def test_held_out_geometry_is_never_acquired(trial: Run) -> None:
    for replica in (404, 505):
        copies = [
            {**f, "replica": 101, "split": "train"} for f in trial.frames(replica)
        ]
        rejected: list[Row] = []
        with patch(
            "protein_polar.live.trial_frames",
            side_effect=lambda _run, _model, r, copies=copies: copies * (r == 101),
        ):
            assert not list(live_candidates(trial, "one", rejected))
        assert {r["reason"] for r in rejected} == {"Known geometry"}


def test_precursor_sites_follow_the_failure(smoke: Run) -> None:
    state = prepared(smoke)
    coords = read(smoke.out / "system/coordinates.json")
    frame: Row = {
        "frame_index": 0,
        "replica": 101,
        "pos": np.asarray(coords["positions_nm"]) * 10,
        "cell": np.asarray(coords["box_nm"]) * 10,
    }
    auto = Discovery(smoke, state)
    ordinary = list(auto.sites(frame))
    serine = state["groups"][1]["atoms"]["OG"]
    focused = list(sites(auto, state, {**frame, "focus": [serine]}))
    assert focused == list(auto.around(1, frame))
    assert "chi1-1" in {s["name"] for s in focused}
    water = next(g for g in state["groups"] if g["kind"] == "water")
    solvent = {**frame, "focus": [water["atoms"]["O"]]}
    assert list(sites(auto, state, solvent)) == ordinary
    assert list(sites(auto, state, frame)) == ordinary


def atom(disagreement: float, error: float) -> Row:
    return {"disagreement": disagreement, "error": error}


def test_calibration_finds_confident_errors() -> None:
    rng = np.random.default_rng(1)
    shared = rng.normal(size=(1, 6, 3))
    atoms = [
        atom(0.01, 0.01),
        atom(0.02, 0.4),
        *(atom(0.1 * i, 0.1) for i in (1, 2, 3)),
    ]
    report = calibration(atoms, [np.repeat(shared, 3, axis=0)], 0.05)
    assert report["member_error_overlap"] == pytest.approx(1)
    assert [a["error"] for a in report["confidently_wrong"]] == [0.4]
    independent = rng.normal(size=(3, 500, 3))
    ordered = [atom(i, i) for i in range(1, 11)]
    report = calibration(ordered, [independent], 100)
    assert abs(report["member_error_overlap"]) < 0.1
    assert report["rank_correlation"] == pytest.approx(1)
    assert not report["confidently_wrong"]


def test_command(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["dynamics", "--config", "config/demo.yaml", "--run-dir", str(run.out)]
    assert main([*args, "--model", "one", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["estimated_stage_jobs"] == 3
