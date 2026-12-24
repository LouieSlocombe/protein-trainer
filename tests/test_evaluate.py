from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import yaml
from ase import Atoms

from protein_polar.__main__ import main
from protein_polar.benchmark import benchmark
from protein_polar.demo import demo
from protein_polar.dynamics import dynamics, simulate_trial, start_frame
from protein_polar.ensemble import observe
from protein_polar.evaluate import (
    Plan,
    blind_records,
    decide,
    deviations,
    evaluate,
    worker,
)
from protein_polar.export import periodic
from protein_polar.inference import infer
from protein_polar.prepare import prepared
from protein_polar.storage import Row, Run, read, rows
from protein_polar.validate import validate

NAMES = ("F0", "F1")
DECISIONS: Row = {
    "schema_version": 1,
    "candidate": "F1",
    "scope": "Side chains of the demonstration peptide",
    "limitations": "Synthetic labels and springs in place of a model",
    "primary_observable": "chi1_populations",
    "reference": {
        "source": "An imaginary measurement",
        "uncertainty": 0.02,
        "populations": {"SER2": [0.2, 0.7, 0.1]},
    },
    "tolerances": {"primary_deviation": 0.1, "boundary_sensitive_fraction": 0.5},
    "critical_classes": {"hydration": 0.1},
}


@pytest.fixture
def mace() -> Iterator[MagicMock]:
    """Answer inference with zeros in place of a real checkpoint."""
    with (
        patch("protein_polar.inference.import_module") as loader,
        patch("protein_polar.inference.version", return_value="fixture"),
    ):
        calc = loader.return_value.mace_polar.return_value
        calc.get_potential_energy.return_value = 0.0
        calc.get_forces.side_effect = lambda atoms: np.zeros_like(atoms.positions)
        yield calc


@pytest.fixture
def study(run: Run, mace: MagicMock, mock_export: Callable[[Run, str], Path]) -> Run:
    """Complete every development stage for a foundation and one candidate."""
    run.cfg.exploration.pilot_steps_per_replica = 80
    run.cfg.exploration.rescore_stride_steps = 20
    run.cfg.exploration.drift_steps = 20
    demo(run)

    def springs(origin: np.ndarray) -> MagicMock:
        def compute(atoms: Atoms, **_: bool) -> dict[str, Any]:
            delta = atoms.positions - origin
            return {"energy": 2.5 * np.sum(delta**2), "forces": -5 * delta}

        return MagicMock(**{"compute.side_effect": compute})

    for name in NAMES:
        mock_export(run, name)
        benchmark(run, name, None, run.out / f"{name}.model", False, "target")
        infer(run.out, name)
        dynamics(run, name, False)
        for replica in run.cfg.sampling.split_by_replica["train"]:
            case = periodic(prepared(run), start_frame(run, replica))
            model = springs(np.array(case["pos"]))
            with patch("protein_polar.dynamics.load_model", return_value=model):
                simulate_trial(run, name, replica)
        observe(run, name)
    observe(run, "classical")
    mace.get_forces.reset_mock()
    return run


def write_plan(run: Run, changes: Row | None = None) -> Path:
    path = run.out / "plan.yaml"
    path.write_text(yaml.safe_dump({**DECISIONS, **(changes or {})}))
    return path


def test_template_leaves_every_decision_open() -> None:
    with pytest.raises(ValueError, match="Decide on") as error:
        Plan.load(Path("config/evaluation.yaml"))
    for name in (
        "candidate",
        "scope",
        "limitations",
        "critical_classes",
        "reference.source",
        "reference.uncertainty",
        "reference.populations",
        "tolerances.primary_deviation",
        "tolerances.boundary_sensitive_fraction",
    ):
        assert name in str(error.value)


def test_planning_never_reads_the_blind_set(study: Run, mace: MagicMock) -> None:
    folder = study.out / "evaluation"
    with patch("protein_polar.evaluate.blind_records") as reader:
        path = write_plan(study, {"tolerances": None})
        with pytest.raises(ValueError, match="Decide on tolerances"):
            evaluate(study, path, None, False)
        write_plan(study)
        first = evaluate(study, path, None, False)
        # An unopened plan can still change.
        write_plan(study, {"scope": "Something else"})
        assert evaluate(study, path, None, False) != first
        write_plan(study)
        assert evaluate(study, path, None, False) == first
        assert first["blind_opened"] is False
        with pytest.raises(ValueError, match="The frozen evaluation is"):
            evaluate(study, path, "0" * 16, False)
        assert not (folder / "opened.json").exists()
        reader.assert_not_called()
    for name in NAMES:
        with pytest.raises(ValueError, match="has not been opened"):
            worker(study.out, name)
    assert mace.get_forces.call_count == 0
    validate(study)
    text = (study.out / "reports/decision.md").read_text()
    assert "remains deferred" in text
    assert "| Observable | classical | F0 | F1 |" in text
    assert "(fixed)" in text


def test_blind_set_opens_once_for_frozen_models(study: Run, mace: MagicMock) -> None:
    folder = study.out / "evaluation"
    path = write_plan(study)
    first = evaluate(study, path, None, False)
    staged = evaluate(study, path, first["frozen_id"], False)
    assert (staged["blind_opened"], staged["tasks"]) == (True, 2)
    write_plan(study, {"scope": "Something else"})
    with pytest.raises(ValueError, match="already opened"):
        evaluate(study, path, None, False)
    write_plan(study)
    request = study.out / "runs/F1/inference.json"
    original = request.read_text()
    request.write_text(original.replace('"head":"target"', '"head":"other"'))
    with pytest.raises(ValueError, match="weights of F1 changed"):
        worker(study.out, "F1")
    request.write_text(original)

    for name in NAMES:
        worker(study.out, name)
    assert mace.get_forces.call_count == 2 * len(blind_records(study))
    assert {j["split"] for j in blind_records(study)} == {"blind_test"}
    result = evaluate(study, path, None, False)
    assert result["decision"] == "resolve_reference_or_sampling_issue"
    assert "Reference forces are unverified or inconsistent" in result["reasons"]
    assert any("sampled too little for SER2" in r for r in result["reasons"])
    decision = read(folder / "decision.json")
    assert decision["frozen_id"][:16] == first["frozen_id"]
    assert decision["evidence"]["fragments"]["parents"] == 1
    assert "Synthetic fixture" in (folder / "report.md").read_text()

    # The outcome is final, whatever is asked for later.
    assert evaluate(study, path, None, False) == result
    write_plan(study, {"scope": "Something else"})
    with pytest.raises(ValueError, match="another plan"):
        evaluate(study, path, None, False)
    validate(study)
    text = (study.out / "reports/decision.md").read_text()
    assert "Later models need a new one" in text
    # Development data never gained a reserved label.
    manifest = rows(study.out / "data/manifest.jsonl")
    assert {j["split"] for j in manifest} == {"train", "validation"}


def test_command_requires_a_plan(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--config", "config/demo.yaml", "--run-dir", str(run.out)]
    assert main(["evaluate", *args]) == 1
    assert "requires --plan" in capsys.readouterr().err
    assert main(["validate", *args, "--open-blind-set", "abc"]) == 1
    assert "require evaluate" in capsys.readouterr().err


def test_freezing_requires_current_evidence(study: Run) -> None:
    path = write_plan(study)
    cases: list[tuple[Row, str]] = [
        ({"candidate": "F0"}, "must be a refined model"),
        ({"candidate": "F2"}, "Benchmark F2"),
        ({"critical_classes": {"packing": 0.1}}, "Unknown fragment class packing"),
        (
            {"reference": {**DECISIONS["reference"], "populations": {"A": [1, 0, 0]}}},
            "No chi1 observable for A",
        ),
        (
            {"reference": {**DECISIONS["reference"], "populations": {"SER2": [1, 1]}}},
            "must be three",
        ),
    ]
    for changes, message in cases:
        write_plan(study, changes)
        with pytest.raises(ValueError, match=message):
            evaluate(study, path, None, False)
    write_plan(study)
    observed = study.out / "observables/F1.json"
    observed.rename(study.out / "elsewhere.json")
    with pytest.raises(ValueError, match="observe for F1"):
        evaluate(study, path, None, False)
    (study.out / "elsewhere.json").rename(observed)
    reserved = study.out / "reserved/manifest.jsonl"
    first = evaluate(study, path, None, False)["frozen_id"]
    evaluate(study, path, first, False)
    reserved.write_text(reserved.read_text() + "\n")
    with pytest.raises(ValueError, match="reserved data changed"):
        blind_records(study)


def test_population_deviation_and_its_uncertainty() -> None:
    rng = np.random.default_rng(6)
    target = np.array([[0.2, 0.7, 0.1], [0.1, 0.1, 0.8]])

    def draw(count: int, repeat: int) -> np.ndarray:
        columns = [rng.choice(3, count // repeat, p=p) for p in target]
        return np.repeat(np.stack(columns, axis=1), repeat, axis=0)

    independent = deviations({r: draw(2000, 1) for r in range(3)}, [0, 1], target, 1)
    assert independent[0] < 0.03
    # Repeated frames add no information, so the interval must widen.
    correlated = deviations({r: draw(2000, 40) for r in range(3)}, [0, 1], target, 1)
    assert np.std(correlated[1:]) > 3 * np.std(independent[1:])
    wrong = {r: np.full((50, 1), 2) for r in range(3)}
    np.testing.assert_allclose(deviations(wrong, [0], target[:1], 1), 0.9)


def evidence(**changes: Any) -> Row:
    """Describe a candidate that clearly beats a failing foundation."""

    def model(error: float) -> Row:
        metrics = {k: {"mae": error} for k in ("gaps", "shift", "core")}
        return {**metrics, "by_class": {"hydration": {"gaps": {"mae": error}}}}

    def sampled(upper: float) -> Row:
        return {"interval_95": [0.0, upper], "unresolved": []}

    result: Row = {
        "fragments": {"models": {"F0": model(0.6), "F1": model(0.04)}},
        "primary": {
            "ensembles": {"F0": sampled(0.3), "F1": sampled(0.05)},
            "improvement_95": [0.1, 0.2],
        },
        "boundary": {"families": 10, "sensitive": 1},
        "force_checks": [{"job_id": "a", "passed": True}],
        "stopped": {"F0": 0, "F1": 0},
    }
    for key, value in changes.items():
        *parents, last = key.split("__")
        target = result
        for name in parents:
            target = target[name]
        target[last] = value
    return result


GOOD = {"mae": 0.04}
BAD = {"mae": 0.6}
PASSING_F0 = {
    "fragments__models__F0__gaps": GOOD,
    "fragments__models__F0__shift": GOOD,
    "fragments__models__F0__core": GOOD,
    "primary__ensembles__F0__interval_95": [0.0, 0.05],
}


@pytest.mark.parametrize(
    ("changes", "expected", "reason"),
    [
        ({}, "deploy_refined", "improves the observable"),
        (
            {**PASSING_F0, "primary__improvement_95": [-0.1, 0.1]},
            "retain_foundation",
            "inconclusive",
        ),
        (
            {"primary__improvement_95": [-0.1, 0.1]},
            "resolve_reference_or_sampling_issue",
            "inconclusive",
        ),
        ({"stopped__F1": 1}, "collect_targeted_data", "F1: 1 unstable trials"),
        (
            {**PASSING_F0, "stopped__F1": 1},
            "retain_foundation",
            "F1: 1 unstable trials",
        ),
        ({"fragments__models__F1__core": BAD}, "collect_targeted_data", "F1: core"),
        (
            {"primary__ensembles__F1__interval_95": [0.0, 0.2]},
            "collect_targeted_data",
            "F1: primary deviation",
        ),
        (
            {
                **PASSING_F0,
                "fragments__models__F1__by_class__hydration__gaps": {"mae": 0.8},
            },
            "retain_foundation",
            "hydration gap error rose",
        ),
        (
            {"force_checks": []},
            "resolve_reference_or_sampling_issue",
            "Reference forces",
        ),
        (
            {"force_checks": [{"job_id": "a", "passed": False}]},
            "resolve_reference_or_sampling_issue",
            "Reference forces",
        ),
        (
            {"boundary__sensitive": 6},
            "resolve_reference_or_sampling_issue",
            "boundary",
        ),
        (
            {"primary__ensembles__F0__unresolved": ["SER2"]},
            "resolve_reference_or_sampling_issue",
            "F0 sampled too little",
        ),
        (
            {"fragments__models__F0__by_class": {}},
            "resolve_reference_or_sampling_issue",
            "no hydration family",
        ),
    ],
)
def test_decision_rules(changes: Row, expected: str, reason: str) -> None:
    plan = Plan.model_validate(DECISIONS)
    limits = {"gaps": 0.5, "shift": 0.5, "core": 0.05}
    result = decide(evidence(**changes), plan, limits)
    assert result["decision"] == expected
    assert any(reason in r for r in result["reasons"])


def test_uncertain_reference_settles_nothing() -> None:
    reference = {**DECISIONS["reference"], "uncertainty": 0.3}
    plan = Plan.model_validate({**DECISIONS, "reference": reference})
    result = decide(evidence(), plan, {"gaps": 0.5, "shift": 0.5, "core": 0.05})
    assert result["decision"] == "resolve_reference_or_sampling_issue"
