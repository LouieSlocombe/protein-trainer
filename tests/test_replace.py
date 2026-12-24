import json
from collections import Counter
from pathlib import Path

import pytest

from protein_polar.__main__ import main
from protein_polar.benchmark import development, score
from protein_polar.collect import collect
from protein_polar.demo import fixture_batch, fixture_output, mock_predictions
from protein_polar.jobs import jobs, preflight, replacements, representatives
from protein_polar.label import Budget, label
from protein_polar.replace import replace
from protein_polar.storage import Row, Run, digest, read, rows, save_rows
from protein_polar.validate import validate


def train_job(name: str, category: str, atoms: int, replica: int = 101) -> Row:
    return {
        "family_id": name,
        "fragment_class": category,
        "species": ["H"] * atoms,
        "replica": replica,
        "split": "train",
    }


def test_preflight_spans_classes_and_sizes() -> None:
    work = [
        *(train_job(f"b{i}", "backbone", 20 + 10 * i) for i in range(5)),
        train_job("h0", "hydration", 90, 202),
        train_job("h1", "hydration", 30, 202),
        train_job("c0", "contact", 200, 303),
        train_job("c0", "contact", 35, 303),
        {**train_job("v0", "target", 500), "split": "validation"},
    ]
    # The largest family comes first, then the smallest of another class.
    assert representatives(work) == ["c0", "b0", "h1"]
    assert representatives(work[:5]) == ["b4", "b0", "b2"]
    assert representatives(work[:2]) == ["b1", "b0"]
    same = [train_job(str(i), "backbone", 20, i // 2) for i in range(6)]
    assert representatives(same) == ["0", "2", "4"]


def test_preflight_choice_is_recorded(pool: Run) -> None:
    result = label(pool)
    path = pool.out / "qm/preflight.json"
    report = read(path)
    assert len(report["families"]) == 3
    assert report["uncovered_classes"] == []
    assert result["planned"] == 12
    work = jobs(pool)
    initial = preflight(pool, work)
    assert [j["family_id"] for j in initial[::4]] == report["families"]
    # Manifests from earlier versions hold the first family of each replica.
    path.unlink()
    assert preflight(pool, work) == initial
    assert label(pool)["pending"] == 12


@pytest.fixture
def exhausted(pool: Run) -> tuple[Run, str]:
    """Complete a preflight except for one job that ORCA cannot converge."""
    label(pool)
    fixture_batch(pool)
    first = jobs(pool)[0]
    folder = pool.out / "qm" / first["job_id"]
    (folder / "attempt_00/orca.out").write_text("edited")
    fixture_output(pool, first, 1)
    (folder / "attempt_01/orca.out").write_text("SCF NOT CONVERGED")
    assert not collect(pool)["cost"]["preflight_complete"]
    failure = next(rows(pool.out / "qm/quarantine.jsonl"))
    assert failure["family_id"] == first["family_id"]
    return pool, first["family_id"]


def test_replace_exhausted_family(exhausted: tuple[Run, str]) -> None:
    run, family = exhausted
    before = jobs(run)
    manifest = run.out / "qm/round_00.jsonl"
    original = manifest.read_bytes()
    spent = read(run.out / "qm/cost.json")["pilot_spent_core_hours"]
    complete = next(j["family_id"] for j in before if j["family_id"] != family)
    for name, reason, message in (
        (family, " ", "--reason"),
        ("missing", "SCF", "not in round"),
        (complete, "SCF", "exhausted or rejected"),
    ):
        with pytest.raises(ValueError, match=message):
            replace(run, name, reason)
    assert manifest.read_bytes() == original

    entry = replace(run, family, "SCF not converged")
    after = jobs(run)
    old, new = before[0], after[0]
    assert new["family_id"] == entry["replacement"] != family
    assert new["replaces"] == [family]
    for key in ("replica", "split", "fragment_class", "round"):
        assert new[key] == old[key]
    assert after[4:] == before[4:]
    assert len(list(rows(manifest))) == 12

    # Repeating the command completes an interruption before the manifest update.
    manifest.write_bytes(original)
    with pytest.raises(ValueError, match="manifest differs"):
        collect(run)
    assert replace(run, family, "ignored") == entry
    assert replacements(run) == [entry]

    # The failed calculations stay in the archive, the costs and the exclusions.
    cost = collect(run)["cost"]
    assert cost["retired_jobs"] == 4
    assert cost["pilot_spent_core_hours"] == pytest.approx(spent)
    assert cost["total_core_hours"] == pytest.approx(spent)
    with pytest.raises(ValueError, match="preflight"):
        label(run, expand=True, budget=Budget(1))
    assert label(run)["pending"] == 4
    result = fixture_batch(run)
    assert result["cost"]["preflight_complete"]
    assert result["cost"]["pilot_spent_core_hours"] > spent
    label(run, expand=True, budget=Budget(1))
    result = fixture_batch(run)
    assert result["accepted"] == 20
    assert result["failed_attempts"] == 2
    records = development(run)
    assert Counter(j["split"] for j in records) == {"train": 12, "validation": 4}
    assert family not in {j["family_id"] for j in records}
    tokens = read(run.out / "data/exclusions.json")["tokens"]
    assert {digest(family), digest(old["frame_id"])} <= set(tokens)

    score(run, "F0", mock_predictions(run, 0.02), source={"kind": "synthetic"})
    report = Path(validate(run)["report"])
    assert "Replaced families: 1." in report.read_text()


def test_replacement_limits(
    exhausted: tuple[Run, str], capsys: pytest.CaptureFixture[str]
) -> None:
    run, family = exhausted
    first = jobs(run)[0]
    args = ["replace", "--config", "config/demo.yaml", "--run-dir", str(run.out)]
    unfinished = run.out / "qm" / jobs(run)[1]["job_id"] / "attempt_01"
    unfinished.mkdir()
    assert main([*args, "--family", family, "--reason", "SCF"]) == 1
    assert "unfinished attempt" in capsys.readouterr().err
    unfinished.rmdir()
    audit = run.out / "selection/audit.jsonl"
    saved = audit.read_bytes()
    save_rows(
        audit,
        [r for r in rows(audit) if r["selected"] or r["replica"] != first["replica"]],
    )
    assert main([*args, "--family", family, "--reason", "SCF"]) == 1
    assert "No unused hydration candidates" in capsys.readouterr().err
    audit.write_bytes(saved)
    assert main([*args, "--family", family, "--reason", "SCF"]) == 0
    assert json.loads(capsys.readouterr().out)["reason"] == "SCF"
    assert main(["label", "--run-dir", str(run.out), "--family", family]) == 1
    assert "require replace" in capsys.readouterr().err
