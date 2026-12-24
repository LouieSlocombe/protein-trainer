from pathlib import Path

import pytest

from protein_polar.collect import collect
from protein_polar.demo import fixture_batch
from protein_polar.label import Budget, label
from protein_polar.storage import Run, read, rows, save, save_rows


def test_duplicate_round_name_cannot_double_count_results(pool: Run) -> None:
    label(pool)
    fixture_batch(pool)
    report = pool.out / "qm/cost.json"
    before = read(report)
    alias = pool.out / "qm/round_0.jsonl"
    alias.write_bytes(alias.with_name("round_00.jsonl").read_bytes())
    with pytest.raises(ValueError, match="Unexpected round manifest"):
        collect(pool)
    assert read(report) == before


def test_expansion_rechecks_preflight_before_staging(pool: Run) -> None:
    label(pool)
    assert fixture_batch(pool)["cost"]["preflight_complete"]
    first = next(rows(pool.out / "data/manifest.jsonl"))
    manifest = pool.out / "qm/round_00.jsonl"
    original = manifest.read_bytes()
    Path(first["raw_output_path"]).with_suffix(".engrad").write_text("# truncated")
    with pytest.raises(ValueError, match="preflight"):
        label(pool, expand=True, budget=Budget(1))
    assert manifest.read_bytes() == original


def test_round_budget_includes_failed_attempts(pool: Run) -> None:
    label(pool)
    fixture_batch(pool)
    label(pool, expand=True, budget=Budget(1))
    fixture_batch(pool)
    used = {r["family_id"] for r in rows(pool.out / "selection/round_00.jsonl")}
    remaining = rows(pool.out / "selection/train_pool.jsonl")
    extra = next(r for r in remaining if r["family_id"] not in used)
    save_rows(pool.out / "selection/round_01.jsonl", [extra])
    assert label(pool, round_id=1, budget=Budget(1))["pending"] == 4
    root = pool.out / "qm"
    job = next(rows(root / "round_01.jsonl"))
    save(
        root / job["job_id"] / "attempt_00/status.json",
        {
            "job_id": job["job_id"],
            "synthetic": True,
            "exit_code": 1,
            "cores": 2,
            "elapsed_s": 1800,
        },
    )
    # The old report predates the failed attempt. Include the retry forecast too.
    assert read(root / "cost.json")["total_core_hours"] < 1
    with pytest.raises(ValueError, match="budget"):
        label(pool, round_id=1, budget=Budget(1))
    assert label(pool, round_id=1, budget=Budget(2))["pending"] == 4

    before = read(root / "cost.json")
    cost = collect(pool)["cost"]
    spending = cost["rounds"]["1"]
    assert spending["spent_core_hours"] == 1
    assert spending["remaining_jobs"] == 4
    assert 1 < spending["forecast_core_hours"] < 2
    assert cost["pilot_spent_core_hours"] == before["pilot_spent_core_hours"]
    assert cost["total_core_hours"] == pytest.approx(1 + cost["pilot_spent_core_hours"])
    assert collect(pool)["cost"] == cost
