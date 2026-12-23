import pytest

from protein_polar.__main__ import main
from protein_polar.storage import Row, Run, read, save
from protein_polar.validate import interpretation, intervals, validate


def test_report_without_blind_access(run: Run) -> None:
    args = ["--config", "config/demo.yaml", "--run-dir", str(run.out)]
    assert main(["demo", *args]) == 0
    (run.out / "reserved").rename(run.out / "offline")
    assert main(["validate", *args]) == 0
    report = read(run.out / "reports/metrics.json")
    assert report["parents"] == 1
    assert report["models"]["F1"]["intervals"] is None
    assert report["blind_evaluated"] is False
    assert report["models"]["F0"]["validation"]["core"]["mae"] == pytest.approx(0.03)
    assert "inconclusive" in (run.out / "reports/decision.md").read_text()
    path = run.out / "runs/F1/metrics.json"
    save(path, {**read(path), "data_hash": "old"})
    assert validate(run)["stale"] == ["F1"]
    (run.out / "runs/F0/errors.jsonl").write_text("")
    with pytest.raises(ValueError, match="changed"):
        validate(run)


def test_paired_parent_bootstrap() -> None:
    baseline: list[Row] = [
        {
            "family_id": str(i),
            "frame_id": str(i // 2),
            "gaps": [0.4, 0.4],
            "core": [0.05, -0.05],
            "shift": -0.2,
        }
        for i in range(6)
    ]
    refined = [
        {**r, "gaps": [0.1, 0.1], "core": [0.0, 0.0], "shift": 0.0} for r in baseline
    ]
    result = intervals(baseline, refined, 77)
    assert result["parents"] == 3
    assert result["intervals"]["gaps"]["improvement_95"] == pytest.approx([0.3, 0.3])
    assert result == intervals(baseline, refined, 77)
    with pytest.raises(ValueError, match="families"):
        intervals(baseline, refined[:-1], 77)
    good = {
        "gaps": {"mae": 0.1},
        "shift": {"mae": 0.0},
        "core": {"mae": 0.0},
        "by_class": {},
    }
    limits = {"gaps": 0.5, "shift": 0.5, "core": 0.05}
    assert "Improvement" in interpretation(good, limits, result, False)
    assert "Foundation" in interpretation(good, limits, result, True)
    assert "regression" in interpretation(
        good, limits, intervals(refined, baseline, 77), False
    )
