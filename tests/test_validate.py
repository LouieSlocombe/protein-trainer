import numpy as np
import pytest

from protein_polar.__main__ import main
from protein_polar.benchmark import EV_KCAL_MOL, development
from protein_polar.boundary import sensitivity
from protein_polar.demo import demo, fixture_batch
from protein_polar.jobs import PREFLIGHT_FAMILIES
from protein_polar.label import label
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


def test_reference_sensitivity_to_the_boundary(run: Run) -> None:
    demo(run)
    records = development(run)
    family = [j for j in records if j["family_id"] == records[0]["family_id"]]
    energies = {("small", "A"): 1.0, ("small", "B"): 1.1}
    energies.update({("large", "A"): 5.0, ("large", "B"): 5.2})
    for job in family:
        job["REF_energy"] = energies[job["shell"], job["variant"]]
        forces = np.zeros((len(job["species"]), 3))
        if job["shell"] == "large":
            forces[job["core_indices"], 0] = -0.3
            # Atoms outside the shared core are not comparable.
            forces[job["cap_indices"]] = 99.0
        job["REF_forces"] = forces.tolist()
    result = sensitivity(family, run.cfg.criteria)
    detail = result["details"][0]
    assert detail["gap_change_kcal_mol"] == pytest.approx(0.1 * EV_KCAL_MOL)
    assert detail["core_force_change_eV_A"] == pytest.approx(0.1)
    assert detail["largest_component_eV_A"] == pytest.approx(0.3)
    assert detail["exceeds"] == ["gap", "core"]
    assert result["by_class"][detail["fragment_class"]]["sensitive"] == 1

    for job in family:
        job["REF_energy"] = 1.0
        job["REF_forces"] = np.zeros((len(job["species"]), 3)).tolist()
    assert sensitivity(family, run.cfg.criteria)["sensitive"] == 0
    incomplete = [{**j, "complete_family": False} for j in family]
    assert sensitivity(incomplete, run.cfg.criteria)["families"] == 0
    with pytest.raises(ValueError, match="development labels only"):
        sensitivity([{**family[0], "split": "blind_test"}], run.cfg.criteria)


def test_boundary_report_excludes_reserved_labels(pool: Run) -> None:
    label(pool)
    summary = fixture_batch(pool)
    report = read(pool.out / "qm/boundary.json")
    # The report is available after the preflight, before any expansion.
    assert report["families"] == PREFLIGHT_FAMILIES
    assert summary["boundary_sensitive_families"] == report["sensitive"]
    demo(pool)
    report = read(pool.out / "qm/boundary.json")
    assert {item["split"] for item in report["details"]} == {"train", "validation"}
    assert read(pool.out / "reports/metrics.json")["boundary"] == report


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
