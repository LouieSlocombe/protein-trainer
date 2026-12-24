"""Development-only comparisons with paired parent-frame bootstrap intervals."""

from collections import defaultdict

import numpy as np

from .benchmark import checked_benchmark, development
from .boundary import sensitivity
from .dynamics import stability
from .ensemble import ensembles, table
from .forces import force_checks
from .jobs import replacements
from .storage import Row, Run, digest, read, save, write
from .training import provenance

PRIMARY = ("gaps", "shift", "core")


def intervals(baseline: list[Row], candidate: list[Row], seed: int) -> Row:
    """Resample whole parent frames, preserving all paired family observations."""
    reference = {r["family_id"]: r for r in baseline}
    target = {r["family_id"]: r for r in candidate}
    if reference.keys() != target.keys() or not reference:
        raise ValueError("Validation families differ across models")
    parents: dict[str, list[str]] = defaultdict(list)
    for key, item in reference.items():
        if item["frame_id"] != target[key]["frame_id"]:
            raise ValueError("Validation parent frames differ")
        parents[item["frame_id"]].append(key)
    groups = list(parents.values())
    if len(groups) < 2:
        return {"parents": len(groups), "intervals": None}
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(groups), size=(2000, len(groups)))
    result = {}
    for metric in PRIMARY:
        values = []
        for model in (reference, target):
            totals = np.array(
                [
                    [
                        np.abs(np.asarray(model[key][metric])).sum(),
                        np.size(model[key][metric]),
                    ]
                    for key in reference
                ]
            )
            indices = {key: i for i, key in enumerate(reference)}
            blocks = np.array(
                [totals[[indices[k] for k in keys]].sum(axis=0) for keys in groups]
            )
            sums = blocks[draws].sum(axis=1)
            values.append(sums[:, 0] / sums[:, 1])
        result[metric] = {
            "mae_95": np.percentile(values[1], [2.5, 97.5]).tolist(),
            "improvement_95": np.percentile(
                values[0] - values[1], [2.5, 97.5]
            ).tolist(),
        }
    return {"parents": len(groups), "intervals": result}


def interpretation(metrics: Row, limits: Row, comparison: Row, baseline: bool) -> str:
    """Describe remaining evidence gaps without issuing a release decision."""
    failed = [k for k in PRIMARY if metrics[k]["mae"] >= limits[k]]
    if failed:
        return {
            "gaps": "Inspect local distortions and paired energy gaps.",
            "shift": "Inspect larger shells, hydration and boundary sensitivity.",
            "core": "Inspect core force outliers by site and family.",
        }[failed[0]]
    if any(
        m[k]["mae"] >= limits[k] for m in metrics["by_class"].values() for k in PRIMARY
    ):
        return "Review classes exceeding a threshold."
    if not comparison["intervals"]:
        return "Inconclusive with one parent frame."
    if baseline:
        return "Foundation meets the development thresholds."
    bounds = [comparison["intervals"][k]["improvement_95"] for k in PRIMARY]
    if any(high < 0 for _, high in bounds):
        return "Review regression against the foundation."
    if any(low > 0 for low, _ in bounds):
        return "Improvement in at least one development metric."
    return "Improvement over the foundation is inconclusive."


def cautions(report: Row) -> list[str]:
    """Describe open problems that the error table cannot show."""
    lines = []
    boundary = report["boundary"]
    if boundary["sensitive"]:
        lines.append(
            f"The reference itself changes by more than a target between the two "
            f"shells in {boundary['sensitive']} of {boundary['families']} development "
            "families. Test a third shell or an embedded reference for them before "
            "adding more small fragments. See boundary in metrics.json."
        )
    checks = report["force_checks"]
    failed = [c["job_id"][:16] for c in checks if not c["passed"]]
    if failed:
        lines.append(
            "Reference forces disagree with energy differences for "
            f"{', '.join(failed)}. Resolve this before using any labels. "
            "See force_checks in metrics.json."
        )
    elif not checks:
        lines.append(
            "The reference forces have not been compared with energy differences. "
            "Run check-forces."
        )
    for model, trials in report["stability"].items():
        if stopped := sum(t["status"] != "completed" for t in trials):
            lines.append(
                f"{stopped} of {len(trials)} trials of {model} stopped on an "
                "instability. Learn from them with explore --live before longer runs. "
                "See stability in metrics.json."
            )
    if report["replacements"]:
        lines.append(
            f"Replaced families: {len(report['replacements'])}. Their reference "
            "calculations could not be completed, so similar cases are "
            "underrepresented. See replacements in metrics.json."
        )
    if len(report["environments"]) > 1:
        lines.append(
            f"The run used {len(report['environments'])} software environments. "
            "See environments in metrics.json."
        )
    if report["stale"]:
        lines.append(
            "Rebenchmark stale results for " + ", ".join(report["stale"]) + "."
        )
    return lines


def markdown(report: Row) -> str:
    """Render a concise review with units, uncertainty and explicit limitations."""
    limits = report["limits"]
    families = report["validation_families"]
    frames = report["parents"]
    family_unit = "family" if families == 1 else "families"
    frame_unit = "frame" if frames == 1 else "frames"
    blind = (
        f"The blind set was opened on {report['blind_opened']}. Later models need a "
        "new one."
        if report["blind_opened"]
        else "Blind evaluation remains deferred."
    )
    lines = ["# Development comparison", ""]
    if report["fixture"]:
        lines.extend(
            [
                "**Synthetic fixture. Labels, errors and costs are artificial.**",
                "",
            ]
        )
    lines.extend(
        [
            (
                f"Compared {families} validation {family_unit} from "
                f"{frames} source {frame_unit}. {blind} "
                "This report makes no deployment decision."
            ),
            "",
            "## Validation mean absolute errors",
            "",
            "| Model | Gap (kcal/mol) | Shift (kcal/mol) | Core (eV/Å) | Assessment |",
            "| --- | ---: | ---: | ---: | --- |",
            (
                f"| Target below | {limits['gaps']:g} | {limits['shift']:g} | "
                f"{limits['core']:g} | All three metrics |"
            ),
        ]
    )
    for model, data in report["models"].items():
        m = data["validation"]
        lines.append(
            f"| {model} | {m['gaps']['mae']:.4f} | {m['shift']['mae']:.4f} | "
            f"{m['core']['mae']:.4f} | {data['assessment']} |"
        )
    lines.extend(["", "## Paired differences from F0", ""])
    if report["parents"] < 2:
        lines.append(
            "The comparison is inconclusive. At least two source frames are "
            "needed to estimate a bootstrap interval."
        )
    else:
        lines.extend(
            [
                (
                    "Positive differences favour the candidate. The 95% intervals "
                    "resample source frames together with all their families. "
                    "Neighbouring frames may remain correlated."
                ),
                "",
            ]
        )
        for name, data in report["models"].items():
            if name != "F0":
                parts = []
                for key in PRIMARY:
                    lo, hi = data["intervals"][key]["improvement_95"]
                    parts.append(f"{key} [{lo:.4f}, {hi:.4f}]")
                lines.append(f"- {name} " + ", ".join(parts))
    if report["observables"]:
        lines.extend(
            [
                "",
                "## Ensemble observables",
                "",
                *table(report["observables"]),
                "",
                (
                    "Means and 95% intervals treat replicas as independent. An "
                    "observable is inconclusive with too few replicas or decorrelated "
                    "frames. See observables in metrics.json for side chains and "
                    "residue fluctuations."
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## Scope and follow-up",
            "",
            (
                f"Recorded reference cost was {report['core_hours']:.4f} core-hours. "
                "See metrics.json for class breakdowns, signed errors and tails."
            ),
            (
                "Check reference convergence, sampling and periodic stability "
                "before considering release. The fragment benchmark cannot establish "
                "ensemble accuracy."
            ),
        ]
    )
    lines.extend(cautions(report))
    return "\n".join(lines) + "\n"


def validate(run: Run) -> Row:
    """Compare only models benchmarked on exactly the current development labels."""
    records = development(run)
    data_hash = digest(records)
    cfg = run.cfg.criteria
    limits = {
        "gaps": cfg.gap_mae_kcal_mol,
        "shift": cfg.shift_mae_kcal_mol,
        "core": cfg.core_force_mae,
    }
    models: dict[str, Row] = {}
    residuals = {}
    stale = []
    for path in sorted((run.out / "runs").glob("*/metrics.json")):
        name = path.parent.name
        benchmark = checked_benchmark(run, name, data_hash)
        if benchmark is None:
            stale.append(name)
            continue
        models[name], errors = benchmark
        residuals[name] = [r for r in errors if r["split"] == "validation"]
    origins = provenance(run)
    for record in models.values():
        weights = record.get("source", {}).get("weights_sha256")
        if weights in origins:
            record["training"] = origins[weights]
    if "F0" not in models:
        raise ValueError("Benchmark F0 on the current development data first")
    for name, record in models.items():
        comparison = intervals(residuals["F0"], residuals[name], run.seed)
        record.update(comparison)
        record["assessment"] = interpretation(
            record["validation"], limits, comparison, name == "F0"
        )
    opened = run.out / "evaluation/opened.json"
    report = {
        "scope": "development_only",
        "blind_evaluated": False,
        "blind_opened": read(opened)["opened"] if opened.is_file() else None,
        "observables": ensembles(run),
        "fixture": run.cfg.fixture,
        "limits": limits,
        "models": models,
        "stale": stale,
        "parents": models["F0"]["parents"],
        "validation_families": len(residuals["F0"]),
        "core_hours": read(run.out / "qm/cost.json")["total_core_hours"],
        "boundary": sensitivity(records, cfg),
        "force_checks": force_checks(run),
        "stability": stability(run),
        "environments": run.environments(),
        "replacements": replacements(run),
        "units": {
            "gaps": "kcal/mol",
            "shift": "kcal/mol",
            "core": "eV/A",
            "caps": "eV/A",
            "force_change": "eV/A",
        },
    }
    folder = run.out / "reports"
    save(folder / "metrics.json", report)
    write(folder / "decision.md", [markdown(report)])
    return {
        "report": str(folder / "decision.md"),
        "models": list(models),
        "stale": stale,
        "validation_families": report["validation_families"],
        "scope": report["scope"],
    }
