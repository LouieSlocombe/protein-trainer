"""Freeze the final evaluation, open the blind set once and record a decision."""

import math
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import numpy as np
import yaml
from pydantic import Field, NonNegativeFloat, model_validator

from .benchmark import aligned, checked_benchmark, development, errors, summarize
from .boundary import sensitivity
from .collect import inspect_job
from .config import Name, Schema
from .decorrelation import inefficiency
from .dynamics import trial_results
from .ensemble import CLASSICAL, chi1_series, ensembles, one_hot
from .export import verified_model
from .forces import force_checks
from .geometry import Array
from .inference import predict, resolve_weights
from .jobs import jobs, protocol_id
from .storage import (
    Row,
    Run,
    checksum,
    digest,
    exclusive,
    read,
    rows,
    save,
    save_rows,
    software,
    write,
)
from .validate import PRIMARY, intervals
from .workflow import batch

FOUNDATION = "F0"
DRAWS = 2000
type Fraction = Annotated[float, Field(ge=0, le=1)]


class Measured(Schema):
    """Independent side-chain populations of the selected residues."""

    source: str = Field(min_length=1)
    uncertainty: Fraction
    populations: dict[str, list[Fraction]] = Field(min_length=1)

    @model_validator(mode="after")
    def normalized(self) -> Self:
        """Require three populations per residue that sum to one."""
        for residue, values in self.populations.items():
            if len(values) != 3 or not math.isclose(sum(values), 1, abs_tol=0.01):
                raise ValueError(f"Populations of {residue} must be three and sum to 1")
        return self


class Tolerances(Schema):
    """Largest acceptable deviations, fixed before the blind set is opened."""

    primary_deviation: Fraction
    boundary_sensitive_fraction: Fraction


class Plan(Schema):
    """Scientific decisions that the software cannot make."""

    schema_version: Literal[1]
    candidate: Name
    scope: str = Field(min_length=1)
    limitations: str = Field(min_length=1)
    primary_observable: Literal["chi1_populations"]
    reference: Measured
    tolerances: Tolerances
    critical_classes: dict[str, NonNegativeFloat]

    @classmethod
    def load(cls, path: Path) -> Self:
        """Name every decision that is still open."""
        data = yaml.safe_load(path.read_text())
        if missing := sorted(_open(data)):
            raise ValueError(f"Decide on {', '.join(missing)} in {path}")
        plan = cls.model_validate(data)
        if plan.candidate == FOUNDATION:
            raise ValueError("The candidate must be a refined model")
        return plan


def _open(value: Any, name: str = "") -> list[str]:
    """List the null entries of a nested mapping."""
    if value is None:
        return [name or "the plan"]
    if isinstance(value, dict):
        prefix = name + "." if name else ""
        return [entry for k, v in value.items() for entry in _open(v, f"{prefix}{k}")]
    return []


def model_identity(run: Run, name: str, data_hash: str) -> Row:
    """Bind a model to its weights, export, trials and development errors."""
    benchmark = checked_benchmark(run, name, data_hash)
    if benchmark is None:
        raise ValueError(f"Benchmark {name} on the current development data first")
    record = benchmark[0]
    if record["source"]["kind"] != "inference":
        raise ValueError(f"The benchmark of {name} did not come from its weights")
    if name not in ensembles(run):
        raise ValueError(f"Run dynamics and observe for {name} first")
    exported = verified_model(run.out / "models" / name)
    request = read(exported.parent / "request.json")
    weights = record["source"]["weights_sha256"]
    if request["checkpoint_hash"] != weights:
        raise ValueError(f"{name} was exported from other weights than benchmarked")
    trials = trial_results(run, name)
    if any(t is None or t["model_hash"] != checksum(exported) for t in trials.values()):
        raise ValueError(f"The trials of {name} used another export")
    staged = read(run.out / "runs" / name / "inference.json")
    if staged["head"] != request["head"]:
        raise ValueError(f"{name} was exported with another head than benchmarked")
    return {
        "weights_sha256": weights,
        "head": request["head"],
        "export_sha256": checksum(exported),
        "observables_sha256": checksum(run.out / f"observables/{name}.json"),
        "benchmark_hash": digest(record),
    }


def blind_ready(run: Run) -> str:
    """Require accepted blind calculations, reporting nothing else about them."""
    path = run.out / "reserved/manifest.jsonl"
    expected = [j for j in jobs(run, 0) if j["split"] == "blind_test"]
    statuses = Counter(inspect_job(run, j, [])["status"] for j in expected)
    if not expected or statuses["accepted"] != len(expected) or not path.is_file():
        raise ValueError("Complete and collect the reserved calculations first")
    return checksum(path)


def freeze(run: Run, plan: Plan) -> Row:
    """Describe everything that the result may depend on."""
    records = development(run)
    data_hash = digest(records)
    reports = ensembles(run)
    if CLASSICAL not in reports:
        raise ValueError("Run observe for the classical replicas first")
    known = (reports[CLASSICAL]["chi1"] or {"residues": {}})["residues"]
    if unknown := plan.reference.populations.keys() - known.keys():
        raise ValueError(f"No chi1 observable for {', '.join(sorted(unknown))}")
    if unknown := plan.critical_classes.keys() - run.cfg.fragments.quotas.keys():
        raise ValueError(f"Unknown fragment class {', '.join(sorted(unknown))}")
    return {
        "plan": plan.model_dump(),
        "criteria": run.cfg.criteria.model_dump(by_alias=True),
        "run_hash": checksum(run.out / "run.json"),
        "source_hash": software()["source_hash"],
        "protocol_id": protocol_id(run),
        "data_hash": data_hash,
        "blind_sha256": blind_ready(run),
        "classical_sha256": checksum(run.out / f"observables/{CLASSICAL}.json"),
        "force_checks": [
            {k: c[k] for k in ("job_id", "passed")} for c in force_checks(run)
        ],
        "models": {
            name: model_identity(run, name, data_hash)
            for name in (FOUNDATION, plan.candidate)
        },
    }


def _frozen(run: Run) -> Row:
    return read(run.out / "evaluation/frozen.json")


def blind_records(run: Run) -> list[Row]:
    """Read the reserved labels, which only an opened evaluation may do."""
    folder = run.out / "evaluation"
    if not (folder / "opened.json").is_file():
        raise ValueError("The blind set has not been opened")
    path = run.out / "reserved/manifest.jsonl"
    if checksum(path) != _frozen(run)["blind_sha256"]:
        raise ValueError("The reserved data changed after the evaluation was frozen")
    records = list(rows(path))
    if any(
        j["split"] != "blind_test"
        or run.cfg.sampling.split(j["replica"]) != "blind_test"
        or not j["complete_family"]
        or j["status"] != "accepted"
        for j in records
    ):
        raise ValueError("Incomplete or misplaced reserved labels")
    return records


def worker(out: Path, name: str) -> None:
    """Predict the opened blind set with exactly the frozen weights."""
    run = Run.from_manifest(out)
    records = blind_records(run)
    frozen = _frozen(run)
    dest = out / "runs" / name
    request = read(dest / "inference.json")
    weights = resolve_weights(dest, request, digest(request))
    identity = frozen["models"][name]
    if (weights["sha256"], request["head"]) != (
        identity["weights_sha256"],
        identity["head"],
    ):
        raise ValueError(f"The weights of {name} changed after freezing")
    predictions = predict(weights["path"], request["head"], records)
    save_rows(out / f"evaluation/{name}.predictions.jsonl", predictions)


def deviations(
    states: dict[int, Array], columns: list[int], target: Array, seed: int
) -> Array:
    """Bootstrap the mean population deviation over decorrelated blocks.

    The first value uses all frames. Blocks keep all residues of a frame together.
    """
    blocks = []
    for series in states.values():
        chosen = one_hot(series[:, columns])
        flat = chosen.reshape(len(series), -1)
        length = math.ceil(inefficiency(flat) or len(series))
        for start in range(0, len(series), length):
            part = chosen[start : start + length]
            blocks.append(np.append(part.sum(axis=0).ravel(), len(part)))
    totals = np.array(blocks)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(totals), np.full(len(totals), 1 / len(totals)), DRAWS)
    sums = np.concatenate([totals.sum(axis=0)[None], weights @ totals])
    populations = (sums[:, :-1] / sums[:, -1:]).reshape(len(sums), len(columns), 3)
    return np.asarray(0.5 * np.abs(populations - target).sum(axis=2).mean(axis=1))


def primary(run: Run, plan: Plan) -> Row:
    """Compare every ensemble with the independent populations."""
    residues = list(plan.reference.populations)
    target = np.array([plan.reference.populations[r] for r in residues])
    reports = ensembles(run)
    result: Row = {"residues": residues, "ensembles": {}}
    draws = {}
    for offset, name in enumerate((CLASSICAL, FOUNDATION, plan.candidate)):
        found = reports[name]["chi1"]["residues"]
        columns = [list(found).index(r) for r in residues]
        draws[name] = deviations(
            chi1_series(run, name), columns, target, run.seed + offset
        )
        populations = np.array([found[r]["populations"] for r in residues])
        result["ensembles"][name] = {
            "deviation": float(draws[name][0]),
            "interval_95": np.percentile(draws[name][1:], [2.5, 97.5]).tolist(),
            "by_residue": dict(
                zip(
                    residues,
                    (0.5 * np.abs(populations - target).sum(axis=1)).tolist(),
                    strict=True,
                )
            ),
            "unresolved": [r for r in residues if not found[r]["resolved"]],
        }
    gain = draws[FOUNDATION][1:] - draws[plan.candidate][1:]
    result["improvement_95"] = np.percentile(gain, [2.5, 97.5]).tolist()
    return result


def fragments(run: Run, plan: Plan, seed: int) -> Row:
    """Score both frozen models on the opened families."""
    records = blind_records(run)
    families: dict[str, list[Row]] = defaultdict(list)
    for job in records:
        families[job["family_id"]].append(job)
    residuals = {}
    models = {}
    for name in (FOUNDATION, plan.candidate):
        path = run.out / f"evaluation/{name}.predictions.jsonl"
        lookup = aligned(records, list(rows(path)))
        residuals[name] = [errors(group, lookup) for group in families.values()]
        classes = sorted({r["fragment_class"] for r in residuals[name]})
        models[name] = {
            **summarize(residuals[name]),
            "by_class": {
                c: summarize([r for r in residuals[name] if r["fragment_class"] == c])
                for c in classes
            },
        }
    comparison = intervals(residuals[FOUNDATION], residuals[plan.candidate], seed)
    return {"models": models, **comparison}


def misses(evidence: Row, plan: Plan, limits: Row, name: str) -> list[str]:
    """List the predeclared tolerances that a model misses."""
    blind = evidence["fragments"]["models"][name]
    failed = [
        f"{key} error {blind[key]['mae']:.3g} is not below {limits[key]:g}"
        for key in PRIMARY
        if blind[key]["mae"] >= limits[key]
    ]
    upper = evidence["primary"]["ensembles"][name]["interval_95"][1]
    if upper > plan.tolerances.primary_deviation:
        failed.append(
            f"primary deviation could be {upper:.3g}, above "
            f"{plan.tolerances.primary_deviation:g}"
        )
    return failed


def unsettled(evidence: Row, plan: Plan) -> list[str]:
    """List reference and sampling problems that no model comparison can settle."""
    issues = []
    checks = evidence["force_checks"]
    if not checks or not all(c["passed"] for c in checks):
        issues.append("Reference forces are unverified or inconsistent")
    boundary = evidence["boundary"]
    share = boundary["sensitive"] / max(1, boundary["families"])
    if share > plan.tolerances.boundary_sensitive_fraction:
        issues.append(f"The boundary changes the reference in {share:.0%} of families")
    result = evidence["primary"]["ensembles"]
    for name in (FOUNDATION, plan.candidate):
        if evidence["stopped"][name]:
            continue
        if missing := result[name]["unresolved"]:
            issues.append(f"{name} sampled too little for {', '.join(missing)}")
    tested = evidence["fragments"]["models"][FOUNDATION]["by_class"]
    if untested := sorted(plan.critical_classes.keys() - tested.keys()):
        issues.append(f"The blind set has no {' or '.join(untested)} family")
    if plan.reference.uncertainty > plan.tolerances.primary_deviation:
        issues.append("The reference is less certain than the tolerance")
    return issues


def decide(evidence: Row, plan: Plan, limits: Row) -> Row:
    """Apply the frozen rules in a fixed order and explain the outcome."""
    candidate = plan.candidate
    blind = evidence["fragments"]["models"]
    reasons = []
    if stopped := evidence["stopped"][candidate]:
        reasons.append(f"{candidate}: {stopped} unstable trials")
    for name, allowed in plan.critical_classes.items():
        pair = [blind[m]["by_class"].get(name) for m in (FOUNDATION, candidate)]
        if None in pair:
            # Reported below, since no model comparison can settle it.
            continue
        change = pair[1]["gaps"]["mae"] - pair[0]["gaps"]["mae"]
        if change > allowed:
            reasons.append(f"The {name} gap error rose by {change:.3g} kcal/mol")
    missed = {
        name: [f"{name}: {r}" for r in misses(evidence, plan, limits, name)]
        for name in (FOUNDATION, candidate)
    }
    reasons.extend(missed[candidate])
    foundation = missed[FOUNDATION]
    if evidence["stopped"][FOUNDATION]:
        foundation.append(f"{FOUNDATION}: unstable trials")
    improvement = evidence["primary"]["improvement_95"][0] > 0
    issues = unsettled(evidence, plan)
    if issues:
        decision, reasons = "resolve_reference_or_sampling_issue", issues
    elif not reasons and improvement:
        decision = "deploy_refined"
        reasons = ["The candidate meets every tolerance and improves the observable"]
    elif not foundation:
        decision = "retain_foundation"
        reasons = reasons or ["The improvement over the foundation is inconclusive"]
    elif reasons:
        decision, reasons = "collect_targeted_data", [*reasons, *foundation]
    else:
        # Only the candidate passes, yet its advantage is within the uncertainty.
        decision = "resolve_reference_or_sampling_issue"
        reasons = ["The improvement over the foundation is inconclusive", *foundation]
    return {"decision": decision, "reasons": reasons}


def finish(run: Run, plan: Plan, frozen: Row) -> Row:
    """Combine the opened labels with the frozen ensembles and record a decision."""
    folder = run.out / "evaluation"
    criteria = run.cfg.criteria
    limits = {
        "gaps": criteria.gap_mae_kcal_mol,
        "shift": criteria.shift_mae_kcal_mol,
        "core": criteria.core_force_mae,
    }
    trials = {n: trial_results(run, n) for n in (FOUNDATION, plan.candidate)}
    evidence = {
        "fragments": fragments(run, plan, run.seed),
        "primary": primary(run, plan),
        "boundary": {
            k: v
            for k, v in sensitivity(development(run), criteria).items()
            if k in {"families", "sensitive"}
        },
        "force_checks": frozen["force_checks"],
        "stopped": {
            n: sum(
                t is not None and t["status"] != "completed" for t in results.values()
            )
            for n, results in trials.items()
        },
    }
    result = {
        **decide(evidence, plan, limits),
        "fixture": run.cfg.fixture,
        "frozen_id": digest(frozen),
        "opened": read(folder / "opened.json")["opened"],
        "limits": limits,
        "evidence": evidence,
        "resources": {
            "reference_core_hours": read(run.out / "qm/cost.json")["total_core_hours"],
            "seconds_per_step": {
                n: [t["seconds_per_step"] for t in results.values() if t]
                for n, results in trials.items()
            },
        },
        "environments": run.environments(),
    }
    save(folder / "decision.json", result)
    write(folder / "report.md", [report(result, plan)])
    predictions = [folder / f"{n}.predictions.jsonl" for n in trials]
    files = ("frozen.json", "opened.json", "decision.json", "report.md")
    run.seal("evaluation", [*(folder / f for f in files), *predictions])
    return result


def report(result: Row, plan: Plan) -> str:
    """Summarize the outcome, its evidence and its limits for a reader."""
    blind = result["evidence"]["fragments"]["models"]
    observed = result["evidence"]["primary"]["ensembles"]
    lines = ["# Final evaluation", ""]
    if result["fixture"]:
        lines.extend(["**Synthetic fixture. This decision has no meaning.**", ""])
    lines.extend(
        [
            f"Decision: `{result['decision']}`",
            "",
            *(f"- {reason}" for reason in result["reasons"]),
            "",
            f"Scope: {plan.scope}",
            "",
            f"Limitations: {plan.limitations}",
            "",
            "## Blind fragment errors",
            "",
            "| Model | Gap (kcal/mol) | Shift (kcal/mol) | Core (eV/Å) |",
            "| --- | ---: | ---: | ---: |",
            *(
                f"| {name} | "
                + " | ".join(f"{data[key]['mae']:.4f}" for key in PRIMARY)
                + " |"
                for name, data in blind.items()
            ),
            "",
            "## Deviation from the reference populations",
            "",
            f"Reference: {plan.reference.source}",
            "",
            "| Ensemble | Mean deviation | 95% interval |",
            "| --- | ---: | ---: |",
            *(
                f"| {name} | {data['deviation']:.3f} | "
                f"{data['interval_95'][0]:.3f} to {data['interval_95'][1]:.3f} |"
                for name, data in observed.items()
            ),
            "",
            (
                f"The blind set was opened on {result['opened']} for the evaluation "
                f"`{result['frozen_id'][:16]}`. It cannot test another model. If this "
                "result informs further training, treat it as development data and "
                "collect a new independent blind set."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def evaluate(run: Run, path: Path, authorization: str | None, submit: bool) -> Row:
    """Freeze, open or finish the evaluation, depending on what exists."""
    folder = run.out / "evaluation"
    with exclusive(folder / "evaluation.lock"):
        if run.complete("evaluation"):
            result = read(folder / "decision.json")
            if Plan.load(run.root / path).model_dump() != _frozen(run)["plan"]:
                raise ValueError("The evaluation was completed with another plan")
            return {k: result[k] for k in ("decision", "reasons", "frozen_id")}
        plan = Plan.load(run.root / path)
        current = freeze(run, plan)
        key = digest(current)
        opened = (folder / "opened.json").is_file()
        if opened and _frozen(run) != current:
            raise ValueError(
                "The blind set was already opened for another plan, model or data"
            )
        if not opened:
            save(folder / "frozen.json", current)
            if authorization != key[:16]:
                if authorization:
                    raise ValueError(f"The frozen evaluation is {key[:16]}")
                return {"frozen_id": key[:16], "blind_opened": False}
            # Record the opening before anything reads a reserved label.
            save(
                folder / "opened.json",
                {"frozen_id": key, "opened": datetime.now(UTC).isoformat()},
            )
        names = (FOUNDATION, plan.candidate)
        commands = [
            ["python", "-m", "protein_polar.evaluate", str(run.out), name]
            for name in names
            if not (folder / f"{name}.predictions.jsonl").is_file()
        ]
        if commands:
            launch = batch(run, "evaluate", commands, submit)
            return {"frozen_id": key[:16], "blind_opened": True, **launch}
        result = finish(run, plan, current)
        return {k: result[k] for k in ("decision", "reasons", "frozen_id")}


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])
