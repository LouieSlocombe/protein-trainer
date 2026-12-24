"""Stable reference job identities and pilot selection order."""

from collections import Counter
from pathlib import Path

from .fragment import check_descriptors, samples
from .orca import PROTOCOL
from .storage import Row, Run, digest, read, rows

PREFLIGHT_FAMILIES = 3


def protocol_id(run: Run) -> str:
    """Identify the reference method independently of the job queue."""
    major = run.cfg.reference.orca_major
    return digest(
        [
            major,
            PROTOCOL,
            run.cfg.reference.model_dump(
                exclude={"orca_major", "max_retries", "max_accepted_pilot_labels"}
            ),
        ]
    )


def identifiers(protocol: str, family_id: str, geometry_hash: str) -> tuple[str, str]:
    """Derive job and sample IDs for both selected and held-out candidates."""
    job_id = digest([protocol, geometry_hash])
    return job_id, "s_" + digest([family_id, job_id])


def replacements(run: Run) -> list[Row]:
    """List retired families with their substitutes, oldest first."""
    path = run.out / "selection/replacements.jsonl"
    return list(rows(path)) if path.is_file() else []


def substituted(run: Run, selected: list[Row], round_id: int) -> list[Row]:
    """Apply recorded replacements in place, using the original candidate rows."""
    ledger = {
        e["retired"]: e["replacement"]
        for e in replacements(run)
        if e["round"] == round_id
    }
    if not ledger:
        return selected
    pool = {
        r["family_id"]: r
        for r in rows(run.out / "selection/audit.jsonl")
        if not r["duplicate"]
    }
    result = []
    for item in selected:
        family_id = item["family_id"]
        retired = []
        while family_id in ledger:
            retired.append(family_id)
            family_id = ledger[family_id]
        if retired:
            chosen = {
                k: v
                for k, v in pool[family_id].items()
                if k not in {"selected", "duplicate"}
            }
            item = {**chosen, "replaces": retired}  # noqa: PLW2901
        result.append(item)
    return result


def _bind(run: Run, selected: list[Row], round_id: int) -> list[Row]:
    """Attach the protocol, geometry and stable IDs to every family member."""
    major = run.cfg.reference.orca_major
    protocol = protocol_id(run)
    work = []
    for item in selected:
        if run.cfg.sampling.split(item["replica"]) != item["split"] or (
            round_id and item["split"] != "train"
        ):
            raise ValueError("Invalid acquisition or split")
        for sample in samples(run, item):
            job_id, sample_id = identifiers(
                protocol, item["family_id"], sample["geometry_hash"]
            )
            work.append(
                {
                    **item,
                    **sample,
                    "round": round_id,
                    "protocol_id": protocol,
                    # Existing ORCA 6 manifests must still match on resume.
                    **({"orca_major": major} if major != 6 else {}),
                    "job_id": job_id,
                    "sample_id": sample_id,
                    "fixture": run.cfg.fixture,
                }
            )
    return work


def jobs(run: Run, round_id: int = 0) -> list[Row]:
    """Bind selection, geometry and protocol to immutable calculation IDs."""
    selected = list(rows(run.out / f"selection/round_{round_id:02d}.jsonl"))
    selected = substituted(run, selected, round_id)
    expected = run.cfg.exploration.labels_per_round if round_id else run.cfg.labels
    if 4 * len(selected) != expected or len({r["family_id"] for r in selected}) != len(
        selected
    ):
        raise ValueError("Selection and label budget differ")
    # Finish a round that is already staged, even after the definition changes.
    if not round_manifest(run, round_id).exists():
        check_descriptors(selected)
    work = _bind(run, selected, round_id)
    if len({j["job_id"] for j in work}) != expected:
        raise ValueError("Duplicate geometry in selected labels")
    return work


def retired_jobs(run: Run) -> list[Row]:
    """Recover the calculations of replaced families for accounting and exclusion."""
    ledger = replacements(run)
    if not ledger:
        return []
    # Families from live trials appear only in the round that selected them.
    folder = run.out / "selection"
    pool = {
        r["family_id"]: r
        for path in (*folder.glob("round_*.jsonl"), folder / "audit.jsonl")
        for r in rows(path)
    }
    return [
        job
        for entry in ledger
        for job in _bind(run, [pool[entry["retired"]]], entry["round"])
    ]


def size_bin(job: Row) -> int:
    """Group calculations of similar cost by their number of atoms."""
    return len(job["species"]) // 50


def representatives(work: list[Row]) -> list[str]:
    """Spread the preflight over classes first, then over fragment sizes."""
    families: dict[str, Row] = {}
    for job in work:
        if job["split"] == "train":
            size = len(job["species"])
            family = families.setdefault(job["family_id"], {**job, "atoms": size})
            family["atoms"] = max(family["atoms"], size)
    sizes = sorted(f["atoms"] for f in families.values())
    chosen: list[Row] = []
    for target in (sizes[-1], sizes[0], sizes[len(sizes) // 2]):
        remaining = [f for f in families.values() if f not in chosen]
        if not remaining:
            break
        classes = {f["fragment_class"] for f in chosen}
        replicas = {f["replica"] for f in chosen}
        chosen.append(
            min(
                remaining,
                key=lambda f: (
                    f["fragment_class"] in classes,
                    abs(f["atoms"] - target),
                    f["replica"] in replicas,
                ),
            )
        )
    return [f["family_id"] for f in chosen]


def preflight(run: Run, work: list[Row]) -> list[Row]:
    """Take the training families chosen when the pilot was first staged."""
    path = run.out / "qm/preflight.json"
    train = [j for j in work if j["split"] == "train"]
    if path.is_file():
        chosen = set(read(path)["families"])
    elif round_manifest(run, 0).is_file():
        # Earlier versions took the first family of each replica without a record.
        first: dict[int, str] = {}
        for job in train:
            first.setdefault(job["replica"], job["family_id"])
        order = dict.fromkeys([*first.values(), *(j["family_id"] for j in train)])
        chosen = set(list(order)[:PREFLIGHT_FAMILIES])
    else:
        chosen = set(representatives(work))
    return [j for j in train if chosen & {j["family_id"], *j.get("replaces", [])}]


def coverage(run: Run, work: list[Row]) -> Row:
    """Describe which parts of the pilot the preflight cannot vouch for."""
    initial = preflight(run, work)
    classes = {j["fragment_class"] for j in initial}
    bins = {size_bin(j) for j in initial}
    return {
        "families": list(dict.fromkeys(j["family_id"] for j in initial)),
        "classes": sorted(classes),
        "atoms": sorted({len(j["species"]) for j in initial}),
        "uncovered_classes": sorted({j["fragment_class"] for j in work} - classes),
        "extrapolated_cost_bins": [
            {"atoms": [50 * k, 50 * k + 49], "jobs": n}
            for k, n in sorted(Counter(map(size_bin, work)).items())
            if k not in bins
        ],
    }


def round_manifest(run: Run, round_id: int) -> Path:
    """Give each reference round a single canonical manifest path."""
    return run.out / f"qm/round_{round_id:02d}.jsonl"


def staged_jobs(run: Run, round_id: int, expected: list[Row]) -> list[Row]:
    """Only the pilot may be staged as a partial manifest during preflight."""
    staged = list(rows(round_manifest(run, round_id)))
    if staged != expected and (round_id or staged != preflight(run, expected)):
        raise ValueError("QM manifest differs from selection")
    return staged
