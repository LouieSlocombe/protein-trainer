"""Stable reference job identities and pilot selection order."""

from pathlib import Path

from .fragment import check_descriptors, samples
from .orca import PROTOCOL
from .storage import Row, Run, digest, rows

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


def jobs(run: Run, round_id: int = 0) -> list[Row]:
    """Bind selection, geometry and protocol to immutable calculation IDs."""
    major = run.cfg.reference.orca_major
    protocol = protocol_id(run)
    selected = list(rows(run.out / f"selection/round_{round_id:02d}.jsonl"))
    expected = run.cfg.exploration.labels_per_round if round_id else run.cfg.labels
    if 4 * len(selected) != expected or len({r["family_id"] for r in selected}) != len(
        selected
    ):
        raise ValueError("Selection and label budget differ")
    # Finish a round that is already staged, even after the definition changes.
    if not round_manifest(run, round_id).exists():
        check_descriptors(selected)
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
    if len({j["job_id"] for j in work}) != expected:
        raise ValueError("Duplicate geometry in selected labels")
    return work


def preflight(work: list[Row]) -> list[Row]:
    """Take one complete training family per replica first, up to three."""
    train = [j for j in work if j["split"] == "train"]
    first: dict[int, str] = {}
    for job in train:
        first.setdefault(job["replica"], job["family_id"])
    order = list(dict.fromkeys([*first.values(), *(j["family_id"] for j in train)]))
    return [j for j in train if j["family_id"] in order[:PREFLIGHT_FAMILIES]]


def round_manifest(run: Run, round_id: int) -> Path:
    """Give each reference round a single canonical manifest path."""
    return run.out / f"qm/round_{round_id:02d}.jsonl"


def staged_jobs(run: Run, round_id: int, expected: list[Row]) -> list[Row]:
    """Only the pilot may be staged as a partial manifest during preflight."""
    staged = list(rows(round_manifest(run, round_id)))
    if staged != expected and (round_id or staged != preflight(expected)):
        raise ValueError("QM manifest differs from selection")
    return staged
