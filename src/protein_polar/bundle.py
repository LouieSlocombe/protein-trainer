"""Collect one verified model and its evidence into a portable archive."""

import gzip
import hashlib
import io
import sys
import tarfile
from pathlib import Path, PurePosixPath
from typing import Literal

import yaml
from pydantic import Field

from .benchmark import checked_benchmark, development
from .config import Schema, decided
from .ensemble import ensembles
from .export import verified_model
from .storage import (
    Row,
    Run,
    atomic_output,
    checksum,
    digest,
    encode,
    exclusive,
    read,
    rows,
    save,
)
from .validate import validate

FOUNDATION = "F0"
MANIFEST = "MANIFEST.json"
CHECKSUMS = "SHA256SUMS"


class Terms(Schema):
    """Release terms that only the user can supply."""

    schema_version: Literal[1]
    weights_source: str = Field(min_length=1)
    weights_license: str = Field(min_length=1)
    data_license: str = Field(min_length=1)
    limitations: str = Field(min_length=1)
    include_weights: bool


def evidence(run: Run, model: str) -> tuple[Row, Path, Path]:
    """Check every receipt, the benchmark and the export of one model."""
    for receipt in sorted((run.out / "checks").glob("*.json")):
        run.complete(receipt.stem)
    data_hash = digest(development(run))
    for name in (FOUNDATION, model):
        if checked_benchmark(run, name, data_hash) is None:
            raise ValueError(f"Benchmark {name} on the current development data first")
    record = read(run.out / "runs" / model / "metrics.json")
    exported = verified_model(run.out / "models" / model)
    request = read(exported.parent / "request.json")
    weights = Path(request["checkpoint"])
    if record["source"].get("weights_sha256") != request["checkpoint_hash"]:
        raise ValueError(f"{model} was exported from other weights than benchmarked")
    if not weights.is_file() or checksum(weights) != request["checkpoint_hash"]:
        raise ValueError(f"The weights of {model} changed or moved from {weights}")
    return record, exported, weights


def contents(run: Run, model: str) -> list[Path]:
    """List the files to copy, relative to the run directory."""
    names = [
        "run.json",
        "software.jsonl",
        "system/state.json",
        "data/manifest.jsonl",
        "qm/cost.json",
        "qm/boundary.json",
        "reports/metrics.json",
        "reports/decision.md",
        f"models/{model}/request.json",
        f"models/{model}/agreement.json",
        *(
            f"runs/{name}/{file}"
            for name in dict.fromkeys((FOUNDATION, model))
            for file in (
                "metrics.json",
                "errors.jsonl",
                "software.json",
                "training.json",
                "trained.json",
            )
        ),
        *(f"observables/{name}.json" for name in ensembles(run)),
    ]
    if run.complete("evaluation"):
        # The predictions stay behind, since they describe reserved samples.
        names.extend(
            f"evaluation/{name}"
            for name in ("frozen.json", "opened.json", "decision.json", "report.md")
        )
    patterns = (f"dynamics/{model}/*/result.json", "force-check/*/report.json")
    found = [p for pattern in patterns for p in sorted(run.out.glob(pattern))]
    listed = [run.out / name for name in names]
    return [p.relative_to(run.out) for p in (*listed, *found) if p.is_file()]


def omissions(run: Run, terms: Terms, weights: Path) -> list[Row]:
    """Explain what a recipient does not get, and where the originals are."""
    raw = "Large raw data. Summarized by the included reports."
    result = [
        {"name": name, "location": str(run.out / name), "reason": raw}
        for name in ("trajectories", "fragments", "selection", "qm", "dynamics")
        if (run.out / name).is_dir()
    ]
    if (run.out / "reserved").is_dir():
        result.append(
            {
                "name": "reserved",
                "location": str(run.out / "reserved"),
                "reason": "Blind labels must stay unavailable for development.",
            }
        )
    result.extend(
        {
            "name": f"input {name}",
            "location": str(path),
            "reason": "Input data. Identified by its checksum in run.json.",
        }
        for name, path in run.inputs.items()
    )
    if not terms.include_weights:
        result.append(
            {
                "name": "weights and exported model",
                "location": str(weights),
                "reason": "The user has not confirmed that they may be passed on.",
            }
        )
    return result


def splits(run: Run) -> Row:
    """Assign every development family, and only count the reserved replicas."""
    families: dict[str, dict[str, None]] = {"train": {}, "validation": {}}
    for job in rows(run.out / "data/manifest.jsonl"):
        families[job["split"]][job["family_id"]] = None
    return {
        "replicas": run.cfg.sampling.split_by_replica,
        "families": {split: list(ids) for split, ids in families.items()},
        "reserved_labels": run.cfg.labels_by_split["blind_test"],
    }


def guide(run: Run, model: str, terms: Terms, info: Row) -> str:
    """Write the first page a recipient reads."""
    evaluation = info["evaluation"]
    verdict = (
        f"The final evaluation of {evaluation['candidate']} recorded "
        f"`{evaluation['decision']}`. See evaluation/report.md."
        if evaluation
        else "No final evaluation exists. Treat this as a development result."
    )
    omitted = "\n".join(f"- {o['name']}: {o['reason']}" for o in info["omitted"])
    fixture = "\n**Synthetic fixture. The model has no meaning.**\n"
    return f"""# {model}
{fixture if run.cfg.fixture else ""}
{verdict}

Limitations: {terms.limitations}

## Contents

- `config/experiment.yaml` repeats the settings behind `run.json`.
- `data/manifest.jsonl` holds the development labels. `data/splits.json` lists the
  split of every replica and family.
- `reports/` and `runs/` hold the development comparison, errors and training record.
- `models/{model}/` holds the export and its agreement with the original weights.
- `run.json`, `software.jsonl` and `runs/*/software.json` record software versions.
- `qm/cost.json` and `dynamics/` record the resources used.

Not included

{omitted}

## Terms

- Foundation: {run.cfg.fit.foundation} from {terms.weights_source}
- Weights: {terms.weights_license}
- Data: {terms.data_license}

## Verify

    sha256sum --check {CHECKSUMS}
    python -m protein_polar.bundle .

## Repeat

Put the inputs named in `config/experiment.yaml` next to `config/`. Their checksums
are in `run.json`. The reference calculations need ORCA and an approved budget.

    protein-polar run --config config/experiment.yaml --run-dir work/repeat \\
      --seed {run.seed} --execute-local
    protein-polar run --config config/experiment.yaml --run-dir work/repeat \\
      --seed {run.seed} --execute-local --expand --budget-core-hours HOURS
    protein-polar benchmark --config config/experiment.yaml --run-dir work/repeat \\
      --seed {run.seed} --model {model} --checkpoint weights/{model}.model
    protein-polar validate --config config/experiment.yaml --run-dir work/repeat \\
      --seed {run.seed}
"""


def archive(path: Path, files: dict[str, bytes | Path]) -> None:
    """Write a reproducible archive without user names or times."""
    with (
        atomic_output(path) as output,
        gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as packed,
        tarfile.open(fileobj=packed, mode="w") as bundle,
    ):
        for name, source in sorted(files.items()):
            entry = tarfile.TarInfo(f"{path.name.removesuffix('.tar.gz')}/{name}")
            if isinstance(source, bytes):
                entry.size = len(source)
                bundle.addfile(entry, io.BytesIO(source))
            else:
                entry.size = source.stat().st_size
                with source.open("rb") as stream:
                    bundle.addfile(entry, stream)


def pack(run: Run, model: str, terms_path: Path) -> Row:
    """Verify, describe and archive one model."""
    terms = Terms.model_validate(decided(run.root / terms_path))
    # Rebuild the report, so that it cannot describe superseded results.
    validate(run)
    record, exported, weights = evidence(run, model)
    completed = run.complete("evaluation")
    evaluation = read(run.out / "evaluation/decision.json") if completed else None
    info: Row = {
        "schema_version": 1,
        "model": model,
        "fixture": run.cfg.fixture,
        "weights_sha256": record["source"]["weights_sha256"],
        "export_sha256": checksum(exported),
        "data_hash": record["data_hash"],
        "foundation": {
            "name": run.cfg.fit.foundation,
            "weights": read(run.out / "runs" / FOUNDATION / "metrics.json")["source"],
        },
        "terms": terms.model_dump(),
        "evaluation": evaluation
        and {
            "candidate": read(run.out / "evaluation/frozen.json")["plan"]["candidate"],
            "decision": evaluation["decision"],
        },
        "omitted": omissions(run, terms, weights),
    }
    files: dict[str, bytes | Path] = {
        str(PurePosixPath(p)): run.out / p for p in contents(run, model)
    }
    settings = run.cfg.model_dump(by_alias=True)
    files["config/experiment.yaml"] = yaml.safe_dump(settings, sort_keys=False).encode()
    files["data/splits.json"] = encode(splits(run)).encode()
    if terms.include_weights:
        files[f"weights/{model}.model"] = weights
        files[f"models/{model}/model.tmace"] = exported
    files["README.md"] = guide(run, model, terms, info).encode()
    reserved = (run.out / "reserved").resolve()
    if any(
        isinstance(source, Path) and source.resolve().is_relative_to(reserved)
        for source in files.values()
    ):
        raise ValueError("Reserved labels cannot be released")

    folder = run.out / "release"
    with exclusive(folder / "release.lock"):
        info["files"] = {name: hashed(files[name]) for name in sorted(files)}
        described = encode(info).encode()
        sums = {**info["files"], MANIFEST: hashed(described)}
        listing = "".join(f"{value}  {name}\n" for name, value in sums.items())
        files.update({MANIFEST: described, CHECKSUMS: listing.encode()})
        path = folder / f"{model}.tar.gz"
        archive(path, files)
        result = {
            "archive": str(path),
            "sha256": checksum(path),
            "files": len(files),
            "contain_local_paths": local_paths(run, files),
            "weights_included": terms.include_weights,
            "evaluation": info["evaluation"],
        }
        save(folder / f"{model}.json", result)
    return result


def hashed(source: bytes | Path) -> str:
    """Hash a file or content that has no file of its own."""
    if isinstance(source, Path):
        return checksum(source)
    return hashlib.sha256(source).hexdigest()


def local_paths(run: Run, files: dict[str, bytes | Path]) -> list[str]:
    """Find recorded paths, which can reveal the names of people or machines."""
    markers = [str(p).encode() for p in (run.root, run.out, Path.home())]
    result = []
    for name, source in files.items():
        if not name.endswith((".model", ".tmace")):
            data = source if isinstance(source, bytes) else source.read_bytes()
            if any(marker in data for marker in markers):
                result.append(name)
    return sorted(result)


def verify(folder: Path) -> Row:
    """Check an unpacked bundle using nothing but its own files."""
    info = read(folder / MANIFEST)
    expected = {**info["files"], MANIFEST: checksum(folder / MANIFEST)}
    lines = (folder / CHECKSUMS).read_text().splitlines()
    listed = {line[66:]: line[:64] for line in lines}
    found = {
        str(PurePosixPath(p.relative_to(folder)))
        for p in folder.rglob("*")
        if p.is_file() or p.is_symlink()
    }
    problems = [
        *(f"missing {name}" for name in sorted(expected.keys() - found)),
        *(f"unexpected {n}" for n in sorted(found - expected.keys() - {CHECKSUMS})),
        *(
            f"changed {name}"
            for name in sorted(expected.keys() & found)
            if (folder / name).is_symlink() or checksum(folder / name) != expected[name]
        ),
    ]
    if listed != expected:
        problems.append(f"{CHECKSUMS} differs from {MANIFEST}")
    if problems:
        raise ValueError("Invalid bundle: " + ", ".join(problems))
    model = info["model"]
    metrics = read(folder / f"runs/{model}/metrics.json")
    agreement = read(folder / f"models/{model}/agreement.json")
    consistent = [
        metrics["source"]["weights_sha256"] == info["weights_sha256"],
        metrics["data_hash"] == info["data_hash"],
        digest(list(rows(folder / "data/manifest.jsonl"))) == info["data_hash"],
        agreement["model_hash"] == info["export_sha256"],
        agreement["passed"],
    ]
    if info["terms"]["include_weights"]:
        consistent.extend(
            (
                info["files"][f"weights/{model}.model"] == info["weights_sha256"],
                info["files"][f"models/{model}/model.tmace"] == info["export_sha256"],
            )
        )
    if not all(consistent):
        raise ValueError("The bundled evidence describes different models or data")
    return {
        "model": model,
        "verified_files": len(expected),
        "weights_included": info["terms"]["include_weights"],
        "evaluation": info["evaluation"],
    }


if __name__ == "__main__":
    print(encode(verify(Path(sys.argv[1]))))
