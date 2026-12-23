"""Geodesic scans of training fragments, separate from the paired pilot."""

from collections import Counter
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
from ase import Atoms
from pydantic import Field, PositiveInt

from .config import Name, Schema
from .fragment import samples
from .geodesic import TOLERANCE, interpolate
from .geometry import Array, rmsd
from .orca import xyz
from .prepare import prepared
from .scan_geometry import fragment_bonds, validate_path
from .scan_qm import stage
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
    write,
)

# Discovery's site names distinguish interactions that share a pilot quota.
KINDS = {
    "backbone": "backbone",
    "chi1": "sidechain",
    "hbond": "hbond",
    "salt": "salt",
    "water": "water",
    "ion": "ion",
    "close": "close",
}


class ScanOptions(Schema):
    """Sampling choices that leave the parent experiment unchanged."""

    name: Name = "geodesic"
    kinds: list[str] = Field(default_factory=list)
    sites: list[str] = Field(default_factory=list)
    shell: Literal["small", "large"] = "small"
    images: int = Field(default=5, ge=3)
    per_kind: PositiveInt = 1


def candidates(run: Run, options: ScanOptions) -> dict[str, list[Row]]:
    """Include different motions with a shared A even if selection kept only one."""
    kinds = options.kinds or list(KINDS.values())
    groups: dict[str, list[Row]] = {name: [] for name in kinds}
    index = run.out / "fragments/index.jsonl"
    if not index.is_file():
        raise ValueError("Run fragment before scan")
    for item in rows(index):
        if run.cfg.sampling.split(item["replica"]) != item["split"]:
            raise ValueError("Scan parent has an inconsistent replica split")
        if item["split"] != "train" or (
            options.sites and item["site"] not in options.sites
        ):
            continue
        kind = (
            KINDS[item["site"].split("-", 1)[0]] if "source_core" in item else "custom"
        )
        if not options.kinds or kind in groups:
            groups.setdefault(kind, []).append(item)
    return groups


def scan_plan(run: Run, options: ScanOptions) -> Row:
    """Preview the maximum number of images before geometry checks."""
    index = run.out / "fragments/index.jsonl"
    counts = (
        {k: len(v) for k, v in candidates(run, options).items()}
        if index.is_file()
        else {}
    )
    return {
        "stage": "scan",
        "output": str(run.out / "scans" / options.name),
        "missing": [] if index.is_file() else [str(index)],
        "available": counts,
        "options": options.model_dump(),
        "max_images": options.images
        * sum(min(n, options.per_kind) for n in counts.values()),
        "submit": False,
    }


def torsions(state: Row, sample: Row, kind: str) -> list[tuple[str, list[int]]]:
    """Find the observed phi, psi or chi1 quartets, including cap neighbours."""
    core = sample["core_indices"]
    edges = fragment_bonds(state, sample)
    if kind == "sidechain":
        # Use the conventional branch for Ile, Val and Thr, independent of
        # atom ordering in the source topology.
        source = sample["source_atom_indices"]
        for group in state["groups"]:
            atoms = group["atoms"]
            if atoms.get("CB") != source[core[2]]:
                continue
            for name in ("CG", "CG1", "OG", "OG1", "SG"):
                if name in atoms and atoms[name] in source:
                    fourth = source.index(atoms[name])
                    if (core[2], fourth) in edges or (fourth, core[2]) in edges:
                        return [("chi1_deg", [*core[:3], fourth])]
        return []
    ca, n, c = core[:3]
    angles = []
    for i, j in edges:
        for a, b in ((i, j), (j, i)):
            if a == n and b != ca and sample["species"][b] == "C":
                angles.append(("phi_deg", [b, n, ca, c]))
            if a == c and sample["species"][b] == "N":
                angles.append(("psi_deg", [n, ca, c, b]))
    return angles


def measure(state: Row, sample: Row, kind: str, path: Array) -> tuple[str, list[float]]:
    """Measure the actual coordinate rather than assuming uniform increments."""
    core = sample["core_indices"]
    if kind == "custom":
        return "rmsd_A", [rmsd(path[0], p) for p in path]
    if kind in {"hbond", "salt", "close", "ion"}:
        distances = np.linalg.norm(path[:, core[0]] - path[:, core[1]], axis=1)
        return "distance_A", distances.tolist()
    angles = (
        [("water_orientation_deg", core)]
        if kind == "water"
        else torsions(state, sample, kind)
    )
    values: dict[str, Array] = {}
    for name, quartet in angles:
        try:
            raw = [Atoms(positions=p).get_dihedral(*quartet) for p in path]
        except ZeroDivisionError:
            continue
        series = np.unwrap(raw, period=360)
        values[name] = series - (360 if series[0] > 180 else 0)
    if not values:
        raise ValueError("No measurable torsion in fragment")
    name = max(values, key=lambda key: abs(values[key][-1] - values[key][0]))
    return name, values[name].tolist()


def path_images(
    run: Run, state: Row, item: Row, options: ScanOptions, kind: str, pair: list[Row]
) -> list[Row]:
    """Bind every image to its source frame, shell, ordered endpoints and seed."""
    if len(pair) != 2:
        raise ValueError("Expected two scan endpoints")
    start, end = pair
    path = interpolate(
        start["species"],
        np.asarray(start["pos"]),
        np.asarray(end["pos"]),
        options.images,
        run.seed,
    ).round(8)
    fractions = validate_path(state, start, end, path)
    coordinate, values = measure(state, start, kind, path)
    if not np.isfinite(values).all() or abs(values[0] - values[-1]) < 1e-7:
        raise ValueError("Target coordinate is unchanged or undefined")
    scan_id = digest([item["family_id"], options.shell, path.tolist()])
    records = []
    for i, coords in enumerate(path):
        sample = {
            **item,
            **start,
            "pos": coords.tolist(),
            "kind": kind,
            "coordinate": coordinate,
            "value": values[i],
            "scan_id": scan_id,
            "image_index": i,
            "images": len(path),
            "path_fraction": fractions[i],
            "sample_id": "s_" + digest([scan_id, i]),
            "fixture": run.cfg.fixture,
            "orca_major": run.cfg.reference.orca_major,
        }
        sample["variant"] = "A" if i == 0 else "B" if i == len(path) - 1 else "interior"
        sample["geometry_hash"] = digest(
            [sample[k] for k in ("species", "pos", "charge", "spin")]
        )
        records.append(sample)
    return records


def generate(
    run: Run, folder: Path, options: ScanOptions, groups: dict[str, list[Row]]
) -> tuple[list[Row], Row]:
    """Try subsequent training sites if a path fails its geometry checks."""
    state = prepared(run)
    images: list[Row] = []
    rejected = []
    counts: Counter[str] = Counter()
    for kind, items in groups.items():
        for item in items:
            pair = [s for s in samples(run, item) if s["shell"] == options.shell]
            try:
                path = path_images(run, state, item, options, kind, pair)
            except ValueError as error:
                rejected.append(
                    {"family_id": item["family_id"], "kind": kind, "reason": str(error)}
                )
                continue
            name = path[0]["scan_id"]
            write(folder / "paths" / f"{name}.xyz", (xyz(j) for j in path))
            images.extend(path)
            counts[kind] += 1
            if counts[kind] == options.per_kind:
                break
    save_rows(folder / "rejected.jsonl", rejected)
    coverage = {
        "available": {k: len(v) for k, v in groups.items()},
        "generated": dict(counts),
        "shortfall": {
            k: options.per_kind - counts[k]
            for k in groups
            if counts[k] < options.per_kind
        },
        "rejected": len(rejected),
    }
    save(folder / "coverage.json", coverage)
    if not images:
        raise ValueError(f"No eligible scan paths. See {folder / 'coverage.json'}")
    save_rows(folder / "images.jsonl", images)
    return images, coverage


def scan(run: Run, options: ScanOptions) -> Row:
    """Generate or resume a named set of scans and stage pending ORCA jobs."""
    folder = run.out / "scans" / options.name
    groups = candidates(run, options)
    identity = {
        "options": options.model_dump(),
        "reactiontools": version("reactiontools"),
        "tolerance": TOLERANCE,
        "seed": run.seed,
        "parents": digest(groups),
        "state": checksum(run.out / "system/state.json"),
    }
    with exclusive(folder / "scan.lock"):
        manifest = folder / "scan.json"
        if manifest.exists():
            saved = read(manifest)
            if identity != saved["identity"]:
                raise ValueError(
                    "Scan settings or inputs changed. Use a new --scan-name"
                )
            for filename, expected in saved["files"].items():
                if checksum(folder / filename) != expected:
                    raise ValueError(f"Changed scan artifact {filename}")
            images = list(rows(folder / "images.jsonl"))
            for image in images:
                if image["image_index"] == 0:
                    samples(run, image)
            coverage = read(folder / "coverage.json")
        else:
            run.complete("fragment")
            images, coverage = generate(run, folder, options, groups)
            files = [
                folder / "images.jsonl",
                folder / "coverage.json",
                folder / "rejected.jsonl",
                *sorted((folder / "paths").glob("*.xyz")),
            ]
            hashes = {str(p.relative_to(folder)): checksum(p) for p in files}
            save(manifest, {"identity": identity, "files": hashes})
        return {
            "output": str(folder),
            **coverage,
            "images": len(images),
            **stage(run, folder, images),
        }
