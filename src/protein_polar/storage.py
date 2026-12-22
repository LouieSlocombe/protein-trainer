"""Atomic artifacts and stable, content-derived identifiers."""

import hashlib
import json
import os
import platform
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .config import Experiment

type Row = dict[str, Any]


def encode(value: object) -> str:
    """Return canonical JSON, rejecting nonfinite values."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: object) -> str:
    """Hash a JSON value, independent of map insertion order."""
    return hashlib.sha256(encode(value).encode()).hexdigest()


def checksum(path: Path) -> str:
    """Hash a file without loading trajectories into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path: Path, chunks: Iterable[str]) -> None:
    """Publish a file only when all chunks have been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.writelines(chunks)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def save(path: Path, value: object) -> None:
    """Store a single JSON document."""
    write(path, [encode(value), "\n"])


def save_rows(path: Path, records: Iterable[Row]) -> None:
    """Stream a JSON Lines manifest to disk."""
    write(path, (encode(item) + "\n" for item in records))


def rows(path: Path) -> Iterator[Row]:
    """Read one JSON object per line with a useful error on malformed input."""
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{number} expected a JSON object")
            yield item


def read(path: Path) -> Row:
    """Read one JSON object."""
    value: Row = json.loads(path.read_text())
    return value


@dataclass(frozen=True)
class Run:
    """Resolve data against the project, and artifacts under a single run."""

    cfg: Experiment
    root: Path
    out: Path
    seed: int

    @classmethod
    def open(cls, path: Path, destination: Path, seed: int) -> "Run":
        """Locate the project above config/ independent of the working directory."""
        parent = path.resolve().parent
        root = parent.parent if parent.name == "config" else parent
        return cls(Experiment.read(path), root, (root / destination).resolve(), seed)

    @property
    def inputs(self) -> dict[str, Path]:
        """Return resolved, user-supplied data locations."""
        return {
            "state": self.root / self.cfg.state_file,
            "topology": self.root / self.cfg.input,
            **{
                str(r): self.root
                / self.cfg.sampling.trajectory.replace("{replica}", str(r))
                for r in self.cfg.sampling.seeds
            },
        }

    def initialize(self) -> None:
        """Refuse to reuse artifacts after changing the data, seed or protocol."""
        manifest = self.out / "run.json"
        settings = self.cfg.model_dump(by_alias=True)
        identity = {
            "config_hash": digest(settings),
            "seed": self.seed,
            "inputs": {k: checksum(p) for k, p in self.inputs.items()},
        }
        if manifest.exists():
            if read(manifest)["identity"] != identity:
                raise ValueError("Run inputs changed. Choose a new --run-dir")
            return
        save(
            manifest,
            {
                "identity": identity,
                "configuration": settings,
                "python": platform.python_version(),
                "revision": os.getenv("PROTEIN_POLAR_REVISION"),
                "source_hash": digest(
                    {p.name: checksum(p) for p in Path(__file__).parent.glob("*.py")}
                ),
                "versions": {
                    p: version(p)
                    for p in (
                        "protein-polar",
                        "numpy",
                        "scipy",
                        "ase",
                        "openmm",
                        "mdtraj",
                        "pyyaml",
                        "pydantic",
                    )
                },
            },
        )
