"""Atomic artifacts and stable, content-derived identifiers."""

import fcntl
import hashlib
import json
import os
import platform
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import mkstemp
from typing import Any, BinaryIO, TypedDict

from .config import Experiment, Source

type Row = dict[str, Any]


class RowReceipt(TypedDict):
    """Count and digest of the exact JSON Lines bytes published."""

    count: int
    sha256: str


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


@contextmanager
def atomic_output(path: Path) -> Iterator[BinaryIO]:
    """Publish a completed file by renaming it within its destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = mkstemp(dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            yield stream
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write(path: Path, chunks: Iterable[str]) -> None:
    """Write UTF-8 text without exposing partial output."""
    with atomic_output(path) as stream:
        stream.writelines(chunk.encode() for chunk in chunks)


def save(path: Path, value: object) -> None:
    """Store a single JSON document."""
    write(path, [encode(value), "\n"])


def save_rows(path: Path, records: Iterable[Row]) -> RowReceipt:
    """Stream a manifest and compute its receipt in a single pass."""
    hasher = hashlib.sha256()
    count = 0
    with atomic_output(path) as stream:
        for item in records:
            line = (encode(item) + "\n").encode()
            stream.write(line)
            hasher.update(line)
            count += 1
    return {"count": count, "sha256": hasher.hexdigest()}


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
        cfg = Experiment.read(path)
        out = (root / destination).resolve()
        return cls(cfg, root, out, seed)

    def set_source(self, source: Source | None) -> None:
        """Continue a raw run with the original source if none is specified."""
        path = self.out / "run.json"
        if source is not None:
            self.cfg.source = source
        elif self.cfg.source is None and path.exists():
            saved = read(path)["configuration"].get("source")
            if saved:
                self.cfg.source = Source.model_validate(saved)

    def seal(self, stage: str, paths: list[Path]) -> None:
        """Record the exact outputs of a completed stage."""
        save(
            self.out / "checks" / f"{stage}.json",
            {str(p.relative_to(self.out)): checksum(p) for p in paths},
        )

    def complete(self, stage: str) -> bool:
        """Fail closed on changed artifacts that may already have descendants."""
        path = self.out / "checks" / f"{stage}.json"
        if not path.exists():
            return False
        for name, expected in read(path).items():
            if not (self.out / name).is_file() or checksum(self.out / name) != expected:
                raise ValueError(f"Changed {stage} output {name}. Use a new --run-dir")
        return True

    @property
    def inputs(self) -> dict[str, Path]:
        """Return resolved, user-supplied data locations."""
        if self.cfg.source:
            return {
                "state": self.out / "system/map.json",
                "topology": self.out / "system/topology.cif",
                **{
                    str(r): self.out / f"trajectories/{r}/replica.dcd"
                    for r in self.cfg.sampling.seeds
                },
            }
        return {
            "state": self.root / self.cfg.state_file,
            "topology": self.root / self.cfg.input,
            **{
                str(r): self.root
                / self.cfg.sampling.trajectory.replace("{replica}", str(r))
                for r in self.cfg.sampling.seeds
            },
        }

    def initialize(self, source_hash: str | None = None) -> None:
        """Refuse to reuse artifacts after changing the data, seed or protocol."""
        manifest = self.out / "run.json"
        settings = self.cfg.model_dump(by_alias=True)
        if self.cfg.source and not source_hash:
            raise ValueError("Initialize raw inputs with the source stage")
        identity = {
            "config_hash": digest(settings),
            "seed": self.seed,
            "inputs": {"source": source_hash}
            if source_hash
            else {k: checksum(p) for k, p in self.inputs.items()},
        }
        if manifest.exists():
            prior = read(manifest)
            saved = prior["identity"]
            # New optional fields may be absent in a prepared-input manifest.
            # Only accept their defaults after verifying the original digest.
            if (
                saved["config_hash"] != digest(prior["configuration"])
                or saved["inputs"] != identity["inputs"]
                or saved["seed"] != self.seed
                or Experiment.model_validate(prior["configuration"]) != self.cfg
            ):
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
                        "gemmi",
                        "pdbfixer",
                        "mdtraj",
                        "pyyaml",
                        "pydantic",
                    )
                },
            },
        )


@contextmanager
def exclusive(path: Path) -> Iterator[int]:
    """Release a writer lock automatically even after process termination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Worker already active for {path}") from error
        yield stream.fileno()
