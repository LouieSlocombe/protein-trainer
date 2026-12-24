"""Atomic artifacts and stable, content-derived identifiers."""

import fcntl
import hashlib
import json
import os
import platform
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import mkstemp
from typing import Any, BinaryIO, Self, TypedDict

from pydantic import NonNegativeInt

from .config import Experiment, Schema, Source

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


def _object(text: str, path: Path, number: int | None = None) -> Row:
    """Locate errors within a document or a stream of independent records."""
    try:
        item = json.loads(text)
    except json.JSONDecodeError as error:
        line = number or error.lineno
        raise ValueError(f"{path}:{line}:{error.colno} {error.msg}") from error
    if not isinstance(item, dict):
        raise ValueError(f"{path}:{number or 1} expected a JSON object")
    return item


def rows(path: Path) -> Iterator[Row]:
    """Read one JSON object per line."""
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            yield _object(line, path, number)


def read(path: Path) -> Row:
    """Read one JSON object."""
    return _object(path.read_text(encoding="utf-8"), path)


PACKAGES = (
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
    "reactiontools",
)


def software() -> Row:
    """Describe the code and dependencies of the current process."""
    return {
        "python": platform.python_version(),
        "revision": os.getenv("PROTEIN_POLAR_REVISION"),
        "source_hash": digest(
            {p.name: checksum(p) for p in Path(__file__).parent.glob("*.py")}
        ),
        "versions": {name: version(name) for name in PACKAGES},
    }


class _RunIdentity(Schema):
    config_hash: str
    seed: NonNegativeInt
    inputs: dict[str, str]


def _load_manifest(path: Path) -> tuple[Experiment, _RunIdentity]:
    """Verify the saved settings before applying defaults for newly added fields."""
    manifest = read(path)
    identity = _RunIdentity.model_validate(manifest.get("identity"))
    settings = manifest.get("configuration")
    if digest(settings) != identity.config_hash:
        raise ValueError(f"Run configuration changed in {path}. Use a new --run-dir")
    return Experiment.model_validate(settings), identity


@dataclass(frozen=True)
class Run:
    """Resolve data against the project, and artifacts under a single run."""

    cfg: Experiment
    root: Path
    out: Path
    seed: int

    @classmethod
    def open(cls, path: Path, destination: Path, seed: int) -> Self:
        """Locate the project above config/ independent of the working directory."""
        parent = path.resolve().parent
        root = parent.parent if parent.name == "config" else parent
        cfg = Experiment.read(path)
        out = (root / destination).resolve()
        return cls(cfg, root, out, seed)

    @classmethod
    def from_manifest(cls, out: Path) -> Self:
        """Restore a worker using only the run directory and its sealed settings."""
        cfg, identity = _load_manifest(out / "run.json")
        return cls(cfg, out, out, identity.seed)

    def set_source(self, source: Source | None) -> None:
        """Continue a raw run with the original source if none is specified."""
        path = self.out / "run.json"
        if source is not None:
            self.cfg.source = source
        elif self.cfg.source is None and path.exists():
            saved, _ = _load_manifest(path)
            self.cfg.source = saved.source

    def seal(self, stage: str, paths: list[Path]) -> None:
        """Record the exact outputs of a completed stage."""
        if not paths:
            raise ValueError(f"Cannot seal {stage} without outputs")
        save(
            self.out / "checks" / f"{stage}.json",
            {str(p.relative_to(self.out)): checksum(p) for p in paths},
        )

    def complete(self, stage: str) -> bool:
        """Fail closed on changed artifacts that may already have descendants."""
        path = self.out / "checks" / f"{stage}.json"
        if not path.exists():
            return False
        outputs = read(path)
        if not outputs:
            raise ValueError(f"Empty {stage} receipt in {path}")
        root = self.out.resolve()
        for name, expected in outputs.items():
            relative = Path(name)
            output = root / relative
            if (
                relative.is_absolute()
                or not output.resolve().is_relative_to(root)
                or not output.is_file()
                or checksum(output) != expected
            ):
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
        if self.cfg.source and not source_hash:
            raise ValueError("Initialize raw inputs with the source stage")
        inputs = (
            {"source": source_hash}
            if source_hash
            else {k: checksum(p) for k, p in self.inputs.items()}
        )
        if manifest.exists():
            saved, identity = _load_manifest(manifest)
            if (
                saved != self.cfg
                or identity.inputs != inputs
                or identity.seed != self.seed
            ):
                raise ValueError("Run inputs changed. Choose a new --run-dir")
            self._record_software()
            return
        settings = self.cfg.model_dump(by_alias=True)
        identity = _RunIdentity(
            config_hash=digest(settings), seed=self.seed, inputs=inputs
        )
        save(
            manifest,
            {
                "identity": identity.model_dump(),
                "configuration": settings,
                **software(),
            },
        )

    def environments(self) -> list[Row]:
        """List the original software and every change recorded on a later resume."""
        path = self.out / "software.jsonl"
        original = read(self.out / "run.json")
        keys = ("python", "revision", "source_hash", "versions")
        return [
            {key: original.get(key) for key in keys},
            *(rows(path) if path.exists() else ()),
        ]

    def _record_software(self) -> None:
        """Append a changed environment. Simulation keys depend on run.json itself."""
        current = software()
        history = self.environments()
        latest = {key: history[-1].get(key) for key in current}
        if latest != current:
            entry = {**current, "resumed": datetime.now(UTC).isoformat()}
            save_rows(self.out / "software.jsonl", [*history[1:], entry])

    def frames(self, replica: int) -> Iterator[Row]:
        """Stream the imported frames of a replica after checking the cache."""
        directory = self.out / f"trajectories/{replica}"
        path = directory / "frames.jsonl"
        if checksum(path) != read(directory / "complete.json")["sha256"]:
            raise ValueError("Trajectory cache changed. Run sample again")
        yield from rows(path)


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
