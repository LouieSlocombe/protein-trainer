"""Immutable checksums for the raw files of a finished reference attempt."""

from pathlib import Path

from .storage import Row, checksum, read, save

FILES = ("geometry.xyz", "orca.inp", "orca.out", "orca.engrad", "status.json")

# Workers seal new attempts on completion. Attempts from earlier versions have no
# such receipt, so their first successful inspection sets the baseline instead.
COMPLETED = "completed.json"
ACCEPTED = "accepted.json"


def receipt(attempt: Path) -> Path | None:
    """Prefer the worker's checksums over a baseline taken on first acceptance."""
    for name in (COMPLETED, ACCEPTED):
        if (attempt / name).is_file():
            return attempt / name
    return None


def seal(attempt: Path, name: str = COMPLETED) -> None:
    """Record the files left by an attempt, whether or not it succeeded."""
    present = [attempt / f for f in FILES if (attempt / f).is_file()]
    save(attempt / name, {path.name: checksum(path) for path in present})


def finished(attempt: Path) -> bool:
    """Treat a sealed attempt without a status as damaged, not still running."""
    return (attempt / "status.json").is_file() or receipt(attempt) is not None


def changed(attempt: Path) -> list[str]:
    """List files that were edited, removed or added since the attempt was sealed."""
    path = receipt(attempt)
    if path is None:
        return []
    expected: Row = read(path)
    return [
        name
        for name in FILES
        if expected.get(name)
        != (checksum(attempt / name) if (attempt / name).is_file() else None)
    ]
