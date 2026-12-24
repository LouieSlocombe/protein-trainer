"""Check a finished MACE run against the command that was staged for it."""

import math
import re
from pathlib import Path

from .storage import Row, Run, checksum, digest, read, save

START = "===========VERIFYING SETTINGS==========="
NUMBER = r"([-+.\deE]+|nan|inf)"
LOSSES = {"weighted": "WeightedEnergyForcesLoss", "universal": "UniversalLoss"}
# MACE's default names for the target data and for multihead replay data.
TARGET_HEAD = "Default"


def options(command: list[str]) -> dict[str, str]:
    """Split a generated command line into its options."""
    return {
        name.removeprefix("--"): value
        for name, _, value in (item.partition("=") for item in command[1:])
    }


def _find(pattern: str, text: str, path: Path) -> str:
    """Take the last report, since MACE can repeat a line for each phase."""
    found: list[str] = re.findall(pattern, text)
    if not found:
        raise ValueError(f"Unfinished or unrecognized MACE log {path}")
    return found[-1]


def effective(text: str, staged: dict[str, str], path: Path) -> Row:
    """Read the options MACE used and refuse any that differ from the command."""
    loss = _find(r"INFO: (\w+Loss\(.*\))", text, path)
    used: Row = {
        "lr": float(_find(rf"INFO: Learning rate: {NUMBER}", text, path)),
        "ema_decay": float(_find(rf"Average with decay: {NUMBER}", text, path)),
        "batch_size": float(_find(rf"INFO: Batch size: {NUMBER}", text, path)),
        **{
            name: float(_find(rf"\b{name}={NUMBER}", loss, path))
            for name in ("energy_weight", "forces_weight")
        },
    }
    changed = [
        f"{name} {value:g} instead of {staged[name]}"
        for name, value in used.items()
        if not math.isclose(value, float(staged[name]), rel_tol=1e-6)
    ]
    if loss.partition("(")[0] != LOSSES[staged["loss"]]:
        changed.append(f"loss {loss} instead of {staged['loss']}")
    if changed:
        raise ValueError(f"MACE used {', '.join(changed)}. Inspect {path}")
    return {**used, "loss": loss}


def progress(text: str, path: Path) -> Row:
    """Compare the selected epoch with the foundation on the target validation set."""
    history = {
        epoch: {
            "loss": float(loss),
            "energy_rmse_meV_atom": float(energy),
            "force_rmse_meV_A": float(force),
        }
        for epoch, loss, energy, force in re.findall(
            rf"(Initial|Epoch \d+): head: {TARGET_HEAD}, loss=\s*{NUMBER}, "
            rf"RMSE_E_per_atom=\s*{NUMBER} meV, RMSE_F=\s*{NUMBER} meV",
            text,
        )
    }
    selected = _find(r"Loaded Stage one model from epoch (\d+)", text, path)
    first, best = history.get("Initial"), history.get(f"Epoch {selected}")
    if first is None or best is None or "INFO: Training complete" not in text:
        raise ValueError(f"Unfinished or unrecognized MACE log {path}")
    if not all(map(math.isfinite, best.values())):
        raise ValueError(f"The selected epoch has nonfinite errors in {path}")
    return {
        "epochs": len(history) - 1,
        "selected_epoch": int(selected),
        "foundation_validation": first,
        "validation": best,
        # The selected loss can fall while one of its two parts gets worse.
        "worse_than_foundation": [
            key for key, value in best.items() if value > first[key]
        ],
    }


def outcome(folder: Path) -> Row:
    """Bind the trained weights to the staged data and the settings MACE used."""
    record = read(folder / "training.json")
    for name, expected in record["files"].items():
        if checksum(folder / name) != expected:
            raise ValueError(f"Training file {name} changed in {folder}")
    staged = options(record["command"])
    log = folder / "logs" / f"{staged['name']}_run-{staged['seed']}.log"
    model = folder / "models" / f"{staged['name']}.model"
    if not log.is_file() or not model.is_file():
        raise ValueError(f"Training has not finished in {folder}")
    # A repeated run appends to the same log.
    text = log.read_text().rpartition(START)[2]
    return {
        "training_hash": digest(record),
        "policy": record["policy"],
        "seed": record["seed"],
        "mace": _find(r"INFO: MACE version: (\S+)", text, log),
        "heads": _find(r"INFO: Using heads: (.*)", text, log),
        "settings": effective(text, staged, log),
        **progress(text, log),
        "log_sha256": checksum(log),
        "model_sha256": checksum(model),
        "model": str(model.relative_to(folder)),
    }


def trained(run: Run, name: str) -> tuple[Path, str | None] | None:
    """Locate the checked weights and target head of a staged training run."""
    folder = run.out / "runs" / name
    if not (folder / "training.json").is_file():
        return None
    result = outcome(folder)
    save(folder / "trained.json", result)
    head = TARGET_HEAD if result["policy"] == "multihead" else None
    return folder / result["model"], head


def provenance(run: Run) -> dict[str, Row]:
    """Index the checked training runs by the weights they produced."""
    return {
        record["model_sha256"]: {"run": path.parent.name, **record}
        for path in sorted((run.out / "runs").glob("*/trained.json"))
        for record in [read(path)]
    }
