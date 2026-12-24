"""Measure how much the reference itself changes with the fragment boundary."""

from collections import defaultdict

import numpy as np

from .benchmark import errors
from .config import Criteria
from .storage import Row


def _family(group: list[Row], limits: Criteria) -> Row:
    """Compare the two shells through the paired definitions used for models."""
    # Residuals against zero predictions are the negated reference values.
    zero = {
        j["sample_id"]: {
            "energy_eV": 0.0,
            "forces_eV_A": np.zeros_like(j["REF_forces"]),
        }
        for j in group
    }
    reference = errors(group, zero)
    change = np.abs(reference["force_change"])
    result = {
        "family_id": reference["family_id"],
        "site": group[0]["site"],
        "fragment_class": reference["fragment_class"],
        "split": reference["split"],
        "atoms": sorted({len(j["species"]) for j in group}),
        "gap_change_kcal_mol": -reference["shift"],
        "core_force_change_eV_A": float(change.mean()),
        "largest_component_eV_A": float(change.max()),
    }
    exceeded = {
        "gap": abs(reference["shift"]) > limits.shift_mae_kcal_mol,
        "core": change.mean() > limits.core_force_mae,
    }
    return {**result, "exceeds": [name for name, over in exceeded.items() if over]}


def sensitivity(records: list[Row], limits: Criteria) -> Row:
    """Summarize complete development families and name the sensitive ones."""
    groups: dict[str, list[Row]] = defaultdict(list)
    for job in records:
        if job["split"] not in {"train", "validation"}:
            raise ValueError("Boundary checks accept development labels only")
        if job["complete_family"]:
            groups[job["family_id"]].append(job)
    families = [_family(group, limits) for group in groups.values()]
    classes: dict[str, list[Row]] = defaultdict(list)
    for item in families:
        classes[item["fragment_class"]].append(item)

    def spread(items: list[Row], key: str) -> Row:
        values = np.abs([item[key] for item in items])
        return {"mean": float(values.mean()), "max": float(values.max())}

    return {
        "limits": {
            "gap_change_kcal_mol": limits.shift_mae_kcal_mol,
            "core_force_change_eV_A": limits.core_force_mae,
        },
        "families": len(families),
        "sensitive": sum(bool(item["exceeds"]) for item in families),
        "by_class": {
            name: {
                "families": len(items),
                "sensitive": sum(bool(item["exceeds"]) for item in items),
                **{
                    key: spread(items, key)
                    for key in ("gap_change_kcal_mol", "core_force_change_eV_A")
                },
            }
            for name, items in sorted(classes.items())
        },
        "details": families,
    }
