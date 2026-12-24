"""Estimate how many independent frames each replica provides."""

from collections import defaultdict

import numpy as np
from ase.geometry import find_mic

from .geometry import Array, dihedrals, torsions
from .storage import Row


def residue_torsions(state: Row) -> list[dict[str, list[int]]]:
    """Find the named torsions of every group in the prepared system."""
    touching = defaultdict(list)
    for bond in state["bonds"]:
        for atom in bond:
            touching[atom].append(bond)
    result = []
    for group in state["groups"]:
        atoms = group["atoms"]
        bonds = [
            bond for name in ("N", "C", "CB") for bond in touching[atoms.get(name)]
        ]
        result.append(torsions(atoms, bonds, state["elements"]))
    return result


def backbone(state: Row) -> list[list[int]]:
    """List every phi and psi quartet of the prepared system."""
    return [
        angles[name]
        for angles in residue_torsions(state)
        for name in ("phi", "psi")
        if name in angles
    ]


def encode(frame: Row, quartets: list[list[int]]) -> Array:
    """Express a frame by torsion cosines and sines, which have no jumps."""
    if not quartets:
        return np.empty(0)
    points = np.asarray(frame["pos"], dtype=float)[quartets]
    vectors = find_mic(np.diff(points, axis=1).reshape(-1, 3), frame["cell"])[0]
    return dihedrals(vectors.reshape(-1, 3, 3)).ravel()


def inefficiency(series: Array) -> float | None:
    """Sum the normalized autocorrelation up to its first zero crossing.

    N correlated frames carry the information of N divided by this value.
    """
    count = len(series)
    centred = series - series.mean(axis=0) if count else series
    variance = float(np.sum(centred**2)) / max(count, 1)
    if count < 3 or variance < 1e-12:
        return None
    total = 1.0
    for lag in range(1, count):
        product = float(np.sum(centred[:-lag] * centred[lag:]))
        correlation = product / (count - lag) / variance
        if correlation <= 0:
            break
        total += 2 * (1 - lag / count) * correlation
    return total


def decorrelation(series: list[Array], stride_ps: float) -> Row:
    """Summarize one replica, leaving short or static trajectories undefined."""
    value = inefficiency(np.array(series))
    return {
        "frames": len(series),
        "statistical_inefficiency": value,
        "correlation_time_ps": None if value is None else value * stride_ps / 2,
        "effective_frames": None if value is None else len(series) / value,
    }
