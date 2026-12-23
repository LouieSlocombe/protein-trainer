"""Geodesic scans between atom-matched, nonperiodic fragment geometries."""

from importlib import import_module

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from scipy.spatial.distance import pdist

from .geometry import Array, rmsd

# The usual reaction-scale tolerance leaves noticeable roughness in the much
# shorter paths between local perturbations of the same protein fragment.
TOLERANCE = 1e-5


def interpolate(
    species: list[str], start: Array, end: Array, images: int, seed: int
) -> Array:
    """Return a seeded reactiontools path in Å, including both exact endpoints."""
    if images < 3 or seed < 0:
        raise ValueError("A scan needs at least three images and a nonnegative seed")
    if len(species) < 2 or not all(atomic_numbers.get(s) for s in species):
        raise ValueError("Expected at least two physical atoms")
    endpoints = np.asarray([start, end], dtype=float)
    if endpoints.shape != (2, len(species), 3) or not np.isfinite(endpoints).all():
        raise ValueError("Expected finite Cartesian endpoints matching the atom count")
    if any(np.min(pdist(x)) < 1e-8 for x in endpoints):
        raise ValueError("Coincident atoms in a scan endpoint")
    if rmsd(*endpoints) < 1e-8:
        raise ValueError("Scan endpoints have no internal displacement")

    # Importing reactiontools also loads its plotting stack. Keep that off the
    # normal preparation, sampling and ORCA worker paths.
    rt = import_module("reactiontools")
    frames = [Atoms(species, positions=x, pbc=False) for x in endpoints]
    band = rt.geodesic_interpolate(frames, n_images=images, seed=seed, tol=TOLERANCE)
    if band is None or len(band) != images:
        raise ValueError("Unexpected number of geodesic images")

    # The optimizer changes the rigid frame of isolated molecules. Use a
    # straight reference solely for each rigid fit, preserving all distances.
    path = np.linspace(start, end, images, dtype=float)
    for i, frame in enumerate(band):
        if (
            frame.get_chemical_symbols() != species
            or not np.isfinite(frame.positions).all()
        ):
            raise ValueError("Invalid atoms or coordinates in a geodesic image")
        deviation, aligned = rt.align_geom(path[i], frame.positions)
        if i in (0, images - 1):
            if deviation > 1e-7:
                raise ValueError("Geodesic interpolation changed an endpoint")
        else:
            path[i] = aligned
    return path
