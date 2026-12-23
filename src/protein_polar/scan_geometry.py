"""Check the ordered, nonperiodic fragment images of a geodesic scan."""

import numpy as np
from scipy.spatial.distance import pdist

from .geometry import Array, links, rmsd
from .storage import Row


def _mapped_atoms(state: Row, sample: Row) -> dict[int, int]:
    """Recover the fragment's physical atoms in topology order, excluding caps."""
    source = sample["source_atom_indices"]
    selected = {i for i in source if i is not None}
    groups = [g for g in state["groups"] if selected.intersection(g["atoms"].values())]
    physical = sorted(
        {i for g in groups for i in g["atoms"].values()} - set(state["virtual_sites"])
    )
    size = len(physical)
    caps = list(range(size, len(sample["species"])))
    for name in ("core_indices", "boundary_indices", "solvent_indices"):
        mask = sample[name]
        if len(set(mask)) != len(mask) or any(i not in range(size) for i in mask):
            raise ValueError(f"Invalid scan mask {name}")
    if (
        not sample["core_indices"]
        or source != physical + [None] * len(caps)
        or sample["species"][:size] != [state["elements"][i] for i in physical]
        or sample["cap_indices"] != caps
        or sample["charge"] != sum(g["charge"] for g in groups)
        or sample["spin"] != state["spin"]
    ):
        raise ValueError("Scan fragment does not match the prepared atom map")
    return {atom: i for i, atom in enumerate(physical)}


def fragment_bonds(state: Row, sample: Row) -> list[tuple[int, int]]:
    """Map physical bonds and ACE/NME attachments in the order used by cluster()."""
    local = _mapped_atoms(state, sample)
    species = sample["species"]
    bonds = [
        (local[i], local[j]) for i, j in state["bonds"] if i in local and j in local
    ]
    offset = len(local)
    for left, right in links(state)[0]:
        carbon = state["groups"][left]["atoms"]["C"]
        nitrogen = state["groups"][right]["atoms"]["N"]
        if (carbon in local) == (nitrogen in local):
            continue
        symbols = "COCHHH" if nitrogen in local else "NHCHHH"
        if species[offset : offset + 6] != list(symbols):
            raise ValueError("Scan cap differs from the peptide cut")
        anchor = nitrogen if nitrogen in local else carbon
        bonds.append((local[anchor], offset))
        bonds.extend((offset, offset + i) for i in (1, 2))
        bonds.extend((offset + 2, offset + i) for i in (3, 4, 5))
        offset += 6
    if offset != len(species):
        raise ValueError("Unexpected scan cap atoms")
    return bonds


def _check_structure(state: Row, sample: Row, path: Array) -> None:
    """Allow modest bond relaxation but reject broken bonds or inverted CA sites."""
    if any(np.any(pdist(frame) < 0.65) for frame in path):
        raise ValueError("Atom collision along scan")
    for i, j in fragment_bonds(state, sample):
        lengths = np.linalg.norm(path[:, i] - path[:, j], axis=1)
        if np.any(lengths > 2.5) or not np.allclose(lengths, lengths[0], rtol=0.15):
            raise ValueError("Distorted covalent bond along scan")
    local = {atom: i for i, atom in enumerate(sample["source_atom_indices"])}
    for group in state["groups"]:
        atoms = group["atoms"]
        if {"N", "CA", "C", "CB"} <= atoms.keys() and atoms["CA"] in local:
            neighbours = [local[atoms[k]] for k in ("N", "C", "CB")]
            centre = path[:, local[atoms["CA"]]]
            volumes = np.linalg.det(path[:, neighbours] - centre[:, None, :])
            if np.any(volumes * volumes[0] < 1e-6):
                raise ValueError("Inverted or degenerate alpha-carbon chirality")


def validate_path(state: Row, start: Row, end: Row, path: Array) -> list[float]:
    """Validate matching A/B geometries and return normalized Cartesian arc length."""
    fields = (
        "species",
        "shell",
        "charge",
        "spin",
        "source_atom_indices",
        "core_indices",
        "cap_indices",
        "boundary_indices",
        "solvent_indices",
    )
    variants = start["variant"], end["variant"]
    if variants != ("A", "B") or any(start[k] != end[k] for k in fields):
        raise ValueError("Inconsistent scan endpoints")
    if (
        path.ndim != 3
        or len(path) < 3
        or path.shape[1:] != (len(start["species"]), 3)
        or not np.isfinite(path).all()
        or not np.array_equal(path[0], start["pos"])
        or not np.array_equal(path[-1], end["pos"])
    ):
        raise ValueError("Invalid scan dimensions, coordinates or endpoints")
    _check_structure(state, start, path)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=(1, 2))
    if np.any(steps < 1e-8) or rmsd(path[0], path[-1]) < 1e-8:
        raise ValueError("Degenerate scan path")
    distance = np.cumsum(steps)
    return [0.0, *(distance / distance[-1]).tolist()]
