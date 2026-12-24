"""Periodic imaging and backbone-aligned caps for explicitly mapped residues."""

from collections import defaultdict
from collections.abc import Iterable

import numpy as np
from ase.geometry import find_mic
from numpy.typing import NDArray

from .storage import Row, digest

type Array = NDArray[np.float64]

GEOMETRY_FIELDS = ("species", "pos", "charge", "spin")


def geometry_hash(record: Row) -> str:
    """Hash a cluster in the field order used by existing fragment and scan IDs."""
    return digest([record[key] for key in GEOMETRY_FIELDS])


def image(frame: Row, state: Row, centre: int) -> Array:
    """Reassemble each bonded component and translate its nearest atom to the site."""
    xyz = np.asarray(frame["pos"], dtype=float)
    box = np.asarray(frame["cell"])
    near, dist = find_mic(xyz - xyz[centre], box)
    result = near + xyz[centre]
    bonds = np.asarray(state["bonds"], dtype=int)
    vectors, lengths = find_mic(xyz[bonds[:, 1]] - xyz[bonds[:, 0]], box)
    if np.any((lengths < 0.5) | (lengths > 2.5)):
        raise ValueError("Implausible bond length in mapped frame")
    edges: dict[int, list[tuple[int, Array]]] = defaultdict(list)
    for (a, b), v in zip(bonds, vectors, strict=True):
        edges[a].append((b, v))
        edges[b].append((a, -v))
    visited = set()
    for root in np.argsort(dist):
        if root in visited:
            continue
        visited.add(root)
        stack = [root]
        while stack:
            i = stack.pop()
            for j, delta in edges[i]:
                if j not in visited:
                    result[j] = result[i] + delta
                    visited.add(j)
                    stack.append(j)
                elif np.linalg.norm(result[j] - result[i] - delta) > 1e-4:
                    raise ValueError("Inconsistent periodic bond cycle")
    return np.asarray(result, dtype=float)


def links(state: Row) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Only peptide C-N links may be cut. Protect all other intergroup bonds."""
    lookup = {
        i: (g, name)
        for g, group in enumerate(state["groups"])
        for name, i in group["atoms"].items()
    }
    peptide = []
    protected = [(a, b) for a, b in state["protected"]]
    for left, right in state["bonds"]:
        a, x = lookup[left]
        b, y = lookup[right]
        if a == b:
            continue
        if {x, y} == {"N", "C"} and all(
            state["groups"][i]["kind"] == "peptide" for i in (a, b)
        ):
            peptide.append((a, b) if x == "C" else (b, a))
        else:
            protected.append((a, b))
    return peptide, protected


def dihedrals(vectors: Array) -> Array:
    """Get the cosine and sine of dihedrals from their three bond vectors.

    Rows are zero where collinear bonds leave the angle undefined.
    """
    first, middle, last = np.moveaxis(vectors, 1, 0)
    left, right = np.cross(first, middle), np.cross(middle, last)
    result = np.stack(
        [
            np.sum(left * right, axis=1),
            np.linalg.norm(middle, axis=1) * np.sum(first * right, axis=1),
        ],
        axis=1,
    )
    length = np.linalg.norm(result, axis=1, keepdims=True)
    length[length < 1e-8] = np.inf
    return np.asarray(result / length, dtype=float)


def torsions(
    atoms: dict[str, int], bonds: Iterable[tuple[int, int]], elements: list[str]
) -> dict[str, list[int]]:
    """Find the phi, psi and chi1 quartets of one residue from its covalent graph.

    ``atoms`` maps the residue's atom names to the indices used by the bonds.
    """
    if not {"N", "CA", "C"} <= atoms.keys():
        return {}
    n, ca, c = (atoms[name] for name in ("N", "CA", "C"))
    cb = atoms.get("CB")
    inside = set(atoms.values())
    bonded = {(i, j) for a, b in bonds for i, j in ((a, b), (b, a)) if i in {n, c, cb}}
    result = {}
    for i, j in bonded:
        # Exclude the residue itself, since proline N is also bonded to its CD.
        if i == n and j not in inside and elements[j] == "C":
            result["phi"] = [j, n, ca, c]
        if i == c and j not in inside and elements[j] == "N":
            result["psi"] = [n, ca, c, j]
    # Use the conventional branch for Ile, Val and Thr, independent of
    # atom ordering in the source topology.
    for name in ("CG", "CG1", "OG", "OG1", "SG"):
        if cb is not None and (cb, atoms.get(name)) in bonded:
            result["chi1"] = [n, ca, cb, atoms[name]]
            break
    return result


def shell(state: Row, site: Row, xyz: Array, radius: float) -> set[int]:
    """Select whole groups and merge adjacent cuts that would reuse a cap."""
    elements = state["elements"]
    heavy = [i for i in site["core"] if elements[i] != "H"]
    groups = state["groups"]
    core = {
        i
        for i, g in enumerate(groups)
        if set(g["atoms"].values()).intersection(site["core"])
    }
    distance = np.full(len(elements), np.inf)
    for atom in heavy:
        distance = np.minimum(distance, np.linalg.norm(xyz - xyz[atom], axis=1))
    nearby = {
        g
        for g, group in enumerate(groups)
        if any(
            elements[i] not in {"H", "X"} and distance[i] <= radius
            for i in group["atoms"].values()
        )
    }
    peptide, protected = links(state)
    selected = core.copy() if site["generator"] == "segment" else nearby | core
    neighbours: dict[int, set[int]] = defaultdict(set)
    for a, b in peptide:
        neighbours[a].add(b)
        neighbours[b].add(a)
    while True:
        prior = selected.copy()
        for a, b in protected:
            if {a, b} & selected:
                selected.update((a, b))
        for a, b in peptide:
            if a in selected and "H" not in groups[b]["atoms"]:
                selected.add(b)
        for g, adjacent in neighbours.items():
            if len(adjacent & selected) > 1 or (g in nearby and adjacent & selected):
                selected.add(g)
        if selected == prior:
            return selected


def unit(vector: Array) -> Array:
    """Normalize a nondegenerate direction."""
    length = float(np.linalg.norm(vector))
    if length < 1e-8:
        raise ValueError("Degenerate cap or rotation axis")
    return vector / length


def methyl(carbon: Array, anchor: Array, orient: Array) -> list[Array]:
    """Construct three 1.09 angstrom C-H bonds in a local tetrahedral frame."""
    z = unit(anchor - carbon)
    x = unit(np.cross(z, orient - carbon))
    y = np.cross(z, x)
    return [
        carbon + 1.09 * (-z + np.sqrt(8) * (np.cos(t) * x + np.sin(t) * y)) / 3
        for t in np.arange(3) * 2 * np.pi / 3
    ]


def cap(group: Row, xyz: Array, ace: bool) -> tuple[list[str], list[Array]]:
    """Keep the observed amide plane and replace the outer CA by a methyl."""
    atoms = group["atoms"]
    ca = xyz[atoms["CA"]]
    if ace:
        carbon, oxygen = xyz[atoms["C"]], xyz[atoms["O"]]
        return list("COCHHH"), [carbon, oxygen, ca, *methyl(ca, carbon, oxygen)]
    if "H" not in atoms:
        raise ValueError("NME cut requires a backbone amide H. Move the cut")
    nitrogen, hydrogen = xyz[atoms["N"]], xyz[atoms["H"]]
    return list("NHCHHH"), [nitrogen, hydrogen, ca, *methyl(ca, nitrogen, hydrogen)]


def rotate(xyz: Array, site: Row) -> Array:
    """Rotate just the specified atoms about their observed bond."""
    if "translation" in site:
        # Translate a complete monatomic ion toward its interaction partner.
        i, j = site["core"][:2]
        moved = xyz.copy()
        moved[site["moving"]] += site["translation"] * unit(xyz[i] - xyz[j])
        return moved
    a, b = site["axis"]
    u = unit(xyz[b] - xyz[a])
    t = np.radians(site["angle_deg"])
    moved = xyz.copy()
    v = xyz[site["moving"]] - xyz[a]
    moved[site["moving"]] = (
        xyz[a]
        + np.cos(t) * v
        + np.sin(t) * np.cross(u, v)
        + (1 - np.cos(t)) * np.outer(v @ u, u)
    )
    if np.allclose(moved, xyz):
        raise ValueError("Empty A/B displacement")
    return moved


def radial_profile(
    species: list[str], pos: list[list[float]]
) -> tuple[tuple[str, ...], Array]:
    """Sort centroid distances within each element, ignoring pose and atom order.

    The RMS difference between two profiles never exceeds the aligned RMSD, so a
    comparison cannot overlook a copy within the same tolerance.
    """
    xyz = np.asarray(pos, dtype=float)
    distances = np.linalg.norm(xyz - xyz.mean(axis=0), axis=1)
    order = sorted(range(len(species)), key=lambda i: (species[i], distances[i]))
    return tuple(species[i] for i in order), distances[order]


def rmsd(first: Array, second: Array) -> float:
    """Compare ordered coordinates after a proper rigid-body alignment."""
    a = first - first.mean(axis=0)
    b = second - second.mean(axis=0)
    left, _, right = np.linalg.svd(a.T @ b)
    left[:, -1] *= np.sign(np.linalg.det(left @ right))
    return float(np.sqrt(np.mean(np.sum((a @ left @ right - b) ** 2, axis=1))))
