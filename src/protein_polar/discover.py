"""Derive perturbations from the mapped covalent graph and periodic contacts."""

from collections import defaultdict
from collections.abc import Iterator

import numpy as np
from ase.geometry import find_mic

from .geometry import Array, links, unit
from .storage import Row, Run


def displacement(xyz: Array, centre: int, cell: Array) -> Array:
    """Get minimum-image displacements, with a fast path for rectangular boxes."""
    diff = xyz - xyz[centre]
    if np.allclose(cell, np.diag(cell.diagonal())):
        size = cell.diagonal()
        return np.asarray(diff - size * np.rint(diff / size), dtype=float)
    return np.asarray(find_mic(diff, cell)[0], dtype=float)


class Discovery:
    """Cache frame-independent topology and select a reproducible subset of centres."""

    def __init__(self, run: Run, state: Row) -> None:
        """Index bonds, residue ownership and allowed centres once per replica."""
        self.run = run
        self.groups = state["groups"]
        self.elements = state["elements"]
        self.owner = {
            i: g for g, group in enumerate(self.groups) for i in group["atoms"].values()
        }
        self.edges: dict[int, set[int]] = defaultdict(set)
        for a, b in state["bonds"]:
            self.edges[a].add(b)
            self.edges[b].add(a)
        peptide, protected = links(state)
        self.links = {frozenset(edge) for edge in peptide + protected}
        self.protected = {i for pair in protected for i in pair}
        self.centers = [i for i, g in enumerate(self.groups) if g["kind"] == "peptide"]
        if selection := run.cfg.fragments.residues:
            self.centers = [
                i for i in self.centers if state["residue_ids"][i] in selection
            ]
            if set(selection) != {state["residue_ids"][i] for i in self.centers}:
                raise ValueError("Unknown protein residue in fragments.residues")
        if not self.centers:
            raise ValueError("No protein centres in atom map")

    def branch(self, a: int, b: int) -> list[int]:
        """Return atoms beyond a-b only if cutting this edge disconnects the graph."""
        seen = {b}
        stack = [b]
        while stack:
            current = stack.pop()
            for atom in self.edges[current] - seen:
                if atom == a:
                    if current != b:
                        return []
                    continue
                seen.add(atom)
                stack.append(atom)
        return sorted(seen - {b})

    def torsions(self, g: int) -> Iterator[Row]:
        """Use a backbone hinge or a rotatable chi1 bond outside protected groups."""
        atoms = self.groups[g]["atoms"]
        ca = atoms["CA"]
        for start, end in ((atoms["N"], ca), (ca, atoms["C"])):
            if start == atoms["N"] and len(self.edges[start]) == 4:
                continue
            moving = self.branch(start, end)
            reverse = self.branch(end, start)
            if moving and reverse:
                yield {
                    "name": f"backbone-{g}",
                    "category": "backbone",
                    "generator": "segment",
                    "axis": [start, end],
                    "core": [ca, atoms["N"], atoms["C"], atoms["O"]],
                    "moving": min((moving, reverse), key=len),
                    "angle_deg": 1.5,
                }
                break
        if "CB" in atoms and g not in self.protected:
            cb = atoms["CB"]
            tail = self.branch(ca, cb)
            distal = [i for i in tail if self.elements[i] != "H"]
            if distal and all(self.owner[i] == g for i in tail):
                yield {
                    "name": f"chi1-{g}",
                    "category": "packing",
                    "generator": "contact",
                    "axis": [ca, cb],
                    "core": [atoms["N"], ca, cb, *distal],
                    "moving": tail,
                    "angle_deg": 5.0,
                }

    def hbond(self, i: int, j: int, delta: Array) -> bool:
        """Check donor hydrogen direction for an N/O donor and oxygen acceptor."""
        for donor, acceptor in [(i, j), (j, i)]:
            if self.elements[acceptor] != "O":
                continue
            for h in self.edges[donor]:
                if self.elements[h] == "H":
                    left, right = delta[donor] - delta[h], delta[acceptor] - delta[h]
                    if np.linalg.norm(right) <= 2.5 and unit(left) @ unit(right) < -0.5:
                        return True
        return False

    def contacts(self, g: int, xyz: Array, cell: Array) -> Iterator[Row]:
        """Keep the nearest qualifying interaction of each kind per centre."""
        group = self.groups[g]
        nearest: dict[str, tuple[float, int, int]] = {}
        for i in sorted(group["atoms"].values()):
            if self.elements[i] not in {"N", "O", "S"}:
                continue
            delta = displacement(xyz, i, cell)
            distances = np.linalg.norm(delta, axis=1)
            for atom in np.flatnonzero(distances < 4.0):
                j = int(atom)
                partner = self.owner[j]
                if partner == g or frozenset((g, partner)) in self.links:
                    continue
                d = float(distances[j])
                kind = self.classify(i, j, d, delta)
                if kind:
                    pair = (d, i, j)
                    nearest[kind] = min(pair, nearest.get(kind, pair))
        for kind, (_, i, j) in sorted(nearest.items()):
            other = self.groups[self.owner[j]]
            name = f"{kind}-{i}-{j}"
            if kind == "water":
                hydrogens = sorted(
                    k for k in other["atoms"].values() if self.elements[k] == "H"
                )
                yield {
                    "name": name,
                    "category": "hydration",
                    "generator": "contact",
                    "core": [i, j, *hydrogens],
                    "axis": [j, hydrogens[0]],
                    "moving": [hydrogens[1]],
                    "angle_deg": 8.0,
                }
            elif kind == "ion":
                yield {
                    "name": name,
                    "category": "hydration",
                    "generator": "contact",
                    "core": [i, j],
                    "moving": [j],
                    "translation": 0.06,
                }
            else:
                for a, b in [(i, j), (j, i)]:
                    hinge = next(
                        (
                            t
                            for t in self.torsions(self.owner[a])
                            if a in t["moving"] and b not in t["moving"]
                        ),
                        None,
                    )
                    if hinge:
                        yield {
                            **hinge,
                            "name": name,
                            "category": "target" if kind == "close" else "contact",
                            "generator": "contact",
                            "core": [a, b],
                            "angle_deg": 1.0,
                        }
                        break

    def charged(self, i: int) -> bool:
        """Restrict salt bridges to ionized side chains and charged termini."""
        group = self.groups[self.owner[i]]
        atoms = group["atoms"]
        name = next(key for key, index in atoms.items() if index == i)
        if group["charge"] > 0:
            return name in {"NZ", "NH1", "NH2", "NE", "ND1", "NE2"} or (
                name == "N" and len(self.edges[i]) == 4
            )
        if group["charge"] < 0:
            return name in {"OD1", "OD2", "OE1", "OE2", "OXT"} or (
                name == "O" and "OXT" in atoms
            )
        return False

    def classify(self, i: int, j: int, d: float, delta: Array) -> str | None:
        """Classify geometric candidates without inferring protonation from distance."""
        a, b = self.groups[self.owner[i]], self.groups[self.owner[j]]
        if b["kind"] == "ion":
            return "ion"
        if b["kind"] == "water":
            return "water" if self.elements[j] == "O" and d <= 3.5 else None
        if self.elements[j] not in {"N", "O"}:
            return None
        if (
            a["charge"] * b["charge"] < 0
            and self.charged(i)
            and self.charged(j)
            and {self.elements[i], self.elements[j]} == {"N", "O"}
        ):
            return "salt"
        if d < 2.75:
            return "close"
        return "hbond" if d < 3.5 and self.hbond(i, j, delta) else None

    def sites(self, frame: Row) -> Iterator[Row]:
        """Cycle across residues in a seeded order, independently for each replica."""
        rng = np.random.default_rng([self.run.seed, frame["replica"]])
        order = rng.permutation(self.centers)
        limit = min(len(order), self.run.cfg.fragments.centers_per_frame)
        for offset in range(limit):
            g = int(order[(frame["frame_index"] * limit + offset) % len(order)])
            yield from self.around(g, frame)

    def around(self, g: int, frame: Row) -> Iterator[Row]:
        """List the torsions and contacts of one residue."""
        xyz, cell = np.asarray(frame["pos"]), np.asarray(frame["cell"])
        yield from self.torsions(g)
        yield from self.contacts(g, xyz, cell)
