"""Check a prepared OpenMM topology against its explicit atom and charge map."""

from pathlib import Path
from typing import Any, Literal

import yaml
from ase.data import atomic_numbers
from openmm.app import PDBFile, PDBxFile
from pydantic import Field, NonNegativeInt

from .config import Name, Schema, Site
from .storage import Row, Run, checksum, digest, read, save


class Group(Schema):
    """One complete residue, ion or water in topology order."""

    name: str
    kind: Literal["peptide", "ion", "water"]
    charge: int
    atoms: dict[str, NonNegativeInt] = Field(min_length=1)


class State(Schema):
    """Explicit singlet state with zero-based DCD indices."""

    state_id: Name
    topology_sha256: str
    charge: int
    spin: Literal[1]
    groups: list[Group] = Field(min_length=1)
    virtual_sites: list[NonNegativeInt]
    protected: list[list[NonNegativeInt]]
    sites: list[Site] = Field(default_factory=list)


def electrons(elements: list[str], charge: int, spin: int) -> int:
    """Reject impossible electron counts and multiplicities."""
    count = sum(atomic_numbers[e] for e in elements) - charge
    if spin < 1 or count < spin - 1 or (count - spin + 1) % 2:
        raise ValueError("Incompatible electron count and multiplicity")
    return int(count)


def read_topology(path: Path) -> Any:
    """Choose the OpenMM reader from the file extension."""
    mmcif = path.suffix.lower() in {".cif", ".mmcif"}
    return (PDBxFile if mmcif else PDBFile)(str(path)).topology


def residue_id(residue: Any) -> str:
    """Return the author chain, residue number and optional insertion code."""
    return f"{residue.chain.id}:{residue.id}{residue.insertionCode.strip()}"


def verify(state: State, topology: Path) -> Row:
    """Check topology order and preserve all physical bonds and source indices."""
    if checksum(topology) != state.topology_sha256:
        raise ValueError("Topology hash differs from the checked atom map")
    top = read_topology(topology)
    if len(state.groups) != top.getNumResidues():
        raise ValueError("Incomplete residue map")
    elements: list[str] = []
    for group, residue in zip(state.groups, top.residues(), strict=True):
        actual = {atom.name: atom.index for atom in residue.atoms()}
        if (
            len(actual) != len(list(residue.atoms()))
            or group.name != residue.name
            or group.atoms != actual
        ):
            raise ValueError(f"Atom map mismatch at residue {residue.index}")
        physical = []
        for atom in residue.atoms():
            symbol = "X" if atom.element is None else atom.element.symbol
            elements.append(symbol)
            if symbol != "X":
                physical.append(symbol)
        if group.kind == "water" and (
            sorted(physical) != ["H", "H", "O"] or group.charge
        ):
            raise ValueError("Expected a complete neutral water")
        if group.kind == "peptide" and not {"N", "CA", "C", "O"} <= actual.keys():
            raise ValueError("Missing peptide backbone")
        if group.kind == "ion" and len(physical) != 1:
            raise ValueError("Expected a monatomic ion")
    if state.virtual_sites != [i for i, e in enumerate(elements) if e == "X"]:
        raise ValueError("Virtual site map differs from topology")
    if sum(g.charge for g in state.groups) != state.charge:
        raise ValueError("Group charges do not sum to state charge")
    electrons([e for e in elements if e != "X"], state.charge, state.spin)
    bonds = [
        [a.index, b.index]
        for a, b in top.bonds()
        if a.element is not None and b.element is not None
    ]
    validate_sites(state, elements, bonds)
    return {
        **state.model_dump(),
        "elements": elements,
        "bonds": bonds,
        "map_hash": digest(
            [state.topology_sha256, elements, bonds, state.virtual_sites]
        ),
    }


def validate_sites(state: State, elements: list[str], bonds: list[list[int]]) -> None:
    """Reject unresolved groups, invalid rotation axes and synthetic centres."""
    physical = set(range(len(elements))) - set(state.virtual_sites)
    if any(
        len(pair) != 2 or max(pair) >= len(state.groups) for pair in state.protected
    ):
        raise ValueError("Invalid protected residue pair")
    if len({s.name for s in state.sites}) != len(state.sites):
        raise ValueError("Duplicate site name")
    edges = {frozenset(bond) for bond in bonds}
    bonded = {atom for bond in bonds for atom in bond}
    ions = {
        atom
        for group in state.groups
        if group.kind == "ion"
        for atom in group.atoms.values()
    }
    if physical - bonded - ions:
        raise ValueError("Missing connectivity for nonionic atoms")
    for site in state.sites:
        if (
            not set(site.core + site.axis + site.moving) <= physical
            or len(set(site.core)) != len(site.core)
            or len(set(site.moving)) != len(site.moving)
            or not set(site.moving) <= set(site.core)
            or frozenset(site.axis) not in edges
            or not site.angle_deg
            or not any(elements[i] != "H" for i in site.core)
        ):
            raise ValueError(f"Invalid physical core or rotation at {site.name}")
        moving = set(site.moving)
        if moving.intersection(site.axis):
            raise ValueError("Exclude the rotation axis from moving atoms")
        if any(
            len(edge & moving) == 1 and not edge.intersection(site.axis)
            for edge in edges
        ):
            raise ValueError(f"Rotation at {site.name} would stretch a bond")


def prepare(run: Run) -> Row:
    """Resolve only explicitly prepared systems, without rebuilding chemistry."""
    state = State.model_validate(yaml.safe_load(run.inputs["state"].read_text()))
    if state.state_id != run.cfg.state_id:
        raise ValueError("Configuration and atom map state IDs differ")
    if run.cfg.fragments.sites:
        state.sites = run.cfg.fragments.sites
    data = verify(state, run.inputs["topology"])
    if run.cfg.fragments.residues:
        top = read_topology(run.inputs["topology"])
        data["residue_ids"] = [residue_id(r) for r in top.residues()]
    save(run.out / "system/state.json", data)
    return {"map_hash": data["map_hash"], "atoms": len(data["elements"])}


def prepared(run: Run) -> Row:
    """Load the checked map saved by prepare."""
    return read(run.out / "system/state.json")
