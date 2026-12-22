"""Prepare a selected soluble protein, with explicit chemistry decisions."""

import random
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from openmm import Platform, app, unit
from pdbfixer import PDBFixer

from .config import Preparation
from .storage import Row, Run, read, save, write

AMINO_ACIDS = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}


@contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Isolate OpenMM Modeller's use of the Python random generator."""
    previous = random.getstate()
    try:
        random.seed(seed)
        yield
    finally:
        random.setstate(previous)


def residue_id(residue: Any) -> str:
    """Return the author chain, residue number and optional insertion code."""
    return f"{residue.chain.id}:{residue.id}{residue.insertionCode.strip()}"


def write_cif(path: Path, model: Any) -> None:
    """Write OpenMM coordinates while retaining author identifiers."""
    stream = StringIO()
    app.PDBxFile.writeFile(model.topology, model.positions, stream, keepIds=True)
    write(path, [stream.getvalue()])


def alternate(res: gemmi.Residue, preferred: str | None) -> str | None:
    """Choose one consistent conformer by mean occupancy, then label."""
    options: dict[str, list[float]] = defaultdict(list)
    for atom in res:
        if atom.has_altloc():
            options[atom.altloc].append(atom.occ)
    if preferred and preferred not in options:
        raise ValueError(f"Unknown alternate location {preferred} at {res}")
    if not options:
        return None
    choice = preferred or min(
        options, key=lambda k: (-sum(options[k]) / len(options[k]), k)
    )
    for i in reversed(range(len(res))):
        if res[i].has_altloc() and res[i].altloc != choice:
            del res[i]
        else:
            res[i].altloc = "\0"
    return choice


def clean(structure: gemmi.Structure, cfg: Preparation) -> Row:
    """Apply explicit exclusions, reject unparameterized species and log origins."""
    model = structure[0]
    for index, cra in enumerate(model.all()):
        cra.atom.serial = index
    removed = []
    choices = {}
    origins = {}
    seen = set()
    for chain in model:
        for i in reversed(range(len(chain))):
            res = chain[i]
            key = f"{chain.name}:{res.seqid}"
            if key in seen:
                raise ValueError(
                    f"Ambiguous residue {key}. Resolve duplicate identities"
                )
            seen.add(key)
            if key in cfg.remove_residues or (res.is_water() and not cfg.retain_waters):
                removed.append(f"{key} {res.name}")
                del chain[i]
                continue
            if not res.is_water() and res.name not in AMINO_ACIDS:
                raise ValueError(
                    f"Unsupported {res.name} at {key}. Supply a prepared map "
                    "or explicitly exclude the group in preparation.remove_residues"
                )
            choice = alternate(res, cfg.altlocs.get(key))
            if choice:
                choices[key] = choice
            for atom in res:
                if not atom.element.is_hydrogen:
                    origins[f"{key}/{atom.name}"] = atom.serial
    unknown = (
        set(cfg.remove_residues) | cfg.variants.keys() | cfg.altlocs.keys()
    ) - seen
    if unknown:
        raise ValueError(f"Unknown residue overrides: {sorted(unknown)}")
    structure.remove_empty_chains()
    structure.remove_hydrogens()
    if not any(r.name in AMINO_ACIDS for chain in model for r in chain):
        raise ValueError("No supported protein residues remain")
    return {"removed": removed, "altlocs": choices, "origins": origins}


def check_gaps(fixer: Any) -> list[str]:
    """Require continuous peptide backbones. Flag truncated sequence ends."""
    fixer.findMissingResidues()
    chains = list(fixer.topology.chains())
    terminal = []
    for (chain, i), names in fixer.missingResidues.items():
        if i not in (0, len(list(chains[chain].residues()))):
            raise ValueError(
                f"Missing loop in chain {chains[chain].id} at index {i}. "
                "Supply a resolved conformer"
            )
        terminal.append(f"{chains[chain].id} at {i} lacks {names}")
    fixer.missingResidues = {}
    xyz = np.asarray(fixer.positions.value_in_unit(unit.angstrom))
    if not np.isfinite(xyz).all():
        raise ValueError("Invalid protein coordinates")
    for component in chains:
        previous = None
        for r in component.residues():
            if r.name not in AMINO_ACIDS:
                continue
            atoms = {a.name: xyz[a.index] for a in r.atoms()}
            if not {"N", "CA", "C"} <= atoms.keys():
                raise ValueError(f"Resolve missing backbone atoms at {residue_id(r)}")
            if (
                previous is not None
                and not 1.0 < np.linalg.norm(atoms["N"] - previous) < 1.8
            ):
                raise ValueError(
                    f"Backbone gap before {residue_id(r)}. Supply a complete chain"
                )
            previous = atoms["C"]
    return terminal


def group_charges(topology: Any, ff: Any) -> tuple[list[int], list[str]]:
    """Get integral residue charges from the matched Amber templates."""
    templates = ff.getMatchingTemplates(topology)
    charges = []
    for t in templates:
        charge = sum(atom.parameters["charge"] for atom in t.atoms)
        if abs(charge - round(charge)) > 1e-4:
            raise ValueError(f"Nonintegral template charge for {t.name}")
        charges.append(round(charge))
    return charges, [t.name for t in templates]


def repair(run: Run) -> Row:
    """Repair supported missing heavy atoms and apply protonation before solvation."""
    folder = run.out / "system"
    report = folder / "preparation.json"
    if run.complete("repair"):
        return read(report)
    if not run.complete("source"):
        raise ValueError("Select a raw structure first")
    cfg = run.cfg.preparation
    structure = gemmi.read_structure(str(run.out / "source/selected.cif"))
    decisions = clean(structure, cfg)
    origins = decisions.pop("origins")
    cpu = Platform.getPlatformByName("CPU")
    fixer = PDBFixer(
        pdbxfile=StringIO(structure.make_mmcif_document().as_string()), platform=cpu
    )
    fixer.topology.setPeriodicBoxVectors(None)
    terminal = check_gaps(fixer)
    fixer.findMissingAtoms()
    repairs = [
        f"{residue_id(r)}/{a.name}"
        for r, atoms in fixer.missingAtoms.items()
        for a in atoms
    ]
    repairs.extend(
        f"{residue_id(r)}/{name}"
        for r, names in fixer.missingTerminals.items()
        for name in names
    )
    with seeded(run.seed):
        fixer.addMissingAtoms(seed=run.seed)
        model = app.Modeller(fixer.topology, fixer.positions)
        ids = [residue_id(r) for r in model.topology.residues()]
        variants = [cfg.variants.get(key) for key in ids]
        # Three-site water is used only while adding physical hydrogens.
        ff = app.ForceField(cfg.protein_xml, "amber19/tip3p.xml")
        chosen = model.addHydrogens(
            ff, pH=run.cfg.conditions.ph, variants=variants, platform=cpu
        )
    charges, templates = group_charges(model.topology, ff)
    source_indices = [
        origins.get(f"{residue_id(a.residue)}/{a.name}") for a in model.topology.atoms()
    ]
    bridges = [
        [residue_id(a.residue), residue_id(b.residue)]
        for a, b in model.topology.bonds()
        if a.name == b.name == "SG"
    ]
    result = {
        **decisions,
        "residues": ids,
        "variants": chosen,
        "templates": templates,
        "group_charges": charges,
        "charge": sum(charges),
        "repaired": repairs,
        "disulfides": bridges,
        "truncated_ends": terminal,
        "source_atom_indices": source_indices,
        "waters": sum(r.name == "HOH" for r in model.topology.residues()),
        "pH": run.cfg.conditions.ph,
    }
    path = folder / "protein.cif"
    write_cif(path, model)
    save(report, result)
    notes = folder / "preparation.md"
    lines = [
        "# Protein preparation",
        "",
        f"pH {run.cfg.conditions.ph:g} with net charge {sum(charges):+d} e.",
        f"Retained {result['waters']} waters. Rebuilt hydrogens.",
        "",
    ]
    lines.extend(
        f"- **{key.replace('_', ' ').capitalize()}** {result[key] or 'None'}"
        for key in ("altlocs", "repaired", "removed", "disulfides", "truncated_ends")
    )
    lines.extend(
        ["", "| Residue | Template | Variant | Charge |", "| --- | --- | --- | --- |"]
    )
    lines.extend(
        f"| {k} | {t} | {v or 'default'} | {q:+d} |"
        for k, t, v, q in zip(ids, templates, chosen, charges, strict=True)
    )
    write(notes, ["\n".join(lines) + "\n"])
    run.seal("repair", [path, report, notes])
    return result
