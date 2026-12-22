"""Build an explicit periodic system and derive the final particle map."""

from typing import Any, Literal

import numpy as np
from openmm import (
    Context,
    NonbondedForce,
    Platform,
    VerletIntegrator,
    XmlSerializer,
    app,
    unit,
)

from .prepare import Group, State, verify
from .repair import AMINO_ACIDS, group_charges, repair, residue_id, seeded, write_cif
from .storage import Row, Run, checksum, read, save, write


def build_box(run: Run, model: Any, ff: Any) -> Any:
    """Pack water and project the starting coordinates onto the chosen constraints."""
    cfg = run.cfg.solvent
    with seeded(run.seed):
        model.addExtraParticles(ff)
        model.addSolvent(
            ff,
            model="tip4pew" if "opc" in cfg.water_xml else "tip3p",
            padding=cfg.padding_nm * unit.nanometer,
            ionicStrength=run.cfg.conditions.salt * unit.molar,
            neutralize=cfg.neutralize,
            positiveIon=cfg.positive_ion,
            negativeIon=cfg.negative_ion,
        )
        model.addExtraParticles(ff)
    dimensions = model.topology.getUnitCellDimensions().value_in_unit(unit.nanometer)
    if min(dimensions) <= 2 * cfg.cutoff_nm:
        raise ValueError("Box too small for cutoff. Increase solvent.padding_nm")
    system = ff.createSystem(
        model.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=cfg.cutoff_nm * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
    )
    # The packing box supplies initial positions. The force field defines the
    # actual O-H distances, H-O-H angle and charge-site displacement.
    context = Context(
        system,
        VerletIntegrator(0.001),
        Platform.getPlatformByName("CPU"),
        {"Threads": "1"},
    )
    context.setPositions(model.positions)
    context.applyConstraints(1e-7)
    context.computeVirtualSites()
    model.positions = context.getState(getPositions=True).getPositions()
    return system


def atom_map(run: Run, top: Any, ff: Any, system: Any) -> State:
    """Bind residues, disulfides, formal charges and extra particles to DCD order."""
    charges, _ = group_charges(top, ff)
    groups = []
    for res, charge in zip(top.residues(), charges, strict=True):
        kind: Literal["peptide", "water", "ion"] = (
            "peptide"
            if res.name in AMINO_ACIDS
            else "water"
            if res.name == "HOH"
            else "ion"
        )
        groups.append(
            Group(
                name=res.name,
                kind=kind,
                charge=charge,
                atoms={a.name: a.index for a in res.atoms()},
            )
        )
    protected = [
        [a.residue.index, b.residue.index]
        for a, b in top.bonds()
        if a.name == b.name == "SG"
    ]
    count = system.getNumParticles()
    nonbonded = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
    total = sum(
        nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        for i in range(count)
    )
    if (
        count != top.getNumAtoms()
        or abs(total - sum(charges)) > 1e-4
        or (run.cfg.solvent.neutralize and sum(charges))
    ):
        raise ValueError("Particle count or total charge mismatch in solvated system")
    return State(
        state_id=run.cfg.state_id,
        topology_sha256=checksum(run.inputs["topology"]),
        charge=sum(charges),
        spin=1,
        groups=groups,
        protected=protected,
        sites=run.cfg.fragments.sites,
        virtual_sites=[i for i in range(count) if system.isVirtualSite(i)],
    )


def solvate(run: Run) -> Row:
    """Serialize the parameterized system and a machine-checkable state."""
    info = repair(run)
    folder = run.out / "system"
    report = folder / "solvation.json"
    if run.complete("solvation"):
        return read(report)
    protein = app.PDBxFile(str(folder / "protein.cif"))
    origin = {
        (a.residue.index, a.name): info["source_atom_indices"][a.index]
        for a in protein.topology.atoms()
    }
    model = app.Modeller(protein.topology, protein.positions)
    cfg = run.cfg.solvent
    ff = app.ForceField(run.cfg.preparation.protein_xml, cfg.water_xml)
    system = build_box(run, model, ff)
    top = model.topology
    path = run.inputs["topology"]
    write_cif(path, model)
    state = atom_map(run, top, ff, system)
    checked = verify(state, path)
    checked["residue_ids"] = [residue_id(r) for r in top.residues()]
    checked["source_indices"] = [
        origin.get((a.residue.index, a.name)) for a in top.atoms()
    ]
    cell = np.asarray(top.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    volume = float(np.linalg.det(cell))
    ions = [g.charge for g in state.groups if g.kind == "ion"]
    pairs = min(ions.count(1), ions.count(-1))
    summary = {
        "solute_charge": info["charge"],
        "charge": state.charge,
        "counterions": {
            cfg.positive_ion: ions.count(1) - pairs,
            cfg.negative_ion: ions.count(-1) - pairs,
        },
        "salt_pairs": pairs,
        "salt_M": pairs / (0.602214076 * volume),
        "requested_salt_M": run.cfg.conditions.salt,
        "waters": sum(g.kind == "water" for g in state.groups),
        "seed": run.seed,
        "atoms": top.getNumAtoms(),
        "virtual_sites": len(state.virtual_sites),
        "box_nm": cell.tolist(),
        "map_hash": checked["map_hash"],
        "water_xml": cfg.water_xml,
    }
    save(run.inputs["state"], state.model_dump())
    save(folder / "state.json", checked)
    write(folder / "system.xml", [XmlSerializer.serialize(system)])
    save(
        folder / "coordinates.json",
        {
            "positions_nm": np.asarray(
                model.positions.value_in_unit(unit.nanometer)
            ).tolist(),
            "box_nm": cell.tolist(),
        },
    )
    save(report, summary)
    run.seal(
        "solvation",
        [
            report,
            path,
            run.inputs["state"],
            folder / "state.json",
            folder / "system.xml",
            folder / "coordinates.json",
        ],
    )
    return summary
