"""Build reproducible, chemically complete paired cluster records."""

from collections.abc import Iterator

import numpy as np
from scipy.spatial.distance import cdist, pdist

from .decorrelation import backbone, decorrelation, encode
from .discover import Discovery
from .geometry import (
    Array,
    cap,
    dihedrals,
    geometry_hash,
    image,
    links,
    rotate,
    shell,
    torsions,
    unit,
)
from .prepare import electrons, prepared
from .storage import Row, Run, digest, read, save, save_rows

# Change the version whenever a component changes its meaning, so that existing
# selections are not mixed with candidates described differently.
DESCRIPTOR_VERSION = 2
DESCRIPTOR = (
    "phi_cos",
    "phi_sin",
    "psi_cos",
    "psi_sin",
    "chi1_cos",
    "chi1_sin",
    "contact",
    "contact_distance",
    "water_dipole",
    "water_normal",
    "solvent",
    "solvent_distance",
    "solvent_atoms",
    "charge",
    "atoms",
)


def check_bonds(state: Row, selected: set[int], xyz: Array, moved: Array) -> None:
    """Require intact covalent bonds, plausible valence and preserved CA chirality."""
    inside = {a for i in selected for a in state["groups"][i]["atoms"].values()}
    valences: dict[int, int] = {}
    for a, b in state["bonds"]:
        if a not in inside and b not in inside:
            continue
        for atom in (a, b):
            valences[atom] = valences.get(atom, 0) + 1
        before = np.linalg.norm(xyz[a] - xyz[b])
        after = np.linalg.norm(moved[a] - moved[b])
        if abs(before - after) > 1e-5:
            raise ValueError("Displacement stretches a covalent bond")
    for i in inside:
        symbol = state["elements"][i]
        degree = valences.get(i, 0)
        if (symbol == "H" and degree != 1) or degree > {
            "C": 4,
            "N": 4,
            "O": 2,
            "S": 6,
        }.get(symbol, 1):
            raise ValueError(f"Invalid valence at atom {i}")
    for group in selected:
        atoms = state["groups"][group]["atoms"]
        if {"N", "CA", "C", "CB"} <= atoms.keys():
            order = [atoms[k] for k in ("N", "C", "CB")]
            volumes = [
                np.linalg.det(coords[order] - coords[atoms["CA"]])
                for coords in (xyz, moved)
            ]
            if volumes[0] * volumes[1] < 1e-6:
                raise ValueError("Inverted or degenerate alpha-carbon chirality")


def cluster(state: Row, site: Row, xyz: Array, selected: set[int]) -> Row:
    """Keep complete groups, explicit caps and local masks in calculation order."""
    groups = state["groups"]
    virtual = set(state["virtual_sites"])
    physical = sorted(
        i for g in selected for i in groups[g]["atoms"].values() if i not in virtual
    )
    local = {idx: i for i, idx in enumerate(physical)}
    elements = [state["elements"][i] for i in physical]
    positions = list(xyz[physical])
    boundary = set()
    for a, b in links(state)[0]:
        if (a in selected) == (b in selected):
            continue
        outer, inner = (b, a) if a in selected else (a, b)
        symbols, coords = cap(groups[outer], xyz, b in selected)
        bond = np.linalg.norm(
            xyz[groups[inner]["atoms"]["N" if b in selected else "C"]] - coords[0]
        )
        if (
            not 1.1 < bond < 1.65
            or not 1.2 < np.linalg.norm(coords[0] - coords[2]) < 1.8
        ):
            raise ValueError("Invalid peptide cap bond length")
        elements.extend(symbols)
        positions.extend(coords)
        boundary.update(groups[inner]["atoms"].values())
    charge = sum(groups[g]["charge"] for g in selected)
    electrons(elements, charge, state["spin"])
    if not np.isfinite(positions).all() or np.min(pdist(positions)) < 0.65:
        raise ValueError("Nonfinite positions or atom collision")
    caps = list(range(len(physical), len(elements)))
    solvent = [
        local[i]
        for g in sorted(selected)
        if groups[g]["kind"] != "peptide"
        for i in groups[g]["atoms"].values()
        if i in local
    ]
    return {
        "species": elements,
        "pos": np.round(positions, 8).tolist(),
        "source_atom_indices": [*physical, *([None] * len(caps))],
        "core_indices": [local[i] for i in site["core"]],
        "cap_indices": caps,
        "boundary_indices": sorted(local[i] for i in boundary if i in local),
        "solvent_indices": solvent,
        "charge": charge,
        "spin": state["spin"],
    }


def descriptor(state: Row, xyz: Array, site: Row, large: Row) -> list[float]:
    """Represent local torsions, the named contact, hydration and charge.

    Torsions are cosine and sine pairs, and both are zero if one is undefined.
    Every site uses the same vector, so flags separate absent contacts and
    solvent from measured distances.
    """
    core = site["core"]
    owner = {i: group for group in state["groups"] for i in group["atoms"].values()}
    values = dict.fromkeys(DESCRIPTOR, 0.0)
    centre = owner[core[0]]["atoms"]
    for name, quartet in torsions(centre, state["bonds"], state["elements"]).items():
        encoded = dihedrals(np.diff(xyz[quartet], axis=0)[None])[0]
        values[f"{name}_cos"], values[f"{name}_sin"] = encoded

    partner = next(
        (i for i in core[1:] if len(core) == 2 or i not in centre.values()), None
    )
    if partner is not None:
        contact = xyz[core[0]] - xyz[partner]
        values["contact"] = 1.0
        values["contact_distance"] = np.linalg.norm(contact)
        if owner[partner]["kind"] == "water":
            values["water_dipole"], values["water_normal"] = _orientation(
                state, xyz, owner[partner], contact
            )

    solvent = [large["source_atom_indices"][i] for i in large["solvent_indices"]]
    values["solvent_atoms"] = len(solvent)
    others = [i for i in solvent if i not in core]
    if others:
        values["solvent"] = 1.0
        values["solvent_distance"] = cdist(xyz[others], xyz[core]).min()
    values["charge"] = large["charge"]
    values["atoms"] = len(large["species"])
    return [float(value) for value in values.values()]


def _orientation(
    state: Row, xyz: Array, water: Row, contact: Array
) -> tuple[float, float]:
    """Project the contact direction onto the water dipole and plane normal.

    Both projections are unchanged if the two hydrogens swap labels.
    """
    atoms = [i for i in water["atoms"].values() if state["elements"][i] != "X"]
    oxygen, first, second = sorted(atoms, key=lambda i: state["elements"][i] == "H")
    left, right = xyz[first] - xyz[oxygen], xyz[second] - xyz[oxygen]
    direction = unit(contact)
    return (
        float(direction @ unit(left + right)),
        float(abs(direction @ unit(np.cross(left, right)))),
    )


def check_descriptors(records: list[Row]) -> None:
    """Refuse candidates ranked with another definition of the descriptor."""
    if any(r.get("descriptor_version") != DESCRIPTOR_VERSION for r in records):
        raise ValueError(
            "Fragment descriptors come from another version. Choose a new --run-dir"
        )


def family(run: Run, state: Row, frame: Row, site: Row) -> Row:
    """Build four matched labels, changing only the local coordinate for B."""
    xyz = image(frame, state, site["core"][0])
    moved = rotate(xyz, site)
    cfg = run.cfg.fragments
    small = shell(state, site, xyz, cfg.radii[0])
    for r in cfg.radii[1:]:
        large = shell(state, site, xyz, r)
        if small < large:
            break
    else:
        raise ValueError("No distinct larger shell")
    check_bonds(state, large, xyz, moved)
    samples = []
    for size, selected in (("small", small), ("large", large)):
        for variant, coord in (("A", xyz), ("B", moved)):
            geom = cluster(state, site, coord, selected)
            samples.append(
                {
                    **geom,
                    "geometry_hash": geometry_hash(geom),
                    "shell": size,
                    "variant": variant,
                    "oversize": len(geom["species"]) > cfg.soft_atom_limit,
                }
            )
    for first, second in zip(samples[:2], samples[2:], strict=True):
        if [first["pos"][i] for i in first["core_indices"]] != [
            second["pos"][i] for i in second["core_indices"]
        ]:
            raise ValueError("Inconsistent common core across shells")
    family_id = digest([frame["frame_id"], site, [s["geometry_hash"] for s in samples]])
    meta = {
        k: frame[k] for k in ("frame_id", "frame_index", "time_ps", "replica", "split")
    }
    return {
        **meta,
        "state_id": state["state_id"],
        "site": site["name"],
        **({"source_core": site["core"]} if not state["sites"] else {}),
        "family_id": family_id,
        "fragment_class": site["category"],
        "descriptor_version": DESCRIPTOR_VERSION,
        "descriptor": descriptor(state, xyz, site, samples[2]),
        "samples": samples,
    }


def candidates(
    run: Run, state: Row, replica: int, rejected: list[Row], correlation: Row
) -> Iterator[Row]:
    """Write coordinate payloads separately from the small candidate index."""
    auto = Discovery(run, state) if not state["sites"] else None
    quartets = backbone(state)
    series = []
    for frame in run.frames(replica):
        series.append(encode(frame, quartets))
        for site in auto.sites(frame) if auto else state["sites"]:
            try:
                result = family(run, state, frame, site)
            except ValueError as error:
                rejected.append(
                    {
                        "frame_id": frame["frame_id"],
                        "site": site["name"],
                        "fragment_class": site["category"],
                        "reason": str(error),
                    }
                )
                continue
            data = result.pop("samples")
            save(
                run.out / "fragments" / (result["family_id"] + ".json"),
                {"samples": data},
            )
            yield result
    stride = run.cfg.sampling.output_stride_ps
    correlation[str(replica)] = decorrelation(series, stride)


def samples(run: Run, item: Row) -> list[Row]:
    """Load the four geometries and verify their fingerprints."""
    bundle = read(run.out / "fragments" / (item["family_id"] + ".json"))
    for geom in bundle["samples"]:
        if geom["geometry_hash"] != geometry_hash(geom):
            raise ValueError("Fragment geometry changed")
    return list(bundle["samples"])


def fragment(run: Run) -> Row:
    """Extract candidates, preserving rejected-site diagnostics."""
    state = prepared(run)
    rejected: list[Row] = []
    correlation: Row = {}
    index = run.out / "fragments/index.jsonl"
    receipt = save_rows(
        index,
        (
            item
            for r in run.cfg.sampling.seeds
            for item in candidates(run, state, r, rejected, correlation)
        ),
    )
    save_rows(run.out / "fragments/rejected.jsonl", rejected)
    save(run.out / "fragments/decorrelation.json", correlation)
    return {"families": receipt["count"], "rejected": len(rejected)}
