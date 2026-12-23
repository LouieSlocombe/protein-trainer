"""Build reproducible, chemically complete paired cluster records."""

from collections.abc import Iterator

import numpy as np
from ase.geometry import get_dihedrals
from scipy.spatial.distance import pdist

from .discover import Discovery
from .geometry import Array, cap, geometry_hash, image, links, rotate, shell
from .prepare import electrons, prepared
from .storage import Row, Run, checksum, digest, read, rows, save, save_rows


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


def descriptor(xyz: Array, site: Row, large: Row) -> list[float]:
    """Represent local orientation, contacts, hydration and charge."""
    core = site["core"]
    angle = 0.0
    if len(core) >= 4:
        v = np.diff(xyz[core[:4]], axis=0)
        angle = float(np.radians(get_dihedrals(v[0:1], v[1:2], v[2:3])[0]))
    solvent = large["solvent_indices"]
    if site["name"].startswith(("ion-", "water-")) and len(core) >= 2:
        # The solvent partner is itself in the core. Measure the named pair
        # instead of matching a solvent atom to itself or its bonded neighbour.
        distance = float(np.linalg.norm(xyz[core[0]] - xyz[core[1]]))
    else:
        distance = min(
            (
                float(np.linalg.norm(np.array(large["pos"][i]) - xyz[j]))
                for i in solvent
                for j in core
                if large["source_atom_indices"][i] != j
            ),
            default=0.0,
        )
    return [
        float(np.cos(angle)),
        float(np.sin(angle)),
        distance,
        len(solvent),
        large["charge"],
        len(large["species"]),
    ]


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
        "descriptor": descriptor(xyz, site, samples[2]),
        "samples": samples,
    }


def candidates(
    run: Run, state: Row, replica: int, rejected: list[Row]
) -> Iterator[Row]:
    """Write coordinate payloads separately from the small candidate index."""
    directory = run.out / f"trajectories/{replica}"
    path = directory / "frames.jsonl"
    if checksum(path) != read(directory / "complete.json")["sha256"]:
        raise ValueError("Trajectory cache changed. Run sample again")
    auto = Discovery(run, state) if not state["sites"] else None
    for frame in rows(path):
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
    index = run.out / "fragments/index.jsonl"
    receipt = save_rows(
        index,
        (
            item
            for r in run.cfg.sampling.seeds
            for item in candidates(run, state, r, rejected)
        ),
    )
    save_rows(run.out / "fragments/rejected.jsonl", rejected)
    return {"families": receipt["count"], "rejected": len(rejected)}
