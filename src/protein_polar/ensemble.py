"""Compare protein and solvent observables of classical and live trajectories."""

import math
from collections import defaultdict
from collections.abc import Iterator
from itertools import islice

import numpy as np
from ase import Atoms, units
from ase.data import atomic_masses, atomic_numbers
from ase.geometry import find_mic
from ase.neighborlist import neighbor_list
from scipy.spatial.transform import Rotation
from scipy.stats import t as student

from .decorrelation import inefficiency, residue_torsions
from .dynamics import trial_frames, trial_results
from .geometry import Array, dihedrals, links
from .prepare import prepared
from .storage import Row, Run, checksum, digest, read, rows, save, save_rows

CLASSICAL = "classical"
# Live trials start from classical frames and need time to forget them.
BURN_IN = 0.25
# Below either value a mean is reported as inconclusive.
MIN_REPLICAS = 3
MIN_EFFECTIVE = 10
CONTACT_A = 8.0
HYDRATION_A = 3.5
RDF_RANGE_A = 6.0
RDF_BINS = 60
SOLVENT_FRAMES = 50
# Boxes in phi and psi, as lower and upper bounds in degrees.
BASINS = {"helical": ((-100, -30), (-80, -5)), "extended": ((-180, -50), (90, 180))}
ROTAMERS = (-60, 60, 180)


def source_frames(run: Run, name: str) -> dict[int, tuple[int, Iterator[Row]]]:
    """List development replicas only, with the number of usable frames."""
    splits = run.cfg.sampling.split_by_replica
    if name == CLASSICAL:
        return {
            r: (
                read(run.out / f"trajectories/{r}/complete.json")["count"],
                run.frames(r),
            )
            for r in (*splits["train"], *splits["validation"])
        }
    result: dict[int, tuple[int, Iterator[Row]]] = {}
    for replica, outcome in trial_results(run, name).items():
        if outcome is None:
            raise ValueError(f"Finish the {name} trial from replica {replica} first")
        skip = math.ceil(BURN_IN * outcome["frames"])
        saved = trial_frames(run, name, int(replica), precursors=False)
        usable = islice(saved, skip, None)
        result[int(replica)] = (outcome["frames"] - skip, usable)
    return result


class Observer:
    """Measure frames against one common reference structure."""

    def __init__(self, state: Row, reference: Row) -> None:
        """Index the physical atoms behind every observable."""
        self.elements = state["elements"]
        self.torsions = residue_torsions(state)
        peptides = [i for i, g in enumerate(state["groups"]) if g["kind"] == "peptide"]
        ids = state.get("residue_ids")
        self.labels = {
            i: ids[i] if ids else f"{state['groups'][i]['name']}{i + 1}"
            for i in peptides
        }
        self.chi1 = [i for i in peptides if "chi1" in self.torsions[i]]
        self.backbone = [
            i for i in peptides if {"phi", "psi"} <= self.torsions[i].keys()
        ]
        alpha = {i: state["groups"][i]["atoms"]["CA"] for i in peptides}
        joined = {frozenset(pair) for pair in links(state)[0]}
        self.segments: list[list[int]] = []
        for i in peptides:
            if self.segments and frozenset((self.segments[-1][-1], i)) in joined:
                self.segments[-1].append(i)
            else:
                self.segments.append([i])
        self.alpha = [
            np.array([alpha[i] for i in segment]) for segment in self.segments
        ]
        pairs = [(a, b) for a in peptides for b in peptides if b - a >= 3]
        self.contacts = np.array(
            [(alpha[a], alpha[b]) for a, b in pairs], dtype=int
        ).reshape(-1, 2)
        self.contacts = self.contacts[self.distances(reference) < CONTACT_A]
        self.water = [
            atom
            for g in state["groups"]
            if g["kind"] == "water"
            for atom in g["atoms"].values()
            if self.elements[atom] == "O"
        ]
        self.polar = [
            atom
            for i in peptides
            for atom in state["groups"][i]["atoms"].values()
            if self.elements[atom] in {"N", "O"}
        ]
        physical = [atomic_numbers[e] for e in self.elements if e != "X"]
        self.mass = float(atomic_masses[physical].sum())
        self.reference = self.whole(reference)

    def distances(self, frame: Row) -> Array:
        """Get minimum-image distances of the candidate contacts."""
        if not len(self.contacts):
            return np.empty(0)
        pos = np.asarray(frame["pos"])
        first, second = self.contacts.T
        return np.asarray(find_mic(pos[second] - pos[first], frame["cell"])[1])

    def whole(self, frame: Row) -> list[Array]:
        """Join each chain segment across the box and centre it."""
        pos = np.asarray(frame["pos"])
        result = []
        for atoms in self.alpha:
            xyz = pos[atoms]
            if len(xyz) > 1:
                steps = find_mic(np.diff(xyz, axis=0), frame["cell"])[0]
                xyz = np.concatenate([[xyz[0]], xyz[0] + np.cumsum(steps, axis=0)])
            result.append(xyz - xyz.mean(axis=0))
        return result

    def aligned(self, frame: Row) -> Array:
        """Superpose every segment on the reference structure."""
        moved = []
        for xyz, target in zip(self.whole(frame), self.reference, strict=True):
            if len(xyz) < 3:
                # Too few points to define an orientation.
                moved.append(np.full_like(xyz, np.nan))
                continue
            moved.append(Rotation.align_vectors(target, xyz)[0].apply(xyz))
        return np.concatenate(moved)

    def angles(self, frame: Row, quartets: list[list[int]]) -> Array:
        """Get dihedral angles in degrees between -180 and 180."""
        points = np.asarray(frame["pos"], dtype=float)[quartets]
        vectors = find_mic(np.diff(points, axis=1).reshape(-1, 3), frame["cell"])[0]
        cosine, sine = dihedrals(vectors.reshape(-1, 3, 3)).T
        return np.asarray(np.degrees(np.arctan2(sine, cosine)))

    def measure(self, frame: Row) -> Row:
        """Reduce the protein of one frame to scalars and rotamer states."""
        volume = abs(np.linalg.det(frame["cell"]))
        result: Row = {"density_g_cm3": 1e24 * self.mass / units.mol / float(volume)}
        if len(self.contacts):
            kept = self.distances(frame) < 1.2 * CONTACT_A
            result["native_contacts"] = float(kept.mean())
        if self.backbone:
            quartets = [
                self.torsions[i][k] for i in self.backbone for k in ("phi", "psi")
            ]
            phi, psi = self.angles(frame, quartets).reshape(-1, 2).T
            for name, ((a, b), (c, d)) in BASINS.items():
                inside = (a <= phi) & (phi <= b) & (c <= psi) & (psi <= d)
                result[f"{name}_fraction"] = float(inside.mean())
        if self.chi1:
            angles = self.angles(frame, [self.torsions[i]["chi1"] for i in self.chi1])
            # The bins are centred at -60, 60 and 180 degrees.
            result["chi1"] = (((angles + 120) % 360) // 120).astype(int).tolist()
        return result

    def solvent(self, frame: Row) -> tuple[float | None, Array | None]:
        """Count waters near polar protein atoms and pairs of water oxygens."""
        if not self.water:
            return None, None
        # The two symbols only tell the neighbour search the groups apart.
        symbols = ["O"] * len(self.water) + ["N"] * len(self.polar)
        atoms = Atoms(
            symbols,
            positions=np.asarray(frame["pos"])[[*self.water, *self.polar]],
            cell=frame["cell"],
            pbc=True,
        )
        cutoffs = {("N", "O"): HYDRATION_A, ("O", "O"): RDF_RANGE_A}
        i, j, distance = neighbor_list("ijd", atoms, cutoffs)
        near = (i < len(self.water)) & (j >= len(self.water))
        hydration = len(set(i[near].tolist())) / len(self.labels)
        if len(self.water) < 2:
            return hydration, None
        pairs = distance[(i < len(self.water)) & (j < len(self.water))]
        counts, edges = np.histogram(pairs, RDF_BINS, (0, RDF_RANGE_A))
        shells = 4 / 3 * np.pi * np.diff(edges**3)
        volume = abs(np.linalg.det(frame["cell"]))
        return hydration, counts * volume / (shells * len(self.water) ** 2)


def summarize(values: list[float], effective: list[float | None] | None = None) -> Row:
    """Treat replicas as the independent observations of a mean."""
    count = len(values)
    mean = float(np.mean(values))
    half = None
    if count >= 2:
        spread = float(np.std(values, ddof=1)) / math.sqrt(count)
        half = float(student.ppf(0.975, count - 1)) * spread
    result: Row = {
        "mean": mean,
        "half_width_95": half,
        "replicas": values,
        "resolved": count >= MIN_REPLICAS,
    }
    if effective is not None:
        result["effective_frames"] = effective
        result["resolved"] &= enough(effective)
    return result


def enough(effective: list[float | None]) -> bool:
    """Require sufficient independent frames from every replica."""
    return all(n is not None and n >= MIN_EFFECTIVE for n in effective)


def effective_frames(series: Array) -> float | None:
    """Count independent frames, or nothing for a series that never changed."""
    value = inefficiency(series.reshape(len(series), -1).astype(float))
    return None if value is None else len(series) / value


def one_hot(states: Array) -> Array:
    """Expand rotamer indices into indicator columns."""
    return np.asarray(np.eye(len(ROTAMERS))[states.astype(int)])


def rotamers(series: dict[int, list[Row]], labels: list[str]) -> Row:
    """Report side-chain populations and how often each side chain changed state."""
    result = {}
    states = {r: np.array([f["chi1"] for f in frames]) for r, frames in series.items()}
    for k, label in enumerate(labels):
        populations = [one_hot(s[:, k]).mean(axis=0) for s in states.values()]
        effective = [effective_frames(one_hot(s[:, k])) for s in states.values()]
        result[label] = {
            "populations": np.mean(populations, axis=0).tolist(),
            "replicas": np.array(populations).tolist(),
            "transitions": sum(
                int(np.count_nonzero(np.diff(s[:, k]))) for s in states.values()
            ),
            "effective_frames": effective,
            "resolved": len(states) >= MIN_REPLICAS and enough(effective),
        }
    return {"bin_centres_deg": list(ROTAMERS), "residues": result}


def radial(profiles: list[Array]) -> Row | None:
    """Locate the first water peak, normalized by the mean density of the box."""
    if not profiles:
        return None
    width = RDF_RANGE_A / RDF_BINS
    centres = (np.arange(RDF_BINS) + 0.5) * width
    first = centres < 3.5
    return {
        "r_A": centres.round(4).tolist(),
        "g": np.mean(profiles, axis=0).tolist(),
        "peak_height": summarize([float(p[first].max()) for p in profiles]),
        "peak_position_A": summarize(
            [float(centres[first][np.argmax(p[first])]) for p in profiles]
        ),
    }


def observe(run: Run, name: str) -> Row:
    """Reduce every development trajectory of one ensemble to a report."""
    state = prepared(run)
    first = run.cfg.sampling.split_by_replica["train"][0]
    observer = Observer(state, next(run.frames(first)))
    series: dict[int, list[Row]] = {}
    fluctuations: list[Array] = []
    hydration: dict[int, list[float]] = defaultdict(list)
    profiles: list[Array] = []
    for replica, (count, frames) in source_frames(run, name).items():
        stride = max(1, math.ceil(count / SOLVENT_FRAMES))
        structures = []
        shells = []
        series[replica] = []
        for index, frame in enumerate(frames):
            structures.append(observer.aligned(frame))
            row = observer.measure(frame)
            if index % stride == 0:
                near, profile = observer.solvent(frame)
                if near is not None:
                    hydration[replica].append(near)
                if profile is not None:
                    shells.append(profile)
            series[replica].append(
                {"replica": replica, "frame_id": frame["frame_id"], **row}
            )
        if not structures:
            raise ValueError(f"No usable frames of {name} from replica {replica}")
        if shells:
            profiles.append(np.mean(shells, axis=0))
        deviation = np.array(structures) - np.mean(structures, axis=0)
        fluctuations.append(np.sqrt(np.mean(np.sum(deviation**2, axis=2), axis=0)))
    scalars = {}
    for key in next(iter(series.values()))[0]:
        if key not in {"replica", "frame_id", "chi1"}:
            data = [np.array([f[key] for f in frames]) for frames in series.values()]
            scalars[key] = summarize(
                [float(values.mean()) for values in data],
                [effective_frames(values) for values in data],
            )
    # The box never changes in these constant-volume trials.
    if name != CLASSICAL:
        scalars["density_g_cm3"]["fixed"] = True
    if hydration:
        scalars["hydration_waters_per_residue"] = summarize(
            [float(np.mean(v)) for v in hydration.values()],
            [effective_frames(np.array(v)) for v in hydration.values()],
        )
    order = [i for segment in observer.segments for i in segment]
    folder = run.out / "observables"
    path = folder / f"{name}.frames.jsonl"
    save_rows(path, (row for frames in series.values() for row in frames))
    report = {
        "ensemble": name,
        "source": provenance(run, name),
        "frames": {str(r): len(frames) for r, frames in series.items()},
        "scalars": scalars,
        "chi1": rotamers(series, [observer.labels[i] for i in observer.chi1])
        if observer.chi1
        else None,
        "rmsf_A": {
            observer.labels[i]: summarize([float(f[k]) for f in fluctuations])
            for k, i in enumerate(order)
            if np.isfinite(fluctuations[0][k])
        },
        "water_rdf": radial(profiles),
        "series_sha256": checksum(path),
    }
    save(folder / f"{name}.json", report)
    return {
        "ensemble": name,
        "frames": report["frames"],
        "inconclusive": sorted(k for k, v in scalars.items() if not v["resolved"]),
        "report": str(folder / f"{name}.json"),
    }


def provenance(run: Run, name: str) -> str:
    """Bind a report to the exact trajectories behind it."""
    if name == CLASSICAL:
        splits = run.cfg.sampling.split_by_replica
        return digest(
            [
                read(run.out / f"trajectories/{r}/complete.json")["sha256"]
                for r in (*splits["train"], *splits["validation"])
            ]
        )
    return digest(trial_results(run, name))


def ensembles(run: Run) -> dict[str, Row]:
    """Load reports that still describe the current trajectories."""
    result = {}
    for path in sorted((run.out / "observables").glob("*.json")):
        report = read(path)
        if report["source"] == provenance(run, path.stem):
            result[path.stem] = report
    return result


def table(reports: dict[str, Row]) -> list[str]:
    """Show the scalar observables of every ensemble side by side."""
    names = sorted(reports, key=lambda name: (name != CLASSICAL, name))
    keys = dict.fromkeys(k for name in names for k in reports[name]["scalars"])
    lines = [
        "| Observable | " + " | ".join(names) + " |",
        "| --- |" + " ---: |" * len(names),
    ]
    for key in keys:
        cells = []
        for name in names:
            value = reports[name]["scalars"].get(key)
            if value is None:
                cells.append("")
                continue
            half = value["half_width_95"]
            text = f"{value['mean']:.3f}" + (f" ± {half:.3f}" if half else "")
            if value.get("fixed"):
                text += " (fixed)"
            elif not value["resolved"]:
                text += " (inconclusive)"
            cells.append(text)
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    return lines


def chi1_series(run: Run, name: str) -> dict[int, Array]:
    """Load the verified rotamer states of every frame."""
    folder = run.out / "observables"
    path = folder / f"{name}.frames.jsonl"
    if checksum(path) != read(folder / f"{name}.json")["series_sha256"]:
        raise ValueError(f"The {name} series changed. Run observe again")
    result = defaultdict(list)
    for row in rows(path):
        result[row["replica"]].append(row["chi1"])
    return {replica: np.array(states) for replica, states in result.items()}
