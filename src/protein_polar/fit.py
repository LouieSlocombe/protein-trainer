"""Generate isolated F1 and F2 training jobs from frozen development data."""

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path

import numpy as np
from ase.io import iread

from .benchmark import checked_benchmark, development
from .collect import extxyz, fingerprint
from .fragment import samples
from .geometry import Array, radial_profile
from .jobs import identifiers
from .prepare import electrons
from .storage import Row, Run, checksum, digest, read, rows, save, write
from .workflow import batch


@dataclass
class Exclusions:
    """Identifiers and geometries that an independent replay set cannot contain."""

    tokens: set[str]
    tolerance: float
    profiles: dict[tuple[str, ...], list[Array]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def add(self, sample: Row) -> None:
        """Block a geometry in any pose or atom order."""
        composition, profile = radial_profile(sample["species"], sample["pos"])
        self.profiles[composition].append(profile)

    def matches(self, species: list[str], pos: list[list[float]]) -> bool:
        """Find a blocked geometry within the split's near-duplicate tolerance."""
        composition, profile = radial_profile(species, pos)
        return any(
            np.sqrt(np.mean((profile - other) ** 2)) <= self.tolerance
            for other in self.profiles.get(composition, [])
        )


def replay_exclusions(run: Run, protocol: str) -> Exclusions:
    """Cover every held-out frame and candidate without reading reserved labels."""
    blocked = Exclusions(
        set(read(run.out / "data/exclusions.json")["tokens"]),
        run.cfg.fragments.duplicate_rmsd,
    )
    # Frames can lack a usable fragment and still be parents of held-out data.
    for split, replicas in run.cfg.sampling.split_by_replica.items():
        if split != "train":
            for replica in replicas:
                blocked.tokens.update(
                    digest(frame["frame_id"]) for frame in run.frames(replica)
                )
    run.complete("fragment")
    acquired = [
        item
        for path in sorted((run.out / "selection").glob("round_*.jsonl"))
        for item in rows(path)
        if "trial" in item
    ]
    for item in chain(rows(run.out / "fragments/index.jsonl"), acquired):
        split = run.cfg.sampling.split(item["replica"])
        if item["split"] != split:
            raise ValueError("Replay exclusion split differs from the replica")
        family = item["family_id"]
        if split == "train" and digest(family) not in blocked.tokens:
            continue
        blocked.tokens.update((digest(item["frame_id"]), digest(family)))
        for sample in samples(run, item):
            _, sample_id = identifiers(protocol, family, sample["geometry_hash"])
            blocked.tokens.add(digest(sample_id))
            blocked.add(sample)
    return blocked


def replay_data(run: Run, path: Path, protocol: str) -> list[Row]:
    """Check replay provenance, physical units and exclusion tokens."""
    if (run.root / path).resolve().is_relative_to(run.out / "reserved"):
        raise ValueError("Reserved inputs cannot be used for replay")
    blocked = replay_exclusions(run, protocol)
    replay: list[Row] = []
    for atoms in iread(run.root / path, format="extxyz"):
        info = atoms.info
        symbols = atoms.get_chemical_symbols()
        pos = atoms.positions.tolist()
        forces = atoms.arrays.get("REF_forces")
        geometry = fingerprint(symbols, pos)
        tokens = {
            geometry,
            *(digest(info.get(k)) for k in ("sample_id", "frame_id", "family_id")),
        }
        if (
            info.get("split") != "replay"
            or info.get("protocol_id") != protocol
            or not all(info.get(k) for k in ("sample_id", "frame_id", "family_id"))
            or tokens & blocked.tokens
            or atoms.pbc.any()
            or forces is None
            or forces.shape != (len(atoms), 3)
            or not np.isfinite(forces).all()
            or not np.isfinite(info.get("REF_energy", np.nan))
            or not np.isfinite(atoms.positions).all()
            or blocked.matches(symbols, pos)
            or not all(
                isinstance(info.get(k), (int, np.integer)) for k in ("charge", "spin")
            )
        ):
            raise ValueError(
                "Replay overlap, missing provenance or incompatible labels in "
                f"record {len(replay)} ({info.get('sample_id')})"
            )
        electrons(symbols, int(info["charge"]), int(info["spin"]))
        blocked.tokens.update({digest(info["sample_id"]), geometry})
        replay.append(
            {
                "species": symbols,
                "pos": pos,
                "REF_forces": forces.tolist(),
                "REF_energy": float(info["REF_energy"]),
                "sample_id": str(info["sample_id"]),
                "frame_id": str(info["frame_id"]),
                "family_id": str(info["family_id"]),
                "split": "replay",
                "charge": int(info["charge"]),
                "spin": int(info["spin"]),
            }
        )
    if not replay:
        raise ValueError("Empty replay file")
    return replay


def bootstrap(train: list[Row], rng: np.random.Generator) -> list[Row]:
    """Draw complete training families with replacement."""
    families: dict[str, list[Row]] = defaultdict(list)
    for job in train:
        families[job["family_id"]].append(job)
    selected = rng.choice(list(families), len(families))
    return [j for family_id in selected for j in families[family_id]]


def training_command(
    run: Run, folder: Path, seed: int, policy: str, smoke: bool
) -> list[str]:
    """Keep target validation fixed in every training variant."""
    cfg = run.cfg.fit
    options: Row = {
        "name": folder.name,
        "seed": seed,
        "work_dir": folder,
        "model_dir": folder / "models",
        "model": "PolarMACE",
        "foundation_model": cfg.foundation,
        "foundation_model_elements": True,
        "multiheads_finetuning": policy == "multihead",
        "train_file": folder / "train.xyz",
        "valid_file": folder / "valid.xyz",
        "energy_key": "REF_energy",
        "forces_key": "REF_forces",
        "total_charge_key": "charge",
        "total_spin_key": "spin",
        "E0s": "foundation",
        "loss": "weighted",
        "stress_weight": 0,
        "energy_weight": 10,
        "forces_weight": 10,
        "lr": cfg.single_head_lr if policy == "target" else cfg.replay_lr,
        "ema_decay": 0.999,
        "clip_grad": 1.0,
        "weight_decay": 0,
        "batch_size": cfg.batch_size,
        "valid_batch_size": cfg.batch_size,
        "max_num_epochs": 2 if smoke else cfg.max_epochs,
        "patience": 10,
        "default_dtype": "float64",
        "device": "cuda",
    }
    if policy == "multihead":
        # MACE always uses its universal Huber loss here. Without the last flag it
        # also replaces the requested learning rate and averaging decay.
        options.update(
            pt_train_file=folder / "replay.xyz",
            loss="universal",
            force_mh_ft_lr=True,
        )
    return [
        "mace_run_train",
        *(f"--{k}={v}" for k, v in options.items()),
        "--ema",
        "--save_cpu",
    ]


def fit(
    run: Run,
    policy: str,
    replay_path: Path | None,
    *,
    committee: bool = False,
    smoke: bool = False,
    submit: bool = False,
    confirmed: bool = False,
) -> Row:
    """Plan one seed or a family-bootstrap committee after the F0 baseline."""
    records = development(run)
    data_hash = digest(records)
    baseline = checked_benchmark(run, "F0", data_hash)
    if baseline is None:
        raise ValueError("Rebenchmark F0 on the current labels")
    baseline_hash = digest(baseline[0])
    if not confirmed and not run.cfg.fixture:
        raise ValueError("Confirm checkpoint energy compatibility with --confirm-e0s")
    if (policy == "target") != (replay_path is None):
        raise ValueError("Provide --replay only for mixed or multihead training")
    replay = (
        replay_data(run, replay_path, records[0]["protocol_id"]) if replay_path else []
    )
    train = [j for j in records if j["split"] == "train"]
    valid = [j for j in records if j["split"] == "validation"]
    cfg = run.cfg.fit
    fraction = cfg.replay_fraction_if_mixed
    count = max(1, round(len(train) * fraction / (1 - fraction)))
    if policy == "mixed" and len(replay) < count:
        raise ValueError(f"Need {count} independent replay samples")
    variant = "F1" if policy == "target" else f"F2_{policy}"
    commands = []
    names = []
    for seed in cfg.member_seeds if committee else cfg.member_seeds[:1]:
        rng = np.random.default_rng(seed)
        target = bootstrap(train, rng) if committee else train.copy()
        if policy == "mixed":
            target.extend(
                replay[i] for i in rng.choice(len(replay), count, replace=False)
            )
        name = (
            f"{variant}_{seed}_"
            + digest([baseline_hash, target, replay, smoke, committee])[:10]
        )
        folder = run.out / "runs" / name
        (folder / "models").mkdir(parents=True, exist_ok=True)
        for filename, data in (("train", target), ("valid", valid), ("replay", replay)):
            if data and (filename != "replay" or policy == "multihead"):
                write(folder / f"{filename}.xyz", (extxyz(j) for j in data))
        command = training_command(run, folder, seed, policy, smoke)
        save(
            folder / "training.json",
            {
                "command": command,
                "seed": seed,
                "policy": policy,
                "data_hash": data_hash,
                "baseline_hash": baseline_hash,
                "fixture": run.cfg.fixture,
                "files": {f.name: checksum(f) for f in folder.glob("*.xyz")},
                "sample_ids": [j["sample_id"] for j in target],
                "replay_sources": [
                    {key: j[key] for key in ("sample_id", "frame_id", "family_id")}
                    for j in (replay if policy == "multihead" else target)
                    if j["split"] == "replay"
                ],
            },
        )
        commands.append(command)
        names.append(name)
    summary = {"variant": variant, "models": names}
    if run.cfg.fixture and not submit:
        return {**summary, "commands": commands, "synthetic": True}
    return {**summary, **batch(run, variant, commands, submit)}
