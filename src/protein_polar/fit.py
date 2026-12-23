"""Generate isolated F1 and F2 training jobs from frozen development data."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from ase.io import iread

from .benchmark import checked_benchmark, development
from .collect import extxyz, fingerprint
from .fragment import samples
from .jobs import identifiers
from .prepare import electrons
from .storage import Row, Run, checksum, digest, read, rows, save, write
from .workflow import batch


def _replay_exclusions(run: Run, protocol: str) -> set[str]:
    """Cover unselected held-out candidates without reading any reserved labels."""
    blocked = set(read(run.out / "data/exclusions.json")["tokens"])
    run.complete("fragment")
    for item in rows(run.out / "fragments/index.jsonl"):
        split = run.cfg.sampling.split(item["replica"])
        if item["split"] != split:
            raise ValueError("Replay exclusion split differs from the replica")
        if split == "train":
            continue
        family = item["family_id"]
        blocked.update((digest(item["frame_id"]), digest(family)))
        for sample in samples(run, item):
            _, sample_id = identifiers(protocol, family, sample["geometry_hash"])
            blocked.add(digest(sample_id))
            blocked.add(fingerprint(sample["species"], sample["pos"]))
    return blocked


def replay_data(run: Run, path: Path, protocol: str) -> list[Row]:
    """Check replay provenance, physical units and exclusion tokens."""
    if (run.root / path).resolve().is_relative_to(run.out / "reserved"):
        raise ValueError("Reserved inputs cannot be used for replay")
    blocked = _replay_exclusions(run, protocol)
    replay = []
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
            or tokens & blocked
            or atoms.pbc.any()
            or forces is None
            or forces.shape != (len(atoms), 3)
            or not np.isfinite(forces).all()
            or not np.isfinite(info.get("REF_energy", np.nan))
            or not np.isfinite(atoms.positions).all()
            or not all(
                isinstance(info.get(k), (int, np.integer)) for k in ("charge", "spin")
            )
        ):
            raise ValueError(
                "Replay overlap, missing provenance or incompatible labels"
            )
        electrons(symbols, int(info["charge"]), int(info["spin"]))
        blocked.update({digest(info["sample_id"]), geometry})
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
        options["pt_train_file"] = folder / "replay.xyz"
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
    if run.cfg.fixture and not submit:
        return {"variant": variant, "commands": commands, "synthetic": True}
    return {"variant": variant, **batch(run, variant, commands, submit)}
