from collections import Counter
from pathlib import Path

import numpy as np
from mdtraj.formats import DCDTrajectoryFile

from protein_polar.demo import fixture_batch
from protein_polar.fragment import fragment
from protein_polar.label import Budget, label
from protein_polar.prepare import prepare
from protein_polar.sample import sample
from protein_polar.select import select
from protein_polar.storage import Run, rows


def test_full_pilot_budget(run: Run, tmp_path: Path) -> None:
    """Exercise all 240 job identities with tiny synthetic DCDs and no ORCA."""
    with DCDTrajectoryFile(str(run.inputs["101"])) as source:
        xyz, lengths, angles = source.read(n_frames=1)
    run.cfg.sampling.trajectory = str(tmp_path / "pilot_{replica}.dcd")
    run.cfg.fragments.quotas = {"hydration": 12}
    run.cfg.fragments.pilot_families_per_replica = 12
    run.cfg.fragments.duplicate_rmsd = 0.0001
    run.cfg.reference.max_accepted_pilot_labels = 240
    for i, replica in enumerate(run.cfg.sampling.seeds):
        with DCDTrajectoryFile(str(run.inputs[str(replica)]), mode="w") as out:
            for j in range(12):
                frame = xyz.copy()
                a, b = frame[0, 13], frame[0, 16]
                v = frame[0, 17] - b
                axis = (b - a) / np.linalg.norm(b - a)
                t = 0.005 * (12 * i + j)
                frame[0, 17] = (
                    b
                    + v * np.cos(t)
                    + np.cross(axis, v) * np.sin(t)
                    + axis * (axis @ v) * (1 - np.cos(t))
                )
                out.write(frame, lengths, angles)
    run.initialize()
    prepare(run)
    sample(run)
    assert fragment(run)["families"] == 60
    assert select(run)["labels"] == 240
    assert label(run)["pending"] == 12
    assert fixture_batch(run)["accepted"] == 12
    assert label(run, expand=True, budget=Budget(1))["pending"] == 228
    jobs = list(rows(run.out / "qm/round_00.jsonl"))
    assert len({j["job_id"] for j in jobs}) == 240
    assert Counter(j["split"] for j in jobs) == {
        "train": 144,
        "validation": 48,
        "blind_test": 48,
    }
