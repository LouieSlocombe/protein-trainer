import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from ase.io import iread

from protein_polar.collect import collect
from protein_polar.demo import demo, fixture_batch, fixture_output, harmonic
from protein_polar.jobs import jobs
from protein_polar.label import Budget, attempt_number, label
from protein_polar.orca import (
    BOHR_A,
    HARTREE_EV,
    convert_orca,
    parse_engrad,
    verify_log,
)
from protein_polar.storage import Run, read, rows, save
from protein_polar.workflow import batch, run_orca


def test_numeric_checks() -> None:
    xyz = np.array([[0.0, 1, 2], [3.0, 1, 1], [4.0, 2, 7]])
    energy, grad = harmonic(xyz / BOHR_A)
    value, forces = convert_orca(energy, grad, 3)
    assert value == pytest.approx(energy * HARTREE_EV)
    assert forces[0, 0] > 0
    for i in range(3):
        delta = np.zeros_like(xyz)
        delta[i, i] = 0.001
        plus = harmonic((xyz + delta) / BOHR_A)[0]
        minus = harmonic((xyz - delta) / BOHR_A)[0]
        assert forces[i, i] == pytest.approx(
            (minus - plus) * HARTREE_EV / 0.002, abs=1e-10
        )
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(np.cross(xyz, forces).sum(axis=0), 0, atol=1e-12)
    with pytest.raises(ValueError, match="gradient"):
        convert_orca(energy, grad, 1)
    with pytest.raises(ValueError, match="Non-finite"):
        convert_orca(float("nan"), grad, 3)


def test_known_engrad() -> None:
    job = {"species": ["Na"], "pos": [[0.0, 0.0, 0.0]]}
    data = "1\n-1.2\n0.001\n0\n0\n11 0 0 0\n"
    energy, forces = parse_engrad(data, job)
    assert energy == pytest.approx(-32.653663495)
    assert forces[0, 0] == pytest.approx(-0.051422067)
    with pytest.raises(ValueError, match="order"):
        parse_engrad(data.replace("11 ", "10 "), job)
    with pytest.raises(ValueError, match="Coordinate"):
        parse_engrad(data.replace("11 ", "11 1 ").rstrip()[:-2], job)


def test_orca_major_is_part_of_protocol(pool: Run) -> None:
    legacy = jobs(pool)[0]
    assert "orca_major" not in legacy
    assert legacy["protocol_id"] == (
        "4cfa232b159849a44e1fb2e146a2b36481427e264a0a182a94dd90128be91084"
    )
    pool.cfg.reference.orca_major = 7
    current = jobs(pool)[0]
    assert current["orca_major"] == 7
    assert current["protocol_id"] != legacy["protocol_id"]
    assert current["job_id"] != legacy["job_id"]
    label(pool)
    fixture_output(pool, current)
    log = pool.out / "qm" / current["job_id"] / "attempt_00/orca.out"
    log.write_text(log.read_text().replace("Version 7.", "Version 6."))
    assert fixture_batch(pool)["accepted"] == 11
    assert "ORCA 7" in next(rows(pool.out / "qm/quarantine.jsonl"))["reason"]


def test_orca_7_water_log() -> None:
    job = {"species": ["O", "H", "H"], "charge": 0, "spin": 1}
    log = """Program Version 7.0.0  -  RELEASE   -
|  3> ! wB97M-V def2-TZVPD def2/J RIJCOSX DEFGRID3 NoUseSym EnGrad
 Total Charge           Charge          ....    0
 Multiplicity           Mult            ....    1
 Number of Electrons    NEL             ....   10
               *           SCF CONVERGED AFTER  10 CYCLES          *
FINAL SINGLE POINT ENERGY       -76.433573500457
                             ****ORCA TERMINATED NORMALLY****
"""
    energy = -76.433573500457 * HARTREE_EV
    with pytest.raises(ValueError, match="ORCA 6"):
        verify_log(log, job, energy)
    job["orca_major"] = 7
    assert verify_log(log, job, energy) == "7.0.0"
    with pytest.raises(ValueError, match="ORCA 7"):
        verify_log(log.replace("7.0.0", "8.0.0"), job, energy)
    with pytest.raises(ValueError, match="protocol"):
        verify_log(log.replace("DEFGRID3", "DEFGRID2"), job, energy)


def test_datasets(run: Run) -> None:
    summary = demo(run)
    assert summary["complete_families"] == 5
    assert summary["accepted"] == 20
    assert demo(run) == summary
    assert len(list(rows(run.out / "data/manifest.jsonl"))) == 16
    ids = set()
    for file, count in (("data/train", 12), ("data/valid", 4), ("reserved/blind", 4)):
        records = list(iread(run.out / f"{file}.xyz"))
        assert len(records) == count
        for atoms in records:
            assert not atoms.pbc.any()
            assert atoms.info["spin"] == 1
            assert atoms.info["sample_id"] not in ids
            ids.add(atoms.info["sample_id"])
            assert atoms.arrays["REF_forces"].shape == (len(atoms), 3)
        assert {a.info["charge"] for a in records} == {0, 1}
    with pytest.raises(ValueError, match="already expanded"):
        label(run)
    assert label(run, expand=True, budget=Budget(1))["pending"] == 0


def test_restage_preserves_existing_inputs(pool: Run) -> None:
    original = label(pool)
    directory = pool.out / "qm" / jobs(pool)[0]["job_id"]
    geometry = directory / "geometry.xyz"
    protocol = directory / "orca.inp"
    for path in (geometry, protocol):
        os.utime(path, (1, 1))
    assert label(pool) == original
    assert geometry.stat().st_mtime == protocol.stat().st_mtime == 1

    protocol.write_text("changed")
    with pytest.raises(ValueError, match="Existing QM input differs"):
        label(pool)
    assert protocol.read_text() == "changed"


def test_changed_gradient_cannot_replace_an_accepted_force(pool: Run) -> None:
    label(pool)
    fixture_batch(pool)
    first = next(rows(pool.out / "data/manifest.jsonl"))
    path = Path(first["raw_output_path"]).with_suffix(".engrad")
    lines = path.read_text().splitlines()
    lines[lines.index("# Gradient") + 1] = "0.581"
    path.write_text("\n".join(lines) + "\n")

    assert collect(pool)["accepted"] == 11
    after = next(rows(pool.out / "data/manifest.jsonl"))
    assert after["status"] == "quarantined"
    assert "REF_forces" not in after
    assert (
        "orca.engrad changed" in next(rows(pool.out / "qm/quarantine.jsonl"))["reason"]
    )
    assert collect(pool)["accepted"] == 11


@pytest.mark.parametrize(
    "filename", ["geometry.xyz", "orca.inp", "orca.out", "status.json"]
)
def test_archive_checks_original_bytes(pool: Run, filename: str) -> None:
    label(pool)
    fixture_batch(pool)
    first = next(rows(pool.out / "data/manifest.jsonl"))
    path = Path(first["raw_output_path"]).with_name(filename)
    # The text parser ignores line ending changes. The receipt must detect them.
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    result = collect(pool)
    assert result["accepted"] == 11
    assert filename in next(rows(pool.out / "qm/quarantine.jsonl"))["reason"]
    expected_unknown = 1 if filename == "status.json" else 0
    assert result["cost"]["jobs_with_unknown_timing"] == expected_unknown


@pytest.mark.usefixtures("stub")
@pytest.mark.parametrize("filename", ["orca.engrad", "status.json"])
def test_edits_before_first_collection_are_repeated(pool: Run, filename: str) -> None:
    pool.cfg.fixture = False
    label(pool)
    job = jobs(pool)[0]
    directory = pool.out / "qm" / job["job_id"]
    run_orca(directory, 0)
    assert attempt_number(pool, job) is None
    path = directory / "attempt_00" / filename
    if filename == "status.json":
        save(path, {**read(path), "elapsed_s": 0.0})
    else:
        path.write_text(path.read_text().replace("\n0\n", "\n0.581\n", 1))
    edited = path.read_bytes()

    result = collect(pool)
    assert result["accepted"] == 0
    reason = next(rows(pool.out / "qm/quarantine.jsonl"))["reason"]
    assert f"{filename} changed after completion" in reason
    assert attempt_number(pool, job) == 1
    run_orca(directory, 1)
    assert collect(pool)["accepted"] == 1
    assert path.read_bytes() == edited


def test_failed_recovery_and_budget(pool: Run) -> None:
    with pytest.raises(ValueError, match="before collect"):
        collect(pool)
    assert label(pool)["planned"] == 12
    assert collect(pool)["accepted"] == 0
    first = jobs(pool)[0]
    directory = pool.out / "qm" / first["job_id"]
    assert "DEFGRID3" in (directory / "orca.inp").read_text()
    fixture_batch(pool)
    path = directory / "attempt_00/orca.engrad"
    path.write_text("# corrupted\n")
    result = collect(pool)
    assert result["failed_attempts"] == 1
    assert result["complete_families"] == 2
    with pytest.raises(ValueError, match="preflight"):
        label(pool, expand=True, budget=Budget(100))
    assert label(pool)["pending"] == 1
    fixture_output(pool, first, 1)
    cost = collect(pool)["cost"]
    assert cost["preflight_complete"]
    assert cost["pilot_spent_core_hours"] == pytest.approx(13 / 3600)
    assert "corrupted" in path.read_text()
    with pytest.raises(ValueError, match="budget"):
        label(pool, expand=True, budget=Budget(0.00001))
    assert label(pool, expand=True, budget=Budget(1))["pending"] == 8
    (directory / "attempt_01/orca.out").write_text("SCF NOT CONVERGED")
    assert collect(pool)["failed_attempts"] == 2
    assert attempt_number(pool, first) is None
    with pytest.raises(ValueError, match="preflight"):
        label(pool, expand=True, budget=Budget(1))


@pytest.mark.usefixtures("stub")
def test_local_and_slurm(pool: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="cannot be submitted"):
        label(pool, submit=True)
    pool.cfg.fixture = False
    with patch("protein_polar.workflow.subprocess.run") as dispatch:
        first = label(pool)["batches"]["size_0"]
        dispatch.assert_not_called()
        assert "SLURM_ARRAY_TASK_ID" in Path(first["slurm"]).read_text()
        dispatch.return_value = subprocess.CompletedProcess([], 0, "12345\n", "")
        assert label(pool, submit=True)["batches"]["size_0"]["slurm_id"] == "12345"
        with pytest.raises(ValueError, match="already submitted"):
            label(pool, submit=True)
        assert dispatch.call_count == 1
    directory = pool.out / "qm" / jobs(pool)[0]["job_id"]
    monkeypatch.setenv("ORCA_EXE", "/usr/bin/false")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    with pytest.raises(ValueError, match="ORCA exited"):
        run_orca(directory, 0)
    assert "nprocs 2" in (directory / "attempt_00/orca.inp").read_text()
    assert collect(pool)["failed_attempts"] == 1
    assert batch(pool, "nothing", [], False) == {"tasks": 0}
