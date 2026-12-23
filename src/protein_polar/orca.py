"""Render and verify an isolated ORCA single-point gradient calculation."""

import re
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers
from numpy.typing import ArrayLike

from .geometry import Array
from .prepare import electrons
from .storage import Row, checksum, read

HARTREE_EV = 27.211386245981
BOHR_A = 0.529177210544
PROTOCOL = """! wB97M-V def2-TZVPD def2/J RIJCOSX DEFGRID3 NoUseSym EnGrad
%scf
  Convergence Tight
  MaxIter 300
  Thresh 1e-12
  TCut 1e-13
end
"""


def render(job: Row) -> str:
    """Render the singlet calculation without scheduler-specific parameters."""
    return PROTOCOL + f"* xyzfile {job['charge']} {job['spin']} geometry.xyz\n"


def xyz(job: Row) -> str:
    """Render all ordered atoms including caps in angstroms."""
    lines = [str(len(job["species"])), job["sample_id"]]
    for symbol, point in zip(job["species"], job["pos"], strict=True):
        lines.append(symbol + " " + " ".join(f"{x:.8f}" for x in point))
    return "\n".join(lines) + "\n"


def convert_orca(
    energy_hartree: float, gradient_hartree_bohr: ArrayLike, n_atoms: int
) -> tuple[float, Array]:
    """Convert a total energy and negate the Cartesian gradient exactly once."""
    gradient = np.asarray(gradient_hartree_bohr, dtype=np.float64)
    if n_atoms < 1 or gradient.shape != (n_atoms, 3):
        raise ValueError("Expected one Cartesian gradient per atom")
    if not np.isfinite(energy_hartree) or not np.isfinite(gradient).all():
        raise ValueError("Non-finite electronic label")
    return float(energy_hartree) * HARTREE_EV, -gradient * HARTREE_EV / BOHR_A


def parse_engrad(text: str, job: Row) -> tuple[float, Array]:
    """Validate the atom-number and bohr coordinate block before conversion."""
    fields = [
        s
        for line in text.splitlines()
        if not line.lstrip().startswith("#")
        for s in line.split()
    ]
    n = len(job["species"])
    if len(fields) != 2 + n * 7 or int(fields[0]) != n:
        raise ValueError("Invalid engrad atom count or truncated data")
    values = np.array([float(x.replace("D", "E")) for x in fields[1:]])
    geometry = values[1 + n * 3 :].reshape(n, 4)
    if not np.array_equal(geometry[:, 0], [atomic_numbers[e] for e in job["species"]]):
        raise ValueError("Element order mismatch")
    if not np.allclose(geometry[:, 1:] * BOHR_A, job["pos"], atol=2e-6, rtol=0):
        raise ValueError("Coordinate mismatch")
    return convert_orca(values[0], values[1 : 1 + n * 3].reshape(n, 3), n)


def verify_log(text: str, job: Row, energy: float) -> str:
    """Require one matched calculation with explicit convergence and state."""
    if "NOT CONVERGED" in text or "SCF NOT FULLY CONVERGED" in text:
        raise ValueError("SCF failed to converge")
    major = job.get("orca_major", 6)
    versions: list[str] = re.findall(r"Program Version\s+(\d+(?:\.\d+)+)\b", text)
    if len(versions) != 1 or versions[0].split(".")[0] != str(major):
        raise ValueError(f"Expected a single ORCA {major} version in the output")
    if (
        text.count("ORCA TERMINATED NORMALLY") != 1
        or "SCF CONVERGED" not in text
        or PROTOCOL.splitlines()[0] not in text
    ):
        raise ValueError("Unverified ORCA protocol, termination or SCF convergence")
    for key, expected in (
        ("Total Charge", job["charge"]),
        ("Multiplicity", job["spin"]),
        ("Number of Electrons", electrons(job["species"], job["charge"], job["spin"])),
    ):
        matches = re.findall(rf"{key}\s+(?:[A-Za-z]+\s*)?[.:\s]+(-?\d+)\b", text)
        if not matches or any(int(x) != expected for x in matches):
            raise ValueError(f"Incorrect or missing {key}")
    totals = re.findall(r"FINAL SINGLE POINT ENERGY\s+(\S+)", text)
    if (
        len(totals) != 1
        or abs(float(totals[0]) * HARTREE_EV - energy) > 1e-5
        or not np.isfinite(float(totals[0]))
    ):
        raise ValueError("Output and engrad energies disagree")
    return versions[0]


def parse(job: Row, directory: Path) -> Row:
    """Bind results, timing and archived inputs to the original job."""
    status = read(directory / "status.json")
    if status.get("synthetic", False) != job["fixture"]:
        raise ValueError("Fixture status mismatch")
    if status["job_id"] != job["job_id"]:
        raise ValueError("Mismatched job")
    if status["exit_code"]:
        raise ValueError(
            status.get("reason", f"Failed ORCA process ({status['exit_code']})")
        )
    actual = (directory / "orca.inp").read_text()
    clean = re.sub(r"\A%maxcore [1-9]\d*\n(?:%pal nprocs [1-9]\d* end\n)?", "", actual)
    if (directory / "geometry.xyz").read_text() != xyz(job) or clean != render(job):
        raise ValueError("Archived input mismatch")
    out = directory / "orca.out"
    grad = directory / "orca.engrad"
    energy, forces = parse_engrad(grad.read_text(), job)
    version = verify_log(out.read_text(), job, energy)
    return {
        "REF_energy": energy,
        "REF_forces": forces.tolist(),
        "orca_version": version,
        "output_hash": checksum(out),
        "gradient_hash": checksum(grad),
        "max_force_eV_A": float(np.max(np.abs(forces))),
        "net_force_eV_A": float(np.linalg.norm(forces.sum(axis=0))),
        "net_torque_eV": float(
            np.linalg.norm(np.cross(job["pos"], forces).sum(axis=0))
        ),
    }
