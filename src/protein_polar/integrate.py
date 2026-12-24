"""Integrate physical atoms on one potential and watch for unphysical motion."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Self

import numpy as np
from ase import Atoms, units
from ase.data import atomic_masses, atomic_numbers
from ase.geometry import find_mic
from ase.neighborlist import neighbor_list

from .geometry import Array
from .storage import Row

type Potential = Callable[[Array], tuple[float, Array]]

# Bond lengths relative to the start and the closest approach of unbonded atoms.
# Ordinary vibrations stay well inside both limits.
BOND_RANGE = (0.6, 1.5)
CONTACT_A = 1.0


class UnstableError(ValueError):
    """Unphysical motion, with the atoms that revealed it."""

    def __init__(self, reason: str, atoms: list[int]) -> None:
        """Keep the atoms so that later sampling can focus on them."""
        super().__init__(reason)
        self.atoms = atoms


@dataclass(frozen=True)
class Walker:
    """The complete integration state apart from the random stream."""

    pos: Array
    vel: Array
    forces: Array
    energy: float
    masses: Array

    @classmethod
    def start(
        cls,
        species: list[str],
        pos: Array,
        potential: Potential,
        temperature: float,
        rng: np.random.Generator,
    ) -> Self:
        """Draw thermal velocities without net momentum."""
        masses = atomic_masses[[atomic_numbers[e] for e in species]][:, None]
        vel = rng.standard_normal(pos.shape) * np.sqrt(units.kB * temperature / masses)
        vel -= (masses * vel).sum(axis=0) / masses.sum()
        energy, forces = potential(pos)
        return cls(pos, vel, forces, energy, masses)

    @property
    def kinetic(self) -> float:
        """Kinetic energy in eV."""
        return float(0.5 * np.sum(self.masses * self.vel**2))

    @property
    def temperature(self) -> float:
        """Instantaneous temperature in K."""
        return self.kinetic / (1.5 * len(self.pos) * units.kB)

    def step(
        self,
        potential: Potential,
        dt: float,
        *,
        thermostat: tuple[float, float, np.random.Generator] | None = None,
    ) -> Self:
        """Take one step in ASE units.

        The thermostat is a friction, a thermal energy and a random stream. This is
        BAOAB Langevin dynamics, and velocity Verlet without a thermostat.
        """
        vel = self.vel + 0.5 * dt * self.forces / self.masses
        pos = self.pos + 0.5 * dt * vel
        if thermostat:
            friction, energy, rng = thermostat
            keep = np.exp(-friction * dt)
            noise = np.sqrt((1 - keep**2) * energy / self.masses)
            vel = keep * vel + noise * rng.standard_normal(vel.shape)
        pos = pos + 0.5 * dt * vel
        potential_energy, forces = potential(pos)
        return replace(
            self,
            pos=pos,
            vel=vel + 0.5 * dt * forces / self.masses,
            forces=forces,
            energy=potential_energy,
        )


def checked(energy: float, forces: Array, shape: tuple[int, ...]) -> None:
    """Stop at the first nonfinite prediction."""
    if forces.shape != shape:
        raise ValueError("The model returned forces for another number of atoms")
    bad = np.flatnonzero(~np.isfinite(forces).all(axis=1))
    if len(bad) or not np.isfinite(energy):
        raise UnstableError("Nonfinite energy or force", bad[:10].tolist())


class Chemistry:
    """Compare covalent bonds and close contacts with the starting structure."""

    def __init__(self, atoms: Atoms, bonds: list[tuple[int, int]]) -> None:
        """Fix the periodic image of every bond, since atoms are never rewrapped."""
        self.atoms = atoms
        self.pairs = np.asarray(bonds, dtype=int).reshape(-1, 2)
        first, second = self.pairs.T
        direct = atoms.positions[second] - atoms.positions[first]
        nearest, self.lengths = find_mic(direct, atoms.cell)
        self.offsets = nearest - direct
        count = len(atoms)
        self.bonded = np.concatenate([first * count + second, second * count + first])

    def check(self, walker: Walker, target: float) -> Row:
        """Measure one structure, and stop on broken bonds, contacts or heat."""
        first, second = self.pairs.T
        vectors = walker.pos[second] - walker.pos[first] + self.offsets
        stretch = np.linalg.norm(vectors, axis=1) / self.lengths
        broken = np.flatnonzero((stretch < BOND_RANGE[0]) | (stretch > BOND_RANGE[1]))
        if len(broken):
            k = broken[0]
            raise UnstableError(
                f"Bond changed to {stretch[k]:.2f} of its initial length",
                self.pairs[k].tolist(),
            )
        self.atoms.positions[:] = walker.pos
        i, j, distance = neighbor_list("ijd", self.atoms, CONTACT_A)
        close = np.flatnonzero(~np.isin(i * len(self.atoms) + j, self.bonded))
        if len(close):
            k = close[np.argmin(distance[close])]
            raise UnstableError(
                f"Unbonded atoms approached to {distance[k]:.2f} A",
                [int(i[k]), int(j[k])],
            )
        temperature = walker.temperature
        if temperature > 3 * target:
            hot = int(np.argmax(np.sum(walker.masses * walker.vel**2, axis=1)))
            raise UnstableError(f"Temperature reached {temperature:.0f} K", [hot])
        return {
            "temperature_K": temperature,
            "potential_eV": walker.energy,
            "largest_bond_stretch": float(stretch.max(initial=1.0)),
        }


def conservation(
    walker: Walker, potential: Potential, dt: float, steps: int, samples: int
) -> Row:
    """Measure drift and fluctuation of the total energy without a thermostat."""
    interval = max(1, steps // samples)
    energies = [walker.energy + walker.kinetic]
    for index in range(1, steps + 1):
        walker = walker.step(potential, dt)
        if index % interval == 0:
            energies.append(walker.energy + walker.kinetic)
    per_atom = 1000 * (np.array(energies) - energies[0]) / len(walker.pos)
    times = np.arange(len(energies)) * interval * dt / (1000 * units.fs)
    slope, origin = np.polyfit(times, per_atom, 1)
    residual = per_atom - slope * times - origin
    return {
        "timestep_fs": dt / units.fs,
        "steps": steps,
        "drift_meV_atom_ps": float(slope),
        "fluctuation_meV_atom": float(np.sqrt(np.mean(residual**2))),
    }
