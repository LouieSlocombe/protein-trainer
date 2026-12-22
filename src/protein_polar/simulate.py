"""Run an independent, restartable replica of a parameterized OpenMM system."""

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from openmm import (
    CustomExternalForce,
    LangevinMiddleIntegrator,
    MonteCarloBarostat,
    Platform,
    XmlSerializer,
    app,
    unit,
)

from .config import Experiment
from .storage import Row, Run, checksum, digest, encode, exclusive, read, save


def build(run: Run, seed: int, state: Row) -> Any:
    """Restrain protein heavy atoms and seed thermostat and volume moves."""
    cfg = run.cfg.sampling
    conditions = run.cfg.conditions
    folder = run.out / "system"
    system = XmlSerializer.deserialize((folder / "system.xml").read_text())
    topology = app.PDBxFile(str(run.inputs["topology"])).topology
    pos = read(folder / "coordinates.json")["positions_nm"]
    force = CustomExternalForce("0.5*kpos*periodicdistance(x,y,z,x0,y0,z0)^2")
    force.addGlobalParameter("kpos", 1000.0)
    for name in ("x0", "y0", "z0"):
        force.addPerParticleParameter(name)
    for group in state["groups"]:
        if group["kind"] == "peptide":
            for i in group["atoms"].values():
                if state["elements"][i] != "H":
                    force.addParticle(i, pos[i])
    system.addForce(force)
    barostat = MonteCarloBarostat(
        conditions.pressure_bar * unit.bar, conditions.temperature * unit.kelvin, 25
    )
    barostat.setRandomNumberSeed(seed)
    system.addForce(barostat)
    integrator = LangevinMiddleIntegrator(
        conditions.temperature * unit.kelvin,
        1 / unit.picosecond,
        cfg.timestep_fs * unit.femtosecond,
    )
    integrator.setRandomNumberSeed(seed)
    properties = {"Threads": str(cfg.cpu_threads)} if cfg.platform == "CPU" else {}
    simulation = app.Simulation(
        topology,
        system,
        integrator,
        Platform.getPlatformByName(cfg.platform),
        properties,
    )
    simulation.context.setPositions(pos)
    simulation.context.computeVirtualSites()
    return simulation


def diagnostics(sim: Any, phase: str, target: float) -> Row:
    """Check for gross instability. These bounds cannot establish equilibration."""
    state = sim.context.getState(getEnergy=True)
    masses = [
        sim.system.getParticleMass(i).value_in_unit(unit.dalton)
        for i in range(sim.system.getNumParticles())
    ]
    dof = 3 * sum(m > 0 for m in masses) - sim.system.getNumConstraints() - 3
    volume = state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3)
    density = sum(masses) * 0.0016605390666 / volume
    temp = (
        2 * state.getKineticEnergy() / (dof * unit.MOLAR_GAS_CONSTANT_R)
    ).value_in_unit(unit.kelvin)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    if (
        not math.isfinite(energy)
        or not 0.3 < density < 2.0
        or not 0.1 * target < temp < 4 * target
    ):
        raise ValueError(
            f"Unstable {phase} at {temp} K, {density} g/mL, {energy} kJ/mol"
        )
    return {
        "phase": phase,
        "density_g_ml": density,
        "temperature_K": temp,
        "potential_kJ_mol": energy,
        "target_K": target,
    }


def equilibrate(sim: Any, run: Run, seed: int) -> list[Row]:
    """Minimize, heat, release restraints and reset production time to zero."""
    cfg = run.cfg.sampling
    temp = run.cfg.conditions.temperature
    sim.minimizeEnergy(maxIterations=cfg.minimize_iterations)
    sim.context.setVelocitiesToTemperature(temp * 0.25, seed)
    log = []
    for phase, scale, k in [
        ("heat", 0.5, 1000),
        ("warm", 1.0, 1000),
        ("release", 1.0, 250),
        ("equilibrate", 1.0, 0),
    ]:
        sim.context.setParameter("kpos", k)
        sim.context.setParameter(MonteCarloBarostat.Temperature(), temp * scale)
        sim.integrator.setTemperature(temp * scale)
        sim.step(cfg.equilibration_steps_per_stage)
        log.append(diagnostics(sim, phase, temp * scale))
    sim.currentStep = 0
    sim.context.setTime(0)
    return log


def update_hash(stream: BinaryIO, start: int, hasher: Any) -> None:
    """Hash only immutable frame bytes appended since the last checkpoint."""
    stream.seek(start)
    while block := stream.read(1 << 20):
        hasher.update(block)


def checkpoint(path: Path, sim: Any, stream: BinaryIO, info: Row) -> None:
    """Atomically pair the OpenMM checkpoint with its precise DCD commit point."""
    stream.flush()
    os.fsync(stream.fileno())
    stream.seek(0)
    header = stream.read(info["header_size"])
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as output:
        np.savez(
            output,
            metadata=encode(info),
            header=np.frombuffer(header, dtype=np.uint8),
            checkpoint=np.frombuffer(sim.context.createCheckpoint(), dtype=np.uint8),
        )
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def restore(path: Path, sim: Any, stream: BinaryIO, key: str, hasher: Any) -> Row:
    """Discard an interrupted append and restore the last confirmed frame."""
    with np.load(path, allow_pickle=False) as archive:
        info: Row = json.loads(archive["metadata"].item())
        if info["key"] != key or stream.seek(0, 2) < info["size"]:
            raise ValueError("Incompatible replica checkpoint or truncated DCD")
        sim.context.loadCheckpoint(archive["checkpoint"].tobytes())
        if sim.currentStep != info["frames"] * info["stride_steps"]:
            raise ValueError("Checkpoint step does not match trajectory time")
        stream.truncate(info["size"])
        stream.seek(0)
        stream.write(archive["header"].tobytes())
        update_hash(stream, info["header_size"], hasher)
        if hasher.hexdigest() != info["frames_hash"]:
            raise ValueError("Changed trajectory before checkpoint")
    return info


def produce(run: Run, seed: int, sim: Any, info: Row) -> Row:
    """Stream frames with the instantaneous periodic box from the simulation."""
    cfg = run.cfg.sampling
    stride, count = cfg.schedule()
    path = run.inputs[str(seed)]
    point = path.with_name("restart.npz")
    resume = point.exists()
    hasher = hashlib.sha256()
    with path.open("r+b" if resume else "w+b") as stream:
        if resume:
            info = restore(point, sim, stream, info["key"], hasher)
        else:
            info["equilibration"] = equilibrate(sim, run, seed)
        writer = app.DCDFile(
            stream,
            sim.topology,
            cfg.timestep_fs * unit.femtosecond,
            firstStep=stride,
            interval=stride,
            append=resume,
        )
        if not resume:
            info.update(header_size=stream.tell(), size=stream.tell(), frames=0)
        for index in range(info["frames"] + 1, count + 1):
            sim.step(stride)
            state = sim.context.getState(getPositions=True)
            writer.writeModel(
                state.getPositions(), periodicBoxVectors=state.getPeriodicBoxVectors()
            )
            if index % cfg.checkpoint_frames == 0 or index == count:
                update_hash(stream, info["size"], hasher)
                info.update(
                    frames=index,
                    size=stream.tell(),
                    frames_hash=hasher.hexdigest(),
                    time_ps=state.getTime().value_in_unit(unit.picosecond),
                )
                checkpoint(point, sim, stream, info)
    info["final"] = diagnostics(sim, "production", run.cfg.conditions.temperature)
    return info


def simulate(run: Run, seed: int) -> Row:
    """Resume one compatible replica or return its verified receipt."""
    cfg = run.cfg.sampling
    split = cfg.split(seed)
    stride, _ = cfg.schedule()
    if not run.cfg.source or not run.complete("solvation"):
        raise ValueError("Prepare the periodic system before sampling")
    path = run.inputs[str(seed)]
    receipt = path.with_name("simulation.json")
    with exclusive(path.with_name("simulation.lock")):
        stage = f"simulation_{seed}"
        if run.complete(stage):
            return read(receipt)
        state = read(run.out / "system/state.json")
        key = digest(
            [
                seed,
                checksum(run.out / "run.json"),
                checksum(run.out / "checks/solvation.json"),
            ]
        )
        info = {
            "key": key,
            "seed": seed,
            "split": split,
            "map_hash": state["map_hash"],
            "topology_sha256": state["topology_sha256"],
            "stride_steps": stride,
            "timestep_fs": cfg.timestep_fs,
            "first_time_ps": cfg.first_time_ps,
            "output_stride_ps": cfg.output_stride_ps,
            "platform": cfg.platform,
        }
        result = produce(run, seed, build(run, seed, state), info)
        save(receipt, result)
        run.seal(stage, [receipt, path, path.with_name("restart.npz")])
        return result


if __name__ == "__main__":
    out = Path(sys.argv[1])
    manifest = read(out / "run.json")
    worker = Run(
        Experiment.model_validate(manifest["configuration"]),
        out,
        out,
        manifest["identity"]["seed"],
    )
    simulate(worker, int(sys.argv[2]))
