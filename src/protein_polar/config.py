"""Portable, versioned experiment settings and invariants."""

from math import isclose
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

type Split = Literal["train", "validation", "blind_test"]
type Category = Literal["backbone", "packing", "contact", "hydration", "target"]
NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"
type Name = Annotated[str, Field(pattern=NAME_PATTERN)]


class Schema(BaseModel):
    """Reject unrecognised settings, nonfinite numbers and ambiguous coercions."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Conditions(Schema):
    """Physical conditions of the prepared ensemble."""

    temperature: PositiveFloat = Field(alias="temperature_K")
    pressure_bar: PositiveFloat
    ph: float = Field(alias="preparation_pH", ge=0, le=14)
    salt: NonNegativeFloat = Field(alias="added_salt_M")


class Sampling(Schema):
    """Replicas are assigned before any frames are read."""

    trajectory: str = Field(
        default="inputs/replica_{replica}.dcd", pattern=r"\{replica\}"
    )
    first_time_ps: NonNegativeFloat
    output_stride_ps: PositiveFloat
    production_ns_per_replica: PositiveFloat = 5.0
    timestep_fs: PositiveFloat = 2.0
    equilibration_steps_per_stage: PositiveInt = 25000
    minimize_iterations: PositiveInt = 1000
    checkpoint_frames: PositiveInt = 10
    platform: Literal["CPU", "CUDA", "OpenCL", "Reference"] = "CPU"
    cpu_threads: PositiveInt = 1
    seeds: list[PositiveInt] = Field(min_length=3)
    split_by_replica: dict[Split, list[PositiveInt]]

    @model_validator(mode="after")
    def partition(self) -> Self:
        """Require exactly one assignment per replica and nonempty splits."""
        values = [r for group in self.split_by_replica.values() for r in group]
        if (
            set(self.split_by_replica) != {"train", "validation", "blind_test"}
            or not all(self.split_by_replica.values())
            or len(set(self.seeds)) != len(self.seeds)
            or sorted(values) != sorted(self.seeds)
        ):
            raise ValueError("Replica splits must partition all seeds exactly once")
        return self

    def schedule(self) -> tuple[int, int]:
        """Require evenly spaced saved frames on exact integration steps."""
        stride = self.output_stride_ps * 1000 / self.timestep_fs
        count = self.production_ns_per_replica * 1000 / self.output_stride_ps
        if self.first_time_ps != self.output_stride_ps or any(
            round(x) < 1 or not isclose(x, round(x), rel_tol=1e-12)
            for x in (stride, count)
        ):
            raise ValueError(
                "Set first_time_ps equal to the stride, integral steps and whole frames"
            )
        return round(stride), round(count)

    def split(self, replica: int) -> Split:
        """Look up an input replica, rejecting unassigned frames."""
        for name, members in self.split_by_replica.items():
            if replica in members:
                return name
        raise ValueError(f"Unknown replica {replica}")


class Site(Schema):
    """A user-selected core and a rotation defining the paired displacement."""

    name: Name
    category: Category
    generator: Literal["segment", "contact"]
    core: list[NonNegativeInt] = Field(min_length=1)
    axis: list[NonNegativeInt] = Field(min_length=2, max_length=2)
    moving: list[NonNegativeInt] = Field(min_length=1)
    angle_deg: float = Field(gt=-30, lt=30)


class Fragments(Schema):
    """Select complete four-member families within each replica."""

    radii: list[PositiveFloat] = Field(alias="heavy_atom_cutoffs_A", min_length=2)
    soft_atom_limit: PositiveInt
    boundary: Literal["ACE_NME"]
    pilot_families_per_replica: PositiveInt
    structures_per_family: Literal[4]
    quotas: dict[Category, PositiveInt]
    sites: list[Site] = Field(default_factory=list)
    residues: list[str] = Field(default_factory=list)
    centers_per_frame: PositiveInt = 3
    shortfall: Literal["error", "redistribute"] = "error"
    duplicate_rmsd: NonNegativeFloat = Field(default=0.01, alias="duplicate_rmsd_A")

    @model_validator(mode="after")
    def check_shells(self) -> Self:
        """Reject inconsistent shell sizes and class budgets."""
        if sorted(set(self.radii)) != self.radii:
            raise ValueError("Shell radii must increase strictly")
        if sum(self.quotas.values()) != self.pilot_families_per_replica:
            raise ValueError("Class quotas must sum to pilot_families_per_replica")
        return self


class Reference(Schema):
    """One fixed reference convention per experiment."""

    engine: Literal["ORCA"]
    orca_major: Literal[6, 7] = 6
    method: Literal["wB97M-V"]
    basis: Literal["def2-TZVPD"]
    task: Literal["EnGrad"]
    max_accepted_pilot_labels: PositiveInt
    max_retries: int = Field(default=1, ge=0, le=3)


class Fit(Schema):
    """Foundation comparison and reproducible training options."""

    foundation: Name
    compare_foundation: Name
    member_seeds: list[PositiveInt] = Field(min_length=2)
    batch_size: PositiveInt
    max_epochs: PositiveInt
    single_head_lr: PositiveFloat
    replay_lr: PositiveFloat
    replay_fraction_if_mixed: float = Field(gt=0, lt=1)


class Exploration(Schema):
    """Independent rescoring and whole-family acquisition."""

    labels_per_round: PositiveInt = Field(multiple_of=4)
    selection_fraction: dict[
        Literal["disagreement", "diversity", "random"], NonNegativeFloat
    ]
    max_rounds_before_review: PositiveInt
    initial_timestep_fs: PositiveFloat
    pilot_steps_per_replica: PositiveInt
    rescore_stride_steps: PositiveInt
    drift_steps: PositiveInt = 2000

    @model_validator(mode="after")
    def fractions(self) -> Self:
        """Ensure all acquisition channels have a defined weight."""
        if set(self.selection_fraction) != {
            "disagreement",
            "diversity",
            "random",
        } or not isclose(sum(self.selection_fraction.values()), 1):
            raise ValueError("Three selection fractions must sum to one")
        return self


class Criteria(Schema):
    """Development thresholds, independent of any deploy decision."""

    gap_mae_kcal_mol: PositiveFloat = 0.5
    shift_mae_kcal_mol: PositiveFloat = 0.5
    core_force_mae: PositiveFloat = Field(default=0.05, alias="core_force_mae_eV_A")


class Source(Schema):
    """Raw inputs are identified separately from the generated system."""

    file: str | None = None
    pdb_id: str | None = Field(
        default=None, pattern=r"^(?:[0-9][a-zA-Z0-9]{3}|pdb_[a-zA-Z0-9]{8})$"
    )
    assembly: Name = "auto"
    model: PositiveInt | None = None
    chains: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def exclusive(self) -> Self:
        """Require a unique origin."""
        if bool(self.file) == bool(self.pdb_id):
            raise ValueError("Choose one local structure or PDB ID")
        return self


class Preparation(Schema):
    """Overrides use chain:residue identifiers including insertion codes."""

    retain_waters: bool = True
    remove_residues: list[str] = Field(default_factory=list)
    variants: dict[str, str] = Field(default_factory=dict)
    altlocs: dict[str, str] = Field(default_factory=dict)
    protein_xml: str = "amber19/protein.ff19SB.xml"


class Solvent(Schema):
    """Amber solvent settings and explicit minimum-image cutoff."""

    padding_nm: PositiveFloat = 1.2
    cutoff_nm: PositiveFloat = 1.0
    water_xml: Literal["amber19/opc.xml", "amber19/tip3p.xml"] = "amber19/opc.xml"
    positive_ion: Literal["Na+", "K+", "Li+", "Rb+", "Cs+"] = "Na+"
    negative_ion: Literal["Cl-", "Br-", "F-", "I-"] = "Cl-"
    neutralize: bool = True


class Experiment(Schema):
    """Configuration shared by local stages and cluster jobs."""

    schema_version: Literal[1]
    project: Name
    input: str = "inputs/topology.pdb"
    state_file: str = "inputs/state.yaml"
    source: Source | None = None
    state_id: Name
    target: Literal["native_state_dynamics"]
    primary_observable: Literal["fragment_energies_and_core_forces"]
    conditions: Conditions
    preparation: Preparation = Field(default_factory=Preparation)
    solvent: Solvent = Field(default_factory=Solvent)
    sampling: Sampling
    fragments: Fragments
    reference: Reference
    fit: Fit
    exploration: Exploration
    criteria: Criteria = Field(default_factory=Criteria)
    fixture: bool = False

    @property
    def labels_by_split(self) -> dict[Split, int]:
        """Count pilot jobs from the configured replica partition."""
        per_replica = (
            self.fragments.pilot_families_per_replica
            * self.fragments.structures_per_family
        )
        return {
            split: len(seeds) * per_replica
            for split, seeds in self.sampling.split_by_replica.items()
        }

    @property
    def labels(self) -> int:
        """Return the full pilot size, including reserved blind jobs."""
        return sum(self.labels_by_split.values())

    @model_validator(mode="after")
    def budgets(self) -> Self:
        """Enforce cost and committee invariants."""
        if self.labels > self.reference.max_accepted_pilot_labels:
            raise ValueError("Pilot exceeds the reference label budget")
        if len(self.fit.member_seeds) != len(set(self.fit.member_seeds)):
            raise ValueError("Committee seeds must be distinct")
        return self

    @classmethod
    def read(cls, path: Path) -> Self:
        """Read a complete experiment from YAML."""
        return cls.model_validate(yaml.safe_load(path.read_text()))


def decided(path: Path) -> Any:
    """Read a template and name every entry that its user has not filled in."""

    def unset(value: Any, name: str) -> list[str]:
        if value is None:
            return [name or "every entry"]
        if not isinstance(value, dict):
            return []
        prefix = name + "." if name else ""
        return [entry for k, v in value.items() for entry in unset(v, f"{prefix}{k}")]

    data = yaml.safe_load(path.read_text())
    if missing := sorted(unset(data, "")):
        raise ValueError(f"Decide on {', '.join(missing)} in {path}")
    return data
