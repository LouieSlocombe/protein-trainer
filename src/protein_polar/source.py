"""Resolve a coordinate file or cached RCSB deposition before any simulation."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import gemmi

from .config import Source
from .storage import Row, Run, checksum, read, save, write


def location(root: Path, source: Source) -> str:
    """Only validated accessions are used to form network requests."""
    if source.pdb_id:
        return f"https://files.rcsb.org/download/{source.pdb_id.lower()}.cif"
    return str((root / str(source.file)).resolve())


def obtain(root: Path, source: Source) -> bytes:
    """Read an original file without normalizing line endings or encoding."""
    uri = location(root, source)
    if not source.pdb_id:
        return Path(uri).read_bytes()
    try:
        with urlopen(uri, timeout=30) as response:  # noqa: S310
            return bytes(response.read())
    except HTTPError as error:
        raise ValueError(
            f"RCSB {source.pdb_id} returned HTTP {error.code}. "
            "Check for a missing or obsolete entry"
        ) from error
    except (URLError, TimeoutError) as error:
        raise ValueError(
            f"Could not retrieve {source.pdb_id} from RCSB: {error}"
        ) from error


def choose(data: bytes, source: Source) -> tuple[gemmi.Structure, Row]:
    """Keep one model and resolve the biological assembly before filtering chains."""
    try:
        structure = gemmi.read_structure_string(data)
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"Malformed PDB or mmCIF input: {error}") from error
    models = [model.num for model in structure]
    if not models or not structure[0].count_atom_sites():
        raise ValueError("No coordinates in PDB or mmCIF input")
    if (source.model is None and len(models) > 1) or (
        source.model and source.model not in models
    ):
        raise ValueError(f"Choose --structure-model from {models}")
    model_id = source.model or models[0]
    for i in reversed(range(len(models))):
        if models[i] != model_id:
            del structure[i]
    assemblies = [a.name for a in structure.assemblies]
    assembly = source.assembly
    if assembly == "auto" and len(assemblies) <= 1:
        assembly = assemblies[0] if assemblies else "deposited"
    if assembly != "deposited":
        if assembly not in assemblies:
            raise ValueError(f"Choose --assembly deposited or one of {assemblies}")
        structure.transform_to_assembly(assembly, gemmi.HowToNameCopiedChain.AddNumber)
    model = structure[0]
    chains = [c.name for c in model]
    if not set(source.chains) <= set(chains):
        raise ValueError(f"Choose --chain from {chains}")
    if source.chains:
        for i in reversed(range(len(model))):
            if model[i].name not in source.chains:
                del model[i]
    if not model.count_atom_sites():
        raise ValueError("No coordinates for the selected assembly")
    structure.name = "selected"
    structure.setup_entities()
    return structure, {
        "assembly": assembly,
        "model": model_id,
        "chains": [c.name for c in model],
        "available_assemblies": assemblies,
        "available_models": models,
        "atoms": model.count_atom_sites(),
    }


def ingest(run: Run) -> Row:
    """Cache original bytes and a normalized mmCIF with its selection metadata."""
    source = run.cfg.source
    if source is None:
        raise ValueError("Provide --pdb or --pdb-id")
    folder = run.out / "source"
    report = folder / "origin.json"
    if run.complete("source"):
        meta = read(report)
        current = checksum(run.root / source.file) if source.file else meta["sha256"]
        run.initialize(current)
        return meta
    data = obtain(run.root, source)
    structure, selection = choose(data, source)
    sha = hashlib.sha256(data).hexdigest()
    run.initialize(sha)
    folder.mkdir(parents=True, exist_ok=True)
    extension = "pdb" if structure.input_format == gemmi.CoorFormat.Pdb else "cif"
    original = folder / f"original.{extension}"
    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        temp.write(data)
    Path(temp.name).replace(original)
    selected = folder / "selected.cif"
    write(selected, [structure.make_mmcif_document().as_string()])
    meta = {
        **selection,
        "uri": location(run.root, source),
        "sha256": sha,
        "original": original.name,
        "pdb_id": source.pdb_id,
        "retrieved": datetime.now(UTC).isoformat(),
    }
    save(report, meta)
    run.seal("source", [original, report, selected])
    return meta
