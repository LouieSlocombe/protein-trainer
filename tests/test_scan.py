import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from ase.io import iread

from protein_polar.__main__ import main
from protein_polar.discover import Discovery
from protein_polar.fragment import cluster, fragment, samples
from protein_polar.geometry import rotate
from protein_polar.sample import sample
from protein_polar.scan import ScanOptions, candidates, scan, scan_plan
from protein_polar.storage import Row, Run, digest, read, rows, save, save_rows


def test_scan_cli(pool: Run, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--config", "config/demo.yaml", "--run-dir", str(pool.out)]
    folder = pool.out / "scans/geodesic"
    flags = ["--scan-kind", "custom", "--site", "ser2", "--images", "3"]
    assert main(["scan", *args, *flags, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["max_images"] == 3
    assert not folder.exists()
    assert main(["scan", *args, *flags]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["batch"] == {"tasks": 0}
    assert summary["generated"] == {"custom": 1}
    records = list(rows(folder / "images.jsonl"))
    assert len(records) == 3
    assert records[0]["coordinate"] == "rmsd_A"
    assert [r["variant"] for r in records] == ["A", "interior", "B"]
    with patch("protein_polar.scan.interpolate") as backend:
        assert main(["scan", *args, *flags]) == 0
        backend.assert_not_called()
    assert main(["collect-scan", *args, "--dry-run"]) == 0
    assert main(["collect-scan", *args]) == 0
    assert (folder / "energies.csv").exists()
    for bad in (
        ["--images", "2"],
        ["--scan-name", ".."],
        ["--submit"],
        ["--shell", "large"],
    ):
        assert main(["scan", *args, *bad]) == 1
    (folder / "images.jsonl").write_text("changed")
    assert main(["scan", *args, *flags]) == 1
    assert not (pool.out / "qm").exists()


def test_scan_smoke(smoke: Run) -> None:
    sample(smoke)
    fragment(smoke)
    opts = ScanOptions(images=5)
    result = scan(smoke, opts)
    assert result["generated"] == {"backbone": 1, "sidechain": 1, "water": 1}
    assert set(result["shortfall"]) == {"ion", "close", "hbond", "salt"}
    folder = Path(result["output"])
    records = list(rows(folder / "images.jsonl"))
    assert len(records) == 15
    assert {r["split"] for r in records} == {"train"}
    assert all(r["replica"] in [101, 202, 303] for r in records)
    for kind, change in [("backbone", 1.5), ("sidechain", 5), ("water", 8)]:
        path = [r for r in records if r["kind"] == kind]
        assert abs(path[0]["value"] - path[-1]["value"]) == pytest.approx(
            change, abs=1e-4
        )
        assert len({r["sample_id"] for r in path}) == 5
        assert [r["image_index"] for r in path] == list(range(5))
        assert np.all(np.diff([r["path_fraction"] for r in path]) > 0)
        a, b = samples(smoke, path[0])[:2]
        assert path[0]["pos"] == a["pos"]
        assert path[-1]["pos"] == b["pos"]
        frames = list(iread(folder / "paths" / (path[0]["scan_id"] + ".xyz")))
        assert len(frames) == 5
        assert frames[2].get_chemical_symbols() == a["species"]
    assert not (smoke.out / "qm").exists()
    assert not (smoke.out / "data").exists()


@pytest.mark.parametrize("kind", ["hbond", "salt", "close", "ion"])
def test_contact_scans(run: Run, kind: str) -> None:
    # A small mapped donor and acceptor for the discovery and scan code.
    symbols = ["N", "C", "C", "O", "C", "N", "H", "N", "C", "C", "O", "C", "O"]
    names = ["N", "CA", "C", "O", "CB", "NZ", "H", "N", "CA", "C", "O", "CB", "OD1"]
    charge = int(kind == "salt")
    groups: list[Row] = [
        {
            "kind": "peptide",
            "atoms": dict(zip(names[:7], range(7), strict=True)),
            "charge": charge,
        },
        {
            "kind": "peptide",
            "atoms": dict(zip(names[7:], range(7, 13), strict=True)),
            "charge": -charge,
        },
    ]
    d = 2.65 if kind == "close" else 3.05
    xyz = np.array(
        [
            [0, 0, 0],
            [1.45, 0, 0],
            [2, 1.35, 0],
            [1.4, 2.4, 0],
            [1.9, -0.8, 1.2],
            [3.3, -1, 1.4],
            [3.3, -2, 1.4],
            [6.7, -4.1, 2.6],
            [6, -5.3, 2],
            [6.7, -6.6, 1.8],
            [6.4, -7.5, 1.1],
            [4.6, -4.9, 1.6],
            [3.3, -1 - d, 1.4],
        ]
    )
    bonds = [
        [0, 1],
        [1, 2],
        [2, 3],
        [1, 4],
        [4, 5],
        [5, 6],
        [7, 8],
        [8, 9],
        [9, 10],
        [8, 11],
        [11, 12],
    ]
    if kind == "ion":
        groups.append({"kind": "ion", "atoms": {"NA": 13}, "charge": 1})
        symbols.append("Na")
        xyz = np.vstack([xyz, [0, 0, 3]])
    state: Row = {
        "groups": groups,
        "elements": symbols,
        "spin": 1,
        "virtual_sites": [],
        "bonds": bonds,
        "protected": [],
        "sites": [],
    }
    discovery = Discovery(run, state)
    site = next(
        s
        for s in discovery.contacts(0, xyz, np.eye(3) * 30)
        if s["name"].startswith(kind)
    )
    item = {
        "site": site["name"],
        "family_id": digest(site),
        "source_core": site["core"],
        "frame_id": "control",
        "replica": 101,
        "split": "train",
    }
    pair = []
    for variant, p in (("A", xyz), ("B", rotate(xyz, site))):
        geom = cluster(state, site, p, set(range(len(groups))))
        key = digest([geom[k] for k in ("species", "pos", "charge", "spin")])
        pair.append(
            {**geom, "shell": "large", "variant": variant, "geometry_hash": key}
        )
    save(run.out / "system/state.json", state)
    save_rows(run.out / "fragments/index.jsonl", [item])
    save(run.out / "fragments" / (item["family_id"] + ".json"), {"samples": pair})
    options = ScanOptions(kinds=[kind], images=3, shell="large")  # noqa: S604
    result = scan(run, options)
    assert result["generated"] == {kind: 1}
    profile = list(rows(Path(result["output"]) / "images.jsonl"))
    assert profile[0]["coordinate"] == "distance_A"
    assert profile[0]["value"] != profile[-1]["value"]
    if kind == "ion":
        assert profile[-1]["value"] == pytest.approx(profile[0]["value"] - 0.06)


def test_scan_split_and_absent_sites(pool: Run) -> None:
    opts = ScanOptions(kinds=["salt"])
    assert scan_plan(pool, opts)["max_images"] == 0
    with pytest.raises(ValueError, match="No eligible"):
        scan(pool, opts)
    assert read(pool.out / "scans/geodesic/coverage.json")["shortfall"] == {"salt": 1}
    index = pool.out / "fragments/index.jsonl"
    first = next(rows(index))
    save_rows(index, [{**first, "replica": 505}])
    with pytest.raises(ValueError, match="split"):
        candidates(pool, opts)
