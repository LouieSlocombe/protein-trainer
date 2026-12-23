from pathlib import Path

import pytest

from protein_polar.storage import (
    Run,
    atomic_output,
    checksum,
    digest,
    read,
    rows,
    save,
    save_rows,
)


@pytest.mark.parametrize("count", [0, 3])
def test_streamed_receipt(tmp_path: Path, count: int) -> None:
    path = tmp_path / "nested/manifest.jsonl"
    records = [{"index": i, "units": "Å"} for i in range(count)]
    receipt = save_rows(path, iter(records))
    assert receipt == {"count": count, "sha256": checksum(path)}
    assert list(rows(path)) == records


def test_atomic_rows(tmp_path: Path) -> None:
    path = tmp_path / "test.jsonl"
    save_rows(path, [{"a": 1}])
    with pytest.raises(ValueError, match="JSON"):
        save_rows(path, [{"a": 2}, {"b": float("inf")}])
    assert list(tmp_path.iterdir()) == [path]
    assert list(rows(path)) == [{"a": 1}]


def test_failed_publish_removes_temporary_file(tmp_path: Path) -> None:
    destination = tmp_path / "directory"
    destination.mkdir()
    with pytest.raises(IsADirectoryError), atomic_output(destination) as stream:
        stream.write(b"content")
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("invalid", ["[]", "null", "{bad}"])
def test_malformed_artifacts_include_location(tmp_path: Path, invalid: str) -> None:
    path = tmp_path / "records.json"
    path.write_text(invalid)
    with pytest.raises(ValueError, match=r"records\.json:1"):
        read(path)
    path.write_text('{}\n{"ok":true}\n' + invalid)
    with pytest.raises(ValueError, match=r"records\.json:3"):
        list(rows(path))


def test_worker_and_controller_verify_original_manifest(run: Run) -> None:
    run.initialize()
    path = run.out / "run.json"
    manifest = read(path)
    # A legacy run omitted the default ORCA major version.
    del manifest["configuration"]["reference"]["orca_major"]
    manifest["identity"]["config_hash"] = digest(manifest["configuration"])
    save(path, manifest)
    run.initialize()
    worker = Run.from_manifest(run.out)
    assert worker.cfg == run.cfg
    assert worker.seed == run.seed
    assert worker.out == worker.root == run.out

    manifest["configuration"]["reference"]["orca_major"] = 7
    save(path, manifest)
    with pytest.raises(ValueError, match="configuration changed"):
        Run.from_manifest(run.out)
    with pytest.raises(ValueError, match="configuration changed"):
        run.initialize()


def test_stage_receipt_requires_local_outputs(run: Run) -> None:
    assert not run.complete("test")
    with pytest.raises(ValueError, match="without outputs"):
        run.seal("test", [])
    receipt = run.out / "checks/test.json"
    save(receipt, {})
    with pytest.raises(ValueError, match="Empty test receipt"):
        run.complete("test")
    external = run.out.parent / "external"
    external.write_text("data")
    (run.out / "link").symlink_to(external)
    for name in (str(external), "../external", "link"):
        save(receipt, {name: checksum(external)})
        with pytest.raises(ValueError, match="Changed test output"):
            run.complete("test")
