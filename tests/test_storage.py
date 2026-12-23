from pathlib import Path

import pytest

from protein_polar.storage import atomic_output, checksum, rows, save_rows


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
    path.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        list(rows(path))


def test_failed_publish_removes_temporary_file(tmp_path: Path) -> None:
    destination = tmp_path / "directory"
    destination.mkdir()
    with pytest.raises(IsADirectoryError), atomic_output(destination) as stream:
        stream.write(b"content")
    assert list(tmp_path.iterdir()) == [destination]
