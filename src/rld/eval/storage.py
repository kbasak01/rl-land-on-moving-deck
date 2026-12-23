"""Per-episode CSVs are stored gzipped beside their logical ``.csv`` path."""

import gzip
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

__all__ = [
    "exists",
    "gz_path",
    "open_text",
    "read_bytes",
    "read_text",
    "resolve",
    "write_gz",
]


def gz_path(path: Path) -> Path:
    """Return the compressed sibling of a CSV path (``episodes.csv.gz``)."""
    return path.with_name(path.name + ".gz")


def resolve(path: Path) -> Path:
    """Return the file that holds a CSV: its ``.gz`` when present, else the path itself."""
    compressed = gz_path(path)
    return compressed if compressed.is_file() else path


def exists(path: Path) -> bool:
    """Return whether a CSV exists, compressed or not."""
    return resolve(path).is_file()


@contextmanager
def open_text(path: Path) -> Iterator[TextIO]:
    """Open a CSV, compressed or not, as UTF-8 text."""
    actual = resolve(path)
    if actual.suffix == ".gz":
        with gzip.open(actual, "rt", encoding="utf-8", newline="") as text:
            yield text
    else:
        with actual.open(newline="", encoding="utf-8") as handle:
            yield handle


def read_bytes(path: Path) -> bytes:
    """Return the uncompressed bytes of a CSV."""
    actual = resolve(path)
    data = actual.read_bytes()
    return gzip.decompress(data) if actual.suffix == ".gz" else data


def read_text(path: Path) -> str:
    """Return the uncompressed text of a CSV."""
    return read_bytes(path).decode("utf-8")


def write_gz(path: Path, text: str) -> Path:
    """Write a CSV's text to its ``.gz`` (no timestamp, so equal text gives equal bytes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    target = gz_path(path)
    target.write_bytes(gzip.compress(text.encode("utf-8"), compresslevel=9, mtime=0))
    return target
