"""Compare the episodes of a new evaluation with the shipped ones."""

import csv
import io
from pathlib import Path

from rld.eval import storage

__all__ = ["count_identical"]

_ROW_KEY = ("method", "run_seed", "pad", "regime", "ss", "index")


def _rows_by_key(path: Path) -> dict[tuple[str, ...], dict[str, str]]:
    rows = csv.DictReader(io.StringIO(storage.read_text(path)))
    return {tuple(row[c] for c in _ROW_KEY): row for row in rows}


def count_identical(new_csv: Path, reference_csv: Path) -> dict[str, tuple[int, int]]:
    """Return ``{method: (identical, compared)}`` for the episodes that both files hold.

    An episode is identical when every column has the same text.
    """
    reference = _rows_by_key(reference_csv)
    counts: dict[str, tuple[int, int]] = {}
    for key, row in _rows_by_key(new_csv).items():
        if key in reference:
            same, total = counts.get(key[0], (0, 0))
            counts[key[0]] = (same + (row == reference[key]), total + 1)
    return counts
