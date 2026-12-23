"""YAML loading primitive and the repository's config paths."""

from pathlib import Path
from typing import Any

import yaml

__all__ = ["CONFIG_DIR", "REPO_ROOT", "load_yaml", "require"]

#: Repository root, resolved from this file so nothing depends on the working directory.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

#: Root of the YAML configs, ``<repo>/configs``.
CONFIG_DIR: Path = REPO_ROOT / "configs"


def load_yaml(path: Path) -> dict[str, Any]:
    """Load one YAML config file into its top-level mapping."""
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level of a config file must be a mapping")
    return {str(key): value for key, value in raw.items()}


def require(raw: dict[str, Any], key: str, path: Path) -> Any:
    """Return one required config value, naming the file and the key when it is missing."""
    if key not in raw:
        raise ValueError(f"{path}: missing required key {key!r}")
    return raw[key]
