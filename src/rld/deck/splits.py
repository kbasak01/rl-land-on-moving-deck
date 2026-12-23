"""Realization-level splits, inherited from dmf rather than re-invented."""

from functools import reduce
from typing import Literal

import pandas as pd
from dmf.config import SimConfig
from dmf.data.splits import REGIMES, RealizationKey, Regime, Split, build_split, realization_key
from dmf.sim.generate import RealizationSpec, realization_grid

__all__ = [
    "META_COLUMNS",
    "PART_NAMES",
    "Part",
    "build_all_splits",
    "dev_pool",
    "key_for_spec",
    "part_specs",
    "realization_meta",
    "sorted_specs",
    "spec_for_key",
]

#: Column names ``dmf.data.splits.build_split`` requires, in manifest order.
META_COLUMNS: tuple[str, ...] = ("ss", "heading", "speed", "vessel", "seed")

#: The three partitions of a split.
Part = Literal["train", "val", "test"]

#: Tuple form of ``Part``, for iteration.
PART_NAMES: tuple[Part, ...] = ("train", "val", "test")


def realization_meta(cfg: SimConfig) -> pd.DataFrame:
    """Build the manifest-shaped metadata frame from the corpus grid, without the corpus."""
    specs = realization_grid(cfg)
    return pd.DataFrame(
        {
            "ss": [spec.sea_state for spec in specs],
            "heading": [float(spec.heading_deg) for spec in specs],
            "speed": [float(spec.speed_kn) for spec in specs],
            "vessel": [spec.vessel for spec in specs],
            "seed": [int(spec.seed) for spec in specs],
        }
    )


def build_all_splits(cfg: SimConfig, val_frac: float = 0.15) -> dict[Regime, Split]:
    """Build all four dmf regimes from the grid metadata."""
    meta = realization_meta(cfg)
    return {regime: build_split(meta, regime, val_frac) for regime in REGIMES}


def key_for_spec(spec: RealizationSpec) -> RealizationKey:
    """Return the canonical realization key of one spec."""
    return realization_key(spec.sea_state, spec.heading_deg, spec.speed_kn, spec.vessel, spec.seed)


def spec_for_key(key: RealizationKey) -> RealizationSpec:
    """Return the realization spec of one canonical key -- the inverse of ``key_for_spec``."""
    sea_state, heading_deg, speed_kn, vessel, seed = key
    return RealizationSpec(
        seed=int(seed),
        sea_state=str(sea_state),
        heading_deg=float(heading_deg),
        speed_kn=float(speed_kn),
        vessel=str(vessel),
    )


def sorted_specs(keys: frozenset[RealizationKey]) -> list[RealizationSpec]:
    """Return the specs of ``keys`` in a deterministic, scheduler-independent order."""
    specs = [spec_for_key(key) for key in keys]
    return sorted(specs, key=lambda s: (s.vessel, s.sea_state, s.heading_deg, s.speed_kn, s.seed))


def part_specs(split: Split, part: Part) -> list[RealizationSpec]:
    """Return one partition of a split as sorted realization specs."""
    if part == "train":
        return sorted_specs(split.train_keys)
    if part == "val":
        return sorted_specs(split.val_keys)
    if part == "test":
        return sorted_specs(split.test_keys)
    raise ValueError(f"unknown partition {part!r}, expected one of {list(PART_NAMES)}")


def dev_pool(cfg: SimConfig) -> tuple[list[RealizationSpec], list[RealizationSpec]]:
    """Return the regime-safe development pool: the (train, tune) realizations."""
    splits = list(build_all_splits(cfg).values())
    train = reduce(frozenset.intersection, (s.train_keys for s in splits))
    development = reduce(frozenset.intersection, (s.train_keys | s.val_keys for s in splits))
    tested = reduce(frozenset.union, (s.test_keys for s in splits))
    tune = development - tested - train
    return sorted_specs(train), sorted_specs(tune)
