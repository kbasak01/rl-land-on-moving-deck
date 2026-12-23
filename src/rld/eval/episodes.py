"""The fixed evaluation episode lists: how they were drawn, and reading them back."""

import csv
import hashlib
import io
import multiprocessing as mp
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import astuple, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from dmf.config import SimConfig
from dmf.data.splits import REGIMES, realization_key

from rld.deck.splits import build_all_splits, dev_pool, part_specs
from rld.eval.arms import EPISODES_DIR, EPISODES_MSS_DIR, MSS_REGIME_MOTION
from rld.eval.envs import (
    STATIC_LABEL,
    EvalConfigs,
    MotionKind,
    load_eval_configs,
    make_env,
    motion_for,
    pad_offset_for,
)

__all__ = [
    "DEFAULT_CHUNK",
    "DEFAULT_GENERATOR_SEED",
    "DEFAULT_PAD",
    "DEFAULT_WORKERS",
    "DRAW_RULE",
    "EPISODES_DIR",
    "EPISODES_MSS_DIR",
    "EPISODES_PER_CELL",
    "LIST_COLUMNS",
    "MANIFEST_COLUMNS",
    "MANIFEST_NAME",
    "MSS_GENERATOR_SEED",
    "MSS_REGIME_GRID",
    "MSS_VESSEL",
    "REGIME_CELLS",
    "EpisodeDraw",
    "ListedEpisode",
    "ManifestRow",
    "cell_order",
    "draw_cell",
    "draw_mss_cell",
    "generate_lists",
    "generate_mss_lists",
    "label_entropy",
    "list_names",
    "manifest_row",
    "motion_kind_for",
    "mss_candidates",
    "mss_list_names",
    "mss_ss",
    "read_list",
    "read_manifest",
    "resolve_draws",
    "training_cells",
    "write_lists",
]

#: Seed of the episode draw.
DEFAULT_GENERATOR_SEED: int = 20260924

#: The draw rule, recorded in every manifest row.
DRAW_RULE: str = "balanced_round_robin"

#: Episodes per (regime, sea state) cell, and in the static list.
EPISODES_PER_CELL: int = 200

#: The pad of every list.
DEFAULT_PAD: str = "aft"

#: The evaluated cells, in file and row order.
REGIME_CELLS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("id", ("SS3", "SS4", "SS5", "SS6")),
    ("unseen_seastate", ("SS6",)),
    ("unseen_heading", ("SS3", "SS4", "SS5", "SS6")),
    ("unseen_vessel", ("SS3", "SS4", "SS5", "SS6")),
    (STATIC_LABEL, (STATIC_LABEL,)),
)

#: The manifest's file name inside ``EPISODES_DIR``.
MANIFEST_NAME: str = "MANIFEST.csv"

#: The MSS transfer lists' generator seed. Distinct from every other draw seed.
MSS_GENERATOR_SEED: int = 20261001

#: MSS list regime -> dmf.mss grid kind, in manifest order.
MSS_REGIME_GRID: dict[str, str] = {"mss_transfer": "mss", "mss_transfer_corpus": "corpus"}

#: The vessel field of every MSS row: dmf's ``s175`` hull config sets the lever arm.
MSS_VESSEL: str = "s175"

#: Episodes per parallel reset task.
DEFAULT_CHUNK: int = 25

#: Default worker processes.
DEFAULT_WORKERS: int = 24


@dataclass(frozen=True)
class EpisodeDraw:
    """One episode as drawn, before the environment has been asked where it starts."""

    regime: str
    ss: str
    index: int
    pad: str
    vessel: str
    heading_deg: float
    speed_kn: float
    realization_seed: int
    episode_seed: int
    in_training_distribution: bool


@dataclass(frozen=True)
class ListedEpisode:
    """One row of an episode list. Field order is the file's column order."""

    regime: str
    ss: str
    index: int
    pad: str
    vessel: str
    heading_deg: float
    speed_kn: float
    realization_seed: int
    episode_seed: int
    t0_model_s: float
    init_x_m: float
    init_y_m: float
    init_z_m: float
    in_training_distribution: bool

    @property
    def key(self) -> tuple[str, float, float, str, int]:
        """Return dmf's realization key ``(ss, heading_deg, speed_kn, vessel, seed)``."""
        return realization_key(
            self.ss, self.heading_deg, self.speed_kn, self.vessel, self.realization_seed
        )

    @property
    def init_xyz_m(self) -> tuple[float, float, float]:
        """Return the initial drone position, metres model scale, world frame."""
        return (self.init_x_m, self.init_y_m, self.init_z_m)


#: Column order of every list file.
LIST_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(ListedEpisode))

#: Arrow schema of every list file.
_LIST_SCHEMA = pa.schema(
    [
        ("regime", pa.string()),
        ("ss", pa.string()),
        ("index", pa.int64()),
        ("pad", pa.string()),
        ("vessel", pa.string()),
        ("heading_deg", pa.float64()),
        ("speed_kn", pa.float64()),
        ("realization_seed", pa.int64()),
        ("episode_seed", pa.int64()),
        ("t0_model_s", pa.float64()),
        ("init_x_m", pa.float64()),
        ("init_y_m", pa.float64()),
        ("init_z_m", pa.float64()),
        ("in_training_distribution", pa.bool_()),
    ]
)


@dataclass(frozen=True)
class ManifestRow:
    """One row of ``results/episodes/MANIFEST.csv``."""

    file: str
    regime: str
    rows: int
    n_cells: int
    cells: str
    n_per_cell: int
    generator_seed: int
    draw: str
    pad: str
    frac_in_training_distribution: float


#: Column order of the manifest.
MANIFEST_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(ManifestRow))


def label_entropy(label: str) -> int:
    """Return a stable 64-bit entropy value for a string label."""
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "big")


def list_names() -> tuple[str, ...]:
    """Return the list names (one parquet file each), in manifest order."""
    return tuple(regime for regime, _ in REGIME_CELLS)


def training_cells(sim_cfg: SimConfig) -> frozenset[tuple[str, str, float, float]]:
    """Return the grid cells of the development pool."""
    train, tune = dev_pool(sim_cfg)
    return frozenset(
        (s.vessel, s.sea_state, float(s.heading_deg), float(s.speed_kn)) for s in (*train, *tune)
    )


def _episode_rng(generator_seed: int, regime: str, ss: str, index: int) -> np.random.Generator:
    """Return the generator of one episode's draw -- a pure function of its coordinates."""
    entropy = [int(generator_seed), label_entropy(regime), label_entropy(ss), int(index)]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def cell_order(generator_seed: int, regime: str, ss: str, n_realizations: int) -> list[int]:
    """Return the cell's shuffled realization order -- a pure function of the cell."""
    entropy = [int(generator_seed), label_entropy(regime), label_entropy(ss)]
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    return [int(v) for v in rng.permutation(n_realizations)]


def draw_cell(
    sim_cfg: SimConfig,
    regime: str,
    ss: str,
    generator_seed: int,
    indices: Iterable[int],
    pad: str = DEFAULT_PAD,
) -> list[EpisodeDraw]:
    """Draw some episodes of one cell from that regime's dmf test partition."""
    in_pool = training_cells(sim_cfg)
    draws: list[EpisodeDraw] = []
    if regime == STATIC_LABEL:
        for index in indices:
            rng = _episode_rng(generator_seed, regime, ss, index)
            draws.append(
                EpisodeDraw(
                    regime=regime,
                    ss=STATIC_LABEL,
                    index=int(index),
                    pad=pad,
                    vessel=STATIC_LABEL,
                    heading_deg=180.0,
                    speed_kn=0.0,
                    realization_seed=0,
                    episode_seed=int(rng.integers(0, 2**31 - 1)),
                    in_training_distribution=False,
                )
            )
        return draws
    splits = build_all_splits(sim_cfg)
    matches = [name for name in REGIMES if name == regime]
    if not matches:
        raise ValueError(f"unknown regime {regime!r}, expected one of {list(REGIMES)}")
    split = splits[matches[0]]
    candidates = [spec for spec in part_specs(split, "test") if spec.sea_state == ss]
    if not candidates:
        raise ValueError(f"no {regime!r} test realization at {ss}")
    order = cell_order(generator_seed, regime, ss, len(candidates))
    for index in indices:
        rng = _episode_rng(generator_seed, regime, ss, index)
        spec = candidates[order[int(index) % len(order)]]
        cell = (spec.vessel, spec.sea_state, float(spec.heading_deg), float(spec.speed_kn))
        draws.append(
            EpisodeDraw(
                regime=regime,
                ss=ss,
                index=int(index),
                pad=pad,
                vessel=spec.vessel,
                heading_deg=float(spec.heading_deg),
                speed_kn=float(spec.speed_kn),
                realization_seed=int(spec.seed),
                episode_seed=int(rng.integers(0, 2**31 - 1)),
                in_training_distribution=cell in in_pool,
            )
        )
    return draws


def mss_list_names() -> tuple[str, ...]:
    """Return the MSS list names (one parquet file each), in manifest order."""
    return tuple(MSS_REGIME_GRID)


def mss_ss(regime: str) -> str:
    """Return an MSS list's ``ss`` label, e.g. ``"SS5/mss:mss"`` for ``mss_transfer``."""
    from rld.deck.mss import load_mss_config, mss_ss_label  # dmf.mss; MSS lists only

    if regime not in MSS_REGIME_GRID:
        raise ValueError(f"unknown MSS list {regime!r}, expected one of {mss_list_names()}")
    return mss_ss_label(MSS_REGIME_GRID[regime], str(load_mss_config()["sea_state"]["name"]))


def mss_candidates() -> list[tuple[float, float, int]]:
    """Return the MSS arm's realizations per grid kind as ``(heading_deg, speed_kn, seed)``."""
    from rld.deck.mss import load_mss_config  # dmf.mss; MSS lists only

    cfg = load_mss_config()
    return sorted(
        (float(h), float(u), int(s))
        for h in cfg["headings_deg"]
        for u in cfg["speeds_kn"]
        for s in cfg["seeds"]
    )


def draw_mss_cell(
    regime: str,
    generator_seed: int,
    indices: Iterable[int],
    pad: str = DEFAULT_PAD,
) -> list[EpisodeDraw]:
    """Draw some episodes of one MSS list by the same balanced round-robin rule."""
    ss = mss_ss(regime)
    candidates = mss_candidates()
    order = cell_order(generator_seed, regime, ss, len(candidates))
    draws: list[EpisodeDraw] = []
    for index in indices:
        rng = _episode_rng(generator_seed, regime, ss, index)
        heading, speed, seed = candidates[order[int(index) % len(order)]]
        draws.append(
            EpisodeDraw(
                regime=regime,
                ss=ss,
                index=int(index),
                pad=pad,
                vessel=MSS_VESSEL,
                heading_deg=heading,
                speed_kn=speed,
                realization_seed=seed,
                episode_seed=int(rng.integers(0, 2**31 - 1)),
                in_training_distribution=False,
            )
        )
    return draws


def motion_kind_for(regime: str) -> MotionKind:
    """Return the motion kind a listed regime is reset under: its MSS kind, else JONSWAP."""
    kind = MSS_REGIME_MOTION.get(regime, "jonswap")
    if kind == "mss":
        return "mss"
    if kind == "mss_corpus":
        return "mss_corpus"
    return "jonswap"


def _resolve_chunk(task: tuple[Sequence[EpisodeDraw], EvalConfigs]) -> list[ListedEpisode]:
    """Reset a real environment once per draw and read back where the episode starts."""
    draws, cfgs = task
    if not draws:
        return []
    first = draws[0]
    env = make_env(
        cfgs,
        motion_for(
            cfgs,
            first.vessel,
            first.ss,
            first.heading_deg,
            first.speed_kn,
            first.realization_seed,
            kind=motion_kind_for(first.regime),
        ),
        first.vessel,
        first.pad,
        first.episode_seed,
    )
    rows: list[ListedEpisode] = []
    try:
        for draw in draws:
            motion = motion_for(
                cfgs,
                draw.vessel,
                draw.ss,
                draw.heading_deg,
                draw.speed_kn,
                draw.realization_seed,
                kind=motion_kind_for(draw.regime),
            )
            env.set_motion(motion, draw.pad, pad_offset_for(cfgs, draw.vessel, draw.pad))
            _, info = env.reset(seed=draw.episode_seed)
            expected_key = realization_key(
                draw.ss, draw.heading_deg, draw.speed_kn, draw.vessel, draw.realization_seed
            )
            assert info["realization_key"] == expected_key, (info["realization_key"], draw)
            position = np.asarray(env.pos[0], dtype=np.float64).reshape(3)
            configured = np.asarray(env.INIT_XYZS, dtype=np.float64).reshape(3)
            assert np.array_equal(position, configured), (position, configured)
            assert float(info["t0_model_s"]) == env.record.t0_model_s
            rows.append(
                ListedEpisode(
                    regime=draw.regime,
                    ss=draw.ss,
                    index=draw.index,
                    pad=draw.pad,
                    vessel=draw.vessel,
                    heading_deg=draw.heading_deg,
                    speed_kn=draw.speed_kn,
                    realization_seed=draw.realization_seed,
                    episode_seed=draw.episode_seed,
                    t0_model_s=float(env.record.t0_model_s),
                    init_x_m=float(position[0]),
                    init_y_m=float(position[1]),
                    init_z_m=float(position[2]),
                    in_training_distribution=draw.in_training_distribution,
                )
            )
    finally:
        env.close()
    return rows


def resolve_draws(
    draws: Sequence[EpisodeDraw],
    cfgs: EvalConfigs,
    *,
    workers: int = DEFAULT_WORKERS,
    chunk: int = DEFAULT_CHUNK,
) -> list[ListedEpisode]:
    """Read every draw's start offset and initial state back from a real environment reset."""
    if workers < 1 or chunk < 1:
        raise ValueError(f"workers and chunk must be positive, got {workers}, {chunk}")
    tasks = [(draws[i : i + chunk], cfgs) for i in range(0, len(draws), chunk)]
    if workers == 1 or len(tasks) <= 1:
        results = [_resolve_chunk(task) for task in tasks]
    else:
        with mp.get_context("spawn").Pool(processes=min(workers, len(tasks))) as pool:
            results = list(pool.imap(_resolve_chunk, tasks, chunksize=1))
    return [row for rows in results for row in rows]


def generate_lists(
    sim_cfg: SimConfig,
    generator_seed: int = DEFAULT_GENERATOR_SEED,
    n: int = EPISODES_PER_CELL,
    *,
    cfgs: EvalConfigs | None = None,
    names: Sequence[str] | None = None,
    pad: str = DEFAULT_PAD,
    workers: int = DEFAULT_WORKERS,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, list[ListedEpisode]]:
    """Draw and resolve the evaluation lists."""
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    wanted = list_names() if names is None else tuple(names)
    unknown = sorted(set(wanted) - set(list_names()))
    if unknown:
        raise ValueError(f"unknown lists {unknown}, expected a subset of {list_names()}")
    env_cfgs = replace(cfgs if cfgs is not None else load_eval_configs(), sim=sim_cfg)
    draws: list[EpisodeDraw] = []
    for regime, sea_states in REGIME_CELLS:
        if regime not in wanted:
            continue
        for ss in sea_states:
            draws += draw_cell(sim_cfg, regime, ss, generator_seed, range(n), pad)
    rows = resolve_draws(draws, env_cfgs, workers=workers, chunk=chunk)
    return {name: [row for row in rows if row.regime == name] for name in wanted}


def generate_mss_lists(
    generator_seed: int = MSS_GENERATOR_SEED,
    n: int = EPISODES_PER_CELL,
    *,
    cfgs: EvalConfigs | None = None,
    names: Sequence[str] | None = None,
    pad: str = DEFAULT_PAD,
    workers: int = DEFAULT_WORKERS,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, list[ListedEpisode]]:
    """Draw and resolve the MSS transfer lists."""
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    wanted = mss_list_names() if names is None else tuple(names)
    unknown = sorted(set(wanted) - set(mss_list_names()))
    if unknown:
        raise ValueError(f"unknown MSS lists {unknown}, expected a subset of {mss_list_names()}")
    env_cfgs = cfgs if cfgs is not None else load_eval_configs()
    draws: list[EpisodeDraw] = []
    for regime in mss_list_names():
        if regime in wanted:
            draws += draw_mss_cell(regime, generator_seed, range(n), pad)
    rows = resolve_draws(draws, env_cfgs, workers=workers, chunk=chunk)
    return {name: [row for row in rows if row.regime == name] for name in wanted}


def _to_table(rows: Sequence[ListedEpisode]) -> pa.Table:
    """Return the rows as an Arrow table with a fixed schema and no pandas metadata."""
    columns: dict[str, list[Any]] = {name: [] for name in LIST_COLUMNS}
    for row in rows:
        for name, value in zip(LIST_COLUMNS, astuple(row), strict=True):
            columns[name].append(value)
    return pa.Table.from_pydict(columns, schema=_LIST_SCHEMA)


def read_list(path: Path) -> list[ListedEpisode]:
    """Read one episode list."""
    table = pq.read_table(path)
    if tuple(table.column_names) != LIST_COLUMNS:
        raise ValueError(f"{path}: columns {table.column_names} != {list(LIST_COLUMNS)}")
    return [ListedEpisode(**record) for record in table.to_pylist()]


def manifest_row(
    name: str, path: Path, rows: Sequence[ListedEpisode], generator_seed: int
) -> ManifestRow:
    """Summarise one written list file for the manifest."""
    ss_order = list(dict.fromkeys(row.ss for row in rows))
    per_cell = {ss: sum(row.ss == ss for row in rows) for ss in ss_order}
    if len(set(per_cell.values())) != 1:
        raise ValueError(f"{name}: unequal cells {per_cell}")
    pads = {row.pad for row in rows}
    if len(pads) != 1:
        raise ValueError(f"{name}: mixed pads {sorted(pads)}")
    return ManifestRow(
        file=path.name,
        regime=name,
        rows=len(rows),
        n_cells=len(ss_order),
        cells="|".join(ss_order),
        n_per_cell=next(iter(per_cell.values())),
        generator_seed=generator_seed,
        draw=DRAW_RULE,
        pad=next(iter(pads)),
        frac_in_training_distribution=sum(r.in_training_distribution for r in rows) / len(rows),
    )


def write_lists(
    lists: Mapping[str, Sequence[ListedEpisode]],
    out_dir: Path,
    generator_seed: int,
) -> list[ManifestRow]:
    """Write every list as parquet plus ``MANIFEST.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[ManifestRow] = []
    order = [name for name in list_names() if name in lists]
    order += [name for name in lists if name not in order]
    for name in order:
        path = out_dir / f"{name}.parquet"
        pq.write_table(_to_table(lists[name]), path, compression="snappy")
        manifest.append(manifest_row(name, path, lists[name], generator_seed))
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(MANIFEST_COLUMNS)
    for row in manifest:
        writer.writerow([repr(v) if isinstance(v, float) else v for v in astuple(row)])
    (out_dir / MANIFEST_NAME).write_text(buffer.getvalue(), encoding="utf-8")
    return manifest


def read_manifest(path: Path) -> list[dict[str, str]]:
    """Read ``MANIFEST.csv`` as raw string records."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise ValueError(f"{path}: header {reader.fieldnames} != {list(MANIFEST_COLUMNS)}")
        return list(reader)
