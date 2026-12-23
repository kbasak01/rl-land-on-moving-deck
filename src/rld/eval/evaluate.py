"""Fly the methods on the episode lists and reduce the episodes to summary tables."""

import csv
import functools
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from rld.eval import storage
from rld.eval.arms import (
    BASELINES,
    FORECAST_CONTROLLERS,
    LEARNED_METHODS,
    LEARNED_SEEDS,
    RESULTS_DIR,
    RUNS_ROOT,
    Condition,
)
from rld.eval.envs import EvalConfigs, with_lambda, with_noise
from rld.eval.episodes import REGIME_CELLS, read_list
from rld.eval.metrics import as_bool, cell_metrics
from rld.eval.runner import (
    DEFAULT_CHUNK,
    DEFAULT_WORKERS,
    EvalArm,
    PolicySpec,
    callable_spec,
    controller_spec,
    episode_rows_csv,
    run_arms,
    split_runnable,
)
from rld.eval.stats import iqm, stratified_bootstrap_ci, wilson_interval

__all__ = [
    "SUMMARY_COLUMNS",
    "evaluate_condition",
    "learned_spec",
    "per_seed_table",
    "read_rows",
    "summary_table",
    "write_rows",
    "write_tables",
]

METHOD_ORDER: tuple[str, ...] = (*LEARNED_METHODS, *BASELINES, *FORECAST_CONTROLLERS)

#: One row per method and cell. ``success`` and ``p95_closing_m_s`` are interquartile means over
#: the training seeds for learned methods, and plain values for the classical controllers.
SUMMARY_COLUMNS: tuple[str, ...] = (
    "method",
    "pad",
    "regime",
    "ss",
    "n_seeds",
    "n_episodes",
    "success",
    "success_lo",
    "success_hi",
    "interval",
    "p95_closing_m_s",
    "p95_closing_lo",
    "p95_closing_hi",
    "n_crash",
    "n_off_pad",
    "n_hard_landing",
    "n_bounce",
    "n_timeout",
    "n_success_tunnelled",
)


def learned_spec(method: str, seed: int, runs_root: Path = RUNS_ROOT) -> PolicySpec:
    """Return the runner spec of a trained policy's final checkpoint."""
    from rld.rl.train import build_policy, run_needs_motion_feed

    run_dir = runs_root / method / str(seed)
    return callable_spec(
        method,
        functools.partial(build_policy, run_dir=run_dir),
        run_seed=seed,
        needs_motion_feed=run_needs_motion_feed(run_dir),
    )


def condition_configs(cond: Condition, cfgs: EvalConfigs) -> EvalConfigs:
    """Return the configs a condition flies under."""
    if cond.noise is not None:
        cfgs = with_noise(
            cfgs,
            position_sigma_m=cond.noise.sigma_p_m,
            velocity_sigma_m_s=cond.noise.sigma_v_m_s,
            latency_ms=cond.noise.latency_ms,
        )
    if cond.lam_inverse != cfgs.scaling.lam_inverse:
        cfgs = with_lambda(cfgs, cond.lam_inverse)
    return cfgs


def fly(
    cond: Condition,
    cfgs: EvalConfigs,
    *,
    methods: Sequence[str] | None = None,
    seeds: Sequence[int] = LEARNED_SEEDS,
    runs_root: Path = RUNS_ROOT,
    per_cell: int | None = None,
    workers: int = DEFAULT_WORKERS,
    chunk: int = DEFAULT_CHUNK,
) -> list[dict[str, Any]]:
    """Fly a condition's methods on its episode lists; return one row per episode."""
    cfgs_arm = condition_configs(cond, cfgs)
    # At another scale the environment draws its own start time, so only position is checked.
    lam_changed = cfgs_arm.scaling.lam_inverse != cfgs.scaling.lam_inverse
    wanted = [m for m in METHOD_ORDER if m in (*cond.learned, *cond.controllers)]
    if methods is not None:
        wanted = [m for m in wanted if m in methods]
    specs = [
        spec
        for m in wanted
        for spec in (
            [learned_spec(m, s, runs_root) for s in seeds]
            if m in LEARNED_METHODS
            else [controller_spec(m)]
        )
    ]
    arms = []
    for spec in specs:
        for regime in cond.lists:
            episodes = read_list(cond.episodes_dir / f"{regime}.parquet")
            if per_cell is not None:
                episodes = [ep for ep in episodes if ep.index < per_cell]
            runnable, _ = split_runnable(episodes, spec, cond.pad)
            if runnable:
                arms.append(
                    EvalArm(
                        spec,
                        cond.pad,
                        runnable,
                        motion_kind=cond.motion_for_regime(regime),  # type: ignore[arg-type]
                        start_check="lambda" if lam_changed else "strict",
                    )
                )
    return run_arms(arms, cfgs_arm, workers=workers, chunk=chunk)


def per_seed_table(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Reduce episode rows to one row per method, training seed and cell."""
    groups: dict[tuple[str, int, str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (row["method"], int(row["run_seed"]), row["pad"], row["regime"], row["ss"])
        groups.setdefault(key, []).append(row)
    cells = [(regime, ss) for regime, states in REGIME_CELLS for ss in states]
    cells += [c for c in dict.fromkeys((k[3], k[4]) for k in groups) if c not in cells]
    order = sorted(groups, key=lambda k: (METHOD_ORDER.index(k[0]), k[1], cells.index(k[3:])))
    out = []
    for key in order:
        episodes = groups[key]
        tunnelled = sum(r["outcome"] == "success" and as_bool(r["tunnelled"]) for r in episodes)
        out.append(
            {
                **dict(zip(("method", "run_seed", "pad", "regime", "ss"), key, strict=True)),
                **asdict(cell_metrics(episodes)),
                "n_success_tunnelled": tunnelled,
            }
        )
    return out


def summary_table(per_seed: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate over training seeds: interquartile mean with a bootstrap interval over seeds.

    Classical controllers have one deterministic run and get the Wilson interval.
    """
    groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = {}
    for rec in per_seed:
        groups.setdefault((rec["method"], rec["pad"], rec["regime"], rec["ss"]), []).append(rec)
    out = []
    nan = float("nan")
    for key, recs in groups.items():
        n = sum(int(r["n_episodes"]) for r in recs)
        counts = {
            f"n_{o}": sum(round(float(r[f"frac_{o}"]) * int(r["n_episodes"])) for r in recs)
            for o in ("crash", "off_pad", "hard_landing", "bounce", "timeout")
        }
        p95 = np.array([[float(r["rel_vz_normal_p95_m_s"])] for r in recs])
        if key[0] in LEARNED_METHODS:
            success = np.array([[float(r["success_rate"])] for r in recs])
            est = stratified_bootstrap_ci(success, iqm)
            values = (est.point, est.lo, est.hi, "bootstrap over seeds")
            closing = (nan, nan, nan)
            if np.all(np.isfinite(p95)):
                est = stratified_bootstrap_ci(p95, iqm)
                closing = (est.point, est.lo, est.hi)
        else:
            k = sum(int(r["n_success"]) for r in recs)
            values = (k / n, *wilson_interval(k, n), "Wilson")
            closing = (float(p95[0, 0]), nan, nan)
        out.append(
            dict(
                zip(
                    SUMMARY_COLUMNS,
                    (
                        *key,
                        len(recs),
                        n,
                        *values,
                        *closing,
                        *counts.values(),
                        sum(int(r["n_success_tunnelled"]) for r in recs),
                    ),
                    strict=True,
                )
            )
        )
    return out


def write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write rows as a CSV with full float precision; NaN becomes an empty cell."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(rows[0])
        for row in rows:
            writer.writerow(["" if isinstance(v, float) and v != v else v for v in row.values()])


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV, compressed or not, as string records."""
    with storage.open_text(path) as handle:
        return list(csv.DictReader(handle))


def write_tables(out_dir: Path) -> None:
    """Write ``per_seed.csv`` and ``summary.csv`` from a condition's episodes."""
    per_seed = per_seed_table(read_rows(out_dir / "episodes.csv"))
    write_rows(out_dir / "per_seed.csv", per_seed)
    write_rows(out_dir / "summary.csv", summary_table(per_seed))


def evaluate_condition(
    cond: Condition, cfgs: EvalConfigs, *, results_dir: Path = RESULTS_DIR, **kwargs: Any
) -> Path:
    """Fly one condition and write its episodes and tables; ``kwargs`` go to ``fly``."""
    out_dir = results_dir / cond.path
    rows = fly(cond, cfgs, **kwargs)
    if not rows:  # none of the requested methods belongs to this condition
        return out_dir
    storage.write_gz(out_dir / "episodes.csv", episode_rows_csv(rows))
    write_tables(out_dir)
    return out_dir
