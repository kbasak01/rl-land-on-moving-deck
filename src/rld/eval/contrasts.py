"""Paired comparisons between methods and between conditions, with bootstrap intervals."""

import csv
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from dmf.typedefs import FloatArray

from rld.eval import storage
from rld.eval.arms import ARMS, BASELINES, LEARNED_METHODS, RESULTS_DIR, conditions
from rld.eval.episodes import REGIME_CELLS
from rld.eval.stats import (
    PAIRED_REPS,
    drop_difference_bootstrap,
    paired_bootstrap,
    paired_relative_p95,
)

__all__ = ["CONTRAST_COLUMNS", "Cell", "EpisodeStore", "align", "arm_effects", "comparisons"]

CONTRAST_COLUMNS: tuple[str, ...] = (
    "comparison",
    "statistic",
    "method_a",
    "method_b",
    "cell",
    "point",
    "ci_lo",
    "ci_hi",
    "separates",
    "value_a",
    "value_b",
)

_NEEDED = (
    "method",
    "run_seed",
    "pad",
    "regime",
    "ss",
    "index",
    "episode_seed",
    "outcome",
    "touchdown_contact",
    "rel_vz_normal_m_s",
)


@dataclass(frozen=True)
class Cell:
    """One method in one cell, as seeds x episodes arrays."""

    method: str
    index: tuple[int, ...]
    episode_seed: tuple[int, ...]
    success: FloatArray
    closing_speed_m_s: FloatArray


class EpisodeStore:
    """Reads each per-episode CSV once and serves ``Cell`` arrays."""

    def __init__(self) -> None:
        self._files: dict[Path, dict[tuple[str, ...], list[list[str]]]] = {}

    def _load(self, path: Path) -> dict[tuple[str, ...], list[list[str]]]:
        if path not in self._files:
            groups: dict[tuple[str, ...], list[list[str]]] = {}
            with storage.open_text(path) as handle:
                reader = csv.reader(handle)
                header = next(reader)
                pos = [header.index(c) for c in _NEEDED]
                for raw in reader:
                    v = [raw[i] for i in pos]
                    groups.setdefault((v[0], v[2], v[3], v[4]), []).append(v)
            self._files[path] = groups
        return self._files[path]

    def cell(self, path: Path, method: str, pad: str, regime: str, ss: str) -> Cell:
        """Return one cell; every seed must cover the same episodes."""
        rows = self._load(path).get((method, pad, regime, ss))
        if not rows:
            raise KeyError(f"{path}: no rows for {method}/{pad}/{regime}/{ss}")
        by_seed: dict[int, list[list[str]]] = {}
        for v in rows:
            by_seed.setdefault(int(v[1]), []).append(v)
        table = [sorted(by_seed[s], key=lambda v: int(v[5])) for s in sorted(by_seed)]
        ids = [tuple((int(v[5]), int(v[6])) for v in seed_rows) for seed_rows in table]
        if any(i != ids[0] for i in ids):
            raise ValueError(f"{path}: {method} seeds cover different episodes")
        return Cell(
            method=method,
            index=tuple(i for i, _ in ids[0]),
            episode_seed=tuple(s for _, s in ids[0]),
            success=np.array([[v[7] == "success" for v in r] for r in table], dtype=float),
            closing_speed_m_s=np.array(
                [[max(0.0, -float(v[9])) if v[8] == "True" else np.nan for v in r] for r in table],
                dtype=float,
            ),
        )


def align(*cells: Cell) -> tuple[Cell, ...]:
    """Return cells restricted to their common episodes, in one column order."""
    common = [i for i in cells[0].index if all(i in c.index for c in cells[1:])]
    if not common:
        raise ValueError("the cells share no episode")
    out = []
    for c in cells:
        pos = {idx: k for k, idx in enumerate(c.index)}
        cols = [pos[i] for i in common]
        out.append(
            replace(
                c,
                index=tuple(common),
                episode_seed=tuple(c.episode_seed[k] for k in cols),
                success=c.success[:, cols],
                closing_speed_m_s=c.closing_speed_m_s[:, cols],
            )
        )
    if any(c.episode_seed != out[0].episode_seed for c in out):
        raise ValueError("the cells fly different episodes")
    return tuple(out)


def _row(*values: Any) -> dict[str, Any]:
    return dict(zip(CONTRAST_COLUMNS, values, strict=True))


class _Source:
    """Finds a method's episodes in the main evaluation or in one of the other arms."""

    def __init__(self, results_dir: Path) -> None:
        self.results = results_dir
        self.store = EpisodeStore()

    def main(self, method: str, regime: str, ss: str) -> Cell:
        name = "learned" if method in LEARNED_METHODS else "baselines"
        return self.arm(ARMS[name][0].path, method, "aft", regime, ss)

    def arm(self, path: str, method: str, pad: str, regime: str, ss: str) -> Cell:
        return self.store.cell(self.results / path / "episodes.csv", method, pad, regime, ss)


def comparisons(results_dir: Path = RESULTS_DIR, reps: int = PAIRED_REPS) -> list[dict[str, Any]]:
    """Return the main method comparisons."""
    src = _Source(results_dir)
    rows: list[dict[str, Any]] = []

    def success(a: str, b: str, regime: str, ss: str) -> None:
        ca, cb = align(src.main(a, regime, ss), src.main(b, regime, ss))
        d = paired_bootstrap(ca.success, cb.success, reps=reps)
        rows.append(
            _row(
                "success",
                "success(a) - success(b)",
                a,
                b,
                f"{regime} {ss}",
                d.diff,
                d.lo,
                d.hi,
                d.separates,
                float(ca.success.mean()),
                float(cb.success.mean()),
            )
        )

    def closing(a: str, b: str, regime: str, ss: str) -> None:
        ca, cb = align(src.main(a, regime, ss), src.main(b, regime, ss))
        r = paired_relative_p95(ca.closing_speed_m_s, cb.closing_speed_m_s, reps=reps)
        rows.append(
            _row(
                "p95 closing speed",
                "1 - p95(a) / p95(b)",
                a,
                b,
                f"{regime} {ss}",
                r.r,
                r.lo,
                r.hi,
                r.separates,
                r.p95_a,
                r.p95_b,
            )
        )

    closing("residual_ppo", "pid_feedforward_lowvz", "id", "SS5")
    success("residual_ppo", "pid_feedforward_lowvz", "id", "SS5")
    success("residual_ppo", "pid_feedforward", "id", "SS6")
    for a, b in (("ppo_forecast", "ppo"), ("residual_ppo_forecast", "residual_ppo")):
        for regime in ("id", "unseen_vessel"):
            for ss in ("SS5", "SS6"):
                closing(a, b, regime, ss)

    # Robustness: how much more does ppo lose than residual_ppo from SS5 to the unseen SS6?
    a1, b1 = align(src.main("ppo", "id", "SS5"), src.main("residual_ppo", "id", "SS5"))
    a2, b2 = align(
        src.main("ppo", "unseen_seastate", "SS6"),
        src.main("residual_ppo", "unseen_seastate", "SS6"),
    )
    drop = drop_difference_bootstrap(
        a1.success, a2.success, b1.success, b2.success, mode="independent_cells", reps=reps
    )
    rows.append(
        _row(
            "success drop",
            "drop(a) - drop(b)",
            "ppo",
            "residual_ppo",
            "id SS5 -> unseen_seastate SS6",
            drop.statistic,
            drop.lo,
            drop.hi,
            drop.separates,
            drop.drop_a,
            drop.drop_b,
        )
    )

    # Motion transfer: each policy's loss from its own training motion to the other motion.
    sin = ARMS["sinusoid"][0].path
    a_sin, a_jon, b_jon, b_sin = align(
        src.arm(sin, "ppo_sinusoid", "aft", "id", "SS5"),
        src.main("ppo_sinusoid", "id", "SS5"),
        src.main("ppo", "id", "SS5"),
        src.arm(sin, "ppo", "aft", "id", "SS5"),
    )
    swap = drop_difference_bootstrap(
        a_sin.success,
        a_jon.success,
        b_jon.success,
        b_sin.success,
        mode="shared_episodes",
        reps=reps,
        estimator="mean",
    )
    rows.append(
        _row(
            "motion transfer",
            "drop(a) - drop(b), drop = own training motion - other motion",
            "ppo_sinusoid",
            "ppo",
            "id SS5",
            swap.statistic,
            swap.lo,
            swap.hi,
            swap.separates,
            swap.drop_a,
            swap.drop_b,
        )
    )
    return rows


def arm_effects(results_dir: Path = RESULTS_DIR, reps: int = PAIRED_REPS) -> list[dict[str, Any]]:
    """Return each method's success in the main evaluation minus its success in another arm."""
    src = _Source(results_dir)
    states = dict(REGIME_CELLS)
    rows = []
    for arm in ("cg", "sinusoid", "noise", "lambda"):
        for cond in conditions(arm):
            for method in (*LEARNED_METHODS, *BASELINES):
                if method not in (*cond.learned, *cond.controllers):
                    continue
                for regime in cond.lists:
                    for ss in states[regime]:
                        main, other = align(
                            src.main(method, regime, ss),
                            src.arm(cond.path, method, cond.pad, regime, ss),
                        )
                        # The scale arm redraws start times, so its episodes are not paired.
                        res = drop_difference_bootstrap(
                            main.success,
                            other.success,
                            mode="independent_cells" if arm == "lambda" else "shared_episodes",
                            reps=reps,
                        )
                        rows.append(
                            _row(
                                cond.path.removeprefix("conditions/"),
                                "success(main) - success(arm)",
                                method,
                                "",
                                f"{regime} {ss}",
                                res.statistic,
                                res.lo,
                                res.hi,
                                res.separates,
                                res.success_a1,
                                res.success_a2,
                            )
                        )
    return rows
