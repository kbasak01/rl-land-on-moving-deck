"""Per-cell metrics: outcome breakdown, success with its Wilson interval, touchdown statistics."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from rld.envs.touchdown import OUTCOMES, TERMINATION_REASONS
from rld.eval.stats import wilson_interval

__all__ = [
    "CELL_METRIC_COLUMNS",
    "CellMetrics",
    "as_bool",
    "as_float",
    "as_optional_bool",
    "cell_metrics",
    "nan_percentile",
]


@dataclass(frozen=True)
class CellMetrics:
    """Every per-cell metric; field order is the column order."""

    n_episodes: int
    n_success: int
    success_rate: float
    success_wilson_lo: float
    success_wilson_hi: float
    frac_crash: float
    frac_off_pad: float
    frac_hard_landing: float
    frac_bounce: float
    frac_success: float
    frac_timeout: float
    n_touchdowns: int
    rel_vz_normal_p50_m_s: float
    rel_vz_normal_p95_m_s: float
    rel_vz_world_z_p50_m_s: float
    rel_vz_world_z_p95_m_s: float
    lateral_p50_m: float
    lateral_p95_m: float
    rel_tilt_p95_deg: float
    time_to_touchdown_mean_s: float
    time_to_touchdown_p50_s: float
    effort_mean_sq: float
    action_jerk_mean: float
    disagreement_n: int
    disagreement_rate: float
    tunnelling_n: int
    max_penetration_m: float
    n_td_in_quiescent_window: int
    frac_td_in_quiescent_window: float
    frac_in_training_distribution: float
    n_reason_ground_contact: int
    n_reason_off_plate_strike: int
    n_reason_tilt_gt_crash: int
    n_reason_below_deck: int
    n_reason_out_of_bounds: int
    n_reason_dwell_complete: int
    n_reason_release: int
    n_reason_time_limit: int


#: Column order of a per-cell summary.
CELL_METRIC_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(CellMetrics))

#: Tolerance on the outcome fractions' sum; the counts themselves are checked exactly.
_SUM_TOL: float = 1e-12


def as_float(value: Any) -> float:
    """Return a row value as a float, mapping ``None`` and ``""`` to NaN."""
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return float("nan")
    return float(value)


def as_bool(value: Any) -> bool:
    """Return a row value as a bool, accepting CSV spellings."""
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1"):
            return True
        if text in ("false", "0"):
            return False
        raise ValueError(f"not a boolean: {value!r}")
    return bool(value)


def as_optional_bool(value: Any) -> bool | None:
    """Return a row value as a bool, or ``None`` for a missing (NaN) value."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str) and value.strip().lower() in ("nan", ""):
        return None
    return as_bool(value)


def nan_percentile(values: Sequence[float], q: float) -> float:
    """Return a percentile over the finite values, or NaN if there are none."""
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    return float("nan") if finite.size == 0 else float(np.percentile(finite, q))


def _nan_mean(values: Sequence[float]) -> float:
    """Return the mean over the finite values, or NaN if there are none."""
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    return float("nan") if finite.size == 0 else float(finite.mean())


def cell_metrics(rows: Sequence[Mapping[str, Any]]) -> CellMetrics:
    """Reduce one cell's per-episode rows to its metrics."""
    n = len(rows)
    if n == 0:
        raise ValueError("a cell needs at least one episode")
    outcomes = [str(row["outcome"]) for row in rows]
    unknown = sorted(set(outcomes) - set(OUTCOMES))
    if unknown:
        raise ValueError(f"unknown outcomes {unknown}, expected {list(OUTCOMES)}")
    reasons = [str(row["termination_reason"]) for row in rows]
    unknown = sorted(set(reasons) - set(TERMINATION_REASONS))
    if unknown:
        raise ValueError(f"unknown termination reasons {unknown}")

    counts = {outcome: outcomes.count(outcome) for outcome in OUTCOMES}
    if sum(counts.values()) != n:
        raise AssertionError(f"outcome counts {counts} do not sum to N = {n}")
    fracs = {outcome: counts[outcome] / n for outcome in OUTCOMES}
    if not math.isclose(sum(fracs.values()), 1.0, rel_tol=0.0, abs_tol=_SUM_TOL):
        raise AssertionError(f"outcome fractions sum to {sum(fracs.values())!r}, not 1")

    landed = [row for row in rows if as_bool(row["touchdown_contact"])]
    closing_normal = [max(0.0, -as_float(r["rel_vz_normal_m_s"])) for r in landed]
    closing_world = [max(0.0, -as_float(r["rel_vz_world_z_m_s"])) for r in landed]
    lateral = [as_float(r["lateral_offset_m"]) for r in landed]
    tilt = [as_float(r["rel_tilt_deg"]) for r in landed]
    t_td = [as_float(r["td_t_episode_s"]) for r in landed]
    disagreements = sum(as_bool(row["detectors_disagree"]) for row in rows)
    n_quiet = 0
    for row in rows:
        quiet = as_optional_bool(row["td_in_quiescent_window"])
        if as_bool(row["touchdown_contact"]) != (quiet is not None):
            raise ValueError("td_in_quiescent_window must be set exactly for the touchdowns")
        n_quiet += bool(quiet)
    k = counts["success"]
    lo, hi = wilson_interval(k, n)
    return CellMetrics(
        n_episodes=n,
        n_success=k,
        success_rate=k / n,
        success_wilson_lo=lo,
        success_wilson_hi=hi,
        frac_crash=fracs["crash"],
        frac_off_pad=fracs["off_pad"],
        frac_hard_landing=fracs["hard_landing"],
        frac_bounce=fracs["bounce"],
        frac_success=fracs["success"],
        frac_timeout=fracs["timeout"],
        n_touchdowns=len(landed),
        rel_vz_normal_p50_m_s=nan_percentile(closing_normal, 50.0),
        rel_vz_normal_p95_m_s=nan_percentile(closing_normal, 95.0),
        rel_vz_world_z_p50_m_s=nan_percentile(closing_world, 50.0),
        rel_vz_world_z_p95_m_s=nan_percentile(closing_world, 95.0),
        lateral_p50_m=nan_percentile(lateral, 50.0),
        lateral_p95_m=nan_percentile(lateral, 95.0),
        rel_tilt_p95_deg=nan_percentile(tilt, 95.0),
        time_to_touchdown_mean_s=_nan_mean(t_td),
        time_to_touchdown_p50_s=nan_percentile(t_td, 50.0),
        effort_mean_sq=_nan_mean([as_float(row["effort_mean_sq"]) for row in rows]),
        action_jerk_mean=_nan_mean([as_float(row["action_jerk_mean"]) for row in rows]),
        disagreement_n=disagreements,
        disagreement_rate=disagreements / n,
        tunnelling_n=sum(as_bool(row["tunnelled"]) for row in rows),
        max_penetration_m=min(as_float(row["max_penetration_m"]) for row in rows),
        n_td_in_quiescent_window=n_quiet,
        frac_td_in_quiescent_window=n_quiet / len(landed) if landed else float("nan"),
        frac_in_training_distribution=(
            sum(as_bool(row["in_training_distribution"]) for row in rows) / n
        ),
        n_reason_ground_contact=reasons.count("ground_contact"),
        n_reason_off_plate_strike=reasons.count("off_plate_strike"),
        n_reason_tilt_gt_crash=reasons.count("tilt_gt_crash"),
        n_reason_below_deck=reasons.count("below_deck"),
        n_reason_out_of_bounds=reasons.count("out_of_bounds"),
        n_reason_dwell_complete=reasons.count("dwell_complete"),
        n_reason_release=reasons.count("release"),
        n_reason_time_limit=reasons.count("time_limit"),
    )
