"""Evaluation statistics: Wilson intervals, rliable aggregates, paired contrasts."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.stats
from dmf.typedefs import FloatArray, IntArray
from rliable import metrics as rly_metrics

__all__ = [
    "DEFAULT_BOOTSTRAP_SEED",
    "PAIRED_REPS",
    "STRATIFIED_REPS",
    "WILSON_Z_95",
    "DropContrast",
    "DropMode",
    "IntervalEstimate",
    "PairedContrast",
    "RelativeP95",
    "drop_difference_bootstrap",
    "iqm",
    "paired_bootstrap",
    "paired_relative_p95",
    "quantile_linear",
    "stratified_bootstrap_ci",
    "wilson_interval",
]

#: Two-sided 95 % standard-normal quantile, ``Phi^-1(0.975)``, to float64 precision.
WILSON_Z_95: float = 1.959963984540054

#: Stratified-bootstrap replicates for rliable aggregates.
STRATIFIED_REPS: int = 2000

PAIRED_REPS: int = 10000

#: Seed of every bootstrap generator unless a caller passes one. Fixed so that every interval is
#: reproducible.
DEFAULT_BOOTSTRAP_SEED: int = 20260926

#: Replicates evaluated per vectorised batch in ``paired_bootstrap``; bounds memory at ``batch x
#: n_seeds x n_episodes`` float64 values and does not change any result.
_PAIRED_BATCH: int = 250


@dataclass(frozen=True)
class IntervalEstimate:
    """A point estimate with a bootstrap confidence interval."""

    point: float
    lo: float
    hi: float
    reps: int
    confidence: float


@dataclass(frozen=True)
class PairedContrast:
    """A paired method contrast ``mean(a) - mean(b)`` with its bootstrap interval."""

    diff: float
    lo: float
    hi: float
    reps: int
    confidence: float
    n_episodes: int
    n_seeds_a: int
    n_seeds_b: int

    @property
    def separates(self) -> bool:
        """Return whether the interval excludes 0 -- the only sense of "separates" used."""
        return self.lo > 0.0 or self.hi < 0.0


def wilson_interval(k: int, n: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    """Return the Wilson score interval for a binomial proportion."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = z * float(np.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def iqm(scores: FloatArray) -> float:
    """Return rliable's interquartile mean over all runs and tasks."""
    return float(rly_metrics.aggregate_iqm(np.asarray(scores, dtype=np.float64)))


def _as_score_matrix(scores: FloatArray) -> FloatArray:
    """Validate an rliable-shaped score matrix."""
    array = np.asarray(scores, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"scores must be (n_runs >= 1, n_tasks >= 1), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("scores must be finite: a missing seed or cell is not a zero")
    return array


def stratified_bootstrap_ci(
    scores: FloatArray,
    statistic: Callable[[FloatArray], float],
    *,
    reps: int = STRATIFIED_REPS,
    confidence: float = 0.95,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> IntervalEstimate:
    """Return a stratified-bootstrap percentile interval for an aggregate over runs x tasks."""
    array = _as_score_matrix(scores)
    if reps < 1 or not 0.0 < confidence < 1.0:
        raise ValueError(f"need reps >= 1 and 0 < confidence < 1, got {reps}, {confidence}")
    n_runs, n_tasks = array.shape
    rng = np.random.default_rng(seed)
    task_index = np.arange(n_tasks)[np.newaxis, :]
    values = np.empty(reps, dtype=np.float64)
    for rep in range(reps):
        run_index = rng.integers(0, n_runs, size=(n_runs, n_tasks))
        values[rep] = statistic(array[run_index, task_index])
    tail = 100.0 * (1.0 - confidence) / 2.0
    lo, hi = np.percentile(values, [tail, 100.0 - tail])
    return IntervalEstimate(
        point=float(statistic(array)),
        lo=float(lo),
        hi=float(hi),
        reps=reps,
        confidence=confidence,
    )


def paired_bootstrap(
    a: FloatArray,
    b: FloatArray,
    *,
    reps: int = PAIRED_REPS,
    confidence: float = 0.95,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> PairedContrast:
    """Return the paired contrast ``mean(a) - mean(b)`` over identical episodes."""
    arr_a = _as_score_matrix(a)
    arr_b = _as_score_matrix(b)
    if arr_a.shape[1] != arr_b.shape[1]:
        raise ValueError(
            f"a and b must cover the same episodes, got {arr_a.shape[1]} and {arr_b.shape[1]}"
        )
    if reps < 1 or not 0.0 < confidence < 1.0:
        raise ValueError(f"need reps >= 1 and 0 < confidence < 1, got {reps}, {confidence}")
    n_a, n_e = arr_a.shape
    n_b = arr_b.shape[0]
    rng = np.random.default_rng(seed)
    values = np.empty(reps, dtype=np.float64)
    for start in range(0, reps, _PAIRED_BATCH):
        size = min(_PAIRED_BATCH, reps - start)
        seeds_a = rng.integers(0, n_a, size=(size, n_a))
        seeds_b = rng.integers(0, n_b, size=(size, n_b))
        episodes = rng.integers(0, n_e, size=(size, n_e))
        per_episode_a = arr_a[seeds_a].mean(axis=1)  # (size, n_e)
        per_episode_b = arr_b[seeds_b].mean(axis=1)
        diff = per_episode_a - per_episode_b
        values[start : start + size] = np.take_along_axis(diff, episodes, axis=1).mean(axis=1)
    tail = 100.0 * (1.0 - confidence) / 2.0
    lo, hi = np.percentile(values, [tail, 100.0 - tail])
    return PairedContrast(
        diff=float(arr_a.mean() - arr_b.mean()),
        lo=float(lo),
        hi=float(hi),
        reps=reps,
        confidence=confidence,
        n_episodes=n_e,
        n_seeds_a=n_a,
        n_seeds_b=n_b,
    )


#: Two-sided percentile of the touchdown closing speed the relative-p95 statistic compares.
P95_QUANTILE: float = 0.95

#: The two resampling designs of ``drop_difference_bootstrap``.
type DropMode = Literal["independent_cells", "shared_episodes"]


def _lerp(a: FloatArray, b: FloatArray, t: FloatArray) -> FloatArray:
    """Linear interpolation exactly as NumPy's ``_lerp`` (``np.percentile`` "linear")."""
    with np.errstate(invalid="ignore"):
        diff = b - a
        out = a + diff * t
        out = np.where(t >= 0.5, b - diff * (1.0 - t), out)
    out = np.where(a == b, a, out)
    out = np.where(np.isneginf(a), -np.inf, out)
    out = np.where(np.isposinf(b) & (t > 0.0), np.inf, out)
    out = np.where(np.isposinf(b) & (t == 0.0), a, out)
    return np.asarray(out, dtype=np.float64)


def quantile_linear(values: FloatArray, q: float) -> FloatArray:
    """Return the ``q``-quantile of each row over its non-NaN entries."""
    arr = np.asarray(values, dtype=np.float64)
    one_d = arr.ndim == 1
    rows = arr.reshape(1, -1) if one_d else arr
    ordered = np.sort(rows, axis=1)  # NaN sorts last; -inf first, +inf before NaN
    counts = np.sum(~np.isnan(rows), axis=1)
    safe = np.maximum(counts, 1)
    virtual = (safe - 1).astype(np.float64) * np.float64(q)
    lower = np.floor(virtual).astype(np.int64)
    upper = np.minimum(lower + 1, safe - 1)
    gamma = virtual - lower
    idx = np.arange(rows.shape[0])
    out = _lerp(ordered[idx, lower], ordered[idx, upper], gamma)
    out = np.where(counts == 0, np.nan, out)
    return out.reshape(()) if one_d else out


def _check_pair(a: FloatArray, b: FloatArray, *, finite: bool) -> tuple[FloatArray, FloatArray]:
    """Validate two ``(n_seeds, n_episodes)`` arrays over the same episodes."""
    out = []
    for name, arr in (("a", a), ("b", b)):
        array = np.asarray(arr, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
            raise ValueError(f"{name} must be (n_seeds >= 1, n_episodes >= 1), got {array.shape}")
        if finite and not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be finite: a missing seed or episode is not a zero")
        if not finite and np.any(np.isinf(array)):
            raise ValueError(f"{name}: a closing speed is never infinite (use timeouts_as_worst)")
        out.append(array)
    if out[0].shape[1] != out[1].shape[1]:
        raise ValueError(
            f"a and b must cover the same episodes, got {out[0].shape[1]} and {out[1].shape[1]}"
        )
    return out[0], out[1]


def _check_reps(reps: int, confidence: float) -> None:
    """Refuse a non-positive replicate count or a coverage outside ``(0, 1)``."""
    if reps < 1 or not 0.0 < confidence < 1.0:
        raise ValueError(f"need reps >= 1 and 0 < confidence < 1, got {reps}, {confidence}")


def _percentile_interval(values: FloatArray, confidence: float) -> tuple[float, float, int]:
    """Return the percentile interval of bootstrap replicates and the number undefined."""
    tail = (1.0 - confidence) / 2.0
    lo = float(quantile_linear(values, tail))
    hi = float(quantile_linear(values, 1.0 - tail))
    return lo, hi, int(np.sum(np.isnan(values)))


@dataclass(frozen=True)
class RelativeP95:
    """The paired relative-p95 closing-speed contrast ``r = 1 - p95(a) / p95(b)``."""

    r: float
    lo: float
    hi: float
    p95_a: float
    p95_b: float
    reps: int
    confidence: float
    n_episodes: int
    n_seeds_a: int
    n_seeds_b: int
    n_touchdowns_a: int
    n_touchdowns_b: int
    n_timeouts_a: int
    n_timeouts_b: int
    timeouts_as_worst: bool
    n_reps_undefined: int

    @property
    def separates(self) -> bool:
        """Return whether the interval excludes 0."""
        return self.lo > 0.0 or self.hi < 0.0


def _relative(p95_a: FloatArray, p95_b: FloatArray) -> FloatArray:
    """Return ``1 - p95_a / p95_b`` elementwise, with the infinite cases made explicit."""
    a = np.asarray(p95_a, dtype=np.float64)
    b = np.asarray(p95_b, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 1.0 - a / b
    out = np.where(np.isinf(a) & np.isfinite(b) & (b > 0.0), -np.inf, out)
    out = np.where(np.isfinite(a) & np.isinf(b), 1.0, out)
    out = np.where(np.isinf(a) & np.isinf(b), np.nan, out)
    out = np.where(b == 0.0, np.nan, out)
    return np.asarray(out, dtype=np.float64)


def _ranked(speeds: FloatArray, timeouts: FloatArray | None, worst: bool) -> FloatArray:
    """Return the closing speeds, with timeouts set to ``+inf`` under the sensitivity variant."""
    if not worst:
        return speeds
    if timeouts is None:
        raise ValueError("timeouts_as_worst needs the timeout masks")
    mask = np.asarray(timeouts, dtype=bool)
    if mask.shape != speeds.shape:
        raise ValueError(f"timeout mask shape {mask.shape} != speeds {speeds.shape}")
    return np.where(mask, np.inf, speeds)


def paired_relative_p95(
    a_speeds: FloatArray,
    b_speeds: FloatArray,
    *,
    a_timeouts: FloatArray | None = None,
    b_timeouts: FloatArray | None = None,
    timeouts_as_worst: bool = False,
    reps: int = PAIRED_REPS,
    confidence: float = 0.95,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> RelativeP95:
    """Return the paired relative-p95 statistic with its bootstrap interval."""
    arr_a, arr_b = _check_pair(a_speeds, b_speeds, finite=False)
    _check_reps(reps, confidence)
    ranked_a = _ranked(arr_a, a_timeouts, timeouts_as_worst)
    ranked_b = _ranked(arr_b, b_timeouts, timeouts_as_worst)
    if not np.any(np.isfinite(arr_a)) or not np.any(np.isfinite(arr_b)):
        raise ValueError("each method needs at least one touchdown for a p95")
    n_a, n_e = arr_a.shape
    n_b = arr_b.shape[0]
    p95_a = float(quantile_linear(ranked_a.reshape(-1), P95_QUANTILE))
    p95_b = float(quantile_linear(ranked_b.reshape(-1), P95_QUANTILE))
    rng = np.random.default_rng(seed)
    values = np.empty(reps, dtype=np.float64)
    for start in range(0, reps, _PAIRED_BATCH):
        size = min(_PAIRED_BATCH, reps - start)
        seeds_a = rng.integers(0, n_a, size=(size, n_a))
        seeds_b = rng.integers(0, n_b, size=(size, n_b))
        episodes = rng.integers(0, n_e, size=(size, n_e))
        pool_a = ranked_a[seeds_a[:, :, None], episodes[:, None, :]].reshape(size, -1)
        pool_b = ranked_b[seeds_b[:, :, None], episodes[:, None, :]].reshape(size, -1)
        values[start : start + size] = _relative(
            quantile_linear(pool_a, P95_QUANTILE), quantile_linear(pool_b, P95_QUANTILE)
        )
    lo, hi, undefined = _percentile_interval(values, confidence)
    timeouts_a = 0 if a_timeouts is None else int(np.sum(np.asarray(a_timeouts, dtype=bool)))
    timeouts_b = 0 if b_timeouts is None else int(np.sum(np.asarray(b_timeouts, dtype=bool)))
    return RelativeP95(
        r=float(_relative(np.array([p95_a]), np.array([p95_b]))[0]),
        lo=lo,
        hi=hi,
        p95_a=p95_a,
        p95_b=p95_b,
        reps=reps,
        confidence=confidence,
        n_episodes=n_e,
        n_seeds_a=n_a,
        n_seeds_b=n_b,
        n_touchdowns_a=int(np.sum(np.isfinite(arr_a))),
        n_touchdowns_b=int(np.sum(np.isfinite(arr_b))),
        n_timeouts_a=timeouts_a,
        n_timeouts_b=timeouts_b,
        timeouts_as_worst=timeouts_as_worst,
        n_reps_undefined=undefined,
    )


def _iqm_rows(rates: FloatArray) -> FloatArray:
    """Return rliable's IQM (25 % trimmed mean) of each row, vectorised over replicates."""
    return np.asarray(scipy.stats.trim_mean(rates, 0.25, axis=1), dtype=np.float64)


def _iqm_point(success: FloatArray) -> float:
    """Return the IQM over seeds of each seed's success rate (rliable's own function)."""
    rates = np.asarray(success, dtype=np.float64).mean(axis=1)
    return iqm(rates.reshape(-1, 1))


def _resampled_rates(success: FloatArray, seeds: IntArray, episodes: IntArray) -> FloatArray:
    """Return ``(batch, n_seeds)`` success rates of resampled seeds over resampled episodes."""
    return np.asarray(
        success[seeds[:, :, None], episodes[:, None, :]].mean(axis=2), dtype=np.float64
    )


@dataclass(frozen=True)
class DropContrast:
    """A success contrast between two cells, or the difference of two methods' contrasts."""

    statistic: float
    lo: float
    hi: float
    mode: str
    drop_a: float
    drop_b: float
    success_a1: float
    success_a2: float
    success_b1: float
    success_b2: float
    reps: int
    confidence: float
    n_episodes_1: int
    n_episodes_2: int
    n_seeds_a: int
    n_seeds_b: int
    estimator: str = "iqm"

    @property
    def separates(self) -> bool:
        """Return whether the interval excludes 0."""
        return self.lo > 0.0 or self.hi < 0.0


#: How ``drop_difference_bootstrap`` aggregates a method's success in a cell over seeds.
type SeedEstimator = Literal["iqm", "mean"]


def _seed_aggregate(rates: FloatArray, estimator: str) -> FloatArray:
    """Aggregate ``(batch, n_seeds)`` per-seed rates over seeds: rliable IQM or plain mean."""
    if estimator == "iqm":
        return _iqm_rows(rates)
    return np.asarray(np.mean(rates, axis=1), dtype=np.float64)


def _seed_point(success: FloatArray, estimator: str) -> float:
    """Return a cell's success over seeds: IQM of per-seed rates, or their plain mean."""
    if estimator == "iqm":
        return _iqm_point(success)
    return float(np.mean(np.asarray(success, dtype=np.float64).mean(axis=1)))


def _method_cells(cell1: FloatArray, cell2: FloatArray, name: str) -> tuple[FloatArray, FloatArray]:
    """Validate one method's two cells: 0/1 outcomes, the same seeds (rows) in both."""
    c1 = _as_score_matrix(cell1)
    c2 = _as_score_matrix(cell2)
    if c1.shape[0] != c2.shape[0]:
        raise ValueError(
            f"{name}: a seed is one policy, so both cells need the same seeds (rows), got "
            f"{c1.shape[0]} and {c2.shape[0]}"
        )
    return c1, c2


def drop_difference_bootstrap(
    a_cell1: FloatArray,
    a_cell2: FloatArray,
    b_cell1: FloatArray | None = None,
    b_cell2: FloatArray | None = None,
    *,
    mode: DropMode,
    reps: int = PAIRED_REPS,
    confidence: float = 0.95,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    estimator: SeedEstimator = "iqm",
) -> DropContrast:
    """Return ``drop(a)`` or ``drop(a) - drop(b)`` with its bootstrap interval."""
    _check_reps(reps, confidence)
    if mode not in ("independent_cells", "shared_episodes"):
        raise ValueError(f"unknown mode {mode!r}")
    if estimator not in ("iqm", "mean"):
        raise ValueError(f"unknown estimator {estimator!r}")
    a1, a2 = _method_cells(a_cell1, a_cell2, "a")
    if (b_cell1 is None) != (b_cell2 is None):
        raise ValueError("give both of b's cells or neither")
    has_b = b_cell1 is not None and b_cell2 is not None
    if has_b:
        assert b_cell1 is not None and b_cell2 is not None
        b1, b2 = _method_cells(b_cell1, b_cell2, "b")
        if b1.shape[1] != a1.shape[1] or b2.shape[1] != a2.shape[1]:
            raise ValueError("a and b must cover the same episodes in each cell")
    else:
        b1 = b2 = np.zeros((0, 0))
    n_e1, n_e2 = a1.shape[1], a2.shape[1]
    if mode == "shared_episodes" and n_e1 != n_e2:
        raise ValueError(f"shared episodes need equal cells, got {n_e1} and {n_e2}")
    n_a = a1.shape[0]
    n_b = b1.shape[0] if has_b else 0

    s_a1, s_a2 = _seed_point(a1, estimator), _seed_point(a2, estimator)
    drop_a = s_a1 - s_a2
    nan = float("nan")
    s_b1, s_b2, drop_b = nan, nan, nan
    if has_b:
        s_b1, s_b2 = _seed_point(b1, estimator), _seed_point(b2, estimator)
        drop_b = s_b1 - s_b2
    point = drop_a - drop_b if has_b else drop_a

    def agg(rates: FloatArray) -> FloatArray:
        return _seed_aggregate(rates, estimator)

    rng = np.random.default_rng(seed)
    values = np.empty(reps, dtype=np.float64)
    for start in range(0, reps, _PAIRED_BATCH):
        size = min(_PAIRED_BATCH, reps - start)
        seeds_a = rng.integers(0, n_a, size=(size, n_a))
        seeds_b = rng.integers(0, n_b, size=(size, n_b)) if has_b else None
        ep1 = rng.integers(0, n_e1, size=(size, n_e1))
        ep2 = rng.integers(0, n_e2, size=(size, n_e2)) if mode == "independent_cells" else ep1
        rep = agg(_resampled_rates(a1, seeds_a, ep1)) - agg(_resampled_rates(a2, seeds_a, ep2))
        if seeds_b is not None:
            rep = rep - (
                agg(_resampled_rates(b1, seeds_b, ep1)) - agg(_resampled_rates(b2, seeds_b, ep2))
            )
        values[start : start + size] = rep
    lo, hi, _ = _percentile_interval(values, confidence)
    return DropContrast(
        statistic=float(point),
        lo=lo,
        hi=hi,
        mode=mode,
        drop_a=float(drop_a),
        drop_b=float(drop_b),
        success_a1=float(s_a1),
        success_a2=float(s_a2),
        success_b1=float(s_b1),
        success_b2=float(s_b2),
        reps=reps,
        confidence=confidence,
        n_episodes_1=n_e1,
        n_episodes_2=n_e2,
        n_seeds_a=n_a,
        n_seeds_b=n_b,
        estimator=estimator,
    )
