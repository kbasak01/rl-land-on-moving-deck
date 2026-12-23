"""Config dataclasses for ``configs/control/*.yaml``: every gain and threshold, none in code."""

import math
from dataclasses import dataclass
from pathlib import Path

from rld.config import CONFIG_DIR, REPO_ROOT, load_yaml, require
from rld.control.quiescence import THRESHOLD_SETS

__all__ = [
    "CONTROL_CONFIG_DIR",
    "FeedforwardConfig",
    "GatedConfig",
    "GatedForecastConfig",
    "LowvzCutConfig",
    "PidConfig",
    "load_feedforward",
    "load_gated",
    "load_gated_forecast",
    "load_lowvz_cut",
    "load_pid",
]

#: Directory of the controller configs.
CONTROL_CONFIG_DIR: Path = CONFIG_DIR / "control"


@dataclass(frozen=True)
class PidConfig:
    """``pid_track_descend``: lateral PI plus a lateral-gated constant-rate descent."""

    kp_xy_per_s: float
    ki_xy_per_s2: float
    integral_limit_m_s: float
    lateral_speed_max_m_s: float
    commit_radius_m: float
    release_factor: float
    descent_rate_m_s: float

    def __post_init__(self) -> None:
        if min(self.kp_xy_per_s, self.ki_xy_per_s2, self.integral_limit_m_s) < 0.0:
            raise ValueError("kp_xy_per_s, ki_xy_per_s2 and integral_limit_m_s must be >= 0")
        if min(self.lateral_speed_max_m_s, self.commit_radius_m, self.descent_rate_m_s) <= 0.0:
            raise ValueError(
                "lateral_speed_max_m_s, commit_radius_m and descent_rate_m_s must be positive"
            )
        if self.release_factor < 1.0:
            raise ValueError(f"release_factor must be >= 1, got {self.release_factor}")


@dataclass(frozen=True)
class FeedforwardConfig:
    """``pid_feedforward``: ``PidConfig`` plus deck-point velocity feedforward."""

    pid: PidConfig
    k_ff: float

    def __post_init__(self) -> None:
        if self.k_ff < 0.0:
            raise ValueError(f"k_ff must be >= 0, got {self.k_ff}")


@dataclass(frozen=True)
class LowvzCutConfig(FeedforwardConfig):
    """``pid_feedforward_lowvz_cut``: lowvz's gains (by reference) plus the post-contact cut."""

    gains_from: Path
    cut_speed_m_s: float

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.cut_speed_m_s > 0.0:
            raise ValueError(f"cut_speed_m_s must be positive, got {self.cut_speed_m_s}")


@dataclass(frozen=True)
class GatedConfig:
    """``gated`` and ``oracle_gated``: hover above the deck, commit on a quiescence rule."""

    gains: FeedforwardConfig
    gains_from: Path
    hover_height_m: float
    hover_kp_per_s: float
    hover_speed_max_m_s: float
    hover_tolerance_m: float
    thresholds: str
    fallback_commit_s: float | None

    def __post_init__(self) -> None:
        values = (
            self.hover_height_m,
            self.hover_kp_per_s,
            self.hover_speed_max_m_s,
            self.hover_tolerance_m,
        )
        if min(values) <= 0.0:
            raise ValueError(f"hover parameters must be positive, got {values}")
        if self.thresholds not in THRESHOLD_SETS:
            raise ValueError(
                f"thresholds must be one of {sorted(THRESHOLD_SETS)}, got {self.thresholds!r}"
            )
        if self.fallback_commit_s is not None and self.fallback_commit_s < 0.0:
            raise ValueError(
                f"fallback_commit_s must be >= 0 or null, got {self.fallback_commit_s}"
            )


@dataclass(frozen=True)
class GatedForecastConfig(GatedConfig):
    """``gated_forecast`` / ``gated_forecast_tcn``: ``GatedConfig`` plus the forecaster."""

    forecaster_dir: Path
    interval: tuple[float, float]

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.interval) != 2 or not 0.0 < self.interval[0] < self.interval[1] < 1.0:
            raise ValueError(f"interval must be (lo, hi) with 0 < lo < hi < 1, got {self.interval}")

    def interval_matches(self, levels: tuple[float, float] | None) -> bool:
        """Return whether a forecaster's band levels are this config's ``interval``."""
        if levels is None or len(levels) != 2:
            return False
        return all(
            math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)
            for a, b in zip(levels, self.interval, strict=True)
        )


#: The YAML keys of ``PidConfig``.
_PID_KEYS: frozenset[str] = frozenset(
    (
        "kp_xy_per_s",
        "ki_xy_per_s2",
        "integral_limit_m_s",
        "lateral_speed_max_m_s",
        "commit_radius_m",
        "release_factor",
        "descent_rate_m_s",
    )
)


def _pid_from(raw: dict[str, object], path: Path) -> PidConfig:
    """Build a ``PidConfig`` from a parsed YAML mapping."""
    return PidConfig(
        kp_xy_per_s=float(require(raw, "kp_xy_per_s", path)),
        ki_xy_per_s2=float(require(raw, "ki_xy_per_s2", path)),
        integral_limit_m_s=float(require(raw, "integral_limit_m_s", path)),
        lateral_speed_max_m_s=float(require(raw, "lateral_speed_max_m_s", path)),
        commit_radius_m=float(require(raw, "commit_radius_m", path)),
        release_factor=float(require(raw, "release_factor", path)),
        descent_rate_m_s=float(require(raw, "descent_rate_m_s", path)),
    )


def load_pid(path: Path) -> PidConfig:
    """Load ``configs/control/pid_track_descend.yaml``."""
    return _pid_from(load_yaml(path), path)


def load_feedforward(path: Path) -> FeedforwardConfig:
    """Load ``configs/control/pid_feedforward.yaml``."""
    raw = load_yaml(path)
    return FeedforwardConfig(pid=_pid_from(raw, path), k_ff=float(require(raw, "k_ff", path)))


def load_lowvz_cut(path: Path) -> LowvzCutConfig:
    """Load ``configs/control/pid_feedforward_lowvz_cut.yaml``."""
    raw = load_yaml(path)
    copied = sorted(set(raw) & (_PID_KEYS | {"k_ff"}))
    if copied:
        raise ValueError(f"{path}: gains must come from gains_from, not be copied: {copied}")
    gains_from = (path.parent / str(require(raw, "gains_from", path))).resolve()
    gains = load_feedforward(gains_from)
    return LowvzCutConfig(
        pid=gains.pid,
        k_ff=gains.k_ff,
        gains_from=gains_from,
        cut_speed_m_s=float(require(raw, "cut_speed_m_s", path)),
    )


def load_gated(path: Path) -> GatedConfig:
    """Load ``configs/control/gated.yaml`` or ``oracle_gated.yaml``."""
    raw = load_yaml(path)
    gains_from = (path.parent / str(require(raw, "gains_from", path))).resolve()
    fallback = require(raw, "fallback_commit_s", path)
    return GatedConfig(
        gains=load_feedforward(gains_from),
        gains_from=gains_from,
        hover_height_m=float(require(raw, "hover_height_m", path)),
        hover_kp_per_s=float(require(raw, "hover_kp_per_s", path)),
        hover_speed_max_m_s=float(require(raw, "hover_speed_max_m_s", path)),
        hover_tolerance_m=float(require(raw, "hover_tolerance_m", path)),
        thresholds=str(require(raw, "thresholds", path)),
        fallback_commit_s=None if fallback is None else float(fallback),
    )


def load_gated_forecast(path: Path) -> GatedForecastConfig:
    """Load ``configs/control/gated_forecast.yaml`` or ``gated_forecast_tcn.yaml``."""
    base = load_gated(path)
    raw = load_yaml(path)
    forecaster_dir = Path(str(require(raw, "forecaster_dir", path)))
    if not forecaster_dir.is_absolute():
        forecaster_dir = REPO_ROOT / forecaster_dir
    interval_raw = require(raw, "interval", path)
    if not isinstance(interval_raw, list | tuple) or len(interval_raw) != 2:
        raise ValueError(f"{path}: interval must be a two-element list, got {interval_raw!r}")
    return GatedForecastConfig(
        gains=base.gains,
        gains_from=base.gains_from,
        hover_height_m=base.hover_height_m,
        hover_kp_per_s=base.hover_kp_per_s,
        hover_speed_max_m_s=base.hover_speed_max_m_s,
        hover_tolerance_m=base.hover_tolerance_m,
        thresholds=base.thresholds,
        fallback_commit_s=base.fallback_commit_s,
        forecaster_dir=forecaster_dir.resolve(),
        interval=(float(interval_raw[0]), float(interval_raw[1])),
    )
