"""Deck motion from the strip-theory RAOs of the Marine Systems Simulator (MSS)."""

import math
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
from dmf.data.splits import RealizationKey, realization_key
from dmf.mss.convert import mss_motion_to_frame
from dmf.mss.export import (
    GRID_KINDS,
    MSSRealizationSpec,
    _build_grid,
    _time_axis,
    realization_seed,
)
from dmf.mss.synth import MSSMotion, WaveGrid, mss_encounter_frequency, synthesize_mss_motion
from dmf.mss.vessel import MSSVessel, load_mss_vessel
from dmf.typedefs import FloatArray

from rld.config import CONFIG_DIR, REPO_ROOT, load_yaml
from rld.deck.bridge import (
    TIME_BOUND_SLACK_S,
    DeckPointTrajectory,
    MotionChannels,
    load_vessel_cached,
)
from rld.deck.config import MotionConfig, PadConfig, ScalingConfig
from rld.deck.kinematics import deck_point_state, to_model_state
from rld.deck.scaling import FroudeScale

__all__ = [
    "GRID_KINDS",
    "KNOT_M_S",
    "MSS_CONFIG",
    "MSS_VESSEL",
    "MssDeckMotion",
    "MssEvalConfigs",
    "load_mss_config",
    "load_mss_vessel_cached",
    "mss_key",
    "mss_motion",
    "mss_ss_label",
    "parse_mss_ss_label",
    "record_time_full_s",
    "resolve_mat_path",
]

MSS_CONFIG: Final[Path] = CONFIG_DIR / "deck" / "mss_s175_ss5.yaml"

#: dmf hull config stem that sets the lever arm: ``-0.4 L = -70.0`` m full scale aft.
MSS_VESSEL: Final[str] = "s175"

#: Metres per second per knot.
KNOT_M_S: Final[float] = 0.514444

#: Separator between the sea-state name and the source tag in an MSS key's ``ss`` field.
_SS_SEPARATOR: Final[str] = "/mss:"


class MssEvalConfigs(Protocol):
    """What ``mss_motion`` reads from the eval side's ``EvalConfigs``."""

    @property
    def scaling(self) -> ScalingConfig:
        """Froude scale config (``lam``, dimensionless)."""
        ...

    @property
    def pads(self) -> PadConfig:
        """Pad geometry; offsets are fractions of the full-scale vessel length."""
        ...

    @property
    def motion(self) -> MotionConfig:
        """Rates; ``forecast_lookback_full_s`` is seconds full scale."""
        ...


def load_mss_config(path: Path = MSS_CONFIG) -> dict[str, Any]:
    """Load the MSS config, cached per process and path."""
    return _load_mss_config_cached(Path(path).resolve())


@cache
def _load_mss_config_cached(path: Path) -> dict[str, Any]:
    """Cached body of ``load_mss_config``, keyed on the resolved path."""
    return load_yaml(path)


def resolve_mat_path(cfg: dict[str, Any]) -> Path:
    """Return the S175 ``.mat`` path from the config, resolved against the repository root."""
    raw = Path(str(cfg["vessel"]["mat_path"]))
    return raw if raw.is_absolute() else REPO_ROOT / raw


@cache
def load_mss_vessel_cached(path: Path) -> MSSVessel:
    """Load the MSS S175 vessel (RAO tables) once per process."""
    return load_mss_vessel(path)


def record_time_full_s(cfg: dict[str, Any]) -> FloatArray:
    """Return the exported record's time axis, seconds full scale, absolute."""
    return np.asarray(_time_axis(cfg), dtype=np.float64)


def mss_ss_label(grid_kind: str, sea_state: str = "SS5") -> str:
    """Return the ``ss`` field of an MSS realization key."""
    if grid_kind not in GRID_KINDS:
        raise ValueError(f"unknown grid_kind {grid_kind!r}, expected one of {GRID_KINDS}")
    return f"{sea_state}{_SS_SEPARATOR}{grid_kind}"


def parse_mss_ss_label(ss: str) -> tuple[str, str]:
    """Invert ``mss_ss_label``."""
    sea_state, sep, grid_kind = ss.partition(_SS_SEPARATOR)
    if not sep or not sea_state or grid_kind not in GRID_KINDS:
        raise ValueError(f"{ss!r} is not an MSS sea-state label like 'SS5/mss:mss'")
    return sea_state, grid_kind


def mss_key(
    grid_kind: str, heading_deg: float, speed_kn: float, seed: int, sea_state: str = "SS5"
) -> RealizationKey:
    """Build an MSS realization's key, never equal to a dmf corpus key."""
    return realization_key(
        mss_ss_label(grid_kind, sea_state), heading_deg, speed_kn, MSS_VESSEL, seed
    )


class MssDeckMotion:
    """One MSS realization as model-scale deck-point trajectories."""

    def __init__(
        self,
        spec: MSSRealizationSpec,
        cfg: dict[str, Any],
        scale: FroudeScale,
        pads: PadConfig,
        lookback_full_s: float = 0.0,
        *,
        vessel: MSSVessel | None = None,
    ) -> None:
        if spec.grid_kind not in GRID_KINDS:
            raise ValueError(f"unknown grid_kind {spec.grid_kind!r}, expected {GRID_KINDS}")
        for name, value, allowed in (
            ("heading_deg", spec.heading_deg, cfg["headings_deg"]),
            ("speed_kn", spec.speed_kn, cfg["speeds_kn"]),
            ("seed", spec.seed, cfg["seeds"]),
        ):
            if float(value) not in {float(a) for a in allowed}:
                raise ValueError(f"{name} {value} is not in the MSS arm's {list(allowed)}")
        rec = cfg["record"]
        self.t_start_s = float(rec["t_start_s"])
        self.duration_s = float(rec["duration_s"])
        if lookback_full_s < 0.0:
            raise ValueError(f"lookback_full_s must be non-negative, got {lookback_full_s}")
        if lookback_full_s >= self.duration_s:
            raise ValueError(
                f"lookback_full_s {lookback_full_s} leaves no usable window inside a "
                f"{self.duration_s} s record"
            )
        self.spec = spec
        self.cfg = cfg
        self.scale = scale
        self.pads = pads
        self.lookback_full_s = float(lookback_full_s)
        self.vessel = (
            vessel if vessel is not None else load_mss_vessel_cached(resolve_mat_path(cfg))
        )
        self.length_full_m = float(load_vessel_cached(MSS_VESSEL).length_m)
        if not math.isclose(self.vessel.length_m, self.length_full_m, rel_tol=1e-12):
            raise ValueError(
                f"MSS Lpp {self.vessel.length_m} m != dmf {MSS_VESSEL} length "
                f"{self.length_full_m} m: the lever arm would disagree with the plate anchor"
            )
        self.speed_m_s = float(spec.speed_kn) * KNOT_M_S
        self._speed_index = int(cfg["vessel"]["speed_index"])
        # Same seeding as dmf.mss.export.generate_realization.
        self.grid: WaveGrid = _build_grid(spec, cfg, realization_seed(spec))
        w_e = mss_encounter_frequency(
            self.grid.w_rad_s,
            self.speed_m_s,
            spec.heading_deg,
            gravity_m_s2=self.vessel.gravity_m_s2,
        )
        # Second derivative of every component: amplitude x w_e**2, phase + pi.
        self._acc_grid = WaveGrid(
            w_rad_s=self.grid.w_rad_s,
            amplitude_m=self.grid.amplitude_m * w_e**2,
            phase_rad=self.grid.phase_rad + np.pi,
            source=self.grid.source,
        )

    @property
    def key(self) -> RealizationKey:
        """Return ``(ss/mss:<grid_kind>, heading_deg, speed_kn, "s175", seed)``; see module."""
        return mss_key(
            self.spec.grid_kind,
            self.spec.heading_deg,
            self.spec.speed_kn,
            self.spec.seed,
            str(self.cfg["sea_state"]["name"]),
        )

    @property
    def x_pad_full_m(self) -> float:
        """Vessel length the pad fractions multiply, metres full scale (175.0)."""
        return self.length_full_m

    @property
    def t_model_window_s(self) -> tuple[float, float]:
        """Usable model-scale span, seconds: ``(lookback, duration)`` in model time."""
        return (
            float(self.scale.to_model_time(self.lookback_full_s)),
            float(self.scale.to_model_time(self.duration_s)),
        )

    def episode_start_window_s(self, episode_len_model_s: float) -> tuple[float, float]:
        """Return the model-scale window of legal episode start offsets, seconds."""
        lo, hi = self.t_model_window_s
        if not 0.0 < episode_len_model_s <= hi - lo:
            raise ValueError(
                f"episode of {episode_len_model_s} s (model) does not fit in the usable "
                f"window {(lo, hi)}"
            )
        return (lo, hi - episode_len_model_s)

    def full_time_s(self, t_model_s: FloatArray) -> FloatArray:
        """Map model-scale seconds to absolute full-scale seconds."""
        t_model = np.asarray(t_model_s, dtype=np.float64)
        return np.asarray(self.t_start_s + self.scale.to_full_time(t_model))

    def _check_record(self, t_full: FloatArray) -> None:
        """Reject full-scale times outside ``[t_start_s, t_start_s + duration_s]``."""
        lo = self.t_start_s - TIME_BOUND_SLACK_S
        hi = self.t_start_s + self.duration_s + TIME_BOUND_SLACK_S
        if t_full.size and (float(t_full.min()) < lo or float(t_full.max()) > hi):
            raise ValueError(
                f"full-scale times [{float(t_full.min())}, {float(t_full.max())}] leave the "
                f"MSS record [{self.t_start_s}, {self.t_start_s + self.duration_s}]"
            )

    def _synthesize(self, grid: WaveGrid, t_full: FloatArray) -> MSSMotion:
        """Call ``synthesize_mss_motion``, widening a one-sample request to ``[t, t]``."""
        t_eval = np.repeat(t_full, 2) if t_full.size == 1 else t_full
        return synthesize_mss_motion(
            self.vessel,
            grid,
            self.spec.heading_deg,
            self.speed_m_s,
            t_eval,
            speed_index=self._speed_index,
        )

    def channels(self, t_full_s: FloatArray) -> MotionChannels:
        """Evaluate the motion channels at absolute full-scale times."""
        t_full = np.asarray(t_full_s, dtype=np.float64)
        if t_full.ndim != 1:
            raise ValueError(f"t_full_s must be one-dimensional, got shape {t_full.shape}")
        self._check_record(t_full)
        n = t_full.size
        if n == 0:
            empty = np.zeros(0, dtype=np.float64)
            return MotionChannels(t_full, *(empty,) * 9)
        motion = mss_motion_to_frame(self._synthesize(self.grid, t_full))
        # Same sign and rad->deg conversion as the motion itself.
        acc = mss_motion_to_frame(self._synthesize(self._acc_grid, t_full), validate=False)

        def col(frame: Any, name: str) -> FloatArray:
            return np.asarray(frame[name].to_numpy(dtype=np.float64)[:n])

        return MotionChannels(
            t_full_s=t_full,
            roll_deg=col(motion, "roll"),
            pitch_deg=col(motion, "pitch"),
            heave_m=col(motion, "heave"),
            roll_rate_dps=col(motion, "roll_rate"),
            pitch_rate_dps=col(motion, "pitch_rate"),
            heave_rate_m_s=col(motion, "heave_rate"),
            heave_acc_m_s2=col(acc, "heave"),
            roll_acc_dps2=col(acc, "roll"),
            pitch_acc_dps2=col(acc, "pitch"),
        )

    def deck_points(
        self, t_model_s: FloatArray, pads: Sequence[str]
    ) -> dict[str, DeckPointTrajectory]:
        """Evaluate several pads from one channel evaluation."""
        t_model = np.asarray(t_model_s, dtype=np.float64)
        t_full = self.full_time_s(t_model)
        ch = self.channels(t_full)
        out: dict[str, DeckPointTrajectory] = {}
        for pad in pads:
            state_full = deck_point_state(
                roll_deg=ch.roll_deg,
                pitch_deg=ch.pitch_deg,
                heave_m=ch.heave_m,
                roll_rate_dps=ch.roll_rate_dps,
                pitch_rate_dps=ch.pitch_rate_dps,
                heave_rate_m_s=ch.heave_rate_m_s,
                roll_acc_dps2=ch.roll_acc_dps2,
                pitch_acc_dps2=ch.pitch_acc_dps2,
                heave_acc_m_s2=ch.heave_acc_m_s2,
                r_pad_m=self.pads.spec(pad).r_pad_full_m(self.length_full_m),
            )
            out[pad] = DeckPointTrajectory(
                pad=pad,
                t_model_s=t_model,
                t_full_s=t_full,
                state=to_model_state(state_full, self.scale),
            )
        return out

    def deck_point(self, t_model_s: FloatArray, pad: str) -> DeckPointTrajectory:
        """Evaluate one pad's world-frame trajectory at model-scale times."""
        return self.deck_points(t_model_s, (pad,))[pad]

    def deck_point_rows(
        self, t_model_s: FloatArray, pad: str, start: int, stop: int
    ) -> DeckPointTrajectory:
        """Evaluate rows ``[start, stop)`` of ``deck_point`` on a grid, bit for bit."""
        grid = np.asarray(t_model_s, dtype=np.float64).reshape(-1)
        if not 0 <= start < stop <= grid.size:
            raise ValueError(f"rows [{start}, {stop}) outside a grid of {grid.size} samples")
        self._check_record(self.full_time_s(grid))
        return self.deck_point(grid[start:stop], pad)


def mss_motion(
    cfgs: MssEvalConfigs,
    grid_kind: str,
    heading_deg: float,
    speed_kn: float,
    seed: int,
    *,
    config_path: Path = MSS_CONFIG,
) -> MssDeckMotion:
    """Build one MSS realization's deck-motion source for the evaluation runner."""
    cfg = load_mss_config(config_path)
    return MssDeckMotion(
        MSSRealizationSpec(
            grid_kind=str(grid_kind),
            heading_deg=float(heading_deg),
            speed_kn=float(speed_kn),
            seed=int(seed),
        ),
        cfg,
        cfgs.scaling.froude_scale(),
        cfgs.pads,
        cfgs.motion.forecast_lookback_full_s,
    )
