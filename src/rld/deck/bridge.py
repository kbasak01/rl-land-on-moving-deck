"""Bridge from the read-only ``dmf`` seakeeping simulator to model-scale deck points."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Protocol

import numpy as np
from dmf.config import SeaState, SimConfig
from dmf.data.splits import RealizationKey, realization_key
from dmf.sim.encounter import encounter_frequency, knots_to_m_s
from dmf.sim.generate import VESSEL_CONFIG_DIR, RealizationSpec, realization_seed_sequence
from dmf.sim.response import MotionRecord, dof_transfer, synthesize_motion
from dmf.sim.spectra import WaveComponents, sample_components
from dmf.sim.vessel import Vessel, load_vessel
from dmf.typedefs import ComplexArray, FloatArray

from rld.deck.config import PadConfig
from rld.deck.kinematics import DeckPointState, deck_point_state, to_model_state
from rld.deck.scaling import FroudeScale

__all__ = [
    "CLEAN_CHANNELS",
    "TIME_CHUNK",
    "FORECAST_CHANNELS",
    "DeckMotionSource",
    "DeckPointTrajectory",
    "DofPhasors",
    "JonswapDeckMotion",
    "MotionChannels",
    "dof_phasors",
    "harmonic_sum",
    "harmonic_sum_rows",
    "MIN_SYNTHESIS_ROWS",
    "load_vessel_cached",
]

#: Corpus column name -> ``MotionChannels`` field, for dmf's seven clean channels.
CLEAN_CHANNELS: dict[str, str] = {
    "roll": "roll_deg",
    "pitch": "pitch_deg",
    "heave": "heave_m",
    "roll_rate": "roll_rate_dps",
    "pitch_rate": "pitch_rate_dps",
    "heave_rate": "heave_rate_m_s",
    "heave_acc": "heave_acc_m_s2",
}

#: Degrees, degrees per second, metres, metres per second -- all full scale, sampled at 10 Hz
#: full scale.
FORECAST_CHANNELS: tuple[str, ...] = (
    "roll",
    "pitch",
    "heave",
    "roll_rate",
    "pitch_rate",
    "heave_rate",
)

#: Time-sample block size of the superposition, matching ``dmf.sim.response._TIME_CHUNK``.
TIME_CHUNK: int = 8192

#: Slack, seconds full scale, allowed when checking a requested time against the record.
TIME_BOUND_SLACK_S: float = 1e-9

#: Fewest time rows ``JonswapDeckMotion.deck_point_rows`` hands dmf's ``synthesize_motion``.
MIN_SYNTHESIS_ROWS: int = 2


@dataclass(frozen=True)
class MotionChannels:
    """dmf's clean motion channels plus the two angular accelerations, full scale."""

    t_full_s: FloatArray
    roll_deg: FloatArray
    pitch_deg: FloatArray
    heave_m: FloatArray
    roll_rate_dps: FloatArray
    pitch_rate_dps: FloatArray
    heave_rate_m_s: FloatArray
    heave_acc_m_s2: FloatArray
    roll_acc_dps2: FloatArray
    pitch_acc_dps2: FloatArray


@dataclass(frozen=True)
class DeckPointTrajectory:
    """One pad's trajectory over a model-scale time grid."""

    pad: str
    t_model_s: FloatArray
    t_full_s: FloatArray
    state: DeckPointState


@dataclass(frozen=True)
class DofPhasors:
    """Per-component complex response phasors for the three DOFs."""

    w_e_rad_s: FloatArray
    roll: ComplexArray
    pitch: ComplexArray
    heave: ComplexArray


class DeckMotionSource(Protocol):
    """The interface every deck-motion model implements (JONSWAP and sinusoid alike)."""

    @property
    def key(self) -> RealizationKey:
        """Return dmf's realization key ``(ss, heading_deg, speed_kn, vessel, seed)``."""
        ...

    @property
    def t_model_window_s(self) -> tuple[float, float]:
        """Usable model-scale span, seconds: ``(lookback, duration)`` (see the class)."""
        ...

    def full_time_s(self, t_model_s: FloatArray) -> FloatArray:
        """Map model-scale seconds to absolute full-scale seconds."""
        ...

    def channels(self, t_full_s: FloatArray) -> MotionChannels:
        """Evaluate the motion channels at absolute full-scale times."""
        ...

    def deck_point(self, t_model_s: FloatArray, pad: str) -> DeckPointTrajectory:
        """Evaluate one pad's model-scale world-frame trajectory."""
        ...


@cache
def load_vessel_cached(name: str) -> Vessel:
    """Load one dmf vessel definition, cached per process."""
    return load_vessel(VESSEL_CONFIG_DIR / f"{name}.yaml")


def dof_phasors(
    components: WaveComponents, vessel: Vessel, heading_deg: float, speed_m_s: float
) -> DofPhasors:
    """Build the per-component response phasors for one realization."""
    w = components.w_rad_s
    w_e = encounter_frequency(w, speed_m_s, heading_deg)
    wave = components.amplitude_m * np.exp(1j * components.phase_rad)
    return DofPhasors(
        w_e_rad_s=w_e,
        roll=dof_transfer("roll", w, w_e, vessel, heading_deg) * wave,
        pitch=dof_transfer("pitch", w, w_e, vessel, heading_deg) * wave,
        heave=dof_transfer("heave", w, w_e, vessel, heading_deg) * wave,
    )


def harmonic_sum(phasors: ComplexArray, w_e_rad_s: FloatArray, t_s: FloatArray) -> FloatArray:
    """Evaluate ``Re(sum_i z_i exp(1j*w_e_i*t))`` for one or more phasor sets."""
    flat_t = np.asarray(t_s, dtype=np.float64).reshape(-1)
    real = np.ascontiguousarray(phasors.real.T)
    imag = np.ascontiguousarray(phasors.imag.T)
    out = np.empty((flat_t.size, real.shape[1]), dtype=np.float64)
    # Chunked over time to bound the (n_samples, n_components) temporary.
    for start in range(0, flat_t.size, TIME_CHUNK):
        stop = min(start + TIME_CHUNK, flat_t.size)
        theta = np.outer(flat_t[start:stop], w_e_rad_s)
        out[start:stop] = np.cos(theta) @ real - np.sin(theta) @ imag
    return out


def harmonic_sum_rows(
    phasors: ComplexArray, w_e_rad_s: FloatArray, t_s: FloatArray, start: int, stop: int
) -> FloatArray:
    """Return rows ``[start, stop)`` of ``harmonic_sum``, bit for bit, evaluating only them."""
    flat_t = np.asarray(t_s, dtype=np.float64).reshape(-1)
    if not 0 <= start <= stop <= flat_t.size:
        raise ValueError(f"rows [{start}, {stop}) outside a grid of {flat_t.size} samples")
    real = np.ascontiguousarray(phasors.real.T)
    imag = np.ascontiguousarray(phasors.imag.T)
    out = np.empty((stop - start, real.shape[1]), dtype=np.float64)
    # The same TIME_CHUNK blocks as harmonic_sum, visited only where they overlap the rows.
    first_block = (start // TIME_CHUNK) * TIME_CHUNK
    for block in range(first_block, stop, TIME_CHUNK):
        block_stop = min(block + TIME_CHUNK, flat_t.size)
        lo, hi = max(start, block), min(stop, block_stop)
        theta = np.outer(flat_t[lo:hi], w_e_rad_s)
        cos_block, sin_block = _rows_workspace(block_stop - block, w_e_rad_s.size)
        cos_block[lo - block : hi - block] = np.cos(theta)
        sin_block[lo - block : hi - block] = np.sin(theta)
        product = cos_block @ real - sin_block @ imag
        out[lo - start : hi - start] = product[lo - block : hi - block]
    return out


#: Reused ``(n_rows, n_components)`` cos/sin operands for ``harmonic_sum_rows``, keyed by shape.
_ROWS_WORKSPACE: dict[tuple[int, int], tuple[FloatArray, FloatArray]] = {}


def _rows_workspace(n_rows: int, n_components: int) -> tuple[FloatArray, FloatArray]:
    """Return the cached cos and sin operands for one block shape, zero-filled on creation."""
    key = (int(n_rows), int(n_components))
    cached = _ROWS_WORKSPACE.get(key)
    if cached is None:
        cached = (np.zeros(key, dtype=np.float64), np.zeros(key, dtype=np.float64))
        _ROWS_WORKSPACE[key] = cached
    return cached


class JonswapDeckMotion:
    """JONSWAP deck motion for one dmf realization, as model-scale deck-point trajectories."""

    def __init__(
        self,
        spec: RealizationSpec,
        sim_cfg: SimConfig,
        scale: FroudeScale,
        pads: PadConfig,
        lookback_full_s: float = 0.0,
    ) -> None:
        if lookback_full_s < 0.0:
            raise ValueError(f"lookback_full_s must be non-negative, got {lookback_full_s}")
        if lookback_full_s >= sim_cfg.duration_s:
            raise ValueError(
                f"lookback_full_s {lookback_full_s} leaves no usable window inside a "
                f"{sim_cfg.duration_s} s record"
            )
        self.spec = spec
        self.sim_cfg = sim_cfg
        self.scale = scale
        self.pads = pads
        self.lookback_full_s = float(lookback_full_s)
        self.vessel = load_vessel_cached(spec.vessel)
        self.speed_m_s = knots_to_m_s(spec.speed_kn)
        sea = self._sea_state(spec.sea_state, sim_cfg)
        # Same seeding as dmf: the second child seeds its IMU noise.
        wave_seq, _imu_seq = realization_seed_sequence(spec).spawn(2)
        self.components = sample_components(
            hs_m=sea.hs_m,
            tp_s=sea.tp_s,
            gamma=sea.gamma,
            n_components=sim_cfg.n_components,
            w_min_rad_s=sim_cfg.w_min_rad_s,
            w_max_rad_s=sim_cfg.w_max_rad_s,
            rng=np.random.default_rng(wave_seq),
            jitter=sim_cfg.jitter_frequencies,
        )
        self._phasors = dof_phasors(self.components, self.vessel, spec.heading_deg, self.speed_m_s)

    @staticmethod
    def _sea_state(name: str, sim_cfg: SimConfig) -> SeaState:
        """Return the named sea state from ``sim_cfg``."""
        for sea in sim_cfg.sea_states:
            if sea.name == name:
                return sea
        known = [sea.name for sea in sim_cfg.sea_states]
        raise ValueError(f"unknown sea state {name!r}, expected one of {known}")

    @property
    def key(self) -> RealizationKey:
        """Return dmf's realization key ``(ss, heading_deg, speed_kn, vessel, seed)``."""
        return realization_key(
            self.spec.sea_state,
            self.spec.heading_deg,
            self.spec.speed_kn,
            self.spec.vessel,
            self.spec.seed,
        )

    @property
    def x_pad_full_m(self) -> float:
        """Longitudinal lever arm of the vessel's length unit, metres full scale (= L)."""
        return float(self.vessel.length_m)

    @property
    def t_model_window_s(self) -> tuple[float, float]:
        """Usable model-scale time span, seconds, as ``(lo, hi)``."""
        return (
            float(self.scale.to_model_time(self.lookback_full_s)),
            float(self.scale.to_model_time(self.sim_cfg.duration_s)),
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
        return np.asarray(self.sim_cfg.spinup_s + self.scale.to_full_time(t_model))

    def _check_record(self, t_full: FloatArray) -> None:
        """Reject full-scale times outside the record."""
        lo = self.sim_cfg.spinup_s - TIME_BOUND_SLACK_S
        hi = self.sim_cfg.spinup_s + self.sim_cfg.duration_s + TIME_BOUND_SLACK_S
        if t_full.size and (float(t_full.min()) < lo or float(t_full.max()) > hi):
            raise ValueError(
                f"full-scale times [{float(t_full.min())}, {float(t_full.max())}] leave the "
                f"record [{self.sim_cfg.spinup_s}, "
                f"{self.sim_cfg.spinup_s + self.sim_cfg.duration_s}]"
            )

    def _angular_acc_phasors(self) -> ComplexArray:
        """Return the roll and pitch acceleration phasors, ``-w_e**2 * z``, radians."""
        return np.stack(
            [
                -(self._phasors.w_e_rad_s**2) * self._phasors.roll,
                -(self._phasors.w_e_rad_s**2) * self._phasors.pitch,
            ]
        )

    @staticmethod
    def _assemble_channels(
        t_full: FloatArray, motion: MotionRecord, angular: FloatArray
    ) -> MotionChannels:
        """Pack dmf's record and the rebuilt angular accelerations into full-scale channels."""
        to_deg = float(np.degrees(1.0))
        return MotionChannels(
            t_full_s=t_full,
            roll_deg=motion.roll_deg,
            pitch_deg=motion.pitch_deg,
            heave_m=motion.heave_m,
            roll_rate_dps=motion.roll_rate_dps,
            pitch_rate_dps=motion.pitch_rate_dps,
            heave_rate_m_s=motion.heave_rate_m_s,
            heave_acc_m_s2=motion.heave_acc_m_s2,
            roll_acc_dps2=angular[:, 0] * to_deg,
            pitch_acc_dps2=angular[:, 1] * to_deg,
        )

    def channels(self, t_full_s: FloatArray) -> MotionChannels:
        """Evaluate the motion channels at absolute full-scale times."""
        t_full = np.asarray(t_full_s, dtype=np.float64)
        self._check_record(t_full)
        motion = synthesize_motion(
            self.components, self.vessel, self.spec.heading_deg, self.speed_m_s, t_full
        )
        angular = harmonic_sum(self._angular_acc_phasors(), self._phasors.w_e_rad_s, t_full)
        return self._assemble_channels(t_full, motion, angular)

    def _pad_trajectory(
        self, ch: MotionChannels, t_model: FloatArray, t_full: FloatArray, pad: str
    ) -> DeckPointTrajectory:
        """Turn full-scale channels into one pad's model-scale trajectory."""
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
            r_pad_m=self.pads.spec(pad).r_pad_full_m(self.vessel.length_m),
        )
        return DeckPointTrajectory(
            pad=pad,
            t_model_s=t_model,
            t_full_s=t_full,
            state=to_model_state(state_full, self.scale),
        )

    def deck_points(
        self, t_model_s: FloatArray, pads: Sequence[str]
    ) -> dict[str, DeckPointTrajectory]:
        """Evaluate several pads' trajectories from a single channel evaluation."""
        t_model = np.asarray(t_model_s, dtype=np.float64)
        t_full = self.full_time_s(t_model)
        ch = self.channels(t_full)
        return {pad: self._pad_trajectory(ch, t_model, t_full, pad) for pad in pads}

    def deck_point(self, t_model_s: FloatArray, pad: str) -> DeckPointTrajectory:
        """Evaluate one pad's world-frame trajectory at model-scale times."""
        return self.deck_points(t_model_s, (pad,))[pad]

    def deck_point_rows(
        self, t_model_s: FloatArray, pad: str, start: int, stop: int
    ) -> DeckPointTrajectory:
        """Evaluate rows ``[start, stop)`` of ``deck_point`` on a grid, bit for bit."""
        t_model_grid = np.asarray(t_model_s, dtype=np.float64).reshape(-1)
        n = t_model_grid.size
        if not 0 <= start < stop <= n:
            raise ValueError(f"rows [{start}, {stop}) outside a grid of {n} samples")
        t_full_grid = self.full_time_s(t_model_grid)
        self._check_record(t_full_grid)
        lo, hi = start, stop
        if hi - lo < MIN_SYNTHESIS_ROWS:
            hi = min(n, lo + MIN_SYNTHESIS_ROWS)
            lo = max(0, hi - MIN_SYNTHESIS_ROWS)
        widened = synthesize_motion(
            self.components,
            self.vessel,
            self.spec.heading_deg,
            self.speed_m_s,
            t_full_grid[lo:hi],
        )
        keep = slice(start - lo, stop - lo)
        motion = MotionRecord(
            t_s=widened.t_s[keep],
            roll_deg=widened.roll_deg[keep],
            pitch_deg=widened.pitch_deg[keep],
            heave_m=widened.heave_m[keep],
            roll_rate_dps=widened.roll_rate_dps[keep],
            pitch_rate_dps=widened.pitch_rate_dps[keep],
            heave_rate_m_s=widened.heave_rate_m_s[keep],
            heave_acc_m_s2=widened.heave_acc_m_s2[keep],
        )
        angular = harmonic_sum_rows(
            self._angular_acc_phasors(), self._phasors.w_e_rad_s, t_full_grid, start, stop
        )
        t_full = t_full_grid[start:stop]
        ch = self._assemble_channels(t_full, motion, angular)
        return self._pad_trajectory(ch, t_model_grid[start:stop], t_full, pad)
