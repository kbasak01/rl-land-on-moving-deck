"""Online dmf forecasting for the landing loop: causal feed, CPU forecaster, pad bands."""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from dmf.deploy.export_onnx import INPUT_NAME
from dmf.typedefs import FloatArray

from rld.deck.bridge import FORECAST_CHANNELS, DeckMotionSource, MotionChannels, load_vessel_cached
from rld.deck.config import PadConfig
from rld.deck.scaling import FroudeScale

__all__ = [
    "BAND",
    "CONFORMAL_FILE",
    "DEFAULT_LEADS_FULL_S",
    "HI",
    "INTERVAL_LEVELS",
    "LO",
    "POINT",
    "DeckForecast",
    "OnlineForecaster",
    "ShipMotionFeed",
    "forecast_from_channels",
    "leads_full_s",
    "calibrate_band",
    "pad_vertical_band",
]

#: Band column order on every ``(..., 3)`` array here.
BAND: tuple[str, str, str] = ("lo", "point", "hi")
LO, POINT, HI = 0, 1, 2

#: The band a quantile model reports: its 5 % and 95 % fan members (dmf's 90 % interval, read off
#: the fan, never interpolated).
INTERVAL_LEVELS: tuple[float, float] = (0.05, 0.95)

#: The observation block's leads, seconds full scale (0.2 / 0.4 / 0.6 s model).
DEFAULT_LEADS_FULL_S: tuple[float, ...] = (1.0, 2.0, 3.0)


#: File holding the per-pad, per-lead conformal factors of an interval model.
CONFORMAL_FILE: str = "conformal_padvz.npz"

#: Tolerance when matching a feed's pad (fraction of vessel length) to a calibrated pad.
_PAD_FRAC_TOL: float = 1e-9

#: ``|pitch|`` above which the monotonicity of ``sin`` and the positivity of ``cos`` used by the
#: band no longer hold, degrees.
_PITCH_LIMIT_DEG: float = 89.0


def _six(ch: MotionChannels) -> FloatArray:
    """Stack dmf's six forecast channels, in ``FORECAST_CHANNELS`` order, shape ``(n, 6)``."""
    return np.stack(
        [
            ch.roll_deg,
            ch.pitch_deg,
            ch.heave_m,
            ch.roll_rate_dps,
            ch.pitch_rate_dps,
            ch.heave_rate_m_s,
        ],
        axis=-1,
    ).astype(np.float64)


def _centreline_x(r_pad_full_m: Sequence[float]) -> float:
    """Return a centreline pad's signed x lever arm, metres full scale, or raise."""
    x, y, z = (float(v) for v in r_pad_full_m)
    if y != 0.0 or z != 0.0:
        raise ValueError(
            f"the forecast pad band is derived for a centreline pad (y = z = 0); got "
            f"r_pad_full_m = {tuple(r_pad_full_m)}"
        )
    return x


class ShipMotionFeed:
    """Causal, clock-gated history of dmf's six clean channels, full scale, 10 Hz."""

    def __init__(
        self,
        source: DeckMotionSource,
        r_pad_full_m: Sequence[float],
        scale: FroudeScale,
        *,
        fs_full_hz: float = 10.0,
        lookback_samples: int = 200,
    ) -> None:
        if fs_full_hz <= 0.0 or lookback_samples < 1:
            raise ValueError(f"bad grid: {fs_full_hz} Hz, {lookback_samples} samples")
        self.source = source
        self.r_pad_full_m: tuple[float, float, float] = (
            _centreline_x(r_pad_full_m),
            0.0,
            0.0,
        )
        self.scale = scale
        self.fs_full_hz = float(fs_full_hz)
        self.lookback_samples = int(lookback_samples)
        #: The pad's x lever arm as a fraction of the vessel length (-0.4 aft, 0 CG), or None when
        #: the source's vessel has no dmf config (the static test deck).
        self.pad_frac: float | None = None
        try:
            length_full_m = float(load_vessel_cached(str(source.key[3])).length_m)
        except FileNotFoundError:
            length_full_m = 0.0
        if length_full_m > 0.0:
            self.pad_frac = self.r_pad_full_m[0] / length_full_m
        source_scale = getattr(source, "scale", None)
        if isinstance(source_scale, FroudeScale) and source_scale.lam != scale.lam:
            raise ValueError(f"source lam {source_scale.lam} != feed lam {scale.lam}")
        probe = np.asarray(source.full_time_s(np.array([0.0, 1.0, 2.0])), dtype=np.float64)
        self._full_at_model_zero = float(probe[0])
        self._full_per_model = float(probe[1] - probe[0])
        if self._full_per_model <= 0.0 or not math.isclose(
            float(probe[2] - probe[1]), self._full_per_model, rel_tol=1e-12
        ):
            raise ValueError("source.full_time_s must be affine and increasing in model time")
        self._buffer: FloatArray = np.full((self.lookback_samples, 6), np.nan)
        self._head = 0
        self._k_last: int | None = None
        self._clock_model_s: float | None = None
        self._clock_full_s: float | None = None

    @classmethod
    def for_pad(
        cls,
        source: DeckMotionSource,
        pad: str,
        pads: PadConfig,
        scale: FroudeScale,
        **kwargs: Any,
    ) -> "ShipMotionFeed":
        """Build a feed for a named pad of the source's vessel."""
        length_full_m = float(load_vessel_cached(str(source.key[3])).length_m)
        return cls(source, pads.spec(pad).r_pad_full_m(length_full_m), scale, **kwargs)

    def _last_k(self, t_full_s: float) -> int:
        """Return the largest grid index ``k`` with ``k / fs <= t_full_s`` (exact)."""
        k = math.floor(t_full_s * self.fs_full_hz)
        while (k + 1) / self.fs_full_hz <= t_full_s:
            k += 1
        while k / self.fs_full_hz > t_full_s:
            k -= 1
        return k

    def _grid_times(self, k_first: int, k_last: int) -> FloatArray:
        """Return ``k / fs`` for ``k`` in ``[k_first, k_last]``, seconds full scale."""
        return np.arange(k_first, k_last + 1, dtype=np.float64) / self.fs_full_hz

    def _to_full(self, t_model_s: float) -> float:
        """Map model seconds to the source's absolute full-scale seconds."""
        return float(np.asarray(self.source.full_time_s(np.array([float(t_model_s)])))[0])

    def reset(self, t0_model_s: float) -> None:
        """Start an episode: set the clock to ``t0`` and fill the lookback from before it."""
        self._clock_model_s = float(t0_model_s)
        self._clock_full_s = self._to_full(t0_model_s)
        k_now = self._last_k(self._clock_full_s)
        self._buffer = self._samples(k_now - self.lookback_samples + 1, k_now)
        self._head = 0
        self._k_last = k_now

    def _samples(self, k_first: int, k_last: int) -> FloatArray:
        """Evaluate grid samples ``k_first..k_last``, one source call per sample."""
        times = self._grid_times(k_first, k_last)
        return np.concatenate([self.query_channels(times[i : i + 1]) for i in range(times.size)])

    def advance_to(self, t_model_s: float) -> None:
        """Move the clock forward and append every grid sample that has become past."""
        if self._clock_model_s is None or self._k_last is None:
            raise RuntimeError("ShipMotionFeed.advance_to called before reset")
        if t_model_s < self._clock_model_s:
            raise ValueError(
                f"clock cannot run backwards: {t_model_s} s < {self._clock_model_s} s (model)"
            )
        self._clock_model_s = float(t_model_s)
        self._clock_full_s = self._to_full(t_model_s)
        k_now = self._last_k(self._clock_full_s)
        if k_now <= self._k_last:
            return
        n_new = k_now - self._k_last
        if n_new >= self.lookback_samples:
            self._buffer = self._samples(k_now - self.lookback_samples + 1, k_now)
            self._head = 0
        else:
            for row in self._samples(self._k_last + 1, k_now):
                self._buffer[self._head] = row
                self._head = (self._head + 1) % self.lookback_samples
        self._k_last = k_now

    def query_channels(self, t_full_s: FloatArray) -> FloatArray:
        """Read the six channels at past full-scale times -- the feed's only source read."""
        if self._clock_full_s is None:
            raise RuntimeError("ShipMotionFeed read before reset")
        t = np.atleast_1d(np.asarray(t_full_s, dtype=np.float64))
        if t.size and float(t.max()) > self._clock_full_s:
            raise ValueError(
                f"causality: requested t_full = {float(t.max())!r} s is ahead of the clock "
                f"{self._clock_full_s!r} s (full scale)"
            )
        return _six(self.source.channels(t))

    def window(self) -> FloatArray:
        """Return the current lookback, oldest first, as a copy."""
        if self._k_last is None:
            raise RuntimeError("ShipMotionFeed read before reset")
        return np.concatenate((self._buffer[self._head :], self._buffer[: self._head]), axis=0)

    @property
    def clock_model_s(self) -> float:
        """The runner's clock, seconds model scale."""
        if self._clock_model_s is None:
            raise RuntimeError("ShipMotionFeed read before reset")
        return self._clock_model_s

    @property
    def clock_full_s(self) -> float:
        """The runner's clock, absolute seconds full scale."""
        if self._clock_full_s is None:
            raise RuntimeError("ShipMotionFeed read before reset")
        return self._clock_full_s

    @property
    def origin_index(self) -> int:
        """Absolute grid index ``k`` of the latest sample at or before the clock."""
        if self._k_last is None:
            raise RuntimeError("ShipMotionFeed read before reset")
        return self._k_last

    @property
    def t_origin_full_s(self) -> float:
        """Forecast origin ``k / fs``, absolute seconds full scale."""
        return self.origin_index / self.fs_full_hz

    @property
    def t_origin_model_s(self) -> float:
        """Forecast origin, seconds model scale (``<=`` the clock)."""
        return (self.t_origin_full_s - self._full_at_model_zero) / self._full_per_model

    @property
    def full_s_per_model_s(self) -> float:
        """Full-scale seconds per model second (``1 / sqrt(lam)`` = 5 at ``lam = 1/25``)."""
        return self._full_per_model

    @property
    def window_times_full_s(self) -> FloatArray:
        """Absolute full-scale times of ``window``'s rows, seconds, oldest first."""
        k = self.origin_index
        return self._grid_times(k - self.lookback_samples + 1, k)


@dataclass(frozen=True)
class DeckForecast:
    """One forecast from one origin, model units for the pad, with its full-scale source."""

    model: str
    interval_levels: tuple[float, float] | None
    t_origin_model_s: float
    t_origin_full_s: float
    lead_model_s: FloatArray
    lead_full_s: FloatArray
    roll_deg: FloatArray
    pitch_deg: FloatArray
    pad_z_m: FloatArray
    pad_vz_m_s: FloatArray
    channels_full: FloatArray
    origin_channels_full: FloatArray
    r_pad_full_m: tuple[float, float, float]
    lam: float

    @property
    def t_model_s(self) -> FloatArray:
        """Absolute model time of each lead, seconds model scale, ``(H,)``."""
        return self.t_origin_model_s + self.lead_model_s

    @property
    def t_end_model_s(self) -> float:
        """Last forecast instant, seconds model scale (origin + 3.0 s at 1/25)."""
        return float(self.t_origin_model_s + self.lead_model_s[-1])

    def band_at(
        self,
        quantity: Literal["roll_deg", "pitch_deg", "pad_z_m", "pad_vz_m_s"],
        t_model_s: FloatArray,
    ) -> FloatArray:
        """Linearly interpolate one quantity's band at arbitrary model times."""
        t = np.atleast_1d(np.asarray(t_model_s, dtype=np.float64))
        grid = np.concatenate(([self.t_origin_model_s], self.t_model_s))
        if t.size and (float(t.min()) < grid[0] or float(t.max()) > grid[-1]):
            raise ValueError(
                f"times [{float(t.min())}, {float(t.max())}] s (model) leave the forecast "
                f"span [{grid[0]}, {grid[-1]}]"
            )
        band = getattr(self, quantity)
        origin = self._origin_value(quantity)
        values = np.concatenate((np.full((1, 3), origin), band), axis=0)
        return np.stack([np.interp(t, grid, values[:, i]) for i in range(3)], axis=-1)

    def _origin_value(self, quantity: str) -> float:
        """Return the observed value of ``quantity`` at the origin, model units."""
        ch = self.origin_channels_full
        if quantity == "roll_deg":
            return float(ch[0])
        if quantity == "pitch_deg":
            return float(ch[1])
        band = np.broadcast_to(ch[None, :, None], (1, 6, 3))
        z_full, vz_full = pad_vertical_band(band, self.r_pad_full_m[0])
        scale = FroudeScale(lam=self.lam)
        if quantity == "pad_z_m":
            return float(scale.length(z_full[0, POINT]))
        return float(scale.velocity(vz_full[0, POINT]))


def pad_vertical_band(
    channels_band_full: FloatArray, x_pad_full_m: float
) -> tuple[FloatArray, FloatArray]:
    """Map channel bands to the exact band of a centreline pad's ``z`` and ``v_z``."""
    band = np.asarray(channels_band_full, dtype=np.float64)
    heave, pitch_deg = band[..., 2, :], band[..., 1, :]
    q_deg, heave_rate = band[..., 4, :], band[..., 5, :]
    if np.any(np.abs(pitch_deg) >= _PITCH_LIMIT_DEG):
        raise ValueError("pitch band reaches +-89 deg; the pad band's monotonicity fails")
    x = float(x_pad_full_m)
    p = np.radians(pitch_deg)
    q = np.radians(q_deg)
    lo, pt, hi = LO, POINT, HI

    s_lo, s_hi = x * np.sin(p[..., lo]), x * np.sin(p[..., hi])
    z = np.stack(
        [
            heave[..., lo] + np.minimum(s_lo, s_hi),
            heave[..., pt] + x * np.sin(p[..., pt]),
            heave[..., hi] + np.maximum(s_lo, s_hi),
        ],
        axis=-1,
    )

    c_a, c_b = np.cos(p[..., lo]), np.cos(p[..., hi])
    straddles = (p[..., lo] <= 0.0) & (p[..., hi] >= 0.0)
    c_min = np.minimum(c_a, c_b)
    c_max = np.where(straddles, 1.0, np.maximum(c_a, c_b))
    a_1, a_2 = x * q[..., lo], x * q[..., hi]
    a_min, a_max = np.minimum(a_1, a_2), np.maximum(a_1, a_2)
    corners = np.stack([a_min * c_min, a_min * c_max, a_max * c_min, a_max * c_max], axis=-1)
    vz = np.stack(
        [
            heave_rate[..., lo] + corners.min(axis=-1),
            heave_rate[..., pt] + (x * q[..., pt]) * np.cos(p[..., pt]),
            heave_rate[..., hi] + corners.max(axis=-1),
        ],
        axis=-1,
    )
    return z, vz


def calibrate_band(box: FloatArray, gamma: FloatArray) -> FloatArray:
    """Rescale a ``[lo, point, hi]`` band's two half-widths about its point."""
    band = np.asarray(box, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64)
    if g.shape != band.shape[-2:-1] or not np.all(np.isfinite(g)) or np.any(g <= 0.0):
        raise ValueError(f"gamma {g.shape} must be positive, finite, one per lead")
    shrink = 1.0 - g  # broadcasts over the leading axes of the (..., H) slices
    lo = band[..., LO] + shrink * (band[..., POINT] - band[..., LO])
    hi = band[..., HI] - shrink * (band[..., HI] - band[..., POINT])
    return np.stack([lo, band[..., POINT], hi], axis=-1)


def forecast_from_channels(
    channels_band_full: FloatArray,
    *,
    origin_channels_full: FloatArray,
    t_origin_full_s: float,
    t_origin_model_s: float,
    full_s_per_model_s: float,
    fs_full_hz: float,
    r_pad_full_m: Sequence[float],
    scale: FroudeScale,
    model: str,
    interval_levels: tuple[float, float] | None,
) -> DeckForecast:
    """Assemble a ``DeckForecast`` from full-scale channel bands."""
    band = np.asarray(channels_band_full, dtype=np.float64)
    arm = (_centreline_x(r_pad_full_m), 0.0, 0.0)
    z_full, vz_full = pad_vertical_band(band, arm[0])
    n_leads = band.shape[0]
    lead_full = np.arange(1, n_leads + 1, dtype=np.float64) / fs_full_hz
    return DeckForecast(
        model=model,
        interval_levels=interval_levels,
        t_origin_model_s=float(t_origin_model_s),
        t_origin_full_s=float(t_origin_full_s),
        lead_model_s=lead_full / full_s_per_model_s,
        lead_full_s=lead_full,
        roll_deg=scale.angle(band[:, 0, :]),
        pitch_deg=scale.angle(band[:, 1, :]),
        pad_z_m=scale.length(z_full),
        pad_vz_m_s=scale.velocity(vz_full),
        channels_full=band,
        origin_channels_full=np.asarray(origin_channels_full, dtype=np.float64).copy(),
        r_pad_full_m=arm,
        lam=scale.lam,
    )


class OnlineForecaster:
    """One fitted dmf model, run on one window at a time on the CPU."""

    def __init__(
        self,
        model_dir: Path,
        *,
        intra_op_threads: int = 1,
    ) -> None:
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        self.meta: dict[str, Any] = json.loads(
            (self.model_dir / "meta.json").read_text(encoding="utf-8")
        )
        with np.load(self.model_dir / "norm_stats.npz", allow_pickle=False) as stats:
            channels = tuple(str(c) for c in stats["channels"].tolist())
            scale = np.asarray(stats["scale"], dtype=np.float64)
        if channels != FORECAST_CHANNELS or tuple(self.meta["input_channels"]) != channels:
            raise ValueError(f"model channels {channels} are not {FORECAST_CHANNELS}")
        self.scale_full: FloatArray = scale
        self.head: str = str(self.meta["head"])
        self.quantiles: tuple[float, ...] = tuple(float(q) for q in self.meta["quantiles"])
        self.lookback = int(self.meta["lookback"])
        self.max_horizon = int(self.meta["max_horizon"])
        self.fs_full_hz = float(self.meta["fs_hz"])
        self._level_index: tuple[int, int, int] | None = None
        if self.head == "quantile":
            self._level_index = (
                self._index(INTERVAL_LEVELS[0]),
                self._index(0.5),
                self._index(INTERVAL_LEVELS[1]),
            )
        elif self.head != "point":
            raise ValueError(f"unsupported head {self.head!r}")
        self._gammas: dict[str, tuple[float, FloatArray]] = {}
        if self.head == "quantile" and (self.model_dir / CONFORMAL_FILE).is_file():
            with np.load(self.model_dir / CONFORMAL_FILE, allow_pickle=False) as data:
                for pad in (str(p) for p in data["pads"].tolist()):
                    self._gammas[pad] = (
                        float(data[f"x_frac_{pad}"]),
                        np.asarray(data[f"gamma_{pad}"], dtype=np.float64),
                    )
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(intra_op_threads)
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(
            str(self.model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    @property
    def name(self) -> str:
        """Artifact name, e.g. ``"tcn_quantile"``."""
        return str(self.meta["model"])

    @property
    def interval_levels(self) -> tuple[float, float] | None:
        """``(0.05, 0.95)`` for a quantile model, None for a point model."""
        return INTERVAL_LEVELS if self.head == "quantile" else None

    def _index(self, level: float) -> int:
        """Return the fan index of a quantile level (exact match, never interpolated)."""
        for i, q in enumerate(self.quantiles):
            if abs(q - level) <= 1e-9:
                return i
        raise ValueError(f"level {level} not in the fan {self.quantiles}")

    def normalise(self, windows_full: FloatArray) -> tuple[np.ndarray, FloatArray]:
        """Apply dmf's input pipeline: float32 storage cast, per-window de-mean, train scale."""
        raw = np.asarray(windows_full, dtype=np.float32).astype(np.float64)
        mean = raw.mean(axis=1, keepdims=True)
        x = ((raw - mean) / self.scale_full[None, None, :]).astype(np.float32)
        return x, mean

    def run_normalised(self, x: np.ndarray) -> np.ndarray:
        """Run the model on normalised windows."""
        batch = np.ascontiguousarray(x, dtype=np.float32)
        (out,) = self._session.run(None, {INPUT_NAME: batch})
        return np.asarray(out)

    def predict_windows(self, windows_full: FloatArray) -> FloatArray:
        """Forecast a batch of windows into full-scale channel bands."""
        x, mean = self.normalise(windows_full)
        raw = self.run_normalised(x).astype(np.float64)
        if self._level_index is not None:
            raw = raw[..., list(self._level_index)]
        else:
            raw = np.repeat(raw[..., None], 3, axis=-1)
        return raw * self.scale_full[None, None, :, None] + mean[..., None]

    def pad_vz_gamma(self, pad_frac: float | None) -> FloatArray:
        """Return the per-lead conformal factors for a pad, identified by its lever arm."""
        if self.head != "quantile":
            raise ValueError(f"{self.name} is a point model; it has no pad-v_z band")
        for frac, gamma in self._gammas.values():
            if pad_frac is not None and abs(frac - pad_frac) <= _PAD_FRAC_TOL:
                return gamma
        raise ValueError(
            f"{self.name} has no pad-velocity calibration for a pad at x = {pad_frac} L; "
            "refit it with scripts/fit_forecasters.py"
        )

    def forecast(self, feed: ShipMotionFeed) -> DeckForecast:
        """Forecast from the feed's current window."""
        gamma = self.pad_vz_gamma(feed.pad_frac) if self.head == "quantile" else None
        window = feed.window()
        band = self.predict_windows(window[None])[0]
        raw = forecast_from_channels(
            band,
            origin_channels_full=window[-1],
            t_origin_full_s=feed.t_origin_full_s,
            t_origin_model_s=feed.t_origin_model_s,
            full_s_per_model_s=feed.full_s_per_model_s,
            fs_full_hz=self.fs_full_hz,
            r_pad_full_m=feed.r_pad_full_m,
            scale=feed.scale,
            model=self.name,
            interval_levels=self.interval_levels,
        )
        if gamma is None:
            return raw
        return replace(
            raw,
            pad_vz_m_s=calibrate_band(raw.pad_vz_m_s, gamma),
        )


def leads_full_s(
    forecast: DeckForecast, leads_s: Sequence[float] = DEFAULT_LEADS_FULL_S
) -> FloatArray:
    """Return the point pad ``z`` and ``v_z`` at full-scale leads that lie on the grid."""
    fs = 1.0 / float(forecast.lead_full_s[0])
    rows = []
    for lead in leads_s:
        j = round(float(lead) * fs)
        if not 1 <= j <= forecast.lead_full_s.size or abs(j / fs - float(lead)) > 1e-9:
            raise ValueError(f"lead {lead} s (full) is not on the forecast grid")
        rows.append((forecast.pad_z_m[j - 1, POINT], forecast.pad_vz_m_s[j - 1, POINT]))
    return np.asarray(rows, dtype=np.float64)
