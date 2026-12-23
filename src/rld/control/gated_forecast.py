"""``gated_forecast``: hover above the deck, commit when the forecast touchdown window is quiet."""

from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
from dmf.typedefs import FloatArray

from rld.control.base import ControlSpec, PrivilegedContext
from rld.control.config import GatedForecastConfig, load_gated_forecast
from rld.control.gated import GatedBase
from rld.control.obs_view import ObsView

if TYPE_CHECKING:
    # Type-only: rld.deck.forecast is slow to import.
    from rld.deck.forecast import DeckForecast, ShipMotionFeed

__all__ = [
    "BAND_HI",
    "BAND_LO",
    "BandForecaster",
    "GatedForecast",
    "make_gated_forecast",
    "make_gated_forecast_tcn",
]

#: Column indices of ``lo`` and ``hi`` in a ``DeckForecast`` band.
BAND_LO: int = 0
BAND_HI: int = 2

type _Quantity = Literal["roll_deg", "pitch_deg", "pad_vz_m_s"]

#: The quantities the rule reads from the band, in ``QuiescenceRule.is_quiet`` order.
_QUANTITIES: tuple[_Quantity, _Quantity, _Quantity] = ("roll_deg", "pitch_deg", "pad_vz_m_s")


class BandForecaster(Protocol):
    """What the controller needs from a forecaster (``OnlineForecaster``)."""

    @property
    def interval_levels(self) -> tuple[float, float] | None:
        """The band's quantile levels, or None for a point model."""
        ...

    def forecast(self, feed: "ShipMotionFeed") -> "DeckForecast":
        """Forecast from the feed's current window without moving its clock."""
        ...


class GatedForecast(GatedBase):
    """``gated_forecast``: commit when the forecast band at predicted touchdown is quiet."""

    name = "gated_forecast"
    privileged = False
    needs_motion_feed = True

    def __init__(
        self,
        cfg: GatedForecastConfig,
        spec: ControlSpec,
        *,
        name: str | None = None,
        forecaster: BandForecaster | None = None,
    ) -> None:
        super().__init__(cfg, spec)
        self.gated: GatedForecastConfig = cfg
        if name is not None:
            self.name = name
        self._forecaster: BandForecaster | None = None
        if forecaster is not None:
            self._forecaster = self._checked(forecaster)
        self._feed: ShipMotionFeed | None = None
        self._t0_model_s = 0.0

    def _checked(self, forecaster: BandForecaster) -> BandForecaster:
        """Return the forecaster after checking its band levels against the config."""
        levels = forecaster.interval_levels
        if not self.gated.interval_matches(levels):
            raise ValueError(
                f"{self.name}: config interval {self.gated.interval} but the forecaster's "
                f"band levels are {levels}"
            )
        return forecaster

    @property
    def forecaster(self) -> BandForecaster:
        """The forecaster, loaded from ``cfg.forecaster_dir`` on first access (ORT, CPU)."""
        if self._forecaster is None:
            from rld.deck.forecast import OnlineForecaster

            self._forecaster = self._checked(OnlineForecaster(self.gated.forecaster_dir))
        return self._forecaster

    def reset(
        self,
        seed: int,
        context: PrivilegedContext | None = None,
        motion_feed: "ShipMotionFeed | None" = None,
    ) -> None:
        """Clear per-episode state and take this episode's ship-motion feed."""
        if context is not None:
            raise ValueError(
                f"{self.name} is not privileged and must never receive a PrivilegedContext"
            )
        if motion_feed is None:
            raise ValueError(
                f"{self.name} needs a ShipMotionFeed at every reset (needs_motion_feed=True): "
                "build one with ShipMotionFeed.for_pad(env.motion, env.pad, pads, scale), "
                "reset it to the episode start, and advance it before every act"
            )
        _ = self.forecaster  # load once, before the first act, so act() has no cold start
        self._t0_model_s = float(motion_feed.clock_model_s)
        self._feed = motion_feed
        super().reset(seed, None, None)

    def _check_clock(self, t_s: float) -> None:
        """Raise unless the feed's clock is this step's instant, within half a step."""
        if self._feed is None:
            raise RuntimeError(f"{self.name}: act() before reset(motion_feed=...)")
        expected = self._t0_model_s + t_s
        clock = float(self._feed.clock_model_s)
        if abs(clock - expected) > 0.5 * self.spec.ctrl_dt_s:
            raise RuntimeError(
                f"{self.name}: feed clock {clock:.6f} s but the controller is at t0 + t = "
                f"{expected:.6f} s (model): the runner must call feed.advance_to(t0 + k * "
                "ctrl_dt) exactly once before every act()"
            )

    def _vertical_m_s(self, v: ObsView, t_s: float) -> float:
        """Check the feed's clock, then run ``GatedBase``'s hover-and-commit."""
        self._check_clock(t_s)
        return super()._vertical_m_s(v, t_s)

    def window_times_model_s(self, v: ObsView, t_s: float) -> FloatArray:
        """Return the absolute model times at which the band is sampled."""
        t_td_abs = self._t0_model_s + self.predicted_touchdown_s(v, t_s)
        j = np.arange(self.rule.n_samples, dtype=np.float64)
        return np.asarray(t_td_abs + j * self.rule.spacing_s, dtype=np.float64)

    def _rule_fires(self, v: ObsView, t_s: float) -> bool:
        """Evaluate the quiescence rule on the forecast band at the predicted touchdown."""
        if self._feed is None:
            raise RuntimeError(f"{self.name}: act() before reset(motion_feed=...)")
        times = self.window_times_model_s(v, t_s)
        forecast = self.forecaster.forecast(self._feed)
        if float(times[-1]) > forecast.t_end_model_s:
            return False
        worst = [
            np.maximum(np.abs(band[:, BAND_LO]), np.abs(band[:, BAND_HI]))
            for band in (forecast.band_at(q, times) for q in _QUANTITIES)
        ]
        return self.rule.is_quiet(worst[0], worst[1], worst[2])


def make_gated_forecast(config_path: Path, spec: ControlSpec) -> GatedForecast:
    """Registry factory for ``gated_forecast`` (dmf ``residual_interval``)."""
    return GatedForecast(load_gated_forecast(config_path), spec)


def make_gated_forecast_tcn(config_path: Path, spec: ControlSpec) -> GatedForecast:
    """Registry factory for ``gated_forecast_tcn`` (dmf ``tcn_quantile``)."""
    return GatedForecast(load_gated_forecast(config_path), spec, name="gated_forecast_tcn")
