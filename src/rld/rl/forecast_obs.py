"""The forecast observation block: dmf's point pad forecast at 1/2/3 s full-scale lead."""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
from dmf.typedefs import FloatArray
from gymnasium.spaces import Box
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecNormalize

from rld.config import REPO_ROOT
from rld.control.base import Controller, PrivilegedContext
from rld.deck.config import PadConfig
from rld.deck.scaling import FroudeScale
from rld.envs.observation import OBS_DTYPE
from rld.eval.envs import EvalConfigs
from rld.rl.config import ForecastObsConfig
from rld.rl.policy import LearnedPolicy
from rld.rl.residual import ResidualPolicy
from rld.rl.wrappers import PREPARED_INFO_KEY

if TYPE_CHECKING:
    from rld.deck.forecast import OnlineForecaster, ShipMotionFeed

__all__ = [
    "FORECASTER_ROOT",
    "FORECAST_BLOCK_BOUND",
    "ForecastObsWrapper",
    "ForecastPolicy",
    "ResidualForecastPolicy",
    "block_observation_space",
    "episode_feed",
    "forecast_block",
    "forecaster_dir",
    "load_forecaster",
]

#: Where ``scripts/fit_forecasters.py`` writes the fitted models.
FORECASTER_ROOT: Path = REPO_ROOT / "artifacts" / "dmf"

#: Clip bound of every block entry, metres (``z``) and metres per second (``v_z``), model scale.
FORECAST_BLOCK_BOUND: float = 10.0


def forecaster_dir(name: str) -> Path:
    """Return the fitted model directory of a forecaster name."""
    return (FORECASTER_ROOT / name).resolve()


def load_forecaster(model_dir: Path) -> "OnlineForecaster":
    """Load a fitted forecaster for the landing loop: ORT, CPU, one thread."""
    from rld.deck.forecast import OnlineForecaster  # heavy (torch, ORT): only where used

    return OnlineForecaster(model_dir)


def forecast_block(
    forecaster: "OnlineForecaster", feed: "ShipMotionFeed", leads_full_s: Sequence[float]
) -> FloatArray:
    """Return the forecast observation block at the feed's clock -- the one shared function."""
    from rld.deck.forecast import leads_full_s as point_leads

    block = point_leads(forecaster.forecast(feed), tuple(leads_full_s)).reshape(-1)
    if not np.all(np.isfinite(block)):
        raise ValueError(f"non-finite forecast block {block}")
    out: FloatArray = np.clip(block, -FORECAST_BLOCK_BOUND, FORECAST_BLOCK_BOUND).astype(OBS_DTYPE)
    return out


def block_observation_space(base: Box, block_size: int) -> Box:
    """Return the environment's observation box with the forecast block appended."""
    bound = np.full(block_size, FORECAST_BLOCK_BOUND, dtype=OBS_DTYPE)
    low = np.concatenate([np.asarray(base.low, dtype=OBS_DTYPE), -bound])
    high = np.concatenate([np.asarray(base.high, dtype=OBS_DTYPE), bound])
    return Box(low=low, high=high, dtype=OBS_DTYPE)


def episode_feed(landing: Any, pads: PadConfig, scale: FroudeScale) -> "ShipMotionFeed":
    """Build the current episode's feed from a landing env just after ``reset``, clock at t0."""
    from rld.deck.forecast import ShipMotionFeed

    t0 = float(landing.record.t0_model_s)
    feed = ShipMotionFeed.for_pad(landing.motion, landing.pad, pads, scale)
    arm_model_m = float(scale.length(np.asarray(feed.r_pad_full_m[0], dtype=np.float64)))
    if not np.isclose(arm_model_m, float(landing.pad_offset_m[0]), rtol=1e-12, atol=1e-12):
        raise RuntimeError(
            f"feed lever arm {arm_model_m} m != env pad lever arm {landing.pad_offset_m[0]} m"
        )
    feed.reset(t0)
    if feed.clock_model_s != t0:
        raise RuntimeError(f"feed clock {feed.clock_model_s!r} != t0 {t0!r} after reset")
    return feed


class ForecastObsWrapper(gym.Wrapper[FloatArray, FloatArray, FloatArray, FloatArray]):
    """Training-side forecast block: every observation gains ``forecast_block``."""

    def __init__(
        self,
        env: gym.Env[FloatArray, FloatArray],
        cfgs: EvalConfigs,
        fc: ForecastObsConfig,
        forecaster: "OnlineForecaster | None" = None,
    ) -> None:
        super().__init__(env)
        self.leads_full_s = tuple(fc.leads_full_s)
        self.forecaster = (
            forecaster if forecaster is not None else load_forecaster(forecaster_dir(fc.forecaster))
        )
        self._pads = cfgs.pads
        self._scale = cfgs.scaling.froude_scale()
        base_space = env.observation_space
        if not isinstance(base_space, Box):
            raise TypeError(f"expected a Box observation space, got {base_space}")
        self.observation_space = block_observation_space(base_space, fc.block_size)
        self._feed: ShipMotionFeed | None = None
        self._t0 = 0.0

    @property
    def feed(self) -> "ShipMotionFeed":
        """This episode's feed (tests)."""
        if self._feed is None:
            raise RuntimeError("ForecastObsWrapper: no episode started")
        return self._feed

    def _augment(self, obs: FloatArray) -> FloatArray:
        """Advance the feed to the env's control time and append the block."""
        landing: Any = self.env.unwrapped
        feed = self.feed
        dt = float(landing.cfg.ctrl_dt_s)
        k = int(landing.record.steps)
        t_ctrl = self._t0 + k * dt
        feed.advance_to(t_ctrl)
        if feed.clock_model_s != t_ctrl:
            raise RuntimeError(f"feed clock {feed.clock_model_s!r} != control time {t_ctrl!r}")
        block = forecast_block(self.forecaster, feed, self.leads_full_s)
        return np.concatenate([np.asarray(obs, dtype=OBS_DTYPE).reshape(-1), block])

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[FloatArray, dict[str, Any]]:
        """Reset the env, take (or build) this episode's feed at ``t0``, return 31 entries."""
        obs, info = self.env.reset(seed=seed, options=options)
        info = dict(info)
        landing: Any = self.env.unwrapped
        prepared = info.pop(PREPARED_INFO_KEY, None)
        t0 = float(landing.record.t0_model_s)
        if prepared is None:
            prepared = episode_feed(landing, self._pads, self._scale)
        elif prepared.source is not landing.motion or prepared.clock_model_s != t0:
            raise RuntimeError("the prepared ship-motion feed is not the flying episode's")
        self._feed = prepared
        self._t0 = t0
        return self._augment(obs), info

    def step(self, action: FloatArray) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        """Step the env and append the block at the new control time."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._augment(obs), float(reward), bool(terminated), bool(truncated), info


class ForecastPolicy(LearnedPolicy):
    """Evaluation-side forecast block: ``pi`` reads ``[o, forecast_block(feed)]``."""

    needs_motion_feed: bool = True

    def __init__(
        self,
        name: str,
        model: BaseAlgorithm,
        normalizer: VecNormalize | None,
        run_dir: Path,
        checkpoint: Path,
        steps: int,
        *,
        forecaster_dir: Path,
        leads_full_s: Sequence[float],
        forecaster: "OnlineForecaster | None" = None,
    ) -> None:
        super().__init__(name, model, normalizer, run_dir, checkpoint, steps)
        self._setup_forecast(forecaster_dir, leads_full_s, forecaster)

    def _setup_forecast(
        self,
        model_dir: Path,
        leads_full_s: Sequence[float],
        forecaster: "OnlineForecaster | None",
    ) -> None:
        """Attach the forecaster's location (shared with the combined class)."""
        self.forecaster_dir = Path(model_dir)
        self.leads_full_s = tuple(float(x) for x in leads_full_s)
        self._forecaster = forecaster
        self._feed: ShipMotionFeed | None = None

    @property
    def forecaster(self) -> "OnlineForecaster":
        """The forecaster, loaded on first use (ORT, CPU, one thread)."""
        if self._forecaster is None:
            self._forecaster = load_forecaster(self.forecaster_dir)
        return self._forecaster

    def reset(
        self,
        seed: int,
        context: PrivilegedContext | None = None,
        motion_feed: "ShipMotionFeed | None" = None,
    ) -> None:
        """Take this episode's feed (required), then the parent's reset without it."""
        if motion_feed is None:
            raise ValueError(
                f"{self.name} reads the forecast block and needs a ShipMotionFeed at every "
                "reset (needs_motion_feed=True)"
            )
        super().reset(seed, context, None)
        _ = self.forecaster  # load before the first act, not inside the timed loop
        self._feed = motion_feed

    def policy_input(self, obs: FloatArray) -> FloatArray:
        """Return ``[obs, forecast_block(feed)]``, float32, at the feed's (runner's) clock."""
        if self._feed is None:
            raise RuntimeError(f"{self.name}: act() before reset(motion_feed=...)")
        block = forecast_block(self.forecaster, self._feed, self.leads_full_s)
        return np.concatenate([super().policy_input(obs), block])


class ResidualForecastPolicy(ForecastPolicy, ResidualPolicy):
    """``residual_ppo_forecast`` at evaluation: residual action, forecast-block input."""

    def __init__(
        self,
        name: str,
        model: BaseAlgorithm,
        normalizer: VecNormalize | None,
        run_dir: Path,
        checkpoint: Path,
        steps: int,
        *,
        base: Controller,
        alpha: float,
        forecaster_dir: Path,
        leads_full_s: Sequence[float],
        forecaster: "OnlineForecaster | None" = None,
    ) -> None:
        LearnedPolicy.__init__(self, name, model, normalizer, run_dir, checkpoint, steps)
        self._setup_residual(base, alpha)
        self._setup_forecast(forecaster_dir, leads_full_s, forecaster)
