"""The controller contract, the environment facts a controller may know, and the oracle's feed."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
from dmf.data.splits import RealizationKey
from dmf.typedefs import FloatArray

from rld.deck.config import SCALING_CONFIG, load_scaling
from rld.deck.scaling import FroudeScale
from rld.envs.config import (
    LANDING_CONFIG,
    OBSERVATION_CONFIG,
    LandingConfig,
    ObservationConfig,
    load_landing,
    load_observation,
)
from rld.envs.platform import build_trajectory

if TYPE_CHECKING:
    # Type-only: rld.deck.forecast is slow to import.
    from rld.deck.forecast import ShipMotionFeed
    from rld.envs.landing_env import DeckLandingAviary

__all__ = [
    "ControlSpec",
    "Controller",
    "DeckWindow",
    "PrivilegedContext",
    "StepClock",
    "reject_motion_feed",
]


@dataclass(frozen=True)
class ControlSpec:
    """What a controller is allowed to know about the environment it flies in."""

    landing: LandingConfig
    observation: ObservationConfig
    scale: FroudeScale

    @classmethod
    def committed(cls) -> "ControlSpec":
        """Load the default configs."""
        return cls(
            landing=load_landing(LANDING_CONFIG),
            observation=load_observation(OBSERVATION_CONFIG),
            scale=load_scaling(SCALING_CONFIG).froude_scale(),
        )

    @property
    def ctrl_dt_s(self) -> float:
        """Control period, seconds model scale (1/30 s)."""
        return self.landing.ctrl_dt_s


@dataclass(frozen=True)
class DeckWindow:
    """Samples of the true deck-point trajectory, for the oracle's commit rule."""

    t_episode_s: FloatArray
    roll_deg: FloatArray
    pitch_deg: FloatArray
    pad_vz_m_s: FloatArray
    normal: FloatArray
    complete: bool


def _frozen(array: FloatArray) -> FloatArray:
    """Return a read-only float64 copy."""
    out = np.array(array, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class PrivilegedContext:
    """The true deck-point trajectory of one episode, read-only."""

    t0_model_s: float
    physics_dt_s: float
    t_episode_s: FloatArray
    position_m: FloatArray
    velocity_m_s: FloatArray
    roll_deg: FloatArray
    pitch_deg: FloatArray
    normal: FloatArray
    realization_key: RealizationKey

    @classmethod
    def from_env(cls, env: "DeckLandingAviary") -> "PrivilegedContext":
        """Rebuild the current episode's trajectory from the environment's public state."""
        cfg = env.cfg
        t0 = float(env.record.t0_model_s)
        grid = np.asarray(
            t0 + np.arange(cfg.n_physics_samples) * cfg.physics_dt_s, dtype=np.float64
        )
        traj = build_trajectory(env.motion, env.pad, cfg.platform, grid, env.pad_offset_m)
        euler = np.asarray(traj.state.euler_xyz_rad, dtype=np.float64)
        return cls(
            t0_model_s=t0,
            physics_dt_s=float(cfg.physics_dt_s),
            t_episode_s=_frozen(
                np.arange(cfg.n_physics_samples, dtype=np.float64) * float(cfg.physics_dt_s)
            ),
            position_m=_frozen(traj.position_m),
            velocity_m_s=_frozen(traj.state.velocity_m_s),
            roll_deg=_frozen(np.asarray(np.degrees(euler[:, 0]), dtype=np.float64)),
            pitch_deg=_frozen(np.asarray(-np.degrees(euler[:, 1]), dtype=np.float64)),
            normal=_frozen(traj.state.normal),
            realization_key=env.motion.key,
        )

    def __len__(self) -> int:
        return int(self.t_episode_s.size)

    def index_at(self, t_episode_s: float) -> int:
        """Return the first sample at or after an episode time."""
        index = int(np.ceil(t_episode_s / self.physics_dt_s - 1e-9))
        return min(max(index, 0), len(self))

    def window(self, t_start_s: float, n_samples: int, stride: int = 1) -> DeckWindow:
        """Return ``n_samples`` deck samples, ``stride`` physics samples apart, from a time."""
        if stride < 1 or n_samples < 1:
            raise ValueError(f"stride and n_samples must be positive, got {stride}, {n_samples}")
        start = self.index_at(t_start_s)
        index = start + int(stride) * np.arange(int(n_samples))
        index = index[index < len(self)]
        return DeckWindow(
            t_episode_s=self.t_episode_s[index],
            roll_deg=self.roll_deg[index],
            pitch_deg=self.pitch_deg[index],
            pad_vz_m_s=self.velocity_m_s[index, 2],
            normal=self.normal[index],
            complete=index.size == int(n_samples),
        )


@dataclass
class StepClock:
    """Episode time for a controller, from its own ``act`` count, cross-checked."""

    ctrl_dt_s: float
    episode_len_s: float
    steps: int = field(default=0)

    def reset(self) -> None:
        """Start a new episode at ``t = 0``."""
        self.steps = 0

    def tick(self, time_fraction: float) -> float:
        """Return the time of the observation being acted on, and advance."""
        t = self.steps * self.ctrl_dt_s
        if time_fraction < 1.0 - 1e-6:
            observed = float(time_fraction) * self.episode_len_s
            if abs(observed - t) > 0.5 * self.ctrl_dt_s:
                raise RuntimeError(
                    f"controller clock at {t:.4f} s but the observation says {observed:.4f} s: "
                    "reset() must follow every env.reset and act() must run once per step"
                )
        self.steps += 1
        return t


def reject_motion_feed(name: str, motion_feed: "ShipMotionFeed | None") -> None:
    """Raise if a controller that does not consume the ship-motion feed is handed one."""
    if motion_feed is not None:
        raise ValueError(
            f"{name} does not consume a ShipMotionFeed (needs_motion_feed=False in the "
            "registry), but reset() was given one: the runner is wiring the wrong controller"
        )


@runtime_checkable
class Controller(Protocol):
    """A landing controller in the shared normalised action space."""

    name: str
    privileged: bool
    needs_motion_feed: bool

    def reset(
        self,
        seed: int,
        context: PrivilegedContext | None = None,
        motion_feed: "ShipMotionFeed | None" = None,
    ) -> None:
        """Clear all per-episode state."""
        ...

    def act(self, obs: FloatArray) -> FloatArray:
        """Return the action for one observation."""
        ...
