"""``pid_track_descend``: the naive baseline. Null the lateral error, then descend at a rate."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from dmf.typedefs import FloatArray

from rld.control.base import ControlSpec, PrivilegedContext, StepClock, reject_motion_feed
from rld.control.config import PidConfig, load_pid
from rld.control.obs_view import ObsLayout, ObsView, obs_layout, setpoint_to_action, view

if TYPE_CHECKING:
    from rld.deck.forecast import ShipMotionFeed

__all__ = ["PidTrackDescend", "TrackDescendBase", "make_pid_track_descend"]


class TrackDescendBase:
    """Shared machinery: the lateral PI, the lateral gate, the clock, the action conversion."""

    name: str = "track_descend_base"
    privileged: bool = False
    needs_motion_feed: bool = False

    def __init__(self, pid: PidConfig, spec: ControlSpec) -> None:
        self.pid = pid
        self.spec = spec
        self._layout: ObsLayout = obs_layout(spec.observation)
        self._clock = StepClock(spec.ctrl_dt_s, spec.landing.episode_len_s)
        self._integral_m = np.zeros(2, dtype=np.float64)
        self._lateral_ok = False
        self._seed = 0
        self._ready = False

    def reset(
        self,
        seed: int,
        context: PrivilegedContext | None = None,
        motion_feed: "ShipMotionFeed | None" = None,
    ) -> None:
        """Clear every per-episode state."""
        del context
        reject_motion_feed(self.name, motion_feed)
        self._seed = int(seed)
        self._clock.reset()
        self._integral_m = np.zeros(2, dtype=np.float64)
        self._lateral_ok = False
        self._ready = True

    def act(self, obs: FloatArray) -> FloatArray:
        """Return the action for one observation."""
        if not self._ready:
            raise RuntimeError(f"{self.name}: act() before reset()")
        return setpoint_to_action(self.setpoint_m_s(obs), self.spec.landing)

    def setpoint_m_s(self, obs: FloatArray) -> FloatArray:
        """Return the world-frame velocity setpoint, before normalisation, and advance."""
        v = view(obs, self._layout)
        t = self._clock.tick(v.time_fraction)
        lateral = self._lateral_m_s(v)
        vertical = self._vertical_m_s(v, t)
        return np.array([lateral[0], lateral[1], vertical]) + self._feedforward_m_s(v)

    @property
    def lateral_ok(self) -> bool:
        """Whether the lateral gate currently permits descent."""
        return self._lateral_ok

    @property
    def time_s(self) -> float:
        """Episode time of the next observation, seconds model scale."""
        return self._clock.steps * self.spec.ctrl_dt_s

    def _lateral_m_s(self, v: ObsView) -> FloatArray:
        """Run the lateral PI and update the lateral gate."""
        cfg = self.pid
        error = v.lateral_error_m
        distance = float(np.linalg.norm(error))
        if distance <= cfg.commit_radius_m:
            self._lateral_ok = True
        elif distance > cfg.release_factor * cfg.commit_radius_m:
            self._lateral_ok = False

        if cfg.ki_xy_per_s2 > 0.0:
            if not v.in_contact:
                self._integral_m = self._integral_m + error * self.spec.ctrl_dt_s
            bound = cfg.integral_limit_m_s / cfg.ki_xy_per_s2
            self._integral_m = np.clip(self._integral_m, -bound, bound)
        command = cfg.kp_xy_per_s * error + cfg.ki_xy_per_s2 * self._integral_m
        speed = float(np.linalg.norm(command))
        if speed > cfg.lateral_speed_max_m_s:
            command = command * (cfg.lateral_speed_max_m_s / speed)
        return np.asarray(command, dtype=np.float64)

    def _vertical_m_s(self, v: ObsView, t_s: float) -> float:
        """Return the vertical command before feedforward."""
        del v, t_s
        return -self.pid.descent_rate_m_s if self._lateral_ok else 0.0

    def _feedforward_m_s(self, v: ObsView) -> FloatArray:
        """Return the deck-velocity feedforward term."""
        del v
        return np.zeros(3, dtype=np.float64)


class PidTrackDescend(TrackDescendBase):
    """``pid_track_descend``: lateral PI, lateral-gated constant-rate descent. Not privileged."""

    name = "pid_track_descend"
    privileged = False


def make_pid_track_descend(config_path: Path, spec: ControlSpec) -> PidTrackDescend:
    """Registry factory."""
    return PidTrackDescend(load_pid(config_path), spec)
