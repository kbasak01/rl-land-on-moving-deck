"""The perception stand-in: the deck as a perception pipeline would report it."""

import dataclasses
from collections import deque

import numpy as np

from rld.envs.config import NoiseConfig
from rld.envs.platform import PlatformSample

__all__ = ["PerceptionNoise", "copy_sample"]


def copy_sample(sample: PlatformSample) -> PlatformSample:
    """Return a copy of a deck sample that owns its arrays."""
    return dataclasses.replace(
        sample,
        position_m=np.array(sample.position_m, dtype=np.float64, copy=True),
        quaternion=np.array(sample.quaternion, dtype=np.float64, copy=True),
        euler_xyz_rad=np.array(sample.euler_xyz_rad, dtype=np.float64, copy=True),
        velocity_m_s=np.array(sample.velocity_m_s, dtype=np.float64, copy=True),
        angular_velocity_rad_s=np.array(sample.angular_velocity_rad_s, dtype=np.float64, copy=True),
        acceleration_m_s2=np.array(sample.acceleration_m_s2, dtype=np.float64, copy=True),
        normal=np.array(sample.normal, dtype=np.float64, copy=True),
    )


class PerceptionNoise:
    """Stateful per-episode perception of the deck sample: delay, hold, then noise."""

    def __init__(self, cfg: NoiseConfig, rng: np.random.Generator, ctrl_freq_hz: float) -> None:
        if ctrl_freq_hz <= 0.0:
            raise ValueError(f"ctrl_freq_hz must be positive, got {ctrl_freq_hz}")
        self.cfg = cfg
        self._rng = rng
        self._ctrl_freq_hz = float(ctrl_freq_hz)
        self.latency_steps = int(cfg.latency_ms * 1e-3 * ctrl_freq_hz)
        self.hold_steps = max(1, int(round(ctrl_freq_hz / cfg.hold_freq_hz)))
        self._step = 0
        self._held: PlatformSample | None = None
        self._delay: deque[PlatformSample] = deque(maxlen=self.latency_steps + 1)

    def reset(self) -> None:
        """Clear the hold and the delay line. Call at the start of every episode."""
        self._step = 0
        self._held = None
        self._delay = deque(maxlen=self.latency_steps + 1)

    def perceive(self, deck: PlatformSample) -> PlatformSample:
        """Return the deck sample the observation is built from at this control step."""
        if not self.cfg.enabled:
            return deck

        # The deque holds latency_steps + 1 samples, so its oldest entry is the delayed one.
        self._delay.append(copy_sample(deck))
        delayed = self._delay[0]

        if self._held is None or self._step % self.hold_steps == 0:
            self._held = delayed
        self._step += 1

        out = copy_sample(self._held)
        position = out.position_m
        velocity = out.velocity_m_s
        if self.cfg.position_sigma_m > 0.0:
            position = position + self._rng.normal(0.0, self.cfg.position_sigma_m, size=3)
        if self.cfg.velocity_sigma_m_s > 0.0:
            velocity = velocity + self._rng.normal(0.0, self.cfg.velocity_sigma_m_s, size=3)
        return dataclasses.replace(out, position_m=position, velocity_m_s=velocity)
