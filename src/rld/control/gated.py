"""``gated``: hover-track above the deck, commit to descent when the deck is quiescent now."""

from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from rld.control.base import ControlSpec, PrivilegedContext
from rld.control.config import GatedConfig, load_gated
from rld.control.feedforward import PidFeedforward
from rld.control.obs_view import ObsView
from rld.control.quiescence import ModelQuiescenceLimits, QuiescenceRule, limits_for

if TYPE_CHECKING:
    from rld.deck.forecast import ShipMotionFeed

__all__ = ["Gated", "GatedBase", "make_gated"]


class GatedBase(PidFeedforward):
    """Hover-and-commit machinery shared by ``gated``, ``oracle_gated`` and ``gated_forecast``."""

    name = "gated_base"
    privileged = False

    def __init__(self, cfg: GatedConfig, spec: ControlSpec) -> None:
        super().__init__(cfg.gains, spec)
        self.gated = cfg
        self.limits: ModelQuiescenceLimits = limits_for(cfg.thresholds, spec.scale)
        self.rule = QuiescenceRule(self.limits, float(spec.landing.ctrl_freq_hz))
        self._committed = False
        self._commit_time_s: float | None = None

    def reset(
        self,
        seed: int,
        context: PrivilegedContext | None = None,
        motion_feed: "ShipMotionFeed | None" = None,
    ) -> None:
        """Clear every per-episode state, including the descent latch."""
        del context
        super().reset(seed, None, motion_feed)
        self._committed = False
        self._commit_time_s = None

    @property
    def committed(self) -> bool:
        """Whether the descent has started."""
        return self._committed

    @property
    def commit_time_s(self) -> float | None:
        """Episode time of the most recent commit, seconds model scale, or ``None``."""
        return self._commit_time_s

    def _observe_deck(self, v: ObsView) -> None:
        """Update rule state from the current deck; called every control step."""
        del v

    def predicted_touchdown_s(self, v: ObsView, t_s: float) -> float:
        """Return the touchdown time a commit now would produce."""
        return t_s + max(v.height_m, 0.0) / self.pid.descent_rate_m_s

    def _rule_fires(self, v: ObsView, t_s: float) -> bool:
        """Return whether the quiescence rule permits a commit now."""
        raise NotImplementedError

    def _vertical_m_s(self, v: ObsView, t_s: float) -> float:
        """Return the vertical command, hover or descent, before feedforward."""
        cfg = self.gated
        self._observe_deck(v)
        if self._committed and not self.lateral_ok:
            self._committed = False
        if not self._committed and self.lateral_ok:
            at_hover = abs(v.height_m - cfg.hover_height_m) <= cfg.hover_tolerance_m
            fallback = cfg.fallback_commit_s is not None and t_s >= cfg.fallback_commit_s
            if fallback or (at_hover and self._rule_fires(v, t_s)):
                self._committed = True
                self._commit_time_s = t_s
        if self._committed:
            return -self.pid.descent_rate_m_s
        correction = cfg.hover_kp_per_s * (cfg.hover_height_m - v.height_m)
        return float(np.clip(correction, -cfg.hover_speed_max_m_s, cfg.hover_speed_max_m_s))


class Gated(GatedBase):
    """``gated``: commit when the current deck has been quiescent for ``sustain``."""

    name = "gated"
    privileged = False

    def __init__(self, cfg: GatedConfig, spec: ControlSpec) -> None:
        super().__init__(cfg, spec)
        self._history: deque[tuple[float, float, float]] = deque(maxlen=self.rule.n_samples)

    def reset(
        self,
        seed: int,
        context: PrivilegedContext | None = None,
        motion_feed: "ShipMotionFeed | None" = None,
    ) -> None:
        """Clear every per-episode state, including the deck history."""
        del context
        super().reset(seed, None, motion_feed)
        self._history.clear()

    @property
    def sustain_samples_needed(self) -> int:
        """Control samples the rule needs in a row, dimensionless (12 at 0.4 s, 30 Hz)."""
        return self.rule.n_samples

    def _observe_deck(self, v: ObsView) -> None:
        """Append the observed deck state to the trailing window."""
        self._history.append((v.deck_roll_deg, v.deck_pitch_deg, float(v.deck_velocity_m_s[2])))

    def _rule_fires(self, v: ObsView, t_s: float) -> bool:
        """Evaluate the quiescence rule on the trailing observed window."""
        del v, t_s
        if not self._history:
            return False
        window = np.asarray(self._history, dtype=np.float64)
        return self.rule.is_quiet(window[:, 0], window[:, 1], window[:, 2])


def make_gated(config_path: Path, spec: ControlSpec) -> Gated:
    """Registry factory."""
    return Gated(load_gated(config_path), spec)
