"""``pid_feedforward_lowvz_cut``: ``pid_feedforward_lowvz`` plus a post-contact throttle cut."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from dmf.typedefs import FloatArray

from rld.control.base import ControlSpec, PrivilegedContext
from rld.control.config import LowvzCutConfig, load_lowvz_cut
from rld.control.feedforward import PidFeedforward
from rld.control.obs_view import view

if TYPE_CHECKING:
    from rld.deck.forecast import ShipMotionFeed

__all__ = ["LOWVZ_CUT_NAME", "PidFeedforwardLowvzCut", "make_pid_feedforward_lowvz_cut"]

#: Registry name.
LOWVZ_CUT_NAME = "pid_feedforward_lowvz_cut"


class PidFeedforwardLowvzCut(PidFeedforward):
    """``pid_feedforward_lowvz`` with a latched post-contact throttle cut. Not privileged."""

    name = LOWVZ_CUT_NAME
    privileged = False
    needs_motion_feed = False
    ff: LowvzCutConfig

    def __init__(self, cfg: LowvzCutConfig, spec: ControlSpec) -> None:
        super().__init__(cfg, spec, name=LOWVZ_CUT_NAME)
        if "in_contact" not in self._layout.slices:
            raise ValueError(
                f"{LOWVZ_CUT_NAME} infers touchdown from the in_contact observation block, "
                "which this observation config does not include"
            )
        self._latched = False
        self._latch_step: int | None = None

    def reset(
        self,
        seed: int,
        context: PrivilegedContext | None = None,
        motion_feed: "ShipMotionFeed | None" = None,
    ) -> None:
        """Clear every per-episode state, including the latch."""
        super().reset(seed, context, motion_feed)
        self._latched = False
        self._latch_step = None

    @property
    def latched(self) -> bool:
        """Whether touchdown has been inferred in this episode, so the cut is active."""
        return self._latched

    @property
    def latch_step(self) -> int | None:
        """The ``act`` index (0-based, 1/30 s model steps) at which the latch set, or None."""
        return self._latch_step

    def setpoint_m_s(self, obs: FloatArray) -> FloatArray:
        """Return lowvz's setpoint, or that setpoint minus the cut once contact has been seen."""
        step = self._clock.steps
        base = super().setpoint_m_s(obs)
        v = view(obs, self._layout)
        if not self._latched and v.in_contact:
            self._latched = True
            self._latch_step = step
        if not self._latched:
            return base
        normal = np.asarray(v.deck_normal, dtype=np.float64)
        return np.asarray(base - self.ff.cut_speed_m_s * normal, dtype=np.float64)


def make_pid_feedforward_lowvz_cut(config_path: Path, spec: ControlSpec) -> PidFeedforwardLowvzCut:
    """Registry factory for ``pid_feedforward_lowvz_cut``."""
    return PidFeedforwardLowvzCut(load_lowvz_cut(config_path), spec)
