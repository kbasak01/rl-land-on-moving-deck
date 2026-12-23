"""``pid_feedforward``: ``pid_track_descend`` plus deck-point velocity feedforward."""

from pathlib import Path

from dmf.typedefs import FloatArray

from rld.control.base import ControlSpec
from rld.control.config import FeedforwardConfig, load_feedforward
from rld.control.obs_view import ObsView
from rld.control.pid import TrackDescendBase

__all__ = ["LOWVZ_NAME", "PidFeedforward", "make_pid_feedforward", "make_pid_feedforward_lowvz"]

#: Registry name of the low-closing-speed gain set of this same law.
LOWVZ_NAME = "pid_feedforward_lowvz"


class PidFeedforward(TrackDescendBase):
    """``pid_feedforward``: lateral PI + gated descent + ``k_ff * v_pad``. Not privileged."""

    name = "pid_feedforward"
    privileged = False

    def __init__(self, cfg: FeedforwardConfig, spec: ControlSpec, name: str | None = None) -> None:
        super().__init__(cfg.pid, spec)
        self.ff = cfg
        if name is not None:
            self.name = name

    def _feedforward_m_s(self, v: ObsView) -> FloatArray:
        """Return ``k_ff * v_pad``."""
        return self.ff.k_ff * v.deck_velocity_m_s


def make_pid_feedforward(config_path: Path, spec: ControlSpec) -> PidFeedforward:
    """Registry factory."""
    return PidFeedforward(load_feedforward(config_path), spec)


def make_pid_feedforward_lowvz(config_path: Path, spec: ControlSpec) -> PidFeedforward:
    """Registry factory for ``pid_feedforward_lowvz``: this law, the low-closing-speed gains."""
    return PidFeedforward(load_feedforward(config_path), spec, name=LOWVZ_NAME)
