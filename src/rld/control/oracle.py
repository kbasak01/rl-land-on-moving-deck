"""``oracle_gated``: the same hover-and-commit, timed on the true future deck motion."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from rld.control.base import ControlSpec, PrivilegedContext, reject_motion_feed
from rld.control.config import GatedConfig, load_gated
from rld.control.gated import GatedBase
from rld.control.obs_view import ObsView, deck_angles_deg

if TYPE_CHECKING:
    from rld.deck.forecast import ShipMotionFeed

__all__ = ["OracleGated", "make_oracle_gated"]


class OracleGated(GatedBase):
    """``oracle_gated``: commit when the true future touchdown window is quiescent."""

    name = "oracle_gated"
    privileged = True

    def __init__(self, cfg: GatedConfig, spec: ControlSpec) -> None:
        super().__init__(cfg, spec)
        landing = spec.landing
        if landing.physics_freq_hz % landing.ctrl_freq_hz != 0:
            raise ValueError(
                f"physics rate {landing.physics_freq_hz} Hz is not a multiple of the control "
                f"rate {landing.ctrl_freq_hz} Hz"
            )
        self._stride = int(landing.pyb_steps_per_ctrl)
        self._context: PrivilegedContext | None = None

    @property
    def window_samples(self) -> int:
        """Samples in the future window, dimensionless: ``gated``'s count (12 at 0.4 s, 30 Hz)."""
        return self.rule.n_samples

    @property
    def window_stride(self) -> int:
        """Physics samples between window samples, dimensionless (8: 1/30 s at 240 Hz)."""
        return self._stride

    def reset(
        self,
        seed: int,
        context: PrivilegedContext | None = None,
        motion_feed: "ShipMotionFeed | None" = None,
    ) -> None:
        """Clear per-episode state and take this episode's true trajectory."""
        reject_motion_feed(self.name, motion_feed)
        if context is None:
            raise ValueError(
                "oracle_gated is privileged and needs a PrivilegedContext at every reset; "
                "build one with PrivilegedContext.from_env(env) after env.reset"
            )
        self._context = context
        super().reset(seed, None)

    def _rule_fires(self, v: ObsView, t_s: float) -> bool:
        """Evaluate the quiescence rule on the true window at the predicted touchdown."""
        if self._context is None:
            raise RuntimeError("oracle_gated: act() before reset(context=...)")
        window = self._context.window(
            self.predicted_touchdown_s(v, t_s), self.rule.n_samples, stride=self._stride
        )
        if not window.complete:
            return False
        angles = np.array([deck_angles_deg(n) for n in window.normal], dtype=np.float64)
        return self.rule.is_quiet(angles[:, 0], angles[:, 1], window.pad_vz_m_s)


def make_oracle_gated(config_path: Path, spec: ControlSpec) -> OracleGated:
    """Registry factory."""
    return OracleGated(load_gated(config_path), spec)
