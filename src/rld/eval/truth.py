"""Eval-side ground truth: was the TRUE deck quiescent at the moment the drone touched down?"""

import math

import numpy as np

from rld.control.base import PrivilegedContext
from rld.control.obs_view import deck_angles_deg
from rld.control.quiescence import QuiescenceRule, limits_for
from rld.eval.envs import EvalConfigs

__all__ = [
    "TD_QUIESCENCE_THRESHOLDS",
    "td_in_quiescent_window",
    "touchdown_rule",
]

TD_QUIESCENCE_THRESHOLDS: str = "permissive"


def touchdown_rule(cfgs: EvalConfigs) -> QuiescenceRule:
    """Return the quiescence rule applied to the true deck at touchdown."""
    return QuiescenceRule(
        limits_for(TD_QUIESCENCE_THRESHOLDS, cfgs.scaling.froude_scale()),
        float(cfgs.landing.ctrl_freq_hz),
    )


def td_in_quiescent_window(
    context: PrivilegedContext,
    rule: QuiescenceRule,
    t_touchdown_s: float | None,
    stride: int,
) -> bool | float:
    """Return whether the true deck was quiescent over the window starting at touchdown."""
    if t_touchdown_s is None or not math.isfinite(t_touchdown_s):
        return float("nan")
    window = context.window(float(t_touchdown_s), rule.n_samples, stride=stride)
    if not window.complete:
        raise RuntimeError(
            f"touchdown at {t_touchdown_s!r} s: the {rule.n_samples}-sample window runs past "
            f"the trajectory's end ({len(context)} samples)"
        )
    angles = np.array([deck_angles_deg(n) for n in window.normal], dtype=np.float64)
    return bool(rule.is_quiet(angles[:, 0], angles[:, 1], window.pad_vz_m_s))
