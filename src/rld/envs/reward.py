"""Dense shaping plus a terminal reward; weights in ``configs/env/reward.yaml``."""

import numpy as np
from dmf.typedefs import FloatArray

from rld.envs.config import RewardConfig
from rld.envs.touchdown import Outcome

__all__ = ["shaping_reward", "terminal_reward"]


def shaping_reward(
    *,
    cfg: RewardConfig,
    distance_prev_m: float,
    distance_now_m: float,
    closing_speed_m_s: float,
    clearance_m: float,
    action: FloatArray,
    prev_action: FloatArray,
) -> float:
    """Return one control step's dense reward.

    r = w_progress (d_prev - d) - w_vz max(0, v_close - v_safe) [clearance < gate_height]
        - w_smooth |a - a_prev|^2 - w_time
    """
    progress = cfg.w_progress * (distance_prev_m - distance_now_m)
    gated = 1.0 if clearance_m < cfg.gate_height_m else 0.0
    vz_penalty = cfg.w_vz * max(0.0, closing_speed_m_s - cfg.v_safe_m_s) * gated
    delta = np.asarray(action, dtype=np.float64) - np.asarray(prev_action, dtype=np.float64)
    smooth_penalty = cfg.w_smooth * float(np.dot(delta, delta))
    return float(progress - vz_penalty - smooth_penalty - cfg.w_time)


def terminal_reward(cfg: RewardConfig, outcome: Outcome) -> float:
    """Return the one-off reward for an episode's outcome.

    A timeout gives 0 and is a truncation, so the value function bootstraps through it.
    """
    table: dict[Outcome, float] = {
        "success": +cfg.r_success,
        "hard_landing": -cfg.r_hard_landing,
        "off_pad": -cfg.r_off_pad,
        "bounce": -cfg.r_bounce,
        "crash": -cfg.r_crash,
        "timeout": 0.0,
    }
    if outcome not in table:
        raise ValueError(f"unknown outcome {outcome!r}")
    return table[outcome]
