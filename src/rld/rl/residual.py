"""Residual RL on ``pid_feedforward``: ``clip(a_base(o) + alpha * pi(o), -1, 1)``."""

from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch
from dmf.typedefs import FloatArray
from gymnasium.spaces import Box
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecNormalize

from rld.control.base import Controller, ControlSpec, PrivilegedContext
from rld.control.registry import make_controller
from rld.envs.landing_env import ACTION_DIM
from rld.eval.envs import EvalConfigs
from rld.rl.policy import LearnedPolicy

if TYPE_CHECKING:
    from rld.deck.forecast import ShipMotionFeed

__all__ = [
    "ResidualActionWrapper",
    "ResidualPolicy",
    "build_base_controller",
    "compose_residual",
    "zero_init_action_net",
]


def compose_residual(a_base: FloatArray, a_res: FloatArray, alpha: float) -> FloatArray:
    """Return the executed residual action, ``clip(a_base + alpha * a_res, -1, 1)``."""
    base = np.asarray(a_base, dtype=np.float64).reshape(-1)
    res = np.asarray(a_res, dtype=np.float64).reshape(-1)
    if base.shape != (ACTION_DIM,) or res.shape != (ACTION_DIM,):
        raise ValueError(f"actions must be ({ACTION_DIM},), got {base.shape} and {res.shape}")
    if not (np.all(np.isfinite(base)) and np.all(np.isfinite(res)) and np.isfinite(alpha)):
        raise ValueError(f"non-finite residual composition: {base}, {res}, alpha {alpha}")
    out: FloatArray = np.clip(base + float(alpha) * res, -1.0, 1.0).astype(np.float32)
    return out


def build_base_controller(name: str, cfgs: EvalConfigs) -> Controller:
    """Build the residual base from the configs the environment was built from."""
    spec = ControlSpec(
        landing=cfgs.landing,
        observation=cfgs.observation,
        scale=cfgs.scaling.froude_scale(),
    )
    base = make_controller(name, spec)
    if base.privileged or base.needs_motion_feed:
        raise ValueError(f"residual base {name!r} must see only the observation")
    return base


def zero_init_action_net(model: BaseAlgorithm) -> None:
    """Zero the weight and bias of a PPO policy's ``action_net`` (the Gaussian mean head)."""
    net = getattr(model.policy, "action_net", None)
    if not isinstance(net, torch.nn.Linear):
        raise TypeError(f"{type(model.policy).__name__} has no linear action_net to zero")
    with torch.no_grad():
        net.weight.zero_()
        if net.bias is not None:
            net.bias.zero_()


class ResidualActionWrapper(gym.Wrapper[FloatArray, FloatArray, FloatArray, FloatArray]):
    """Training-side residual: the wrapped env executes ``compose_residual(a_base, a_res)``."""

    def __init__(
        self, env: gym.Env[FloatArray, FloatArray], base: Controller, alpha: float
    ) -> None:
        super().__init__(env)
        self.base = base
        self.alpha = float(alpha)
        self.action_space = Box(-1.0, 1.0, (ACTION_DIM,), dtype=np.float32)
        self._obs: FloatArray | None = None
        self.last_base_action: FloatArray | None = None
        self.last_action: FloatArray | None = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[FloatArray, dict[str, Any]]:
        """Reset the env, then the base with the episode seed."""
        obs, info = self.env.reset(seed=seed, options=options)
        episode_seed = info.get("episode_seed", 0 if seed is None else seed)
        self.base.reset(int(episode_seed))
        self._obs = obs
        return obs, info

    def step(self, action: FloatArray) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        """Execute ``compose_residual(base.act(o), action, alpha)``."""
        if self._obs is None:
            raise RuntimeError("ResidualActionWrapper.step before reset")
        a_base = np.asarray(self.base.act(self._obs))
        executed = compose_residual(a_base, action, self.alpha)
        obs, reward, terminated, truncated, info = self.env.step(executed)
        self.last_base_action = a_base
        self.last_action = executed
        self._obs = obs
        return obs, float(reward), bool(terminated), bool(truncated), info


class ResidualPolicy(LearnedPolicy):
    """Evaluation-side residual: ``compose_residual(base.act(o), pi(o), alpha)``."""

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
    ) -> None:
        super().__init__(name, model, normalizer, run_dir, checkpoint, steps)
        self._setup_residual(base, alpha)

    def _setup_residual(self, base: Controller, alpha: float) -> None:
        """Attach the base and ``alpha`` (shared with the combined residual-forecast class)."""
        if base.privileged or base.needs_motion_feed:
            raise ValueError(f"residual base {base.name!r} must see only the observation")
        self.base = base
        self.alpha = float(alpha)

    def reset(
        self,
        seed: int,
        context: PrivilegedContext | None = None,
        motion_feed: "ShipMotionFeed | None" = None,
    ) -> None:
        """Start an episode: check the flags, then reset the base with the episode seed."""
        super().reset(seed, context, motion_feed)
        self.base.reset(int(seed))

    def act(self, obs: FloatArray) -> FloatArray:
        """Return ``compose_residual(base.act(obs), pi(obs), alpha)``."""
        a_res = self.network_action(obs)
        a_base = np.asarray(self.base.act(obs))
        return compose_residual(a_base, a_res, self.alpha)
