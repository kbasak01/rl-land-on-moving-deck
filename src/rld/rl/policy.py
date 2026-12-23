"""The evaluation-time learned policy behind the ``rld.control.base.Controller`` contract."""

from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
from dmf.typedefs import FloatArray
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecNormalize

from rld.control.base import PrivilegedContext, reject_motion_feed

if TYPE_CHECKING:
    from rld.deck.forecast import ShipMotionFeed

__all__ = ["LearnedPolicy"]


class LearnedPolicy:
    """A trained policy behind the ``rld.control.base.Controller`` contract."""

    privileged: bool = False
    needs_motion_feed: bool = False

    def __init__(
        self,
        name: str,
        model: BaseAlgorithm,
        normalizer: VecNormalize | None,
        run_dir: Path,
        checkpoint: Path,
        steps: int,
    ) -> None:
        self.name = name
        self.model = model
        self.normalizer = normalizer
        self.run_dir = run_dir
        self.checkpoint = checkpoint
        self.steps = steps

    def reset(
        self,
        seed: int,
        context: PrivilegedContext | None = None,
        motion_feed: "ShipMotionFeed | None" = None,
    ) -> None:
        """Start an episode; nothing to clear."""
        del seed
        if context is not None:
            raise ValueError(f"{self.name} is a learned policy and is never privileged")
        reject_motion_feed(self.name, motion_feed)

    def policy_input(self, obs: FloatArray) -> FloatArray:
        """Return the raw (unnormalised) network input for one observation."""
        return cast(FloatArray, np.asarray(obs, dtype=np.float32).reshape(-1))

    def network_action(self, obs: FloatArray) -> FloatArray:
        """Return the network's deterministic action for one observation."""
        x = self.policy_input(obs).reshape(1, -1)
        if self.normalizer is not None:
            x = np.asarray(self.normalizer.normalize_obs(x), dtype=np.float32)
        action, _ = self.model.predict(x, deterministic=True)
        out: FloatArray = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        return out

    def act(self, obs: FloatArray) -> FloatArray:
        """Return the deterministic action for one observation."""
        return self.network_action(obs)
