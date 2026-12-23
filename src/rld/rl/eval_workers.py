"""Evaluation workers that fly their share of the tune-pool draw independently."""

import copy
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import gymnasium as gym
import numpy as np
import torch
from dmf.typedefs import FloatArray
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.vec_env import VecNormalize

from rld.control.tuning import TuningEpisode
from rld.rl.wrappers import EnvFactory

__all__ = [
    "MAX_EPISODE_STEPS",
    "EpisodeRunner",
    "EvalTask",
    "EvalWorkerFactory",
    "normalizer_from_state",
    "normalizer_state",
    "policy_from_payload",
    "policy_payload",
    "split_shares",
]

#: Guard against an episode that never ends, control steps.
MAX_EPISODE_STEPS: int = 100_000

#: ``VecNormalize`` attributes that belong to the vector env it wraps, not to its statistics.
_VENV_KEYS: tuple[str, ...] = ("venv", "class_attributes", "returns")


def normalizer_state(normalizer: VecNormalize) -> dict[str, Any]:
    """Return a detached, picklable copy of a normaliser's state (statistics and settings)."""
    return {
        key: copy.deepcopy(value)
        for key, value in normalizer.__dict__.items()
        if key not in _VENV_KEYS
    }


def normalizer_from_state(state: Mapping[str, Any]) -> VecNormalize:
    """Rebuild a frozen, detached normaliser from ``normalizer_state``."""
    frozen: VecNormalize = VecNormalize.__new__(VecNormalize)
    frozen.__setstate__(dict(state))
    frozen.training = False
    frozen.norm_reward = False
    return frozen


def policy_payload(policy: BasePolicy) -> bytes:
    """Serialise a policy's class, constructor arguments and weights."""
    buffer = io.BytesIO()
    torch.save(
        {
            "cls": type(policy),
            "data": policy._get_constructor_parameters(),
            "state_dict": policy.state_dict(),
        },
        buffer,
    )
    return buffer.getvalue()


def policy_from_payload(payload: bytes) -> BasePolicy:
    """Rebuild a policy from ``policy_payload``, in evaluation mode, on the CPU."""
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    policy = cast(BasePolicy, saved["cls"](**saved["data"]))
    policy.load_state_dict(saved["state_dict"])
    policy.to("cpu")
    policy.set_training_mode(False)
    return policy


@dataclass(frozen=True)
class EvalTask:
    """One evaluation, as shipped to every worker."""

    policy: bytes
    normalizer: dict[str, Any] | None
    deterministic: bool
    batch_width: int
    shares: tuple[tuple[TuningEpisode, ...], ...]


class EpisodeRunner(gym.Wrapper[FloatArray, FloatArray, FloatArray, FloatArray]):
    """A worker-side loop that flies a list of queued episodes with a shipped policy."""

    def __init__(
        self, env: gym.Env[FloatArray, FloatArray], rank: int, torch_threads: int | None
    ) -> None:
        super().__init__(env)
        self.rank = int(rank)
        if torch_threads is not None:
            torch.set_num_threads(int(torch_threads))

    def fly(self, task: EvalTask) -> tuple[list[dict[str, Any]], int]:
        """Fly this worker's share of an evaluation."""
        share = task.shares[self.rank] if self.rank < len(task.shares) else ()
        if not share:
            return [], 0
        if not 0 <= self.rank < task.batch_width:
            raise ValueError(f"worker rank {self.rank} outside batch width {task.batch_width}")
        policy = policy_from_payload(task.policy)
        normalizer = None if task.normalizer is None else normalizer_from_state(task.normalizer)
        self.env.get_wrapper_attr("load_episode_queue")(list(share))
        rows: list[dict[str, Any]] = []
        steps = 0
        for episode in share:
            if not task.deterministic:
                torch.manual_seed(int(episode.episode_seed))
            obs, _ = self.env.reset()
            info: dict[str, Any] = {}
            for _ in range(MAX_EPISODE_STEPS):
                action = self._act(policy, normalizer, obs, task, self.rank)
                obs, _, terminated, truncated, info = self.env.step(action)
                steps += 1
                if terminated or truncated:
                    break
            else:
                raise RuntimeError(f"evaluation episode {episode.ss}/{episode.index} never ended")
            row = dict(info["episode_row"])
            if (row["ss"], int(row["index"])) != (episode.ss, int(episode.index)):
                raise RuntimeError(
                    f"worker {self.rank} flew {row['ss']}/{row['index']}, "
                    f"expected {episode.ss}/{episode.index}"
                )
            rows.append(row)
        return rows, steps

    @staticmethod
    def _act(
        policy: BasePolicy,
        normalizer: VecNormalize | None,
        obs: FloatArray,
        task: EvalTask,
        row: int,
    ) -> FloatArray:
        """Return one action, from a batch of ``batch_width`` copies of the observation."""
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        if normalizer is not None:
            x = np.asarray(normalizer.normalize_obs(x), dtype=np.float32)
        batch = np.repeat(x, task.batch_width, axis=0)
        actions, _ = policy.predict(batch, deterministic=task.deterministic)
        out: FloatArray = np.asarray(actions)[row]
        return out


@dataclass(frozen=True)
class EvalWorkerFactory:
    """Picklable factory of one evaluation worker: the pool env inside an ``EpisodeRunner``."""

    inner: EnvFactory
    torch_threads: int | None = 1

    def __call__(self) -> gym.Env[FloatArray, FloatArray]:
        """Build the worker's environment."""
        return EpisodeRunner(self.inner(), self.inner.rank, self.torch_threads)


def split_shares(
    episodes: Sequence[TuningEpisode], n_workers: int
) -> tuple[tuple[TuningEpisode, ...], ...]:
    """Return worker ``i``'s episodes as ``episodes[i::n_workers]``."""
    return tuple(tuple(episodes[i::n_workers]) for i in range(n_workers))
