"""ONNX export of a PPO policy: the deterministic actor with its observation normaliser."""

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from dmf.deploy.export_onnx import INPUT_NAME, OUTPUT_NAME
from dmf.typedefs import FloatArray
from torch import Tensor, nn

from rld.config import REPO_ROOT
from rld.rl.policy import LearnedPolicy

__all__ = [
    "DEFAULT_ONNX_DIR",
    "EXPORTS",
    "FoldedActor",
    "NormalizerConstants",
    "export_folded",
    "folded_actor",
    "graph_name",
    "normalizer_constants",
]

DEFAULT_ONNX_DIR: Path = REPO_ROOT / "artifacts" / "onnx"

#: The exported (method, seed) pairs.
EXPORTS: tuple[tuple[str, int], ...] = (
    ("ppo", 0),
    ("ppo", 4),
    ("residual_ppo_forecast", 0),
    ("residual_ppo_forecast", 4),
)


def graph_name(method: str, seed: int) -> str:
    """Return the graph file name, ``<method>_s<seed>.onnx``."""
    return f"{method}_s{seed}.onnx"


@dataclass(frozen=True)
class NormalizerConstants:
    """The ``VecNormalize`` constants folded into a graph."""

    mean: FloatArray
    var: FloatArray
    epsilon: float
    clip_obs: float

    @property
    def std(self) -> FloatArray:
        """``sqrt(var + epsilon)``."""
        out: FloatArray = np.sqrt(np.asarray(self.var, dtype=np.float64) + self.epsilon)
        return out


def normalizer_constants(policy: LearnedPolicy) -> NormalizerConstants:
    """Read the normaliser of a loaded policy."""
    norm = policy.normalizer
    if norm is None:
        raise ValueError(f"{policy.name}: no VecNormalize to fold")
    return NormalizerConstants(
        mean=np.asarray(norm.obs_rms.mean, dtype=np.float64).copy(),  # type: ignore[union-attr]
        var=np.asarray(norm.obs_rms.var, dtype=np.float64).copy(),  # type: ignore[union-attr]
        epsilon=float(norm.epsilon),
        clip_obs=float(norm.clip_obs),
    )


class FoldedActor(nn.Module):
    """``clip(action_net(policy_net(clip((x - mean) / std, -c, c))), -1, 1)`` as one module."""

    mean: Tensor
    std: Tensor

    def __init__(
        self, constants: NormalizerConstants, policy_net: nn.Module, action_net: nn.Module
    ) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(constants.mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(constants.std, dtype=torch.float32))
        self.clip_obs = float(constants.clip_obs)
        self.policy_net = copy.deepcopy(policy_net).float()
        self.action_net = copy.deepcopy(action_net).float()
        self.eval()

    def forward(self, x: Tensor) -> Tensor:
        """Map raw policy inputs to deterministic actions."""
        z = torch.clamp((x - self.mean) / self.std, -self.clip_obs, self.clip_obs)
        return torch.clamp(self.action_net(self.policy_net(z)), -1.0, 1.0)


def folded_actor(policy: LearnedPolicy) -> FoldedActor:
    """Build the folded actor of a loaded PPO policy."""
    sb3 = policy.model.policy
    return FoldedActor(
        normalizer_constants(policy),
        sb3.mlp_extractor.policy_net,  # type: ignore[union-attr, arg-type]
        sb3.action_net,  # type: ignore[arg-type]
    )


def export_folded(module: FoldedActor, path: Path) -> Path:
    """Export a folded actor to ONNX; only the batch axis is dynamic."""
    import onnx

    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            module.to("cpu").eval(),
            (torch.zeros(1, module.mean.shape[0], dtype=torch.float32),),
            str(path),
            input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME],
            dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,  # the dynamo exporter needs onnxscript
        )
    onnx.checker.check_model(onnx.load(str(path)))
    return path
