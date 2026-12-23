"""Evaluation policies whose network runs in ONNX Runtime."""

from pathlib import Path
from typing import Any, cast

import numpy as np
from dmf.deploy.export_onnx import INPUT_NAME
from dmf.deploy.providers import preload_gpu_libraries, session_providers
from dmf.typedefs import FloatArray

from rld.eval.envs import EvalConfigs
from rld.rl.forecast_obs import ForecastPolicy, ResidualForecastPolicy
from rld.rl.policy import LearnedPolicy
from rld.rl.residual import ResidualPolicy

__all__ = [
    "ONNX_TWINS",
    "OnnxForecastPolicy",
    "OnnxLearnedPolicy",
    "OnnxNetworkMixin",
    "OnnxResidualForecastPolicy",
    "OnnxResidualPolicy",
    "attach_onnx",
    "build_onnx_policy",
    "cpu_session",
]


def cpu_session(onnx_path: Path, threads: int = 1) -> Any:
    """Open an ORT session on the CPU provider with a fixed thread count."""
    import onnxruntime as ort

    preload_gpu_libraries()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = threads
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=options,
        providers=session_providers(("CPUExecutionProvider",)),
    )


class OnnxNetworkMixin:
    """Run the policy network through an exported ONNX graph instead of SB3."""

    onnx_path: Path
    onnx_session: Any

    def network_action(self, obs: FloatArray) -> FloatArray:
        """Return the graph's deterministic action for one observation."""
        x = np.ascontiguousarray(
            cast(LearnedPolicy, self).policy_input(obs).reshape(1, -1), dtype=np.float32
        )
        (out,) = self.onnx_session.run([], {INPUT_NAME: x})
        action: FloatArray = np.clip(np.asarray(out, dtype=np.float32).reshape(-1), -1.0, 1.0)
        return action


class OnnxLearnedPolicy(OnnxNetworkMixin, LearnedPolicy):
    """``ppo`` (and any pure policy) with the ONNX network."""


class OnnxResidualPolicy(OnnxNetworkMixin, ResidualPolicy):
    """``residual_ppo`` with the ONNX network; base and composition unchanged."""


class OnnxForecastPolicy(OnnxNetworkMixin, ForecastPolicy):
    """``ppo_forecast`` with the ONNX network; forecaster and feed unchanged."""


class OnnxResidualForecastPolicy(OnnxNetworkMixin, ResidualForecastPolicy):
    """``residual_ppo_forecast`` with the ONNX network; base, forecaster, feed unchanged."""


#: The ONNX twin of each evaluation policy class.
ONNX_TWINS: dict[type[LearnedPolicy], type[LearnedPolicy]] = {
    LearnedPolicy: OnnxLearnedPolicy,
    ResidualPolicy: OnnxResidualPolicy,
    ForecastPolicy: OnnxForecastPolicy,
    ResidualForecastPolicy: OnnxResidualForecastPolicy,
}


def attach_onnx(policy: LearnedPolicy, onnx_path: Path, threads: int = 1) -> LearnedPolicy:
    """Turn a built policy into its ONNX twin in place."""
    twin = ONNX_TWINS.get(type(policy))
    if twin is None:
        raise TypeError(f"no ONNX twin for {type(policy).__name__}")
    session = cpu_session(onnx_path, threads)
    width = session.get_inputs()[0].shape[1]
    expected = int((policy.model.observation_space.shape or (0,))[0])
    if width != expected:
        raise ValueError(f"{onnx_path}: input width {width} != policy input {expected}")
    policy.__class__ = twin
    host = cast(OnnxNetworkMixin, policy)
    host.onnx_path = Path(onnx_path)
    host.onnx_session = session
    return policy


def build_onnx_policy(
    cfgs: EvalConfigs, *, run_dir: Path, onnx_path: Path, ckpt: str = "final"
) -> LearnedPolicy:
    """Picklable runner factory: the trained policy with its network swapped for the graph."""
    from rld.rl.train import build_policy

    return attach_onnx(build_policy(cfgs, run_dir=run_dir, ckpt=ckpt), onnx_path)
