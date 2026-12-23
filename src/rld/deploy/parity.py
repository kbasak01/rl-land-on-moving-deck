"""Numeric parity of an exported policy with Stable-Baselines3, per execution provider."""

from pathlib import Path
from typing import Any, cast

import numpy as np
from dmf.deploy.export_onnx import INPUT_NAME
from dmf.deploy.parity import PARITY_N_WINDOWS, ParityResult
from dmf.deploy.providers import disable_tf32, preload_gpu_libraries, session_providers
from dmf.typedefs import FloatArray

from rld.deploy.export import NormalizerConstants
from rld.rl.policy import LearnedPolicy

__all__ = [
    "PARITY_TOLERANCE",
    "check_ort",
    "open_session",
    "parity_draw",
    "reference_actions",
]

#: Largest accepted absolute action error, relative to ``max(1, |action|)``.
PARITY_TOLERANCE: float = 1e-4

#: One fifth of each draw has 20 times the spread, to reach the observation clipping.
TAIL_FRACTION: float = 0.2
TAIL_SCALE: float = 20.0


def parity_draw(
    constants: NormalizerConstants, seed: int, n_obs: int = PARITY_N_WINDOWS
) -> FloatArray:
    """Draw a batch of raw observations around the normaliser's statistics."""
    rng = np.random.default_rng(seed)
    n_tail = int(round(n_obs * TAIL_FRACTION))
    scale = np.ones((n_obs, 1), dtype=np.float64)
    scale[n_obs - n_tail :] = TAIL_SCALE
    noise = rng.standard_normal((n_obs, constants.mean.shape[0]))
    x = (np.asarray(constants.mean) + constants.std * noise * scale).astype(np.float32)
    return cast(FloatArray, x)


def reference_actions(policy: LearnedPolicy, x: FloatArray) -> FloatArray:
    """Return ``LearnedPolicy.network_action`` for a batch."""
    if policy.normalizer is None:
        raise ValueError(f"{policy.name}: no normaliser")
    z = np.asarray(policy.normalizer.normalize_obs(np.asarray(x, dtype=np.float32)))
    action, _ = policy.model.predict(z.astype(np.float32), deterministic=True)
    out: FloatArray = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
    return out


def open_session(onnx_path: Path, provider: str, threads: int = 1) -> tuple[Any, str]:
    """Open an ONNX Runtime session; raise if the requested provider did not load."""
    import onnxruntime as ort

    preload_gpu_libraries()
    disable_tf32()
    requested = (
        (provider,) if provider == "CPUExecutionProvider" else (provider, "CPUExecutionProvider")
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = threads
    session = ort.InferenceSession(
        str(onnx_path), sess_options=options, providers=session_providers(requested)
    )
    realized = [str(p) for p in session.get_providers()]
    if not realized or realized[0] != provider:  # onnxruntime falls back silently
        raise ValueError(f"requested {provider!r} but the session realized {realized}")
    return session, realized[0]


def check_ort(
    session: Any,
    x: FloatArray,
    reference: FloatArray,
    provider: str,
    *,
    seed: int,
    tolerance: float = PARITY_TOLERANCE,
) -> ParityResult:
    """Compare a session's actions on a batch with the reference actions."""
    (out,) = session.run([], {INPUT_NAME: np.ascontiguousarray(x, dtype=np.float32)})
    candidate = np.asarray(out)
    if candidate.shape != reference.shape:
        raise ValueError(f"{provider}: output {candidate.shape} != reference {reference.shape}")
    err = np.abs(reference.astype(np.float64) - candidate.astype(np.float64))
    output_abs_max = float(np.abs(reference).max())
    scale = max(1.0, output_abs_max)
    max_abs_err = float(err.max())
    return ParityResult(
        max_abs_err=max_abs_err,
        mean_abs_err=float(err.sum()) / int(err.size),
        n_windows=int(reference.shape[0]),
        tolerance=tolerance,
        passed=max_abs_err < tolerance * scale,
        output_abs_max=output_abs_max,
        scale=scale,
        scaled_tolerance=tolerance * scale,
        passed_absolute=max_abs_err < tolerance,
        seed=seed,
        provider=provider,
    )
