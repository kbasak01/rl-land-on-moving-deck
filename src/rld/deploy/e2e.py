"""Per-step compute budget of an exported policy, measured inside full episodes."""

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from dmf.deploy.export_onnx import INPUT_NAME
from dmf.typedefs import FloatArray

from rld.deploy.latency import CONTROL_PERIOD_MS
from rld.deploy.onnx_policy import OnnxNetworkMixin, build_onnx_policy
from rld.eval.envs import EvalConfigs, make_env, motion_for, pad_offset_for
from rld.eval.episodes import ListedEpisode
from rld.rl.forecast_obs import ForecastPolicy, episode_feed, forecast_block
from rld.rl.residual import ResidualPolicy, compose_residual

__all__ = ["COMPONENTS", "budget_rows", "run_e2e"]

#: Timed parts of one control step. The velocity tracker runs inside the simulation step and is
#: not included.
COMPONENTS: tuple[str, ...] = (
    "obs_build",
    "forecaster",
    "policy_onnx",
    "base_controller",
    "compose",
)


class _ObsTimer:
    """Wraps ``env._computeObs`` and keeps its last duration, seconds."""

    def __init__(self, inner: Callable[[], FloatArray]) -> None:
        self.inner = inner
        self.last_s = 0.0

    def __call__(self) -> FloatArray:
        start = time.perf_counter()
        out = self.inner()
        self.last_s = time.perf_counter() - start
        return out


def run_e2e(
    cfgs: EvalConfigs, episodes: Sequence[ListedEpisode], *, run_dir: Path, onnx_path: Path
) -> list[dict[str, float]]:
    """Fly the ONNX policy and return each control step's component times, seconds."""
    import torch

    torch.set_num_threads(1)
    policy: Any = build_onnx_policy(cfgs, run_dir=run_dir, onnx_path=onnx_path)
    session = cast(OnnxNetworkMixin, policy).onnx_session
    scale = cfgs.scaling.froude_scale()

    def motion(ep: ListedEpisode) -> Any:
        return motion_for(cfgs, ep.vessel, ep.ss, ep.heading_deg, ep.speed_kn, ep.realization_seed)

    first = episodes[0]
    env = make_env(cfgs, motion(first), first.vessel, first.pad, first.episode_seed)
    timer = _ObsTimer(env._computeObs)
    env._computeObs = timer  # type: ignore[method-assign]
    clock = time.perf_counter
    steps: list[dict[str, float]] = []
    try:
        for n, ep in enumerate([first, *episodes]):  # the first pass is a warm-up
            env.set_motion(motion(ep), ep.pad, pad_offset_for(cfgs, ep.vessel, ep.pad))
            obs, _ = env.reset(seed=ep.episode_seed)
            t0 = float(env.record.t0_model_s)
            feed = (
                episode_feed(env, cfgs.pads, scale) if isinstance(policy, ForecastPolicy) else None
            )
            if feed is None:
                policy.reset(ep.episode_seed)
            else:
                policy.reset(ep.episode_seed, None, feed)
            done = False
            k = 0
            while not done:
                times = {"obs_build": timer.last_s}
                x = np.asarray(obs, dtype=np.float32).reshape(-1)
                if feed is not None:
                    feed.advance_to(t0 + k * env.cfg.ctrl_dt_s)
                    start = clock()
                    block = forecast_block(policy.forecaster, feed, policy.leads_full_s)
                    times["forecaster"] = clock() - start
                    x = np.concatenate([x, block])
                start = clock()
                batch = np.ascontiguousarray(x.reshape(1, -1), dtype=np.float32)
                (out,) = session.run([], {INPUT_NAME: batch})
                action = np.clip(np.asarray(out, dtype=np.float32).reshape(-1), -1.0, 1.0)
                times["policy_onnx"] = clock() - start
                if isinstance(policy, ResidualPolicy):
                    start = clock()
                    base = policy.base.act(obs)
                    times["base_controller"] = clock() - start
                    start = clock()
                    action = compose_residual(base, action, policy.alpha)
                    times["compose"] = clock() - start
                obs, _, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float64))
                done = terminated or truncated
                k += 1
                if n > 0:
                    steps.append(times)
    finally:
        env.close()
    return steps


def budget_rows(method: str, seed: int, steps: Sequence[dict[str, float]]) -> list[dict[str, Any]]:
    """Return p50 and p99 of each component and of their per-step sum."""
    columns = {c: [s[c] for s in steps] for c in COMPONENTS if c in steps[0]}
    columns["total"] = [sum(s.values()) for s in steps]
    out = []
    for name, values in columns.items():
        p50, p99 = 1e3 * np.percentile(values, (50.0, 99.0))
        out.append(
            {
                "method": method,
                "seed": seed,
                "component": name,
                "n_steps": len(values),
                "p50_ms": f"{p50:.6g}",
                "p99_ms": f"{p99:.6g}",
                "p99_fraction_of_period": f"{p99 / CONTROL_PERIOD_MS:.6g}",
            }
        )
    return out
