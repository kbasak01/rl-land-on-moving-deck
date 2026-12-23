"""Inference latency of an exported policy, one fresh process per configuration."""

import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from dmf.deploy.export_onnx import INPUT_NAME
from dmf.deploy.providers import disable_tf32, tf32_environment
from dmf.typedefs import FloatArray

from rld.deploy.export import folded_actor, normalizer_constants
from rld.deploy.parity import open_session

__all__ = ["CONTROL_PERIOD_MS", "PROVIDERS", "LatencyJob", "latency_jobs", "measure"]

Backend = Literal["torch-cpu", "torch-cuda", "ort-cpu", "ort-cuda", "ort-trt"]

#: ONNX Runtime execution provider of each backend.
PROVIDERS: dict[str, str] = {
    "ort-cpu": "CPUExecutionProvider",
    "ort-cuda": "CUDAExecutionProvider",
    "ort-trt": "TensorrtExecutionProvider",
}

#: The control period, milliseconds model scale (30 Hz).
CONTROL_PERIOD_MS: float = 1000.0 / 30.0

WARMUP_ITERS: int = 200
TIMED_ITERS: int = 2000
N_INPUTS: int = 64
INPUT_SEED: int = 20260910


@dataclass(frozen=True)
class LatencyJob:
    """One latency configuration."""

    method: str
    seed: int
    onnx_path: Path
    run_dir: Path
    backend: Backend
    batch_size: int = 1
    threads: int = 1


def latency_jobs(
    method: str, seed: int, onnx_path: Path, run_dir: Path, *, gpu: bool = True
) -> list[LatencyJob]:
    """Return the grid: every backend at one thread, and the CPU backends at 2, 4 and 8."""
    backends: list[Backend] = ["torch-cpu", "ort-cpu"]
    if gpu:
        backends += ["torch-cuda", "ort-cuda", "ort-trt"]
    grid = [(b, batch, 1) for b in backends for batch in (1, 32)]
    grid += [(b, batch, t) for t in (2, 4, 8) for b in backends[:2] for batch in (1, 32)]
    return [LatencyJob(method, seed, onnx_path, run_dir, b, n, t) for b, n, t in grid]


def _batches(x: FloatArray, batch_size: int) -> list[FloatArray]:
    n = x.shape[0] // batch_size
    return [np.ascontiguousarray(x[i * batch_size : (i + 1) * batch_size]) for i in range(n)]


def _run(job: LatencyJob) -> dict[str, Any]:
    """Time one configuration, host array in to host array out."""
    import torch

    from rld.eval.envs import load_eval_configs
    from rld.rl.train import build_policy

    disable_tf32()
    torch.set_num_threads(job.threads)
    policy = build_policy(load_eval_configs(), run_dir=job.run_dir)
    constants = normalizer_constants(policy)
    noise = np.random.default_rng(INPUT_SEED).standard_normal((N_INPUTS, constants.mean.shape[0]))
    batches = _batches((constants.mean + constants.std * noise).astype(np.float32), job.batch_size)
    on_gpu = job.backend in ("torch-cuda", "ort-cuda", "ort-trt")
    if job.backend.startswith("torch"):
        device = "cuda" if on_gpu else "cpu"
        module = folded_actor(policy).to(device)

        def infer(batch: FloatArray) -> None:
            module(torch.from_numpy(batch).to(device)).cpu().numpy()
    else:
        session, _ = open_session(job.onnx_path, PROVIDERS[job.backend], job.threads)

        def infer(batch: FloatArray) -> None:
            session.run([], {INPUT_NAME: batch})

    samples_ms = []
    with torch.no_grad():
        for i in range(WARMUP_ITERS + TIMED_ITERS):
            start = time.perf_counter()
            infer(batches[i % len(batches)])
            if on_gpu:
                torch.cuda.synchronize()
            samples_ms.append(1e3 * (time.perf_counter() - start))
    p50, p90, p99 = np.percentile(samples_ms[WARMUP_ITERS:], (50.0, 90.0, 99.0))
    return {
        "method": job.method,
        "seed": job.seed,
        "backend": job.backend,
        "batch_size": job.batch_size,
        "threads": job.threads,
        "p50_ms": f"{p50:.6g}",
        "p90_ms": f"{p90:.6g}",
        "p99_ms": f"{p99:.6g}",
    }


def measure(job: LatencyJob) -> dict[str, Any]:
    """Time one configuration in a fresh process, with TF32 disabled in its environment."""
    os.environ.update(tf32_environment())
    with mp.get_context("spawn").Pool(processes=1) as pool:
        return pool.apply(_run, (job,))
