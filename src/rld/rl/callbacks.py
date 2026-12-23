"""Training callbacks: tune-pool evaluation, curriculum, checkpoints and status."""

import csv
import json
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

from rld.control.tuning import TuningEpisode, summarise_episodes
from rld.envs.touchdown import OUTCOMES
from rld.rl.curriculum import Curriculum
from rld.rl.eval_workers import (
    EvalTask,
    EvalWorkerFactory,
    normalizer_from_state,
    normalizer_state,
    policy_payload,
    split_shares,
)
from rld.rl.wrappers import EnvFactory

__all__ = [
    "CheckpointCallback",
    "PeriodicEvalCallback",
    "RunStatus",
    "StatusCallback",
    "TunePoolEvaluator",
    "frozen_normalizer",
    "save_checkpoint",
    "write_json",
]


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON through a temporary file, with NaN and inf stored as null."""

    def safe(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): safe(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [safe(v) for v in value]
        if isinstance(value, np.generic):
            value = value.item()
        return None if isinstance(value, float) and not np.isfinite(value) else value

    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(safe(payload), indent=2) + "\n")
    tmp.replace(path)


def frozen_normalizer(normalizer: VecNormalize) -> VecNormalize:
    """Return a detached, frozen copy of a ``VecNormalize`` for evaluation."""
    return normalizer_from_state(normalizer_state(normalizer))


def save_checkpoint(
    model: BaseAlgorithm,
    normalizer: VecNormalize | None,
    directory: Path,
    meta: Mapping[str, Any],
) -> Path:
    """Save the model and its normalisation statistics together."""
    directory.mkdir(parents=True, exist_ok=False)
    model.save(str(directory / "model.zip"))
    if normalizer is not None:
        normalizer.save(str(directory / "vecnormalize.pkl"))
    write_json(directory / "checkpoint.json", meta)
    return directory


class TunePoolEvaluator:
    """Fly a fixed list of tune-pool episodes with the current policy."""

    def __init__(
        self,
        factories: Sequence[EnvFactory],
        episodes: Sequence[TuningEpisode],
        vec_env: Literal["subproc", "dummy"],
        deterministic: bool = True,
    ) -> None:
        self.episodes = list(episodes)
        self.sea_states = list(dict.fromkeys(ep.ss for ep in self.episodes))
        self._factories = list(factories)[: len(self.episodes)]
        self._vec_env = vec_env
        self._deterministic = deterministic
        self._venv: VecEnv | None = None

    def _ensure(self) -> VecEnv:
        """Return the evaluation workers, building them on first use."""
        if self._venv is None:
            threads = 1 if self._vec_env == "subproc" else None
            fns: list[Callable[[], Any]] = [EvalWorkerFactory(f, threads) for f in self._factories]
            self._venv = SubprocVecEnv(fns) if self._vec_env == "subproc" else DummyVecEnv(fns)
        return self._venv

    def evaluate(
        self, model: BaseAlgorithm, normalizer: VecNormalize | None
    ) -> tuple[list[dict[str, Any]], int]:
        """Fly every episode once; return the episode rows in list order and the env steps."""
        venv = self._ensure()
        n = len(self._factories)
        task = EvalTask(
            policy=policy_payload(model.policy),
            normalizer=None if normalizer is None else normalizer_state(normalizer),
            deterministic=self._deterministic,
            batch_width=n,
            shares=split_shares(self.episodes, n),
        )
        found: dict[tuple[str, int], dict[str, Any]] = {}
        steps = 0
        for rows, worker_steps in venv.env_method("fly", task):
            steps += int(worker_steps)
            found.update({(str(row["ss"]), int(row["index"])): row for row in rows})
        return [found[(ep.ss, ep.index)] for ep in self.episodes], steps

    def close(self) -> None:
        """Close the evaluation workers."""
        if self._venv is not None:
            self._venv.close()
            self._venv = None


class RunStatus:
    """``status.json`` of one run, with the curriculum and the latest evaluation."""

    def __init__(self, path: Path, static: Mapping[str, Any], curriculum: Curriculum) -> None:
        self.path = path
        self.static = dict(static)
        self.curriculum = curriculum
        self.last_eval: dict[str, Any] | None = None
        self.started = time.monotonic()

    def write(
        self, state: Literal["running", "done", "failed"], steps: int, error: str | None = None
    ) -> dict[str, Any]:
        """Write the status file and return its content."""
        wall = time.monotonic() - self.started
        payload = {
            "state": state,
            **self.static,
            "steps": int(steps),
            "wall_s": wall,
            "fps": steps / wall if wall > 0 else 0.0,
            "curriculum": self.curriculum.state(),
            "last_eval": self.last_eval,
            "updated": datetime.now(UTC).isoformat(timespec="seconds"),
            "error": error,
        }
        write_json(self.path, payload)
        return payload


def _append_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Append rows to a CSV, writing the header when the file is new."""
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


class PeriodicEvalCallback(BaseCallback):
    """Evaluate on the tune pool every ``interval_steps`` and drive the curriculum."""

    def __init__(
        self,
        evaluator: TunePoolEvaluator,
        status: RunStatus,
        run_dir: Path,
        interval_steps: int,
        broadcast: Callable[[str | None], None],
        normalizer: VecNormalize,
    ) -> None:
        super().__init__(verbose=0)
        self.evaluator = evaluator
        self.status = status
        self.run_dir = run_dir
        self.interval = int(interval_steps)
        self.broadcast = broadcast
        self.normalizer = normalizer
        self.next_eval = self.interval
        self.n_evals = 0
        self.last_eval_steps = -1
        self._tb: Any = None

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.run_eval(self.num_timesteps)
            while self.next_eval <= self.num_timesteps:
                self.next_eval += self.interval
        return True

    def run_eval(self, steps: int) -> dict[str, Any]:
        """Evaluate once, log it, and update the curriculum."""
        assert self.model is not None
        cur = self.status.curriculum
        t0 = time.monotonic()
        rows, eval_steps = self.evaluator.evaluate(self.model, self.normalizer)
        stage = cur.stage
        promoted = cur.observe([r["outcome"] == "success" for r in rows if r["ss"] == stage], steps)
        if promoted:
            self.broadcast(cur.sampling_stage)
        summary = summarise_episodes(rows, self.evaluator.sea_states)
        summary["mean_return"] = float(np.mean([float(r["return"]) for r in rows]))
        row: dict[str, Any] = {
            "eval_index": self.n_evals,
            "steps": int(steps),
            "eval_s": time.monotonic() - t0,
            "eval_env_steps": eval_steps,
            "stage_evaluated": stage,
            "stage_after": cur.stage,
            "promoted": promoted,
            **summary,
        }
        _append_csv(self.run_dir / "evals.csv", [row])
        self._log(summary, cur.index, steps)
        self.status.last_eval = {
            "steps": int(steps),
            "success": summary["success"],
            "success_by_ss": {
                ss: summary[f"{ss}_frac_success"] for ss in self.evaluator.sea_states
            },
            "td_closing_p95_m_s": summary["td_closing_p95_m_s"],
        }
        self.n_evals += 1
        self.last_eval_steps = int(steps)
        self.status.write("running", steps)
        return row

    def _log(self, summary: Mapping[str, float], stage_index: int, steps: int) -> None:
        """Write one evaluation to TensorBoard."""
        if self._tb is None:
            from torch.utils.tensorboard import SummaryWriter

            self._tb = SummaryWriter(log_dir=str(self.run_dir / "tb" / "eval"))
        names = ["success", "mean_return", "td_closing_p95_m_s", *(f"frac_{o}" for o in OUTCOMES)]
        names += [f"{ss}_frac_success" for ss in self.evaluator.sea_states]
        for name in names:
            if np.isfinite(summary[name]):
                self._tb.add_scalar(f"eval/{name}", summary[name], steps)
        self._tb.add_scalar("curriculum/stage_index", stage_index, steps)
        self._tb.flush()

    def close(self) -> None:
        """Close the TensorBoard writer."""
        if self._tb is not None:
            self._tb.close()
            self._tb = None


class CheckpointCallback(BaseCallback):
    """Save ``model.zip`` and ``vecnormalize.pkl`` every ``interval_steps``."""

    def __init__(
        self, run_dir: Path, interval_steps: int, normalizer: VecNormalize, status: RunStatus
    ) -> None:
        super().__init__(verbose=0)
        self.run_dir = run_dir
        self.interval = int(interval_steps)
        self.normalizer = normalizer
        self.status = status
        self.next_ckpt = self.interval

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_ckpt:
            assert self.model is not None
            while self.next_ckpt <= self.num_timesteps:
                self.next_ckpt += self.interval
            save_checkpoint(
                self.model,
                self.normalizer,
                self.run_dir / "checkpoints" / f"step_{self.num_timesteps:010d}",
                {"steps": self.num_timesteps, "curriculum": self.status.curriculum.state()},
            )
        return True


class StatusCallback(BaseCallback):
    """Refresh ``status.json`` every ``interval_s`` seconds."""

    def __init__(self, status: RunStatus, interval_s: float) -> None:
        super().__init__(verbose=0)
        self.status = status
        self.interval_s = float(interval_s)
        self._last = time.monotonic()

    def _on_step(self) -> bool:
        now = time.monotonic()
        if now - self._last >= self.interval_s:
            self.status.write("running", self.num_timesteps)
            self._last = now
        return True
