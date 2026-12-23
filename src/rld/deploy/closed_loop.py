"""Closed-loop parity: the same episodes flown with PyTorch and with ONNX Runtime."""

import functools
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rld.deploy.onnx_policy import build_onnx_policy
from rld.eval.arms import EPISODES_DIR
from rld.eval.envs import EvalConfigs
from rld.eval.episodes import ListedEpisode, read_list
from rld.eval.evaluate import learned_spec
from rld.eval.runner import EvalArm, callable_spec, run_arms

__all__ = ["closed_loop_episodes", "closed_loop_parity"]

#: Episodes per sea state of the ``id`` list, 50 in total.
CLOSED_LOOP_PER_SS: dict[str, int] = {"SS3": 13, "SS4": 13, "SS5": 12, "SS6": 12}


def closed_loop_episodes(episodes_dir: Path = EPISODES_DIR) -> list[ListedEpisode]:
    """Return the first listed ``id`` episodes of each sea state."""
    rows = read_list(episodes_dir / "id.parquet")
    return [r for r in rows if r.index < CLOSED_LOOP_PER_SS.get(r.ss, 0)]


def closed_loop_parity(
    method: str,
    seed: int,
    onnx_path: Path,
    cfgs: EvalConfigs,
    episodes: Sequence[ListedEpisode],
    *,
    runs_root: Path,
    workers: int,
) -> dict[str, Any]:
    """Fly one policy both ways and count the episodes with the same outcome."""
    torch_spec = learned_spec(method, seed, runs_root)
    onnx_spec = callable_spec(
        method,
        functools.partial(
            build_onnx_policy, run_dir=runs_root / method / str(seed), onnx_path=onnx_path
        ),
        run_seed=seed,
        needs_motion_feed=torch_spec.needs_motion_feed,
    )
    arms = [EvalArm(spec, None, episodes) for spec in (torch_spec, onnx_spec)]
    rows = run_arms(arms, cfgs, workers=workers)
    pairs = list(zip(rows[: len(episodes)], rows[len(episodes) :], strict=True))
    changed = [
        f"{t['ss']}/{t['index']}:{t['outcome']}->{o['outcome']}"
        for t, o in pairs
        if t["outcome"] != o["outcome"]
    ]
    return {
        "method": method,
        "seed": seed,
        "n_episodes": len(pairs),
        "n_same_outcome": len(pairs) - len(changed),
        "changed": " ".join(changed),
        "max_steps_difference": max(abs(int(t["steps"]) - int(o["steps"])) for t, o in pairs),
    }
