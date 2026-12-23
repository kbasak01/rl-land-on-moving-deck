"""The tune-pool episodes used to select gains and to monitor training."""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from dmf.config import SimConfig
from dmf.sim.generate import RealizationSpec

from rld.config import load_yaml, require
from rld.control.config import CONTROL_CONFIG_DIR
from rld.deck.splits import dev_pool
from rld.envs.touchdown import OUTCOMES

__all__ = [
    "TUNING_CONFIG",
    "TuningConfig",
    "TuningEpisode",
    "draw_tuning_episodes",
    "load_tuning",
    "summarise_episodes",
]

TUNING_CONFIG: Path = CONTROL_CONFIG_DIR / "tuning.yaml"


@dataclass(frozen=True)
class TuningConfig:
    """``configs/control/tuning.yaml``."""

    tuning_seed: int
    sea_states: tuple[str, ...]
    episodes_per_sea_state: int
    pad: str


def load_tuning(path: Path = TUNING_CONFIG) -> TuningConfig:
    """Load the tune-pool draw config."""
    raw = load_yaml(path)
    return TuningConfig(
        tuning_seed=int(require(raw, "tuning_seed", path)),
        sea_states=tuple(str(s) for s in require(raw, "sea_states", path)),
        episodes_per_sea_state=int(require(raw, "episodes_per_sea_state", path)),
        pad=str(require(raw, "pad", path)),
    )


@dataclass(frozen=True)
class TuningEpisode:
    """One tune-pool episode: its realization and its episode seed."""

    ss: str
    index: int
    pad: str
    vessel: str
    heading_deg: float
    speed_kn: float
    realization_seed: int
    episode_seed: int

    @property
    def realization(self) -> RealizationSpec:
        """Return the deck realization this episode flies against."""
        return RealizationSpec(
            sea_state=self.ss,
            heading_deg=self.heading_deg,
            speed_kn=self.speed_kn,
            vessel=self.vessel,
            seed=self.realization_seed,
        )


def _label_entropy(label: str) -> int:
    """Return a stable 32-bit value for a label (``hash()`` is salted per process)."""
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:4], "big")


def draw_tuning_episodes(sim_cfg: SimConfig, cfg: TuningConfig) -> list[TuningEpisode]:
    """Draw the episodes from the tune pool."""
    _, tune = dev_pool(sim_cfg)
    episodes: list[TuningEpisode] = []
    for ss in cfg.sea_states:
        candidates = [spec for spec in tune if spec.sea_state == ss]
        if not candidates:
            raise ValueError(f"the tune pool has no realization at {ss}")
        seq = np.random.SeedSequence([cfg.tuning_seed, _label_entropy(f"tune|{ss}")])
        rng = np.random.default_rng(seq)
        picks = rng.integers(0, len(candidates), size=cfg.episodes_per_sea_state)
        seeds = rng.integers(0, 2**31 - 1, size=cfg.episodes_per_sea_state)
        for index, (pick, seed) in enumerate(zip(picks, seeds, strict=True)):
            spec = candidates[int(pick)]
            episodes.append(
                TuningEpisode(
                    ss=ss,
                    index=index,
                    pad=cfg.pad,
                    vessel=spec.vessel,
                    heading_deg=float(spec.heading_deg),
                    speed_kn=float(spec.speed_kn),
                    realization_seed=int(spec.seed),
                    episode_seed=int(seed),
                )
            )
    return episodes


def _p95(values: Sequence[float]) -> float:
    """Return the 95th percentile, or NaN if there are no values."""
    return float(np.percentile(values, 95.0)) if values else float("nan")


def summarise_episodes(
    rows: Sequence[Mapping[str, Any]], sea_states: Sequence[str]
) -> dict[str, float]:
    """Return success and closing-speed statistics of a set of episodes.

    ``success`` is the mean over the sea states with equal weight.
    """
    out: dict[str, float] = {}
    successes = []
    for ss in sea_states:
        subset = [r for r in rows if r["ss"] == ss]
        for outcome in OUTCOMES:
            out[f"{ss}_frac_{outcome}"] = sum(r["outcome"] == outcome for r in subset) / len(subset)
        successes.append(out[f"{ss}_frac_success"])
        closing = [float(r["closing_speed_normal_m_s"]) for r in subset if r["touchdown_contact"]]
        out[f"{ss}_td_closing_p95_m_s"] = _p95(closing)
    closing = [float(r["closing_speed_normal_m_s"]) for r in rows if r["touchdown_contact"]]
    return {
        "success": float(np.mean(successes)),
        **{f"frac_{o}": sum(r["outcome"] == o for r in rows) / len(rows) for o in OUTCOMES},
        "td_closing_p95_m_s": _p95(closing),
        **out,
    }
