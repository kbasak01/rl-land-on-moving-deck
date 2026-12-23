"""Per-episode sinusoidal deck motion, matched to a JONSWAP realization."""

import csv
import math
from collections.abc import Iterable, Mapping
from pathlib import Path

from dmf.data.splits import RealizationKey, realization_key
from dmf.sim.generate import RealizationSpec

from rld.config import CONFIG_DIR
from rld.deck.bridge import load_vessel_cached
from rld.deck.sinusoid import SinusoidDeckMotion, sinusoid_params
from rld.eval.envs import EvalConfigs

__all__ = ["SINUSOID_AMPLITUDES", "RmsTable", "committed_rms_full", "sinusoid_motion"]

#: Sinusoid amplitudes of every realization: sqrt(2) times the RMS of its JONSWAP record, full
#: scale. ``rld.deck.sinusoid.matched_rms`` computes the RMS from scratch.
SINUSOID_AMPLITUDES: Path = CONFIG_DIR / "deck" / "sinusoid_amplitudes.csv"

#: ``{realization key: (roll_rms_deg, pitch_rms_deg, heave_rms_m)}``, full scale.
type RmsTable = Mapping[RealizationKey, tuple[float, float, float]]


def committed_rms_full(
    keys: Iterable[RealizationKey], path: Path = SINUSOID_AMPLITUDES
) -> dict[RealizationKey, tuple[float, float, float]]:
    """Read the per-realization RMS of roll, pitch and heave, full scale."""
    wanted = set(keys)
    root_two = math.sqrt(2.0)
    out: dict[RealizationKey, tuple[float, float, float]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = realization_key(
                row["ss"],
                float(row["heading_deg"]),
                float(row["speed_kn"]),
                row["vessel"],
                int(row["seed"]),
            )
            if key in wanted:
                out[key] = (
                    float(row["roll_amp_deg"]) / root_two,
                    float(row["pitch_amp_deg"]) / root_two,
                    float(row["heave_amp_m"]) / root_two,
                )
    if missing := sorted(wanted - set(out), key=str):
        raise KeyError(f"{path} has no row for {len(missing)} realizations: {missing[:3]}")
    return out


def sinusoid_motion(
    cfgs: EvalConfigs,
    spec: RealizationSpec,
    episode_seed: int,
    rms_full: tuple[float, float, float],
) -> SinusoidDeckMotion:
    """Build one episode's sinusoidal deck motion, matched to its realization."""
    scale = cfgs.scaling.froude_scale()
    params = sinusoid_params(
        spec, cfgs.sim, scale, cfgs.pads, episode_seed=int(episode_seed), rms_full=rms_full
    )
    return SinusoidDeckMotion(
        params,
        cfgs.sim,
        scale,
        cfgs.pads,
        length_full_m=float(load_vessel_cached(spec.vessel).length_m),
        lookback_full_s=cfgs.motion.forecast_lookback_full_s,
    )
