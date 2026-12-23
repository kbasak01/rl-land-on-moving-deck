"""The configs and the environment factory of the evaluation."""

import dataclasses
import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dmf.config import SimConfig, load_sim
from dmf.sim.generate import RealizationSpec

from rld.deck.bridge import JonswapDeckMotion
from rld.deck.config import (
    MOTION_JONSWAP_CONFIG,
    PAD_CONFIG,
    SCALING_CONFIG,
    MotionConfig,
    PadConfig,
    ScalingConfig,
    load_motion,
    load_pads,
    load_scaling,
)
from rld.envs.config import (
    LANDING_CONFIG,
    NOISE_CONFIG,
    OBSERVATION_CONFIG,
    REWARD_CONFIG,
    SUCCESS_CONFIG,
    LandingConfig,
    NoiseConfig,
    ObservationConfig,
    RewardConfig,
    SuccessConfig,
    load_landing,
    load_noise,
    load_observation,
    load_reward,
    load_success,
)
from rld.envs.landing_env import DeckLandingAviary
from rld.envs.platform import EpisodeMotionSource, StaticDeckMotion, pad_offset_model_m

__all__ = [
    "MOTION_KINDS",
    "STATIC_LABEL",
    "EvalConfigs",
    "MotionKind",
    "load_eval_configs",
    "make_env",
    "motion_for",
    "pad_offset_for",
    "with_lambda",
    "with_noise",
]

#: Deck-motion models the runner can fly a listed realization under.
type MotionKind = Literal["jonswap", "sinusoid", "mss", "mss_corpus"]

#: Every ``MotionKind``, in documentation order.
MOTION_KINDS: tuple[str, ...] = ("jonswap", "sinusoid", "mss", "mss_corpus")

#: The MSS grid kind each MSS motion kind evaluates.
_MSS_GRID: dict[str, str] = {"mss": "mss", "mss_corpus": "corpus"}

#: Label used for the regime, sea state and vessel of the static-pad list.
STATIC_LABEL: str = "static"


@dataclass(frozen=True)
class EvalConfigs:
    """Every config an evaluation worker needs, as one picklable object."""

    sim: SimConfig
    scaling: ScalingConfig
    pads: PadConfig
    motion: MotionConfig
    landing: LandingConfig
    success: SuccessConfig
    observation: ObservationConfig
    noise: NoiseConfig
    reward: RewardConfig


def load_eval_configs(
    *,
    landing: Path = LANDING_CONFIG,
    success: Path = SUCCESS_CONFIG,
    observation: Path = OBSERVATION_CONFIG,
    noise: Path = NOISE_CONFIG,
    reward: Path = REWARD_CONFIG,
    scaling: Path = SCALING_CONFIG,
    pads: Path = PAD_CONFIG,
    motion: Path = MOTION_JONSWAP_CONFIG,
) -> EvalConfigs:
    """Load the configs, by default the files under ``configs/``."""
    motion_cfg = load_motion(motion)
    return EvalConfigs(
        sim=load_sim(motion_cfg.sim_config_path),
        scaling=load_scaling(scaling),
        pads=load_pads(pads),
        motion=motion_cfg,
        landing=load_landing(landing),
        success=load_success(success),
        observation=load_observation(observation),
        noise=load_noise(noise),
        reward=load_reward(reward),
    )


def motion_for(
    cfgs: EvalConfigs,
    vessel: str,
    ss: str,
    heading_deg: float,
    speed_kn: float,
    realization_seed: int,
    *,
    kind: MotionKind = "jonswap",
    episode_seed: int | None = None,
) -> EpisodeMotionSource:
    """Return the deck-motion source of one listed realization."""
    if kind not in MOTION_KINDS:
        raise ValueError(f"unknown motion kind {kind!r}; expected one of {MOTION_KINDS}")
    if vessel == STATIC_LABEL:
        if kind != "jonswap":
            raise ValueError(f"the static pad has no ship motion to fly as {kind!r}")
        return StaticDeckMotion()
    spec = RealizationSpec(
        sea_state=ss,
        heading_deg=float(heading_deg),
        speed_kn=float(speed_kn),
        vessel=vessel,
        seed=int(realization_seed),
    )
    if kind == "sinusoid":
        if episode_seed is None:
            raise ValueError("a sinusoid source needs the listed episode seed (its phases)")
        return _sinusoid_motion(cfgs, spec, int(episode_seed))
    if kind in _MSS_GRID:
        return _mss_motion(cfgs, spec, _MSS_GRID[kind])
    return JonswapDeckMotion(
        spec,
        cfgs.sim,
        cfgs.scaling.froude_scale(),
        cfgs.pads,
        cfgs.motion.forecast_lookback_full_s,
    )


@functools.lru_cache(maxsize=4096)
def _committed_rms(
    ss: str, heading_deg: float, speed_kn: float, vessel: str, seed: int
) -> tuple[float, float, float]:
    """Return one realization's per-DOF RMS, full scale (cached)."""
    from dmf.data.splits import realization_key

    from rld.rl.motion import committed_rms_full  # imports this module; import lazily

    key = realization_key(ss, heading_deg, speed_kn, vessel, seed)
    return committed_rms_full([key])[key]


def _sinusoid_motion(
    cfgs: EvalConfigs, spec: RealizationSpec, episode_seed: int
) -> EpisodeMotionSource:
    """Build the sinusoid matched to one realization."""
    from rld.rl.motion import sinusoid_motion  # imports this module; import lazily

    rms = _committed_rms(
        spec.sea_state, float(spec.heading_deg), float(spec.speed_kn), spec.vessel, int(spec.seed)
    )
    return sinusoid_motion(cfgs, spec, episode_seed, rms)


def _mss_motion(cfgs: EvalConfigs, spec: RealizationSpec, grid: str) -> EpisodeMotionSource:
    """Build an MSS transfer source through ``rld.deck.mss.mss_motion``."""
    from rld.deck.mss import mss_motion, parse_mss_ss_label  # dmf.mss; MSS arm only

    _, label_grid = parse_mss_ss_label(spec.sea_state)
    if label_grid != grid:
        raise ValueError(f"listed ss {spec.sea_state!r} is grid {label_grid!r}, flown as {grid!r}")
    return mss_motion(cfgs, grid, spec.heading_deg, spec.speed_kn, spec.seed)


def with_noise(
    cfgs: EvalConfigs,
    *,
    position_sigma_m: float,
    velocity_sigma_m_s: float,
    latency_ms: float,
    hold_freq_hz: float | None = None,
) -> EvalConfigs:
    """Return ``cfgs`` with the perception stand-in enabled at the given settings."""
    noise = dataclasses.replace(
        cfgs.noise,
        enabled=True,
        position_sigma_m=float(position_sigma_m),
        velocity_sigma_m_s=float(velocity_sigma_m_s),
        latency_ms=float(latency_ms),
        hold_freq_hz=cfgs.noise.hold_freq_hz if hold_freq_hz is None else float(hold_freq_hz),
    )
    return dataclasses.replace(cfgs, noise=noise)


def with_lambda(cfgs: EvalConfigs, lam_inverse: float) -> EvalConfigs:
    """Return ``cfgs`` at another Froude scale ``lambda = 1 / lam_inverse``."""
    if not lam_inverse > 0.0:
        raise ValueError(f"lam_inverse must be positive, got {lam_inverse}")
    return dataclasses.replace(
        cfgs, scaling=dataclasses.replace(cfgs.scaling, lam_inverse=float(lam_inverse))
    )


def pad_offset_for(cfgs: EvalConfigs, vessel: str, pad: str) -> tuple[float, float, float]:
    """Return the pad's standing lever arm from the ship's CG, metres model scale."""
    if vessel == STATIC_LABEL:
        return (0.0, 0.0, 0.0)
    return pad_offset_model_m(vessel, cfgs.pads, cfgs.scaling.froude_scale(), pad)


def make_env(
    cfgs: EvalConfigs,
    motion: EpisodeMotionSource,
    vessel: str,
    pad: str,
    episode_seed: int,
) -> DeckLandingAviary:
    """Build one landing environment from the configs."""
    return DeckLandingAviary(
        motion=motion,
        pad=pad,
        pad_radius_m=cfgs.pads.radius_model_m,
        pad_offset_m=pad_offset_for(cfgs, vessel, pad),
        cfg=cfgs.landing,
        success=cfgs.success,
        obs_cfg=cfgs.observation,
        noise_cfg=cfgs.noise,
        reward_cfg=cfgs.reward,
        episode_seed=episode_seed,
    )
