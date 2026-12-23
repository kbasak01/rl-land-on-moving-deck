"""Config dataclasses for ``rld.envs``: the landing environment and its success criteria."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from rld.config import CONFIG_DIR, load_yaml, require

__all__ = [
    "CRASH_TILT_COMPONENTS",
    "DRIVERS",
    "LANDING_CONFIG",
    "NOISE_CONFIG",
    "OBSERVATION_CONFIG",
    "REWARD_CONFIG",
    "SUCCESS_CONFIG",
    "VZ_COMPONENTS",
    "BoundsConfig",
    "CrashTiltComponent",
    "Driver",
    "InitConfig",
    "LandingConfig",
    "NoiseConfig",
    "ObservationConfig",
    "PlatformConfig",
    "RewardConfig",
    "SuccessConfig",
    "VzComponent",
    "load_landing",
    "load_noise",
    "load_observation",
    "load_reward",
    "load_success",
]

#: How the deck plate is driven along the deck-motion trajectory.
type Driver = Literal["constraint", "kinematic"]

#: Tuple form of ``Driver``, for validation.
DRIVERS: tuple[Driver, ...] = ("constraint", "kinematic")

#: Which component of the relative velocity the touchdown criterion is on.
type VzComponent = Literal["deck_normal", "world_z"]

#: Tuple form of ``VzComponent``.
VZ_COMPONENTS: tuple[VzComponent, ...] = ("deck_normal", "world_z")

#: Which tilt the ``crash`` threshold is read on.
type CrashTiltComponent = Literal["absolute", "relative"]

#: Tuple form of ``CrashTiltComponent``.
CRASH_TILT_COMPONENTS: tuple[CrashTiltComponent, ...] = ("absolute", "relative")

LANDING_CONFIG: Path = CONFIG_DIR / "env" / "landing.yaml"
SUCCESS_CONFIG: Path = CONFIG_DIR / "env" / "success.yaml"
OBSERVATION_CONFIG: Path = CONFIG_DIR / "env" / "observation.yaml"
NOISE_CONFIG: Path = CONFIG_DIR / "env" / "noise.yaml"
REWARD_CONFIG: Path = CONFIG_DIR / "env" / "reward.yaml"


@dataclass(frozen=True)
class PlatformConfig:
    """The deck plate and how it is driven."""

    driver: Driver
    half_extents_m: tuple[float, float, float]
    deck_origin_m: tuple[float, float, float]
    mass_kg: float
    constraint_max_force_n: float
    lateral_friction: float
    restitution: float

    @property
    def deck_origin_z_m(self) -> float:
        """Mean deck height above PyBullet's ground plane, metres model scale."""
        return self.deck_origin_m[2]


@dataclass(frozen=True)
class InitConfig:
    """The per-episode initial drone state distribution."""

    height_above_deck_m: tuple[float, float]
    lateral_m: float


@dataclass(frozen=True)
class BoundsConfig:
    """Divergence bounds. Leaving them is a ``crash``."""

    rel_xy_max_m: float
    rel_z_max_m: float
    below_deck_m: float


@dataclass(frozen=True)
class LandingConfig:
    """``configs/env/landing.yaml``: rates, episode geometry and the shared action space."""

    physics_freq_hz: int
    ctrl_freq_hz: int
    episode_len_s: float
    dwell_grace_s: float
    v_max_m_s: float
    v_max_is_norm_cap: bool
    yaw_setpoint_deg: float
    platform: PlatformConfig
    init: InitConfig
    bounds: BoundsConfig

    @property
    def total_len_s(self) -> float:
        """Simulated span of one episode, seconds model scale (flight plus dwell grace)."""
        return self.episode_len_s + self.dwell_grace_s

    @property
    def physics_dt_s(self) -> float:
        """Physics timestep, seconds model scale."""
        return 1.0 / self.physics_freq_hz

    @property
    def ctrl_dt_s(self) -> float:
        """Control timestep, seconds model scale."""
        return 1.0 / self.ctrl_freq_hz

    @property
    def pyb_steps_per_ctrl(self) -> int:
        """Physics substeps per control step, dimensionless."""
        return self.physics_freq_hz // self.ctrl_freq_hz

    @property
    def n_physics_samples(self) -> int:
        """Deck samples one episode needs, dimensionless."""
        return int(round(self.total_len_s * self.physics_freq_hz)) + 1

    @property
    def max_substeps(self) -> int:
        """Physics substeps one episode may execute, dimensionless."""
        return self.n_physics_samples - 1


@dataclass(frozen=True)
class SuccessConfig:
    """``configs/env/success.yaml``: the four success criteria and the outcome thresholds."""

    rel_vertical_velocity_max_m_s: float
    vz_component: VzComponent
    lateral_offset_max_m: float
    relative_tilt_max_deg: float
    contact_dwell_min_s: float
    contact_loss_grace_s: float
    crash_tilt_deg: float
    crash_tilt_component: CrashTiltComponent
    hard_landing_includes_relative_tilt: bool
    tunnelling_penetration_m: float
    contact_normal_force_min_n: float
    analytic_contact_margin_m: float
    detector_disagreement_window_s: float


@dataclass(frozen=True)
class ObservationConfig:
    """``configs/env/observation.yaml``: which blocks are on and their clipping bounds."""

    include_last_action: bool
    include_contact: bool
    max_body_rate_rad_s: float
    max_velocity_m_s: float
    max_rel_position_m: float
    max_rel_velocity_m_s: float
    max_height_m: float


@dataclass(frozen=True)
class NoiseConfig:
    """``configs/env/noise.yaml``: the perception stand-in, applied to the perceived deck."""

    enabled: bool
    position_sigma_m: float
    velocity_sigma_m_s: float
    latency_ms: float
    hold_freq_hz: float


@dataclass(frozen=True)
class RewardConfig:
    """``configs/env/reward.yaml``: the reward weights."""

    w_progress: float
    w_vz: float
    v_safe_m_s: float
    gate_height_m: float
    w_smooth: float
    w_time: float
    r_success: float
    r_hard_landing: float
    r_off_pad: float
    r_bounce: float
    r_crash: float


def _triple(raw: Any, path: Path, key: str) -> tuple[float, float, float]:
    """Coerce a YAML sequence to a 3-tuple of floats."""
    values = [float(v) for v in raw]
    if len(values) != 3:
        raise ValueError(f"{path}: {key} must have 3 entries, got {len(values)}")
    return (values[0], values[1], values[2])


def _pair(raw: Any, path: Path, key: str) -> tuple[float, float]:
    """Coerce a YAML sequence to an ordered 2-tuple of floats."""
    values = [float(v) for v in raw]
    if len(values) != 2:
        raise ValueError(f"{path}: {key} must have 2 entries, got {len(values)}")
    if values[0] > values[1]:
        raise ValueError(f"{path}: {key} must be ordered (lo, hi), got {values}")
    return (values[0], values[1])


def load_landing(path: Path) -> LandingConfig:
    """Load ``configs/env/landing.yaml``."""
    raw = load_yaml(path)
    pyb = int(require(raw, "physics_freq_hz", path))
    ctrl = int(require(raw, "ctrl_freq_hz", path))
    if pyb <= 0 or ctrl <= 0:
        raise ValueError(f"{path}: physics_freq_hz and ctrl_freq_hz must be positive")
    if pyb % ctrl != 0:
        raise ValueError(f"{path}: physics_freq_hz {pyb} is not a multiple of ctrl_freq_hz {ctrl}")

    plat_raw = require(raw, "platform", path)
    if not isinstance(plat_raw, dict):
        raise ValueError(f"{path}: 'platform' must be a mapping")
    driver = str(plat_raw["driver"])
    if driver not in DRIVERS:
        raise ValueError(f"{path}: unknown driver {driver!r}, expected one of {list(DRIVERS)}")
    platform = PlatformConfig(
        driver=driver,
        half_extents_m=_triple(plat_raw["half_extents_m"], path, "platform.half_extents_m"),
        deck_origin_m=_triple(plat_raw["deck_origin_m"], path, "platform.deck_origin_m"),
        mass_kg=float(plat_raw["mass_kg"]),
        constraint_max_force_n=float(plat_raw["constraint_max_force_n"]),
        lateral_friction=float(plat_raw["lateral_friction"]),
        restitution=float(plat_raw["restitution"]),
    )
    if min(platform.half_extents_m) <= 0.0 or platform.mass_kg <= 0.0:
        raise ValueError(f"{path}: plate half-extents and mass must be positive")

    init_raw = require(raw, "init", path)
    bounds_raw = require(raw, "bounds", path)
    if not isinstance(init_raw, dict) or not isinstance(bounds_raw, dict):
        raise ValueError(f"{path}: 'init' and 'bounds' must be mappings")

    episode_len_s = float(require(raw, "episode_len_s", path))
    dwell_grace_s = float(require(raw, "dwell_grace_s", path))
    if episode_len_s <= 0.0 or dwell_grace_s < 0.0:
        raise ValueError(f"{path}: episode_len_s must be positive and dwell_grace_s non-negative")
    v_max = float(require(raw, "v_max_m_s", path))
    if v_max <= 0.0:
        raise ValueError(f"{path}: v_max_m_s must be positive, got {v_max}")

    return LandingConfig(
        physics_freq_hz=pyb,
        ctrl_freq_hz=ctrl,
        episode_len_s=episode_len_s,
        dwell_grace_s=dwell_grace_s,
        v_max_m_s=v_max,
        v_max_is_norm_cap=bool(require(raw, "v_max_is_norm_cap", path)),
        yaw_setpoint_deg=float(require(raw, "yaw_setpoint_deg", path)),
        platform=platform,
        init=InitConfig(
            height_above_deck_m=_pair(
                init_raw["height_above_deck_m"], path, "init.height_above_deck_m"
            ),
            lateral_m=float(init_raw["lateral_m"]),
        ),
        bounds=BoundsConfig(
            rel_xy_max_m=float(bounds_raw["rel_xy_max_m"]),
            rel_z_max_m=float(bounds_raw["rel_z_max_m"]),
            below_deck_m=float(bounds_raw["below_deck_m"]),
        ),
    )


def load_success(path: Path) -> SuccessConfig:
    """Load ``configs/env/success.yaml``."""
    raw = load_yaml(path)
    vz = str(require(raw, "vz_component", path))
    if vz not in VZ_COMPONENTS:
        raise ValueError(f"{path}: vz_component must be one of {list(VZ_COMPONENTS)}, got {vz!r}")
    crash_component = str(require(raw, "crash_tilt_component", path))
    if crash_component not in CRASH_TILT_COMPONENTS:
        raise ValueError(f"{path}: crash_tilt_component must be 'absolute' or 'relative'")
    cfg = SuccessConfig(
        rel_vertical_velocity_max_m_s=float(require(raw, "rel_vertical_velocity_max_m_s", path)),
        vz_component=vz,
        lateral_offset_max_m=float(require(raw, "lateral_offset_max_m", path)),
        relative_tilt_max_deg=float(require(raw, "relative_tilt_max_deg", path)),
        contact_dwell_min_s=float(require(raw, "contact_dwell_min_s", path)),
        contact_loss_grace_s=float(require(raw, "contact_loss_grace_s", path)),
        crash_tilt_deg=float(require(raw, "crash_tilt_deg", path)),
        crash_tilt_component=crash_component,
        hard_landing_includes_relative_tilt=bool(
            require(raw, "hard_landing_includes_relative_tilt", path)
        ),
        tunnelling_penetration_m=float(require(raw, "tunnelling_penetration_m", path)),
        contact_normal_force_min_n=float(require(raw, "contact_normal_force_min_n", path)),
        analytic_contact_margin_m=float(require(raw, "analytic_contact_margin_m", path)),
        detector_disagreement_window_s=float(require(raw, "detector_disagreement_window_s", path)),
    )
    positive = {
        "rel_vertical_velocity_max_m_s": cfg.rel_vertical_velocity_max_m_s,
        "lateral_offset_max_m": cfg.lateral_offset_max_m,
        "relative_tilt_max_deg": cfg.relative_tilt_max_deg,
        "contact_dwell_min_s": cfg.contact_dwell_min_s,
        "crash_tilt_deg": cfg.crash_tilt_deg,
        "tunnelling_penetration_m": cfg.tunnelling_penetration_m,
        "contact_normal_force_min_n": cfg.contact_normal_force_min_n,
        "analytic_contact_margin_m": cfg.analytic_contact_margin_m,
        "detector_disagreement_window_s": cfg.detector_disagreement_window_s,
    }
    bad = sorted(name for name, value in positive.items() if value <= 0.0)
    if bad:
        raise ValueError(f"{path}: these must be positive: {bad}")
    if cfg.relative_tilt_max_deg >= cfg.crash_tilt_deg:
        raise ValueError(
            f"{path}: relative_tilt_max_deg {cfg.relative_tilt_max_deg} must be below "
            f"crash_tilt_deg {cfg.crash_tilt_deg}, or no landing can be a hard_landing"
        )
    return cfg


def load_observation(path: Path) -> ObservationConfig:
    """Load ``configs/env/observation.yaml``."""
    raw = load_yaml(path)
    cfg = ObservationConfig(
        include_last_action=bool(require(raw, "include_last_action", path)),
        include_contact=bool(require(raw, "include_contact", path)),
        max_body_rate_rad_s=float(require(raw, "max_body_rate_rad_s", path)),
        max_velocity_m_s=float(require(raw, "max_velocity_m_s", path)),
        max_rel_position_m=float(require(raw, "max_rel_position_m", path)),
        max_rel_velocity_m_s=float(require(raw, "max_rel_velocity_m_s", path)),
        max_height_m=float(require(raw, "max_height_m", path)),
    )
    bounds = (
        cfg.max_body_rate_rad_s,
        cfg.max_velocity_m_s,
        cfg.max_rel_position_m,
        cfg.max_rel_velocity_m_s,
        cfg.max_height_m,
    )
    if min(bounds) <= 0.0:
        raise ValueError(f"{path}: every clipping bound must be positive, got {bounds}")
    return cfg


def load_noise(path: Path) -> NoiseConfig:
    """Load ``configs/env/noise.yaml``."""
    raw = load_yaml(path)
    cfg = NoiseConfig(
        enabled=bool(require(raw, "enabled", path)),
        position_sigma_m=float(require(raw, "position_sigma_m", path)),
        velocity_sigma_m_s=float(require(raw, "velocity_sigma_m_s", path)),
        latency_ms=float(require(raw, "latency_ms", path)),
        hold_freq_hz=float(require(raw, "hold_freq_hz", path)),
    )
    if min(cfg.position_sigma_m, cfg.velocity_sigma_m_s, cfg.latency_ms) < 0.0:
        raise ValueError(f"{path}: sigmas and latency must be non-negative")
    if cfg.hold_freq_hz <= 0.0:
        raise ValueError(f"{path}: hold_freq_hz must be positive, got {cfg.hold_freq_hz}")
    return cfg


def load_reward(path: Path) -> RewardConfig:
    """Load ``configs/env/reward.yaml``."""
    raw = load_yaml(path)
    cfg = RewardConfig(
        w_progress=float(require(raw, "w_progress", path)),
        w_vz=float(require(raw, "w_vz", path)),
        v_safe_m_s=float(require(raw, "v_safe_m_s", path)),
        gate_height_m=float(require(raw, "gate_height_m", path)),
        w_smooth=float(require(raw, "w_smooth", path)),
        w_time=float(require(raw, "w_time", path)),
        r_success=float(require(raw, "r_success", path)),
        r_hard_landing=float(require(raw, "r_hard_landing", path)),
        r_off_pad=float(require(raw, "r_off_pad", path)),
        r_bounce=float(require(raw, "r_bounce", path)),
        r_crash=float(require(raw, "r_crash", path)),
    )
    negative = sorted(
        name for name, value in vars(cfg).items() if isinstance(value, float) and value < 0.0
    )
    if negative:
        raise ValueError(
            f"{path}: these must be non-negative (penalties are magnitudes): {negative}"
        )
    return cfg
