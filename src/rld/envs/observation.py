"""The observation vector: a declared field table, its Box, and the builder."""

from dataclasses import dataclass
from functools import cache

import numpy as np
from dmf.typedefs import FloatArray
from gymnasium.spaces import Box

from rld.envs.config import ObservationConfig
from rld.envs.platform import PlatformSample
from rld.envs.touchdown import DroneCollisionGeometry, analytic_clearance_m, relative_tilt_deg

__all__ = ["OBS_DTYPE", "ObsField", "build_observation", "obs_fields", "observation_space"]

OBS_DTYPE = np.float32


@dataclass(frozen=True)
class ObsField:
    """One named block of the observation vector."""

    name: str
    size: int
    unit: str
    frame: str
    low: float
    high: float


@cache
def obs_fields(cfg: ObservationConfig) -> tuple[ObsField, ...]:
    """Return the observation layout for one config."""
    fields = [
        ObsField("attitude", 3, "rad", "world", -np.pi, np.pi),
        ObsField(
            "body_rates", 3, "rad/s", "body", -cfg.max_body_rate_rad_s, cfg.max_body_rate_rad_s
        ),
        ObsField("velocity", 3, "m/s", "drone-yaw", -cfg.max_velocity_m_s, cfg.max_velocity_m_s),
        ObsField(
            "rel_position", 3, "m", "drone-yaw", -cfg.max_rel_position_m, cfg.max_rel_position_m
        ),
        ObsField(
            "rel_velocity",
            3,
            "m/s",
            "drone-yaw",
            -cfg.max_rel_velocity_m_s,
            cfg.max_rel_velocity_m_s,
        ),
        ObsField("deck_normal", 3, "1", "drone-yaw", -1.0, 1.0),
        ObsField("rel_tilt", 1, "rad", "-", 0.0, np.pi),
        ObsField("height", 1, "m", "deck normal", -cfg.max_height_m, cfg.max_height_m),
        ObsField("time_fraction", 1, "1", "-", 0.0, 1.0),
    ]
    if cfg.include_last_action:
        fields.append(ObsField("last_action", 3, "1", "world", -1.0, 1.0))
    if cfg.include_contact:
        fields.append(ObsField("in_contact", 1, "1", "-", 0.0, 1.0))
    return tuple(fields)


@cache
def observation_space(cfg: ObservationConfig) -> Box:
    """Build the flat ``Box`` the layout describes."""
    fields = obs_fields(cfg)
    low = np.concatenate([np.full(field.size, field.low) for field in fields]).astype(OBS_DTYPE)
    high = np.concatenate([np.full(field.size, field.high) for field in fields]).astype(OBS_DTYPE)
    return Box(low=low, high=high, dtype=OBS_DTYPE)


def _yaw_frame(yaw_rad: float) -> FloatArray:
    """Return the world-to-drone-yaw rotation matrix."""
    cos_yaw, sin_yaw = np.cos(yaw_rad), np.sin(yaw_rad)
    return np.array(
        [[cos_yaw, sin_yaw, 0.0], [-sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )


def build_observation(
    *,
    cfg: ObservationConfig,
    drone_position_m: FloatArray,
    drone_rpy_rad: FloatArray,
    drone_velocity_m_s: FloatArray,
    drone_body_rates_rad_s: FloatArray,
    drone_rotation: FloatArray,
    deck: PlatformSample,
    geometry: DroneCollisionGeometry,
    time_fraction: float,
    last_action: FloatArray,
    in_contact: bool,
) -> FloatArray:
    """Assemble one observation vector."""
    yaw = float(drone_rpy_rad[2])
    rot_yaw = _yaw_frame(yaw)
    normal = np.asarray(deck.normal, dtype=np.float64)

    rel_position_world = np.asarray(deck.position_m, dtype=np.float64) - np.asarray(
        drone_position_m, dtype=np.float64
    )
    rel_velocity_world = np.asarray(deck.velocity_m_s, dtype=np.float64) - np.asarray(
        drone_velocity_m_s, dtype=np.float64
    )
    relative_block = np.concatenate([rot_yaw @ rel_position_world, rot_yaw @ rel_velocity_world])

    blocks: list[FloatArray] = [
        np.asarray(drone_rpy_rad, dtype=np.float64).reshape(3),
        np.asarray(drone_body_rates_rad_s, dtype=np.float64).reshape(3),
        rot_yaw @ np.asarray(drone_velocity_m_s, dtype=np.float64),
        relative_block[0:3],
        relative_block[3:6],
        rot_yaw @ normal,
        np.array([np.radians(relative_tilt_deg(drone_rotation[:, 2], normal))]),
        np.array([analytic_clearance_m(drone_position_m, drone_rotation, deck, geometry)]),
        np.array([time_fraction]),
    ]
    if cfg.include_last_action:
        blocks.append(np.asarray(last_action, dtype=np.float64).reshape(3))
    if cfg.include_contact:
        blocks.append(np.array([1.0 if in_contact else 0.0]))

    vector = np.concatenate(blocks)
    space = observation_space(cfg)
    return np.clip(vector, space.low.astype(np.float64), space.high.astype(np.float64)).astype(
        OBS_DTYPE
    )
