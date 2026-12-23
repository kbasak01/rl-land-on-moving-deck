"""Named, world-frame access to the observation, and the setpoint-to-action conversion."""

from dataclasses import dataclass
from functools import cache

import numpy as np
from dmf.typedefs import FloatArray

from rld.envs.config import LandingConfig, ObservationConfig
from rld.envs.observation import obs_fields

__all__ = [
    "ACTION_DTYPE",
    "ObsLayout",
    "ObsView",
    "deck_angles_deg",
    "obs_layout",
    "setpoint_to_action",
    "view",
]

#: The dtype actions are returned in; the action space is ``Box(-1, 1, (3,), float32)``.
ACTION_DTYPE = np.float32


@dataclass(frozen=True)
class ObsLayout:
    """Offsets of every observation block, from the declared layout table."""

    slices: dict[str, slice]
    size: int

    def __hash__(self) -> int:
        """Hash on the ordered block offsets, so the layout can key a cache."""
        return hash(tuple((k, s.start, s.stop) for k, s in self.slices.items()))

    def block(self, obs: FloatArray, name: str) -> FloatArray:
        """Return one block as float64."""
        return np.asarray(obs[self.slices[name]], dtype=np.float64)


@cache
def obs_layout(cfg: ObservationConfig) -> ObsLayout:
    """Return the block offsets for one observation config."""
    slices: dict[str, slice] = {}
    start = 0
    for obs_field in obs_fields(cfg):
        slices[obs_field.name] = slice(start, start + obs_field.size)
        start += obs_field.size
    return ObsLayout(slices=slices, size=start)


def _yaw_to_world(yaw_rad: float) -> FloatArray:
    """Return ``R_z(+yaw)``, the drone-yaw-to-world rotation."""
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def deck_angles_deg(normal_world: FloatArray) -> tuple[float, float]:
    """Recover deck roll and pitch from the unit deck normal."""
    n = np.asarray(normal_world, dtype=np.float64).reshape(3)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    roll = -np.arcsin(np.clip(n[1], -1.0, 1.0))
    pitch = np.arctan2(-n[0], n[2])
    return float(np.degrees(roll)), float(np.degrees(pitch))


@dataclass(frozen=True)
class ObsView:
    """One observation, rotated to the world frame and named."""

    yaw_rad: float
    velocity_m_s: FloatArray
    rel_position_m: FloatArray
    rel_velocity_m_s: FloatArray
    deck_velocity_m_s: FloatArray
    deck_normal: FloatArray
    deck_roll_deg: float
    deck_pitch_deg: float
    height_m: float
    time_fraction: float
    in_contact: bool

    @property
    def lateral_error_m(self) -> FloatArray:
        """``(x, y)`` of ``p_pad - p_drone``, metres model scale, world frame."""
        return self.rel_position_m[:2]


def view(obs: FloatArray, layout: ObsLayout) -> ObsView:
    """Read one observation through its layout, in the world frame."""
    vector = np.asarray(obs).reshape(-1)
    if vector.size != layout.size:
        raise ValueError(f"observation has {vector.size} entries, layout expects {layout.size}")
    yaw = float(layout.block(vector, "attitude")[2])
    rot = _yaw_to_world(yaw)
    velocity = rot @ layout.block(vector, "velocity")
    rel_velocity = rot @ layout.block(vector, "rel_velocity")
    normal = rot @ layout.block(vector, "deck_normal")
    roll_deg, pitch_deg = deck_angles_deg(normal)
    in_contact = "in_contact" in layout.slices and bool(layout.block(vector, "in_contact")[0] > 0.5)
    return ObsView(
        yaw_rad=yaw,
        velocity_m_s=velocity,
        rel_position_m=rot @ layout.block(vector, "rel_position"),
        rel_velocity_m_s=rel_velocity,
        deck_velocity_m_s=velocity + rel_velocity,
        deck_normal=normal,
        deck_roll_deg=roll_deg,
        deck_pitch_deg=pitch_deg,
        height_m=float(layout.block(vector, "height")[0]),
        time_fraction=float(layout.block(vector, "time_fraction")[0]),
        in_contact=in_contact,
    )


def setpoint_to_action(setpoint_m_s: FloatArray, landing: LandingConfig) -> FloatArray:
    """Convert a world-frame velocity setpoint to the shared normalised action."""
    command = np.asarray(setpoint_m_s, dtype=np.float64).reshape(3)
    v_max = landing.v_max_m_s
    if landing.v_max_is_norm_cap:
        speed = float(np.linalg.norm(command))
        if speed > v_max:
            command = command * (v_max / speed)
    action = np.clip(command / v_max, -1.0, 1.0)
    return action.astype(ACTION_DTYPE)
