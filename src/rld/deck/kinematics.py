"""Deck-point kinematics: pose, velocity and acceleration of a pad on a 3-DOF deck."""

from dataclasses import dataclass

import numpy as np
from dmf.typedefs import FloatArray

from rld.deck.scaling import FroudeScale

__all__ = [
    "DeckPointState",
    "angular_acceleration_rad_s2",
    "angular_velocity_rad_s",
    "deck_normal",
    "deck_point_state",
    "euler_xyz_rad",
    "rotation_matrix",
    "tilt_deg",
    "to_model_state",
]


@dataclass(frozen=True)
class DeckPointState:
    """Pose and motion of one deck point, in the world frame at one consistent scale."""

    position_m: FloatArray
    velocity_m_s: FloatArray
    acceleration_m_s2: FloatArray
    euler_xyz_rad: FloatArray
    angular_velocity_rad_s: FloatArray
    angular_acceleration_rad_s2: FloatArray
    normal: FloatArray
    tilt_deg: FloatArray


def _world_angles(roll_deg: FloatArray, pitch_deg: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Convert dmf's roll and pitch, degrees, to world-frame Euler angles, radians."""
    phi = np.radians(np.asarray(roll_deg, dtype=np.float64))
    theta = -np.radians(np.asarray(pitch_deg, dtype=np.float64))
    return phi, theta


def euler_xyz_rad(roll_deg: FloatArray, pitch_deg: FloatArray) -> FloatArray:
    """Return the world-frame ZYX Euler triple for PyBullet."""
    phi, theta = _world_angles(roll_deg, pitch_deg)
    phi, theta = np.broadcast_arrays(phi, theta)
    return np.stack([phi, theta, np.zeros_like(phi)], axis=-1)


def rotation_matrix(roll_deg: FloatArray, pitch_deg: FloatArray) -> FloatArray:
    """Return the deck's body-to-world rotation ``R = R_y(theta) R_x(phi)`` (ZYX)."""
    phi, theta = _world_angles(roll_deg, pitch_deg)
    phi, theta = np.broadcast_arrays(phi, theta)
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    zero = np.zeros_like(phi)
    rows = [
        [cos_theta, sin_theta * sin_phi, sin_theta * cos_phi],
        [zero, cos_phi, -sin_phi],
        [-sin_theta, cos_theta * sin_phi, cos_theta * cos_phi],
    ]
    return np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)


def deck_normal(roll_deg: FloatArray, pitch_deg: FloatArray) -> FloatArray:
    """Return the unit deck normal in the world frame."""
    phi, theta = _world_angles(roll_deg, pitch_deg)
    phi, theta = np.broadcast_arrays(phi, theta)
    return np.stack(
        [np.sin(theta) * np.cos(phi), -np.sin(phi), np.cos(theta) * np.cos(phi)], axis=-1
    )


def tilt_deg(roll_deg: FloatArray, pitch_deg: FloatArray) -> FloatArray:
    """Return the angle between the deck normal and world ``+z``, degrees."""
    normal_z = deck_normal(roll_deg, pitch_deg)[..., 2]
    return np.degrees(np.arccos(np.clip(normal_z, -1.0, 1.0)))


def angular_velocity_rad_s(
    roll_deg: FloatArray,
    pitch_deg: FloatArray,
    roll_rate_dps: FloatArray,
    pitch_rate_dps: FloatArray,
) -> FloatArray:
    """Return the deck's angular velocity in world axes, radians per second."""
    _, theta = _world_angles(roll_deg, pitch_deg)
    phi_dot = np.radians(np.asarray(roll_rate_dps, dtype=np.float64))
    theta_dot = -np.radians(np.asarray(pitch_rate_dps, dtype=np.float64))
    theta, phi_dot, theta_dot = np.broadcast_arrays(theta, phi_dot, theta_dot)
    return np.stack([phi_dot * np.cos(theta), theta_dot, -phi_dot * np.sin(theta)], axis=-1)


def angular_acceleration_rad_s2(
    roll_deg: FloatArray,
    pitch_deg: FloatArray,
    roll_rate_dps: FloatArray,
    pitch_rate_dps: FloatArray,
    roll_acc_dps2: FloatArray,
    pitch_acc_dps2: FloatArray,
) -> FloatArray:
    """Return the deck's angular acceleration in world axes, radians per second squared."""
    _, theta = _world_angles(roll_deg, pitch_deg)
    phi_dot = np.radians(np.asarray(roll_rate_dps, dtype=np.float64))
    theta_dot = -np.radians(np.asarray(pitch_rate_dps, dtype=np.float64))
    phi_ddot = np.radians(np.asarray(roll_acc_dps2, dtype=np.float64))
    theta_ddot = -np.radians(np.asarray(pitch_acc_dps2, dtype=np.float64))
    theta, phi_dot, theta_dot, phi_ddot, theta_ddot = np.broadcast_arrays(
        theta, phi_dot, theta_dot, phi_ddot, theta_ddot
    )
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    return np.stack(
        [
            phi_ddot * cos_theta - phi_dot * theta_dot * sin_theta,
            theta_ddot,
            -phi_ddot * sin_theta - phi_dot * theta_dot * cos_theta,
        ],
        axis=-1,
    )


def deck_point_state(
    *,
    roll_deg: FloatArray,
    pitch_deg: FloatArray,
    heave_m: FloatArray,
    roll_rate_dps: FloatArray,
    pitch_rate_dps: FloatArray,
    heave_rate_m_s: FloatArray,
    roll_acc_dps2: FloatArray,
    pitch_acc_dps2: FloatArray,
    heave_acc_m_s2: FloatArray,
    r_pad_m: tuple[float, float, float],
) -> DeckPointState:
    """Evaluate one deck point's pose, velocity and acceleration analytically."""
    rot = rotation_matrix(roll_deg, pitch_deg)
    offset = np.einsum("...ij,j->...i", rot, np.asarray(r_pad_m, dtype=np.float64))
    omega = angular_velocity_rad_s(roll_deg, pitch_deg, roll_rate_dps, pitch_rate_dps)
    alpha = angular_acceleration_rad_s2(
        roll_deg, pitch_deg, roll_rate_dps, pitch_rate_dps, roll_acc_dps2, pitch_acc_dps2
    )
    heave = np.broadcast_to(np.asarray(heave_m, dtype=np.float64), offset.shape[:-1])
    heave_rate = np.broadcast_to(np.asarray(heave_rate_m_s, dtype=np.float64), offset.shape[:-1])
    heave_acc = np.broadcast_to(np.asarray(heave_acc_m_s2, dtype=np.float64), offset.shape[:-1])
    zero = np.zeros_like(heave)
    position = offset + np.stack([zero, zero, heave], axis=-1)
    velocity = np.stack([zero, zero, heave_rate], axis=-1) + np.cross(omega, offset)
    acceleration = (
        np.stack([zero, zero, heave_acc], axis=-1)
        + np.cross(alpha, offset)
        + np.cross(omega, np.cross(omega, offset))
    )
    return DeckPointState(
        position_m=position,
        velocity_m_s=velocity,
        acceleration_m_s2=acceleration,
        euler_xyz_rad=euler_xyz_rad(roll_deg, pitch_deg),
        angular_velocity_rad_s=omega,
        angular_acceleration_rad_s2=alpha,
        normal=deck_normal(roll_deg, pitch_deg),
        tilt_deg=tilt_deg(roll_deg, pitch_deg),
    )


def to_model_state(state_full: DeckPointState, scale: FroudeScale) -> DeckPointState:
    """Froude-scale a full-scale deck-point state to model scale."""
    return DeckPointState(
        position_m=scale.length(state_full.position_m),
        velocity_m_s=scale.velocity(state_full.velocity_m_s),
        acceleration_m_s2=scale.acceleration(state_full.acceleration_m_s2),
        euler_xyz_rad=state_full.euler_xyz_rad,
        angular_velocity_rad_s=scale.angular_rate(state_full.angular_velocity_rad_s),
        angular_acceleration_rad_s2=state_full.angular_acceleration_rad_s2 / scale.lam,
        normal=state_full.normal,
        tilt_deg=state_full.tilt_deg,
    )
