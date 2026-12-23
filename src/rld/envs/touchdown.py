"""Touchdown detection, by two independent paths, and the six-class outcome rule."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pybullet as pyb
from dmf.typedefs import FloatArray

from rld.envs.config import SuccessConfig
from rld.envs.platform import PlatformSample

__all__ = [
    "OUTCOMES",
    "TERMINATION_REASONS",
    "ContactPoll",
    "DroneCollisionGeometry",
    "Outcome",
    "TerminationReason",
    "TouchdownRecord",
    "analytic_clearance_m",
    "analytic_touchdown",
    "classify",
    "contact_touchdown",
    "ground_contact",
    "lowest_point_offset_m",
    "poll_contacts",
    "relative_tilt_deg",
]

#: The six outcome classes, exhaustive and mutually exclusive, in the order ``classify`` matches
#: them (first match wins).
type Outcome = Literal["crash", "off_pad", "hard_landing", "bounce", "success", "timeout"]

#: Tuple form of ``Outcome``, in match order.
OUTCOMES: tuple[Outcome, ...] = (
    "crash",
    "off_pad",
    "hard_landing",
    "bounce",
    "success",
    "timeout",
)

#: Free-text reason recorded beside every outcome. Keeps the ``crash`` bar decomposable without
#: adding a seventh class.
type TerminationReason = Literal[
    "ground_contact",
    "off_plate_strike",
    "tilt_gt_crash",
    "below_deck",
    "out_of_bounds",
    "dwell_complete",
    "release",
    "time_limit",
]

#: Tuple form of ``TerminationReason``.
TERMINATION_REASONS: tuple[TerminationReason, ...] = (
    "ground_contact",
    "off_plate_strike",
    "tilt_gt_crash",
    "below_deck",
    "out_of_bounds",
    "dwell_complete",
    "release",
    "time_limit",
)


@dataclass(frozen=True)
class DroneCollisionGeometry:
    """The drone's collision cylinder, as parsed from its URDF by ``BaseAviary``."""

    height_m: float
    radius_m: float
    z_offset_m: float


@dataclass(frozen=True)
class TouchdownRecord:
    """The state of one touchdown event, from one of the two detectors."""

    t_model_s: float
    t_episode_s: float
    source: Literal["contact", "analytic"]
    rel_velocity_m_s: FloatArray
    rel_vz_normal_m_s: float
    rel_vz_world_z_m_s: float
    lateral_offset_m: float
    rel_tilt_deg: float
    abs_tilt_deg: float
    deck_tilt_deg: float
    penetration_m: float
    n_contacts: int
    on_plate: bool

    @property
    def closing_speed_normal_m_s(self) -> float:
        """Closing speed into the deck surface, metres per second model scale, ``>= 0``."""
        return max(0.0, -self.rel_vz_normal_m_s)

    @property
    def closing_speed_world_z_m_s(self) -> float:
        """Closing speed under the world-z reading, metres per second model scale, ``>= 0``."""
        return max(0.0, -self.rel_vz_world_z_m_s)


def _unit(vector: FloatArray) -> FloatArray:
    """Return a unit vector, dimensionless."""
    norm = float(np.linalg.norm(vector))
    return vector if norm < 1e-12 else np.asarray(vector / norm, dtype=np.float64)


def relative_tilt_deg(drone_body_z: FloatArray, reference: FloatArray) -> float:
    """Return the angle between the drone's body z axis and a reference direction."""
    cosine = float(np.clip(np.dot(_unit(drone_body_z), _unit(reference)), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def lowest_point_offset_m(
    drone_body_z: FloatArray, direction: FloatArray, geometry: DroneCollisionGeometry
) -> float:
    """Return how far the drone's collision cylinder reaches below its body origin."""
    axis = _unit(drone_body_z)
    normal = _unit(direction)
    cosine = float(np.clip(np.dot(axis, normal), -1.0, 1.0))
    sine = float(np.sqrt(max(0.0, 1.0 - cosine * cosine)))
    half_height = 0.5 * geometry.height_m
    support = half_height * abs(cosine) + geometry.radius_m * sine
    return float(support - geometry.z_offset_m * cosine)


def analytic_clearance_m(
    drone_position_m: FloatArray,
    drone_rotation: FloatArray,
    deck: PlatformSample,
    geometry: DroneCollisionGeometry,
) -> float:
    """Return the signed clearance from the drone's lowest point to the pad plane."""
    normal = _unit(deck.normal)
    offset = np.asarray(drone_position_m, dtype=np.float64) - np.asarray(
        deck.position_m, dtype=np.float64
    )
    height = float(np.dot(offset, normal))
    return height - lowest_point_offset_m(drone_rotation[:, 2], normal, geometry)


def _deck_frame_offset_m(
    drone_position_m: FloatArray, deck: PlatformSample
) -> tuple[float, float, float]:
    """Return the drone's offset from the pad centre expressed in the deck's body frame."""
    rot = np.asarray(pyb.getMatrixFromQuaternion(list(deck.quaternion)), dtype=np.float64).reshape(
        3, 3
    )
    offset = np.asarray(drone_position_m, dtype=np.float64) - np.asarray(
        deck.position_m, dtype=np.float64
    )
    local = rot.T @ offset
    return (float(local[0]), float(local[1]), float(local[2]))


def _build_record(
    *,
    source: Literal["contact", "analytic"],
    t_model_s: float,
    t_episode_s: float,
    drone_position_m: FloatArray,
    drone_velocity_m_s: FloatArray,
    drone_rotation: FloatArray,
    deck: PlatformSample,
    half_extents_m: tuple[float, float, float],
    penetration_m: float,
    n_contacts: int,
) -> TouchdownRecord:
    """Assemble one ``TouchdownRecord`` from states both detectors already have."""
    rel_velocity = np.asarray(drone_velocity_m_s, dtype=np.float64) - np.asarray(
        deck.velocity_m_s, dtype=np.float64
    )
    normal = _unit(deck.normal)
    dx, dy, _ = _deck_frame_offset_m(drone_position_m, deck)
    return TouchdownRecord(
        t_model_s=float(t_model_s),
        t_episode_s=float(t_episode_s),
        source=source,
        rel_velocity_m_s=rel_velocity,
        rel_vz_normal_m_s=float(np.dot(rel_velocity, normal)),
        rel_vz_world_z_m_s=float(rel_velocity[2]),
        lateral_offset_m=float(np.hypot(dx, dy)),
        rel_tilt_deg=relative_tilt_deg(drone_rotation[:, 2], normal),
        abs_tilt_deg=relative_tilt_deg(drone_rotation[:, 2], np.array([0.0, 0.0, 1.0])),
        deck_tilt_deg=float(deck.tilt_deg),
        penetration_m=float(penetration_m),
        n_contacts=int(n_contacts),
        on_plate=bool(abs(dx) <= half_extents_m[0] and abs(dy) <= half_extents_m[1]),
    )


@dataclass(frozen=True)
class ContactPoll:
    """One physics substep's drone contacts, from a single PyBullet query."""

    deck_distances: tuple[float, ...]
    touches_ground: bool


def poll_contacts(
    *, client: int, drone_id: int, deck_id: int, plane_id: int, cfg: SuccessConfig
) -> ContactPoll:
    """Read and partition the drone's contacts for one physics substep."""
    points = pyb.getContactPoints(bodyA=drone_id, physicsClientId=client)
    deck: list[float] = []
    ground = False
    for point in points:
        if float(point[9]) <= cfg.contact_normal_force_min_n:
            continue
        other = int(point[2])
        if other == deck_id:
            deck.append(float(point[8]))
        elif other == plane_id:
            ground = True
    return ContactPoll(deck_distances=tuple(deck), touches_ground=ground)


def contact_touchdown(
    *,
    poll: ContactPoll,
    t_model_s: float,
    t_episode_s: float,
    drone_position_m: FloatArray,
    drone_velocity_m_s: FloatArray,
    drone_rotation: FloatArray,
    deck: PlatformSample,
    half_extents_m: tuple[float, float, float],
) -> TouchdownRecord | None:
    """Detect drone-versus-deck contact from PyBullet's contact manifold."""
    distances = poll.deck_distances
    if not distances:
        return None
    return _build_record(
        source="contact",
        t_model_s=t_model_s,
        t_episode_s=t_episode_s,
        drone_position_m=drone_position_m,
        drone_velocity_m_s=drone_velocity_m_s,
        drone_rotation=drone_rotation,
        deck=deck,
        half_extents_m=half_extents_m,
        penetration_m=min(distances),
        n_contacts=len(distances),
    )


def analytic_touchdown(
    *,
    t_model_s: float,
    t_episode_s: float,
    drone_position_m: FloatArray,
    drone_velocity_m_s: FloatArray,
    drone_rotation: FloatArray,
    deck: PlatformSample,
    half_extents_m: tuple[float, float, float],
    geometry: DroneCollisionGeometry,
    contact_margin_m: float,
) -> TouchdownRecord | None:
    """Detect touchdown from recorded states only, with no PyBullet contact query."""
    clearance = analytic_clearance_m(drone_position_m, drone_rotation, deck, geometry)
    if clearance > contact_margin_m:
        return None
    dx, dy, _ = _deck_frame_offset_m(drone_position_m, deck)
    reach = geometry.radius_m
    if abs(dx) > half_extents_m[0] + reach or abs(dy) > half_extents_m[1] + reach:
        return None
    return _build_record(
        source="analytic",
        t_model_s=t_model_s,
        t_episode_s=t_episode_s,
        drone_position_m=drone_position_m,
        drone_velocity_m_s=drone_velocity_m_s,
        drone_rotation=drone_rotation,
        deck=deck,
        half_extents_m=half_extents_m,
        penetration_m=clearance,
        n_contacts=0,
    )


def ground_contact(*, client: int, drone_id: int, plane_id: int, cfg: SuccessConfig) -> bool:
    """Report whether the drone is touching PyBullet's ground plane."""
    points = pyb.getContactPoints(bodyA=drone_id, bodyB=plane_id, physicsClientId=client)
    return any(float(point[9]) > cfg.contact_normal_force_min_n for point in points)


def classify(
    record: TouchdownRecord | None,
    *,
    dwell_s: float,
    contact_lost: bool,
    crash: bool,
    timed_out: bool,
    cfg: SuccessConfig,
) -> Outcome:
    """Assign one of the six outcome classes. A pure function of its arguments."""
    if crash:
        return "crash"
    if record is not None:
        if record.lateral_offset_m > cfg.lateral_offset_max_m:
            return "off_pad"
        too_fast = record.closing_speed_normal_m_s > cfg.rel_vertical_velocity_max_m_s
        too_tilted = (
            cfg.hard_landing_includes_relative_tilt
            and record.rel_tilt_deg > cfg.relative_tilt_max_deg
        )
        if too_fast or too_tilted:
            return "hard_landing"
        if contact_lost:
            return "bounce"
        if dwell_s >= cfg.contact_dwell_min_s:
            return "success"
    if timed_out:
        return "timeout"
    raise ValueError(
        "no outcome class matched: no touchdown, no crash and no timeout. The episode "
        "ended for a reason the classifier does not know about."
    )
