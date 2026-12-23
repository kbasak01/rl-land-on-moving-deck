"""The deck plate as a PyBullet body, driven along the bridge's deck-point trajectory."""

from dataclasses import dataclass, fields
from typing import Protocol

import numpy as np
import pybullet as pyb
from dmf.data.splits import RealizationKey, realization_key
from dmf.typedefs import FloatArray

from rld.deck.bridge import (
    DeckMotionSource,
    DeckPointTrajectory,
    JonswapDeckMotion,
    MotionChannels,
    load_vessel_cached,
)
from rld.deck.config import PadConfig
from rld.deck.kinematics import DeckPointState, deck_point_state
from rld.deck.scaling import FroudeScale
from rld.deck.sinusoid import SinusoidDeckMotion
from rld.envs.config import PlatformConfig

__all__ = [
    "DECK_CHUNK_SAMPLES",
    "PAD_MARKER_RGBA",
    "PLATE_RGBA",
    "DeckPlatform",
    "EpisodeMotionSource",
    "DeckTrajectory",
    "LazyDeckTrajectory",
    "PlatformSample",
    "StaticDeckMotion",
    "build_trajectory",
    "pad_offset_model_m",
    "quaternion_angle_rad",
]

#: Samples in the first lazily synthesised deck chunk: 240 physics samples = 1.0 s model = 30
#: control steps.
DECK_CHUNK_SAMPLES: int = 240

#: Plate colour, RGBA in [0, 1]. Visual only; DIRECT mode ignores it.
PLATE_RGBA: tuple[float, float, float, float] = (0.35, 0.38, 0.42, 1.0)

#: Painted-pad marker colour, RGBA in [0, 1].
PAD_MARKER_RGBA: tuple[float, float, float, float] = (0.95, 0.75, 0.15, 1.0)

#: Thickness of the painted-pad visual disc, metres model scale. Visual only -- it carries no
#: collision shape, so it cannot change a contact.
PAD_MARKER_HEIGHT_M: float = 1.0e-3


class EpisodeMotionSource(DeckMotionSource, Protocol):
    """``DeckMotionSource`` plus the one method an episode needs."""

    def episode_start_window_s(self, episode_len_model_s: float) -> tuple[float, float]:
        """Return the model-scale window of legal episode start offsets, seconds."""
        ...


def _vec(value: object, size: int) -> FloatArray:
    """Narrow an untyped PyBullet return into a fixed-length float64 array."""
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size != size:
        raise ValueError(f"expected {size} entries from PyBullet, got {array.size}")
    return array


def quaternion_angle_rad(a: FloatArray, b: FloatArray) -> float:
    """Return the rotation angle between two unit quaternions, radians."""
    dot = float(np.clip(abs(float(np.dot(a, b))), -1.0, 1.0))
    return float(2.0 * np.arccos(dot))


@dataclass(frozen=True)
class PlatformSample:
    """The analytic deck state at one physics instant, ready for PyBullet."""

    t_model_s: float
    position_m: FloatArray
    quaternion: FloatArray
    euler_xyz_rad: FloatArray
    velocity_m_s: FloatArray
    angular_velocity_rad_s: FloatArray
    acceleration_m_s2: FloatArray
    normal: FloatArray
    tilt_deg: float


@dataclass(frozen=True)
class DeckTrajectory:
    """A deck-point trajectory evaluated on a block of the physics grid."""

    pad: str
    t_model_s: FloatArray
    position_m: FloatArray
    quaternion: FloatArray
    state: DeckPointState

    def __len__(self) -> int:
        return int(self.t_model_s.size)

    def sample(self, index: int) -> PlatformSample:
        """Return one physics instant."""
        if not 0 <= index < len(self):
            raise IndexError(f"deck sample {index} out of range [0, {len(self)})")
        return PlatformSample(
            t_model_s=float(self.t_model_s[index]),
            position_m=self.position_m[index],
            quaternion=self.quaternion[index],
            euler_xyz_rad=self.state.euler_xyz_rad[index],
            velocity_m_s=self.state.velocity_m_s[index],
            angular_velocity_rad_s=self.state.angular_velocity_rad_s[index],
            acceleration_m_s2=self.state.acceleration_m_s2[index],
            normal=self.state.normal[index],
            tilt_deg=float(self.state.tilt_deg[index]),
        )


def pad_offset_model_m(
    vessel: str, pads: PadConfig, scale: FroudeScale, pad: str
) -> tuple[float, float, float]:
    """Return a pad's lever arm from the ship's mean-position CG, metres model scale."""
    length_full_m = float(load_vessel_cached(vessel).length_m)
    arm_full = pads.spec(pad).r_pad_full_m(length_full_m)
    arm_model = [float(scale.length(np.asarray(value, dtype=np.float64))) for value in arm_full]
    return (arm_model[0], arm_model[1], arm_model[2])


def _anchored(
    traj: DeckPointTrajectory,
    cfg: PlatformConfig,
    pad_offset_m: tuple[float, float, float],
) -> DeckTrajectory:
    """Anchor a bridge trajectory at the plate: add the origin, build the quaternions."""
    origin = np.asarray(cfg.deck_origin_m, dtype=np.float64) - np.asarray(
        pad_offset_m, dtype=np.float64
    )
    position = np.asarray(traj.state.position_m, dtype=np.float64) + origin
    quaternion = np.asarray(
        [pyb.getQuaternionFromEuler(list(euler)) for euler in traj.state.euler_xyz_rad],
        dtype=np.float64,
    )
    return DeckTrajectory(
        pad=traj.pad,
        t_model_s=np.asarray(traj.t_model_s, dtype=np.float64),
        position_m=position,
        quaternion=quaternion,
        state=traj.state,
    )


def build_trajectory(
    motion: DeckMotionSource,
    pad: str,
    cfg: PlatformConfig,
    t_model_s: FloatArray,
    pad_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> DeckTrajectory:
    """Evaluate one pad's trajectory on a physics-rate time grid, anchored at the plate."""
    traj: DeckPointTrajectory = motion.deck_point(np.asarray(t_model_s, dtype=np.float64), pad)
    return _anchored(traj, cfg, pad_offset_m)


class LazyDeckTrajectory:
    """One episode's deck trajectory, synthesised in chunks as the episode reaches them."""

    def __init__(
        self,
        motion: DeckMotionSource,
        pad: str,
        cfg: PlatformConfig,
        t_model_s: FloatArray,
        pad_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        chunk_samples: int = DECK_CHUNK_SAMPLES,
    ) -> None:
        if chunk_samples < 1:
            raise ValueError(f"chunk_samples must be positive, got {chunk_samples}")
        self.pad = pad
        self.t_model_s = np.asarray(t_model_s, dtype=np.float64).reshape(-1)
        if self.t_model_s.size == 0:
            raise ValueError("empty deck grid")
        self._motion = motion
        self._cfg = cfg
        self._pad_offset_m = pad_offset_m
        self._lazy = isinstance(motion, JonswapDeckMotion | SinusoidDeckMotion | StaticDeckMotion)
        self.chunk_samples = int(chunk_samples) if self._lazy else int(self.t_model_s.size)
        self._chunks: dict[int, DeckTrajectory] = {}

    def __len__(self) -> int:
        return int(self.t_model_s.size)

    @property
    def lazy(self) -> bool:
        """Whether the source is evaluated in chunks (False: one eager full-grid chunk)."""
        return self._lazy

    @property
    def chunks_evaluated(self) -> int:
        """Chunks synthesised so far this episode, dimensionless."""
        return len(self._chunks)

    def _bounds(self, k: int) -> tuple[int, int]:
        """Return chunk ``k``'s sample range ``[start, stop)``."""
        start = 0 if k == 0 else self.chunk_samples << (k - 1)
        return start, min(self.chunk_samples << k, len(self))

    def _chunk_index(self, index: int) -> int:
        """Return the chunk holding one sample index."""
        return (index // self.chunk_samples).bit_length()

    def _chunk(self, k: int) -> DeckTrajectory:
        """Return chunk ``k``, synthesising it on first use."""
        chunk = self._chunks.get(k)
        if chunk is not None:
            return chunk
        start, stop = self._bounds(k)
        motion = self._motion
        if isinstance(motion, JonswapDeckMotion):
            traj = motion.deck_point_rows(self.t_model_s, self.pad, start, stop)
        else:
            traj = motion.deck_point(self.t_model_s[start:stop], self.pad)
        chunk = _anchored(traj, self._cfg, self._pad_offset_m)
        self._chunks[k] = chunk
        return chunk

    def sample(self, index: int) -> PlatformSample:
        """Return one physics instant, synthesising its chunk if needed."""
        if not 0 <= index < len(self):
            raise IndexError(f"deck sample {index} out of range [0, {len(self)})")
        k = self._chunk_index(index)
        return self._chunk(k).sample(index - self._bounds(k)[0])

    def full(self) -> DeckTrajectory:
        """Synthesise every remaining chunk and return the whole grid as one trajectory."""
        parts = [self._chunk(k) for k in range(self._chunk_index(len(self) - 1) + 1)]
        state = DeckPointState(
            **{
                f.name: np.concatenate([getattr(p.state, f.name) for p in parts])
                for f in fields(DeckPointState)
            }
        )
        return DeckTrajectory(
            pad=self.pad,
            t_model_s=np.concatenate([p.t_model_s for p in parts]),
            position_m=np.concatenate([p.position_m for p in parts]),
            quaternion=np.concatenate([p.quaternion for p in parts]),
            state=state,
        )


class StaticDeckMotion:
    """A zero-motion ``DeckMotionSource``: a pad on flat water."""

    def __init__(self, duration_s: float = 120.0) -> None:
        if duration_s <= 0.0:
            raise ValueError(f"duration_s must be positive, got {duration_s}")
        self.duration_s = float(duration_s)

    @property
    def key(self) -> RealizationKey:
        """Return a dmf-shaped key identifying this fixture, so rows stay self-describing."""
        return realization_key("static", 180.0, 0.0, "static", 0)

    @property
    def t_model_window_s(self) -> tuple[float, float]:
        """Usable model-scale span, seconds, as ``(lo, hi)``."""
        return (0.0, self.duration_s)

    def episode_start_window_s(self, episode_len_model_s: float) -> tuple[float, float]:
        """Return the model-scale window of legal episode start offsets, seconds."""
        lo, hi = self.t_model_window_s
        if not 0.0 < episode_len_model_s <= hi - lo:
            raise ValueError(
                f"episode of {episode_len_model_s} s (model) does not fit in {(lo, hi)}"
            )
        return (lo, hi - episode_len_model_s)

    def full_time_s(self, t_model_s: FloatArray) -> FloatArray:
        """Map model-scale seconds to full-scale seconds; the identity for a static deck."""
        return np.asarray(t_model_s, dtype=np.float64)

    def channels(self, t_full_s: FloatArray) -> MotionChannels:
        """Return all-zero motion channels."""
        t = self._checked(t_full_s)
        zeros = np.zeros_like(t)
        return MotionChannels(
            t_full_s=t,
            roll_deg=zeros,
            pitch_deg=zeros.copy(),
            heave_m=zeros.copy(),
            roll_rate_dps=zeros.copy(),
            pitch_rate_dps=zeros.copy(),
            heave_rate_m_s=zeros.copy(),
            heave_acc_m_s2=zeros.copy(),
            roll_acc_dps2=zeros.copy(),
            pitch_acc_dps2=zeros.copy(),
        )

    def deck_point(self, t_model_s: FloatArray, pad: str) -> DeckPointTrajectory:
        """Return a motionless pad trajectory."""
        t = self._checked(t_model_s)
        zeros = np.zeros_like(t)
        state = deck_point_state(
            roll_deg=zeros,
            pitch_deg=zeros,
            heave_m=zeros,
            roll_rate_dps=zeros,
            pitch_rate_dps=zeros,
            heave_rate_m_s=zeros,
            roll_acc_dps2=zeros,
            pitch_acc_dps2=zeros,
            heave_acc_m_s2=zeros,
            r_pad_m=(0.0, 0.0, 0.0),
        )
        return DeckPointTrajectory(pad=pad, t_model_s=t, t_full_s=t, state=state)

    def _checked(self, t_s: FloatArray) -> FloatArray:
        """Validate a time grid against the pretend record."""
        t = np.asarray(t_s, dtype=np.float64)
        if t.size and (float(t.min()) < -1e-9 or float(t.max()) > self.duration_s + 1e-9):
            raise ValueError(
                f"times [{float(t.min())}, {float(t.max())}] leave the static record "
                f"[0, {self.duration_s}]"
            )
        return t


class DeckPlatform:
    """The deck plate body and its driver."""

    def __init__(self, cfg: PlatformConfig, pad_radius_m: float) -> None:
        if pad_radius_m <= 0.0:
            raise ValueError(f"pad_radius_m must be positive, got {pad_radius_m}")
        if pad_radius_m > min(cfg.half_extents_m[0], cfg.half_extents_m[1]):
            raise ValueError(
                f"pad radius {pad_radius_m} m does not fit on a "
                f"{2 * cfg.half_extents_m[0]} x {2 * cfg.half_extents_m[1]} m plate"
            )
        self.cfg = cfg
        self.pad_radius_m = float(pad_radius_m)
        self._client: int = -1
        self._body_id: int = -1
        self._constraint_id: int = -1
        self._weight_n: float = 0.0

    @property
    def body_id(self) -> int:
        """PyBullet body id of the plate; ``-1`` before ``spawn``."""
        return self._body_id

    @property
    def constraint_id(self) -> int:
        """PyBullet constraint id; ``-1`` unless the ``constraint`` driver is in use."""
        return self._constraint_id

    def spawn(self, client: int, sample: PlatformSample) -> int:
        """Create the plate body (and, for ``constraint``, its constraint) at one instant."""
        self._client = client
        hx, hy, hz = self.cfg.half_extents_m
        collision = int(
            pyb.createCollisionShape(
                pyb.GEOM_BOX,
                halfExtents=[hx, hy, hz],
                # Shift the box down so that the body origin is on the plate's top surface.
                collisionFramePosition=[0.0, 0.0, -hz],
                physicsClientId=client,
            )
        )
        visual = int(
            pyb.createVisualShape(
                pyb.GEOM_BOX,
                halfExtents=[hx, hy, hz],
                visualFramePosition=[0.0, 0.0, -hz],
                rgbaColor=list(PLATE_RGBA),
                physicsClientId=client,
            )
        )
        self._body_id = int(
            pyb.createMultiBody(
                baseMass=self.cfg.mass_kg,
                baseCollisionShapeIndex=collision,
                baseVisualShapeIndex=visual,
                basePosition=list(sample.position_m),
                baseOrientation=list(sample.quaternion),
                physicsClientId=client,
            )
        )
        pyb.changeDynamics(
            self._body_id,
            -1,
            lateralFriction=self.cfg.lateral_friction,
            restitution=self.cfg.restitution,
            physicsClientId=client,
        )
        self._spawn_pad_marker(client, sample)
        self._weight_n = self.cfg.mass_kg * self._read_gravity(client)
        self._constraint_id = -1
        if self.cfg.driver == "constraint":
            self._constraint_id = int(
                pyb.createConstraint(
                    self._body_id,
                    -1,
                    -1,
                    -1,
                    pyb.JOINT_FIXED,
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    list(sample.position_m),
                    childFrameOrientation=list(sample.quaternion),
                    physicsClientId=client,
                )
            )
        return self._body_id

    def _spawn_pad_marker(self, client: int, sample: PlatformSample) -> None:
        """Attach the painted-pad disc."""
        marker = int(
            pyb.createVisualShape(
                pyb.GEOM_CYLINDER,
                radius=self.pad_radius_m,
                length=PAD_MARKER_HEIGHT_M,
                rgbaColor=list(PAD_MARKER_RGBA),
                physicsClientId=client,
            )
        )
        pyb.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=marker,
            basePosition=list(sample.position_m),
            baseOrientation=list(sample.quaternion),
            physicsClientId=client,
        )

    def advance(self, sample: PlatformSample) -> None:
        """Drive the plate to one deck state."""
        if self._body_id < 0:
            raise RuntimeError("DeckPlatform.advance() before spawn()")
        position = list(sample.position_m)
        orientation = list(sample.quaternion)
        if self.cfg.driver == "constraint":
            pyb.changeConstraint(
                self._constraint_id,
                jointChildPivot=position,
                jointChildFrameOrientation=orientation,
                maxForce=self.cfg.constraint_max_force_n,
                physicsClientId=self._client,
            )
            return
        pyb.resetBasePositionAndOrientation(
            self._body_id, position, orientation, physicsClientId=self._client
        )
        pyb.resetBaseVelocity(
            self._body_id,
            linearVelocity=list(sample.velocity_m_s),
            angularVelocity=list(sample.angular_velocity_rad_s),
            physicsClientId=self._client,
        )
        # Cancel the plate's weight.
        pyb.applyExternalForce(
            self._body_id,
            -1,
            forceObj=[0.0, 0.0, self._weight_n],
            posObj=position,
            flags=pyb.WORLD_FRAME,
            physicsClientId=self._client,
        )

    @staticmethod
    def _read_gravity(client: int) -> float:
        """Return the client's gravitational acceleration magnitude, m/s^2."""
        params = pyb.getPhysicsEngineParameters(physicsClientId=client)
        gravity = np.array(
            [
                float(params["gravityAccelerationX"]),
                float(params["gravityAccelerationY"]),
                float(params["gravityAccelerationZ"]),
            ],
            dtype=np.float64,
        )
        return float(np.linalg.norm(gravity))

    def pose(self) -> tuple[FloatArray, FloatArray]:
        """Read the plate's pose back from PyBullet."""
        position, orientation = pyb.getBasePositionAndOrientation(
            self._body_id, physicsClientId=self._client
        )
        return _vec(position, 3), _vec(orientation, 4)

    def velocity(self) -> tuple[FloatArray, FloatArray]:
        """Read the plate's velocity back from PyBullet."""
        linear, angular = pyb.getBaseVelocity(self._body_id, physicsClientId=self._client)
        return _vec(linear, 3), _vec(angular, 3)

    def corner_positions_m(self, sample: PlatformSample) -> FloatArray:
        """Return the plate's four top-surface corners for one analytic sample."""
        hx, hy, _ = self.cfg.half_extents_m
        local = np.array(
            [[+hx, +hy, 0.0], [+hx, -hy, 0.0], [-hx, +hy, 0.0], [-hx, -hy, 0.0]],
            dtype=np.float64,
        )
        rot = _vec(pyb.getMatrixFromQuaternion(list(sample.quaternion)), 9).reshape(3, 3)
        return np.asarray(sample.position_m + local @ rot.T, dtype=np.float64)

    def measured_corner_positions_m(self) -> FloatArray:
        """Return the plate's four top-surface corners as PyBullet currently holds them."""
        hx, hy, _ = self.cfg.half_extents_m
        local = np.array(
            [[+hx, +hy, 0.0], [+hx, -hy, 0.0], [-hx, +hy, 0.0], [-hx, -hy, 0.0]],
            dtype=np.float64,
        )
        position, quaternion = self.pose()
        rot = _vec(pyb.getMatrixFromQuaternion(list(quaternion)), 9).reshape(3, 3)
        return np.asarray(position + local @ rot.T, dtype=np.float64)
