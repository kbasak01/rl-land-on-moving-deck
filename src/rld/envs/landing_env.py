"""``DeckLandingAviary``: a quadrotor landing on a moving deck plate."""

import time
from importlib.resources import files
from typing import Any

import numpy as np
import pybullet as pyb
import pybullet_data  # type: ignore[import-untyped]
from dmf.typedefs import FloatArray
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.BaseAviary import BaseAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gymnasium.spaces import Box

from rld.envs.config import (
    LandingConfig,
    NoiseConfig,
    ObservationConfig,
    RewardConfig,
    SuccessConfig,
)
from rld.envs.noise import PerceptionNoise
from rld.envs.observation import OBS_DTYPE, build_observation, observation_space
from rld.envs.platform import (
    DeckPlatform,
    EpisodeMotionSource,
    LazyDeckTrajectory,
    PlatformSample,
)
from rld.envs.reward import shaping_reward, terminal_reward
from rld.envs.touchdown import (
    DroneCollisionGeometry,
    Outcome,
    TerminationReason,
    TouchdownRecord,
    analytic_clearance_m,
    analytic_touchdown,
    classify,
    contact_touchdown,
    poll_contacts,
)

__all__ = ["ACTION_DIM", "EPISODE_SALT", "DeckLandingAviary", "EpisodeRecord"]

#: Dimension of the shared action space.
ACTION_DIM: int = 3

#: Mixed into every episode seed, so that equal integers used as realization or training seeds give
#: different draws.
EPISODE_SALT: int = 0x1A2D1E


class EpisodeRecord:
    """Everything one episode produced."""

    def __init__(self, t0_model_s: float) -> None:
        self.outcome: Outcome | None = None
        self.termination_reason: TerminationReason | None = None
        self.contact_record: TouchdownRecord | None = None
        self.analytic_record: TouchdownRecord | None = None
        self.dwell_s: float = 0.0
        self.max_penetration_m: float = 0.0
        self.tunnelled: bool = False
        self.contact_events: int = 0
        self.steps: int = 0
        self.t0_model_s: float = float(t0_model_s)
        self.control_effort: float = 0.0
        self.action_jerk: float = 0.0
        self.return_: float = 0.0

    def detectors_disagree(self, window_s: float) -> bool:
        """Report whether the two touchdown detectors disagree on this episode."""
        contact, analytic = self.contact_record, self.analytic_record
        if (contact is None) != (analytic is None):
            return True
        if contact is None or analytic is None:
            return False
        return abs(contact.t_model_s - analytic.t_model_s) > window_s

    def as_row(self) -> dict[str, float | int | str | bool | None]:
        """Return the episode as one flat CSV row."""
        contact, analytic = self.contact_record, self.analytic_record
        return {
            "outcome": self.outcome,
            "termination_reason": self.termination_reason,
            "t0_model_s": self.t0_model_s,
            "steps": self.steps,
            "return": self.return_,
            "control_effort": self.control_effort,
            "action_jerk": self.action_jerk,
            "dwell_s": self.dwell_s,
            "max_penetration_m": self.max_penetration_m,
            "tunnelled": self.tunnelled,
            "contact_events": self.contact_events,
            "touchdown_contact": contact is not None,
            "touchdown_analytic": analytic is not None,
            "td_t_episode_s": None if contact is None else contact.t_episode_s,
            "td_t_episode_analytic_s": None if analytic is None else analytic.t_episode_s,
            "rel_vz_normal_m_s": None if contact is None else contact.rel_vz_normal_m_s,
            "rel_vz_world_z_m_s": None if contact is None else contact.rel_vz_world_z_m_s,
            "closing_speed_normal_m_s": None
            if contact is None
            else contact.closing_speed_normal_m_s,
            "lateral_offset_m": None if contact is None else contact.lateral_offset_m,
            "rel_tilt_deg": None if contact is None else contact.rel_tilt_deg,
            "abs_tilt_deg": None if contact is None else contact.abs_tilt_deg,
            "deck_tilt_deg": None if contact is None else contact.deck_tilt_deg,
            "n_contacts": None if contact is None else contact.n_contacts,
        }


class DeckLandingAviary(BaseAviary):  # type: ignore[misc]
    """A Crazyflie landing on a moving ship deck."""

    metadata: dict[str, list[str]] = {"render_modes": []}

    #: Physics substeps executed since the last reset.
    step_counter: int

    def __init__(
        self,
        *,
        motion: EpisodeMotionSource,
        pad: str,
        pad_radius_m: float,
        pad_offset_m: tuple[float, float, float],
        cfg: LandingConfig,
        success: SuccessConfig,
        obs_cfg: ObservationConfig,
        noise_cfg: NoiseConfig,
        reward_cfg: RewardConfig,
        episode_seed: int = 0,
        gui: bool = False,
        visual_shapes: bool | None = None,
    ) -> None:
        self.cfg = cfg
        self.success = success
        self.motion = motion
        self.pad = pad
        self.pad_offset_m = pad_offset_m
        self._obs_cfg = obs_cfg
        self._noise_cfg = noise_cfg
        self._reward_cfg = reward_cfg
        self._visual_shapes = bool(gui) if visual_shapes is None else bool(visual_shapes)
        self._base_seed = int(episode_seed)
        self._episode_index = 0
        self._platform = DeckPlatform(cfg.platform, pad_radius_m)
        self._geometry = DroneCollisionGeometry(height_m=0.0, radius_m=0.0, z_offset_m=0.0)
        self._trajectory: LazyDeckTrajectory
        self._substep = 0
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float64)
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float64)
        self._prev_distance_m = 0.0
        self._step_reward = 0.0
        self._in_contact = False
        self._contact_lost = False
        self._last_contact_s = 0.0
        self._crash = False
        self._reason: TerminationReason | None = None
        self._terminated = False
        self._truncated = False
        self._noise: PerceptionNoise
        self.record: EpisodeRecord

        self._prepare_episode(self._base_seed)

        super().__init__(
            drone_model=DroneModel.CF2X,
            num_drones=1,
            initial_xyzs=self._init_xyzs,
            initial_rpys=np.zeros((1, 3)),
            physics=Physics.PYB,
            pyb_freq=cfg.physics_freq_hz,
            ctrl_freq=cfg.ctrl_freq_hz,
            gui=gui,
            record=False,
            obstacles=True,
            user_debug_gui=False,
        )
        self._geometry = DroneCollisionGeometry(
            height_m=float(self.COLLISION_H),
            radius_m=float(self.COLLISION_R),
            z_offset_m=float(self.COLLISION_Z_OFFSET),
        )
        self._ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)
        self._begin_episode()

    def _actionSpace(self) -> Box:  # noqa: N802
        """Return the shared action space."""
        return Box(low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=OBS_DTYPE)

    def _observationSpace(self) -> Box:  # noqa: N802
        """Return the observation space declared by ``rld.envs.observation``."""
        return observation_space(self._obs_cfg)

    def _prepare_episode(self, entropy: int) -> None:
        """Draw one episode's start offset, initial state and noise stream."""
        seq = np.random.SeedSequence([int(entropy), EPISODE_SALT])
        start_seq, init_seq, noise_seq = seq.spawn(3)
        rng_start = np.random.default_rng(start_seq)
        rng_init = np.random.default_rng(init_seq)

        lo, hi = self.motion.episode_start_window_s(self.cfg.total_len_s)
        self._t0_model_s = float(rng_start.uniform(lo, hi))

        init = self.cfg.init
        height = float(rng_init.uniform(*init.height_above_deck_m))
        lateral = rng_init.uniform(-init.lateral_m, init.lateral_m, size=2)
        origin = np.asarray(self.cfg.platform.deck_origin_m, dtype=np.float64)
        self._init_xyzs = np.array(
            [[origin[0] + lateral[0], origin[1] + lateral[1], origin[2] + height]],
            dtype=np.float64,
        )

        grid = np.asarray(
            self._t0_model_s + np.arange(self.cfg.n_physics_samples) * self.cfg.physics_dt_s,
            dtype=np.float64,
        )
        # Lazy: only the chunk holding sample 0 is synthesised here, when the plate is spawned;
        # later chunks as the episode reaches them.
        self._trajectory = LazyDeckTrajectory(
            self.motion, self.pad, self.cfg.platform, grid, self.pad_offset_m
        )
        self._noise = PerceptionNoise(
            self._noise_cfg, np.random.default_rng(noise_seq), float(self.cfg.ctrl_freq_hz)
        )

    def _begin_episode(self) -> None:
        """Zero every per-episode accumulator. Called after the simulation is rebuilt."""
        self._substep = 0
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float64)
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float64)
        self._step_reward = 0.0
        self._in_contact = False
        self._contact_lost = False
        self._last_contact_s = 0.0
        self._crash = False
        self._reason = None
        self._terminated = False
        self._truncated = False
        self._noise.reset()
        self.record = EpisodeRecord(self._t0_model_s)
        self._prev_distance_m = float(
            np.linalg.norm(self._init_xyzs[0] - self._deck_sample().position_m)
        )

    def _housekeeping(self) -> None:
        """Rebuild the world after ``resetSimulation``; upstream's, minus the drone's mesh."""
        if self._visual_shapes:
            super()._housekeeping()
            return
        # BaseAviary._housekeeping with other flags for loading the drone.
        self.RESET_TIME = time.time()
        self.step_counter = 0
        self.first_render_call = True
        self.X_AX = -1 * np.ones(self.NUM_DRONES)
        self.Y_AX = -1 * np.ones(self.NUM_DRONES)
        self.Z_AX = -1 * np.ones(self.NUM_DRONES)
        self.GUI_INPUT_TEXT = -1 * np.ones(self.NUM_DRONES)
        self.USE_GUI_RPM = False
        self.last_input_switch = 0
        self.last_clipped_action = np.zeros((self.NUM_DRONES, 4))
        self.gui_input = np.zeros(4)
        self.pos = np.zeros((self.NUM_DRONES, 3))
        self.quat = np.zeros((self.NUM_DRONES, 4))
        self.rpy = np.zeros((self.NUM_DRONES, 3))
        self.vel = np.zeros((self.NUM_DRONES, 3))
        self.ang_v = np.zeros((self.NUM_DRONES, 3))
        if self.PHYSICS == Physics.DYN:
            self.rpy_rates = np.zeros((self.NUM_DRONES, 3))
        pyb.setGravity(0, 0, -self.G, physicsClientId=self.CLIENT)
        pyb.setRealTimeSimulation(0, physicsClientId=self.CLIENT)
        pyb.setTimeStep(self.PYB_TIMESTEP, physicsClientId=self.CLIENT)
        pyb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.CLIENT)
        self.PLANE_ID = pyb.loadURDF("plane.urdf", physicsClientId=self.CLIENT)
        self.DRONE_IDS = np.array(
            [
                pyb.loadURDF(
                    str(files("gym_pybullet_drones") / "assets" / self.URDF),
                    self.INIT_XYZS[i, :],
                    pyb.getQuaternionFromEuler(self.INIT_RPYS[i, :]),
                    flags=pyb.URDF_USE_INERTIA_FROM_FILE | pyb.URDF_IGNORE_VISUAL_SHAPES,
                    physicsClientId=self.CLIENT,
                )
                for i in range(self.NUM_DRONES)
            ]
        )
        if self.GUI and self.USER_DEBUG:
            for i in range(self.NUM_DRONES):
                self._showDroneLocalAxes(i)
        if self.OBSTACLES:
            self._addObstacles()

    def _addObstacles(self) -> None:  # noqa: N802
        """Spawn the deck plate."""
        self._platform.spawn(int(self.CLIENT), self._trajectory.sample(0))

    def set_motion(
        self,
        motion: EpisodeMotionSource,
        pad: str | None = None,
        pad_offset_m: tuple[float, float, float] | None = None,
    ) -> None:
        """Point the environment at a different deck-motion source."""
        self.motion = motion
        if pad is not None:
            self.pad = pad
        if pad_offset_m is not None:
            self.pad_offset_m = pad_offset_m

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[FloatArray, dict[str, Any]]:
        """Reset to a fresh episode."""
        entropy = int(seed) if seed is not None else self._base_seed + 1 + self._episode_index
        self._episode_index += 1
        self._prepare_episode(entropy)
        self.INIT_XYZS = self._init_xyzs
        self._begin_episode()
        self._ctrl.reset()
        obs, info = super().reset(seed=seed, options=options)
        return np.asarray(obs, dtype=OBS_DTYPE), dict(info)

    def _deck_sample(self, index: int | None = None) -> PlatformSample:
        """Return the analytic deck state at one physics substep."""
        return self._trajectory.sample(self._substep if index is None else index)

    def velocity_setpoint_m_s(self, action: FloatArray) -> FloatArray:
        """Map an action in ``[-1, 1]^3`` to a world-frame velocity setpoint."""
        clipped = np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)
        command = self.cfg.v_max_m_s * clipped
        if self.cfg.v_max_is_norm_cap:
            speed = float(np.linalg.norm(command))
            if speed > self.cfg.v_max_m_s:
                command = command * (self.cfg.v_max_m_s / speed)
        return command

    def _drone_state(self) -> FloatArray:
        """Return gym-pybullet-drones' 20-entry state vector for the single drone."""
        return np.asarray(self._getDroneStateVector(0), dtype=np.float64).reshape(20)

    def _drone_rotation(self, quaternion: FloatArray) -> FloatArray:
        """Return the drone's body-to-world rotation matrix."""
        flat = np.asarray(pyb.getMatrixFromQuaternion(list(quaternion)), dtype=np.float64).reshape(
            9
        )
        return flat.reshape(3, 3)

    def step(self, action: FloatArray) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        """Advance one control step: ``PYB_STEPS_PER_CTRL`` physics substeps."""
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)
        self._prev_action = self._last_action
        self._last_action = act
        target_vel = self.velocity_setpoint_m_s(act)

        state = self._drone_state()
        rpm, _, _ = self._ctrl.computeControl(
            control_timestep=self.CTRL_TIMESTEP,
            cur_pos=state[0:3],
            cur_quat=state[3:7],
            cur_vel=state[10:13],
            cur_ang_vel=state[13:16],
            target_pos=state[0:3],
            target_rpy=np.array([0.0, 0.0, np.radians(self.cfg.yaw_setpoint_deg)]),
            target_vel=target_vel,
        )
        clipped_rpm = np.clip(np.asarray(rpm, dtype=np.float64).reshape(1, 4), 0.0, self.MAX_RPM)

        for _ in range(self.PYB_STEPS_PER_CTRL):
            if self._substep >= self.cfg.max_substeps:
                break
            self._platform.advance(self._deck_sample())
            self._physics(clipped_rpm[0, :], 0)
            pyb.stepSimulation(physicsClientId=self.CLIENT)
            self.last_clipped_action = clipped_rpm
            self._substep += 1
            self._updateAndStoreKinematicInformation()
            self._poll_detectors()

        self.record.steps += 1
        self.record.control_effort += float(np.linalg.norm(act))
        self.record.action_jerk += float(np.linalg.norm(act - self._prev_action))

        obs = self._computeObs()
        reward = self._computeReward()
        terminated = self._computeTerminated()
        truncated = self._computeTruncated()
        info = self._computeInfo()
        self.step_counter = self.step_counter + (1 * self.PYB_STEPS_PER_CTRL)
        self.record.return_ += reward
        return obs, reward, terminated, truncated, info

    def _poll_detectors(self) -> None:
        """Run both touchdown detectors and the bail-out checks for one physics substep."""
        deck = self._deck_sample()
        position = np.asarray(self.pos[0], dtype=np.float64)
        velocity = np.asarray(self.vel[0], dtype=np.float64)
        rotation = self._drone_rotation(np.asarray(self.quat[0], dtype=np.float64))
        t_episode = self._substep * self.cfg.physics_dt_s
        half = self.cfg.platform.half_extents_m

        poll = poll_contacts(
            client=int(self.CLIENT),
            drone_id=int(self.DRONE_IDS[0]),
            deck_id=self._platform.body_id,
            plane_id=int(self.PLANE_ID),
            cfg=self.success,
        )
        contact = contact_touchdown(
            poll=poll,
            t_model_s=deck.t_model_s,
            t_episode_s=t_episode,
            drone_position_m=position,
            drone_velocity_m_s=velocity,
            drone_rotation=rotation,
            deck=deck,
            half_extents_m=half,
        )
        analytic = analytic_touchdown(
            t_model_s=deck.t_model_s,
            t_episode_s=t_episode,
            drone_position_m=position,
            drone_velocity_m_s=velocity,
            drone_rotation=rotation,
            deck=deck,
            half_extents_m=half,
            geometry=self._geometry,
            contact_margin_m=self.success.analytic_contact_margin_m,
        )
        if self.record.analytic_record is None and analytic is not None:
            self.record.analytic_record = analytic

        was_in_contact = self._in_contact
        self._in_contact = contact is not None
        if self._in_contact and not was_in_contact:
            gap_s = t_episode - self._last_contact_s
            if self.record.contact_events == 0 or gap_s > self.success.contact_loss_grace_s:
                self.record.contact_events += 1
        if contact is not None:
            self.record.max_penetration_m = min(
                self.record.max_penetration_m, contact.penetration_m
            )
            if contact.penetration_m < -self.success.tunnelling_penetration_m:
                self.record.tunnelled = True
            if self.record.contact_record is None:
                self.record.contact_record = contact
                if not contact.on_plate:
                    self._crash = True
                    self._reason = "off_plate_strike"
            self._last_contact_s = t_episode
        first = self.record.contact_record
        if first is not None:
            if self._in_contact:
                self.record.dwell_s = t_episode - first.t_episode_s
            elif t_episode - self._last_contact_s > self.success.contact_loss_grace_s:
                self._contact_lost = True

        abs_tilt = float(
            np.degrees(
                np.arccos(np.clip(float(np.dot(rotation[:, 2], np.array([0.0, 0.0, 1.0]))), -1, 1))
            )
        )
        if not self._crash:
            if abs_tilt > self.success.crash_tilt_deg:
                self._crash, self._reason = True, "tilt_gt_crash"
            elif poll.touches_ground:
                self._crash, self._reason = True, "ground_contact"
            elif position[2] < self.cfg.platform.deck_origin_z_m - self.cfg.bounds.below_deck_m:
                self._crash, self._reason = True, "below_deck"
            else:
                offset = position - np.asarray(deck.position_m, dtype=np.float64)
                out = (
                    abs(float(offset[0])) > self.cfg.bounds.rel_xy_max_m
                    or abs(float(offset[1])) > self.cfg.bounds.rel_xy_max_m
                    or abs(float(offset[2])) > self.cfg.bounds.rel_z_max_m
                )
                if out:
                    self._crash, self._reason = True, "out_of_bounds"

    def _computeObs(self) -> FloatArray:  # noqa: N802
        """Build the observation for the current state."""
        deck = self._deck_sample()
        if self._noise_cfg.enabled:
            deck = self._noise.perceive(deck)
        position = np.asarray(self.pos[0], dtype=np.float64)
        velocity = np.asarray(self.vel[0], dtype=np.float64)
        rotation = self._drone_rotation(np.asarray(self.quat[0], dtype=np.float64))
        rpy = np.asarray(self.rpy[0], dtype=np.float64)
        return build_observation(
            cfg=self._obs_cfg,
            drone_position_m=position,
            drone_rpy_rad=rpy,
            drone_velocity_m_s=velocity,
            drone_body_rates_rad_s=np.asarray(self.ang_v[0], dtype=np.float64),
            drone_rotation=rotation,
            deck=deck,
            geometry=self._geometry,
            time_fraction=float(
                np.clip(
                    self._substep * self.cfg.physics_dt_s / self.cfg.episode_len_s,
                    0.0,
                    1.0,
                )
            ),
            last_action=self._last_action,
            in_contact=self._in_contact,
        )

    def _computeReward(self) -> float:  # noqa: N802
        """Return this control step's reward, dense plus any terminal term."""
        deck = self._deck_sample()
        position = np.asarray(self.pos[0], dtype=np.float64)
        velocity = np.asarray(self.vel[0], dtype=np.float64)
        rotation = self._drone_rotation(np.asarray(self.quat[0], dtype=np.float64))
        distance = float(np.linalg.norm(position - np.asarray(deck.position_m, dtype=np.float64)))
        normal = np.asarray(deck.normal, dtype=np.float64)
        closing = max(
            0.0,
            -float(np.dot(velocity - np.asarray(deck.velocity_m_s, dtype=np.float64), normal)),
        )
        clearance = analytic_clearance_m(position, rotation, deck, self._geometry)
        reward = shaping_reward(
            cfg=self._reward_cfg,
            distance_prev_m=self._prev_distance_m,
            distance_now_m=distance,
            closing_speed_m_s=closing,
            clearance_m=clearance,
            action=self._last_action,
            prev_action=self._prev_action,
        )
        self._prev_distance_m = distance
        outcome = self._resolve_outcome()
        if outcome is not None:
            reward += terminal_reward(self._reward_cfg, outcome)
        return reward

    def _resolve_outcome(self) -> Outcome | None:
        """Classify the episode if it has ended, and latch the result."""
        if self.record.outcome is not None:
            return self.record.outcome
        elapsed = self._substep * self.cfg.physics_dt_s
        first = self.record.contact_record
        timed_out = first is None and elapsed >= self.cfg.episode_len_s
        dwell_done = first is not None and self.record.dwell_s >= self.success.contact_dwell_min_s
        hard_cap = self._substep >= self.cfg.max_substeps
        finished = self._crash or self._contact_lost or dwell_done or timed_out or hard_cap
        if not finished:
            return None
        outcome = classify(
            first,
            dwell_s=self.record.dwell_s,
            contact_lost=self._contact_lost,
            crash=self._crash,
            timed_out=timed_out or hard_cap,
            cfg=self.success,
        )
        if self._reason is None:
            if self._contact_lost:
                self._reason = "release"
            elif dwell_done:
                self._reason = "dwell_complete"
            else:
                self._reason = "time_limit"
        self.record.outcome = outcome
        self.record.termination_reason = self._reason
        self._truncated = outcome == "timeout"
        self._terminated = not self._truncated
        return outcome

    def _computeTerminated(self) -> bool:  # noqa: N802
        """Report terminal failure or terminal success."""
        self._resolve_outcome()
        return self._terminated

    def _computeTruncated(self) -> bool:  # noqa: N802
        """Report the time limit, and only the time limit."""
        self._resolve_outcome()
        return self._truncated

    def _computeInfo(self) -> dict[str, Any]:  # noqa: N802
        """Return the per-step info dict."""
        return {
            "outcome": self.record.outcome,
            "termination_reason": self.record.termination_reason,
            "touchdown_contact": self.record.contact_record,
            "touchdown_analytic": self.record.analytic_record,
            "dwell_s": self.record.dwell_s,
            "in_contact": self._in_contact,
            "detectors_disagree": self.record.detectors_disagree(
                self.success.detector_disagreement_window_s
            ),
            "t0_model_s": self._t0_model_s,
            "t_model_s": self._deck_sample().t_model_s,
            "realization_key": self.motion.key,
        }

    def _preprocessAction(self, action: FloatArray) -> FloatArray:  # noqa: N802
        """Unused: ``step`` is overridden and never calls this hook."""
        raise NotImplementedError(
            "DeckLandingAviary overrides step(); _preprocessAction is never called"
        )
