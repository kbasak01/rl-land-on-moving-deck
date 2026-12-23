"""Landing GIFs: several methods flown on the same episode, side by side."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pybullet as pyb

from rld.envs.landing_env import DeckLandingAviary
from rld.eval.envs import EvalConfigs, motion_for, pad_offset_for
from rld.eval.episodes import ListedEpisode
from rld.eval.runner import PolicySpec

__all__ = ["Camera", "Flight", "compose_gif", "fly"]

SEA_RGBA = (0.16, 0.30, 0.42, 1.0)
SKY_RGB = (226, 234, 240)
SUCCESS_RGB = (22, 120, 60)
FAILURE_RGB = (176, 40, 38)


@dataclass(frozen=True)
class Camera:
    """A fixed world-frame camera (PyBullet yaw/pitch convention, degrees)."""

    target_m: tuple[float, float, float] = (0.0, 0.0, 1.40)
    distance_m: float = 1.45
    yaw_deg: float = 38.0
    pitch_deg: float = -7.0
    fov_deg: float = 50.0
    width_px: int = 400
    height_px: int = 420
    supersample: int = 2

    def grab(self, client: int) -> np.ndarray:
        """Render one RGB frame from ``client``."""
        view = pyb.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=list(self.target_m),
            distance=self.distance_m,
            yaw=self.yaw_deg,
            pitch=self.pitch_deg,
            roll=0.0,
            upAxisIndex=2,
            physicsClientId=client,
        )
        proj = pyb.computeProjectionMatrixFOV(
            fov=self.fov_deg,
            aspect=self.width_px / self.height_px,
            nearVal=0.05,
            farVal=30.0,
            physicsClientId=client,
        )
        w, h = self.width_px * self.supersample, self.height_px * self.supersample
        _, _, rgba, _, _ = pyb.getCameraImage(
            w,
            h,
            viewMatrix=view,
            projectionMatrix=proj,
            renderer=pyb.ER_TINY_RENDERER,
            shadow=1,
            lightDirection=[1.0, -0.6, 2.0],
            physicsClientId=client,
        )
        img = np.array(np.asarray(rgba, dtype=np.uint8).reshape(h, w, 4)[:, :, :3])
        img[np.all(img >= 254, axis=2)] = SKY_RGB  # TinyRenderer's empty background
        if self.supersample == 1:
            return np.ascontiguousarray(img)
        from PIL import Image

        small = Image.fromarray(np.ascontiguousarray(img)).resize(
            (self.width_px, self.height_px), Image.Resampling.LANCZOS
        )
        return np.asarray(small, dtype=np.uint8)


@dataclass
class Flight:
    """One flown episode with its rendered frames."""

    label: str
    frames: list[np.ndarray] = field(default_factory=list)
    times_s: list[float] = field(default_factory=list)
    heights_m: list[float] = field(default_factory=list)
    record: dict[str, Any] = field(default_factory=dict)


def fly(
    listed: ListedEpisode,
    spec: PolicySpec,
    cfgs: EvalConfigs,
    camera: Camera,
    *,
    label: str,
    frame_stride: int = 2,
) -> Flight:
    """Fly one listed episode, rendering a frame every ``frame_stride`` control steps."""
    motion = motion_for(
        cfgs,
        listed.vessel,
        listed.ss,
        listed.heading_deg,
        listed.speed_kn,
        listed.realization_seed,
    )
    env = DeckLandingAviary(
        motion=motion,
        pad=listed.pad,
        pad_radius_m=cfgs.pads.radius_model_m,
        pad_offset_m=pad_offset_for(cfgs, listed.vessel, listed.pad),
        cfg=cfgs.landing,
        success=cfgs.success,
        obs_cfg=cfgs.observation,
        noise_cfg=cfgs.noise,
        reward_cfg=cfgs.reward,
        episode_seed=listed.episode_seed,
        visual_shapes=True,
    )
    flight = Flight(label)
    try:
        policy = spec.build(cfgs)
        obs, _ = env.reset(seed=listed.episode_seed)
        client = int(env.CLIENT)
        plate = int(env._platform.body_id)
        marker = plate + 1  # the pad marker is spawned right after the plate
        pyb.changeVisualShape(
            int(env.PLANE_ID), -1, rgbaColor=list(SEA_RGBA), physicsClientId=client
        )
        policy.reset(listed.episode_seed, None)

        def snap(k: int) -> None:
            pos, quat = pyb.getBasePositionAndOrientation(plate, physicsClientId=client)
            normal = np.asarray(pyb.getMatrixFromQuaternion(quat)).reshape(3, 3)[:, 2]
            lift = np.asarray(pos) + 0.0012 * normal
            pyb.resetBasePositionAndOrientation(marker, lift.tolist(), quat, physicsClientId=client)
            flight.frames.append(camera.grab(client))
            flight.times_s.append(k * cfgs.landing.ctrl_dt_s)
            flight.heights_m.append(float(np.asarray(env.pos[0])[2] - pos[2]))

        snap(0)
        done = False
        k = 0
        while not done:
            k += 1
            obs, _, terminated, truncated, _ = env.step(np.asarray(policy.act(obs), dtype=float))
            done = terminated or truncated
            if done or k % frame_stride == 0:
                snap(k)
        flight.record = dict(env.record.as_row())
    finally:
        env.close()
    return flight


def _font(size: int) -> Any:
    import matplotlib
    from PIL import ImageFont

    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    return ImageFont.truetype(str(path), size=size)


def _outcome_text(record: dict[str, Any]) -> tuple[str, str]:
    """Return the two lines of the final banner."""
    head = str(record["outcome"]).replace("_", " ").upper()
    if record["rel_vz_normal_m_s"] is None:
        return head, "no touchdown"
    speed, tilt = abs(float(record["rel_vz_normal_m_s"])), float(record["rel_tilt_deg"])
    return head, f"closing speed {speed:.2f} m/s, relative tilt {tilt:.1f}\N{DEGREE SIGN}"


def compose_gif(
    flights: Sequence[Flight], out_gif: Path, *, header: str, fps: float, hold_s: float = 1.6
) -> Path:
    """Compose synchronised panels into one looping GIF."""
    from PIL import Image, ImageDraw

    pw, ph = flights[0].frames[0].shape[1], flights[0].frames[0].shape[0]
    top = 30
    width, height = pw * len(flights), ph + top
    n = max(len(f.frames) for f in flights)
    large, small = _font(14), _font(11)
    composites: list[Image.Image] = []
    for j in range(n):
        canvas = Image.new("RGB", (width, height), (252, 252, 251))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 7), header, fill=(20, 20, 20), font=large)
        for p, flight in enumerate(flights):
            i = min(j, len(flight.frames) - 1)
            x0 = p * pw
            canvas.paste(Image.fromarray(flight.frames[i]), (x0, top))
            draw.rectangle((x0 + 6, top + 6, x0 + pw - 6, top + 28), fill=(255, 255, 255))
            draw.text((x0 + 11, top + 9), flight.label, fill=(20, 20, 20), font=large)
            draw.text(
                (x0 + 11, top + ph - 20),
                f"t = {flight.times_s[i]:.2f} s   height above pad {flight.heights_m[i]:+.2f} m",
                fill=(255, 255, 255),
                font=small,
            )
            if j >= len(flight.frames) - 1:
                head, sub = _outcome_text(flight.record)
                colour = SUCCESS_RGB if flight.record["outcome"] == "success" else FAILURE_RGB
                draw.rectangle((x0 + 6, top + 34, x0 + pw - 6, top + 78), fill=colour)
                draw.text((x0 + 12, top + 38), head, fill=(255, 255, 255), font=large)
                draw.text((x0 + 12, top + 59), sub, fill=(255, 255, 255), font=small)
        composites.append(canvas)
    # One palette for all frames, taken from the first, middle and last, avoids flicker.
    probe = Image.new("RGB", (width, height * 3))
    for k, idx in enumerate((0, n // 2, n - 1)):
        probe.paste(composites[idx], (0, k * height))
    palette = probe.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    frames = [c.quantize(palette=palette, dither=Image.Dither.NONE) for c in composites]
    durations = [round(1000.0 / fps)] * n
    durations[-1] += round(1000.0 * hold_s)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )
    return out_gif
