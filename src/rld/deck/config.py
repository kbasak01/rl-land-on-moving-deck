"""Config dataclasses for ``rld.deck``: Froude scale, pad geometry, motion sources."""

from dataclasses import dataclass
from pathlib import Path

from rld.config import CONFIG_DIR, load_yaml, require
from rld.deck.scaling import FroudeScale

__all__ = [
    "MOTION_JONSWAP_CONFIG",
    "PAD_CONFIG",
    "SCALING_CONFIG",
    "MotionConfig",
    "PadConfig",
    "PadSpec",
    "ScalingConfig",
    "load_motion",
    "load_pads",
    "load_scaling",
]

SCALING_CONFIG: Path = CONFIG_DIR / "deck" / "scaling.yaml"
PAD_CONFIG: Path = CONFIG_DIR / "deck" / "pad.yaml"
MOTION_JONSWAP_CONFIG: Path = CONFIG_DIR / "deck" / "motion_jonswap.yaml"


@dataclass(frozen=True)
class ScalingConfig:
    """The Froude scale of the deck."""

    lam_inverse: float
    gravity_m_s2: float

    @property
    def lam(self) -> float:
        """Length scale ``L_model / L_full``, dimensionless."""
        return 1.0 / self.lam_inverse

    def froude_scale(self) -> FroudeScale:
        """Return the ``FroudeScale`` this config describes."""
        return FroudeScale(lam=self.lam, gravity_m_s2=self.gravity_m_s2)


@dataclass(frozen=True)
class PadSpec:
    """One landing pad, as an offset from the vessel's centre of gravity."""

    name: str
    r_pad_frac: tuple[float, float, float]

    def r_pad_full_m(self, length_full_m: float) -> tuple[float, float, float]:
        """Return the pad offset in metres, full scale, in the body frame."""
        x_frac, y_frac, z_frac = self.r_pad_frac
        return (x_frac * length_full_m, y_frac * length_full_m, z_frac * length_full_m)


@dataclass(frozen=True)
class PadConfig:
    """The set of landing pads and their shared geometry."""

    radius_model_m: float
    pads: tuple[PadSpec, ...]

    @property
    def names(self) -> tuple[str, ...]:
        """Pad names in config order, dimensionless labels."""
        return tuple(pad.name for pad in self.pads)

    def spec(self, name: str) -> PadSpec:
        """Return one pad by name."""
        for pad in self.pads:
            if pad.name == name:
                return pad
        raise ValueError(f"unknown pad {name!r}, expected one of {list(self.names)}")


@dataclass(frozen=True)
class MotionConfig:
    """Sampling rates and the dmf corpus config behind one deck-motion source."""

    sim_config_path: Path
    physics_freq_hz: float
    ctrl_freq_hz: float
    forecast_fs_hz: float
    forecast_lookback_samples: int

    @property
    def forecast_lookback_full_s(self) -> float:
        """Forecaster lookback span, seconds, full scale (200 / 10 Hz = 20.0 s)."""
        return self.forecast_lookback_samples / self.forecast_fs_hz

    @property
    def physics_dt_model_s(self) -> float:
        """Physics timestep, seconds, model scale."""
        return 1.0 / self.physics_freq_hz


def load_scaling(path: Path) -> ScalingConfig:
    """Load ``configs/deck/scaling.yaml``."""
    raw = load_yaml(path)
    lam_inverse = float(require(raw, "lam_inverse", path))
    if lam_inverse < 1.0:
        raise ValueError(f"{path}: lam_inverse must be >= 1 (lam <= 1), got {lam_inverse}")
    return ScalingConfig(
        lam_inverse=lam_inverse, gravity_m_s2=float(require(raw, "gravity_m_s2", path))
    )


def load_pads(path: Path) -> PadConfig:
    """Load ``configs/deck/pad.yaml``."""
    raw = load_yaml(path)
    pads: list[PadSpec] = []
    for entry in require(raw, "pads", path):
        frac = [float(v) for v in entry["r_pad_frac"]]
        if len(frac) != 3:
            raise ValueError(f"{path}: pad {entry.get('name')!r} r_pad_frac must have 3 entries")
        pads.append(PadSpec(name=str(entry["name"]), r_pad_frac=(frac[0], frac[1], frac[2])))
    names = [pad.name for pad in pads]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate pad names {names}")
    return PadConfig(
        radius_model_m=float(require(raw, "radius_model_m", path)),
        pads=tuple(pads),
    )


def load_motion(path: Path) -> MotionConfig:
    """Load ``configs/deck/motion_jonswap.yaml``."""
    raw = load_yaml(path)
    sim_config_path = (path.parent / str(require(raw, "sim_config", path))).resolve()
    if not sim_config_path.exists():
        raise FileNotFoundError(f"{path}: sim_config does not exist: {sim_config_path}")
    rates = {
        key: float(require(raw, key, path))
        for key in ("physics_freq_hz", "ctrl_freq_hz", "forecast_fs_hz")
    }
    if any(value <= 0.0 for value in rates.values()):
        raise ValueError(f"{path}: rates must be positive, got {rates}")
    lookback = int(require(raw, "forecast_lookback_samples", path))
    if lookback <= 0:
        raise ValueError(f"{path}: forecast_lookback_samples must be positive, got {lookback}")
    return MotionConfig(
        sim_config_path=sim_config_path,
        physics_freq_hz=rates["physics_freq_hz"],
        ctrl_freq_hz=rates["ctrl_freq_hz"],
        forecast_fs_hz=rates["forecast_fs_hz"],
        forecast_lookback_samples=lookback,
    )
