"""dmf's quiescence thresholds, Froude-converted to the model-scale deck."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from dmf.eval.quiescence import PERMISSIVE, STRICT, QuiescenceThresholds, sustain_samples
from dmf.typedefs import FloatArray

from rld.deck.scaling import FroudeScale

__all__ = [
    "THRESHOLD_SETS",
    "ModelQuiescenceLimits",
    "QuiescenceRule",
    "ThresholdSetName",
    "froude_limits",
    "limits_for",
]

#: Threshold-set names a controller YAML may name.
type ThresholdSetName = Literal["permissive", "strict"]

#: dmf's threshold sets by name, full scale, imported rather than copied.
THRESHOLD_SETS: dict[str, QuiescenceThresholds] = {
    PERMISSIVE.name: PERMISSIVE,
    STRICT.name: STRICT,
}


@dataclass(frozen=True)
class ModelQuiescenceLimits:
    """Quiescence limits on the model-scale deck."""

    name: str
    roll_deg: float
    pitch_deg: float
    pad_vz_m_s: float
    sustain_s: float
    source: QuiescenceThresholds
    lam: float

    def sustain_samples(self, rate_hz: float) -> int:
        """Return the minimum run length at a sampling rate."""
        return sustain_samples(self.sustain_s, rate_hz)

    def holds(self, roll_deg: float, pitch_deg: float, pad_vz_m_s: float) -> bool:
        """Return whether one instantaneous deck state is inside all three limits."""
        return (
            abs(roll_deg) <= self.roll_deg
            and abs(pitch_deg) <= self.pitch_deg
            and abs(pad_vz_m_s) <= self.pad_vz_m_s
        )


def froude_limits(thresholds: QuiescenceThresholds, scale: FroudeScale) -> ModelQuiescenceLimits:
    """Convert dmf's full-scale thresholds to the model-scale deck."""
    return ModelQuiescenceLimits(
        name=thresholds.name,
        roll_deg=float(scale.angle(thresholds.roll_deg)),
        pitch_deg=float(scale.angle(thresholds.pitch_deg)),
        pad_vz_m_s=float(scale.velocity(thresholds.heave_rate_mps)),
        sustain_s=float(scale.time(thresholds.sustain_s)),
        source=thresholds,
        lam=scale.lam,
    )


def limits_for(name: str, scale: FroudeScale) -> ModelQuiescenceLimits:
    """Return a named dmf threshold set, Froude-converted."""
    if name not in THRESHOLD_SETS:
        raise ValueError(
            f"unknown threshold set {name!r}, expected one of {sorted(THRESHOLD_SETS)}"
        )
    return froude_limits(THRESHOLD_SETS[name], scale)


@dataclass(frozen=True)
class QuiescenceRule:
    """The one commit predicate shared by ``gated`` and ``oracle_gated``."""

    limits: ModelQuiescenceLimits
    rate_hz: float

    def __post_init__(self) -> None:
        if self.rate_hz <= 0.0:
            raise ValueError(f"rate_hz must be positive, got {self.rate_hz}")

    @property
    def n_samples(self) -> int:
        """Samples a qualifying window holds, dimensionless."""
        return self.limits.sustain_samples(self.rate_hz)

    @property
    def spacing_s(self) -> float:
        """Spacing between the window's samples, seconds model scale."""
        return 1.0 / self.rate_hz

    def is_quiet(self, roll_deg: FloatArray, pitch_deg: FloatArray, pad_vz_m_s: FloatArray) -> bool:
        """Return whether one window of deck samples permits a commit."""
        roll = np.asarray(roll_deg, dtype=np.float64).reshape(-1)
        pitch = np.asarray(pitch_deg, dtype=np.float64).reshape(-1)
        vz = np.asarray(pad_vz_m_s, dtype=np.float64).reshape(-1)
        if not roll.size == pitch.size == vz.size:
            raise ValueError(
                f"channel lengths differ: roll {roll.size}, pitch {pitch.size}, v_z {vz.size}"
            )
        if roll.size > self.n_samples:
            raise ValueError(f"window has {roll.size} samples, the rule takes {self.n_samples}")
        if roll.size < self.n_samples:
            return False
        return all(
            self.limits.holds(float(r), float(p), float(z))
            for r, p, z in zip(roll, pitch, vz, strict=True)
        )
