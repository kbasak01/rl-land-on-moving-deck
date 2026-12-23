"""Froude scaling between full-scale ship motion and model-scale (Crazyflie) motion."""

from dataclasses import dataclass
from typing import TypeVar

from dmf.sim.encounter import GRAVITY_M_S2
from dmf.typedefs import FloatArray

__all__ = ["SCALE_EXPONENTS", "FroudeScale"]

SCALE_EXPONENTS: dict[str, float] = {
    "length": 1.0,
    "time": 0.5,
    "velocity": 0.5,
    "acceleration": 0.0,
    "angle": 0.0,
    "angular_rate": -0.5,
    "frequency": -0.5,
}

#: Either a scalar or a float64 array; scaling is elementwise and shape-preserving.
Value = TypeVar("Value", float, FloatArray)


@dataclass(frozen=True)
class FroudeScale:
    """Froude similarity between a full-scale hull and its model-scale stand-in."""

    lam: float
    gravity_m_s2: float = GRAVITY_M_S2

    def __post_init__(self) -> None:
        if not 0.0 < self.lam <= 1.0:
            raise ValueError(f"lam must lie in (0, 1], got {self.lam}")
        if self.gravity_m_s2 <= 0.0:
            raise ValueError(f"gravity_m_s2 must be positive, got {self.gravity_m_s2}")

    @property
    def sqrt_lam(self) -> float:
        """Square root of the length scale, dimensionless. The time and velocity factor."""
        return float(self.lam**0.5)

    def factor(self, quantity: str) -> float:
        """Return the full-scale-to-model-scale multiplier for one named quantity."""
        if quantity not in SCALE_EXPONENTS:
            raise ValueError(
                f"unknown scaled quantity {quantity!r}, expected one of {sorted(SCALE_EXPONENTS)}"
            )
        return float(self.lam ** SCALE_EXPONENTS[quantity])

    def _scaled(self, value: Value, quantity: str) -> Value:
        """Multiply ``value`` by the factor for ``quantity``, preserving shape and type."""
        return value * self.factor(quantity)

    def length(self, value_full_m: Value) -> Value:
        """Scale a length or displacement, metres full scale to metres model scale."""
        return self._scaled(value_full_m, "length")

    def time(self, value_full_s: Value) -> Value:
        """Scale a duration or period, seconds full scale to seconds model scale."""
        return self._scaled(value_full_s, "time")

    def velocity(self, value_full_m_s: Value) -> Value:
        """Scale a linear velocity, m/s full scale to m/s model scale."""
        return self._scaled(value_full_m_s, "velocity")

    def acceleration(self, value_full_m_s2: Value) -> Value:
        """Scale a linear acceleration, m/s^2 full scale to m/s^2 model scale (identity)."""
        return self._scaled(value_full_m_s2, "acceleration")

    def angle(self, value_full_deg: Value) -> Value:
        """Scale an angle, degrees full scale to degrees model scale (identity)."""
        return self._scaled(value_full_deg, "angle")

    def angular_rate(self, value_full_dps: Value) -> Value:
        """Scale an angular rate, deg/s full scale to deg/s model scale (x 1/sqrt(lam))."""
        return self._scaled(value_full_dps, "angular_rate")

    def frequency(self, value_full_hz: Value) -> Value:
        """Scale a frequency, Hz full scale to Hz model scale (x 1/sqrt(lam))."""
        return self._scaled(value_full_hz, "frequency")

    def to_model_time(self, t_full_s: Value) -> Value:
        """Convert full-scale time to model-scale time, seconds: ``t * sqrt(lam)``."""
        return self.time(t_full_s)

    def to_full_time(self, t_model_s: Value) -> Value:
        """Convert model-scale time to full-scale time, seconds: ``t / sqrt(lam)``."""
        return t_model_s / self.sqrt_lam

    def froude_number(self, speed_m_s: float, length_m: float) -> float:
        """Return ``v / sqrt(g * L)``, dimensionless, at whichever scale both inputs are."""
        if length_m <= 0.0:
            raise ValueError(f"length_m must be positive, got {length_m}")
        return float(speed_m_s / (self.gravity_m_s2 * length_m) ** 0.5)
