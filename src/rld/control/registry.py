"""Controller registry: name -> (factory, config path, ``privileged``, ``needs_motion_feed``)."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rld.control.base import Controller, ControlSpec
from rld.control.config import CONTROL_CONFIG_DIR
from rld.control.feedforward import make_pid_feedforward, make_pid_feedforward_lowvz
from rld.control.gated import make_gated
from rld.control.gated_forecast import (
    make_gated_forecast,
    make_gated_forecast_tcn,
)
from rld.control.lowvz_cut import make_pid_feedforward_lowvz_cut
from rld.control.oracle import make_oracle_gated
from rld.control.pid import make_pid_track_descend

__all__ = ["REGISTRY", "RegistryEntry", "entry", "make_controller"]

#: Factory signature: ``(config_path, spec) -> Controller``.
type Factory = Callable[[Path, ControlSpec], Controller]


@dataclass(frozen=True)
class RegistryEntry:
    """One registered controller."""

    name: str
    factory: Factory
    config_path: Path
    privileged: bool
    description: str
    needs_motion_feed: bool = False


#: Every registered controller, in the order tables print them.
REGISTRY: dict[str, RegistryEntry] = {
    item.name: item
    for item in (
        RegistryEntry(
            name="pid_track_descend",
            factory=make_pid_track_descend,
            config_path=CONTROL_CONFIG_DIR / "pid_track_descend.yaml",
            privileged=False,
            description="lateral PI, descend at a constant rate once laterally inside a radius",
        ),
        RegistryEntry(
            name="pid_feedforward",
            factory=make_pid_feedforward,
            config_path=CONTROL_CONFIG_DIR / "pid_feedforward.yaml",
            privileged=False,
            description=(
                "pid_track_descend + k_ff * pad velocity (ideal noise-free, zero-latency "
                "ship motion reference unit plus state estimate); residual base"
            ),
        ),
        RegistryEntry(
            name="pid_feedforward_lowvz",
            factory=make_pid_feedforward_lowvz,
            config_path=CONTROL_CONFIG_DIR / "pid_feedforward_lowvz.yaml",
            privileged=False,
            description=(
                "pid_feedforward's law with the lowest-closing-speed gains within 0.02 of "
                "the best tune success"
            ),
        ),
        RegistryEntry(
            name="pid_feedforward_lowvz_cut",
            factory=make_pid_feedforward_lowvz_cut,
            config_path=CONTROL_CONFIG_DIR / "pid_feedforward_lowvz_cut.yaml",
            privileged=False,
            description=(
                "pid_feedforward_lowvz + latched post-contact throttle cut (motors to idle once "
                "in_contact is observed)"
            ),
        ),
        RegistryEntry(
            name="gated",
            factory=make_gated,
            config_path=CONTROL_CONFIG_DIR / "gated.yaml",
            privileged=False,
            description="hover 0.3 m above the pad, commit on current-state dmf quiescence",
        ),
        RegistryEntry(
            name="oracle_gated",
            factory=make_oracle_gated,
            config_path=CONTROL_CONFIG_DIR / "oracle_gated.yaml",
            privileged=True,
            description=(
                "commit-timing oracle (privileged): commit on the true future quiescent window"
            ),
        ),
        RegistryEntry(
            name="gated_forecast",
            factory=make_gated_forecast,
            config_path=CONTROL_CONFIG_DIR / "gated_forecast.yaml",
            privileged=False,
            needs_motion_feed=True,
            description=(
                "hover 0.3 m above the pad, commit when dmf residual_interval's 90 % band at "
                "the predicted touchdown is quiescent (past-only ship-motion feed)"
            ),
        ),
        RegistryEntry(
            name="gated_forecast_tcn",
            factory=make_gated_forecast_tcn,
            config_path=CONTROL_CONFIG_DIR / "gated_forecast_tcn.yaml",
            privileged=False,
            needs_motion_feed=True,
            description=(
                "gated_forecast with dmf tcn_quantile's 90 % band (past-only ship-motion feed)"
            ),
        ),
    )
}


def entry(name: str) -> RegistryEntry:
    """Return one registry entry."""
    if name not in REGISTRY:
        raise KeyError(f"unknown controller {name!r}, expected one of {list(REGISTRY)}")
    return REGISTRY[name]


def make_controller(
    name: str, spec: ControlSpec | None = None, config_path: Path | None = None
) -> Controller:
    """Build a registered controller."""
    item = entry(name)
    return item.factory(
        item.config_path if config_path is None else config_path,
        ControlSpec.committed() if spec is None else spec,
    )
