"""The evaluated conditions: which methods fly which episode lists, and under what."""

from dataclasses import dataclass
from pathlib import Path

from rld.config import REPO_ROOT

__all__ = [
    "ARMS",
    "BASELINES",
    "EPISODES_DIR",
    "EPISODES_MSS_DIR",
    "FORECAST_CONTROLLERS",
    "LEARNED_METHODS",
    "LEARNED_SEEDS",
    "MSS_REGIME_MOTION",
    "NOISE_GRID",
    "RESULTS_DIR",
    "RUNS_ROOT",
    "Condition",
    "NoiseSetting",
    "conditions",
]

RESULTS_DIR: Path = REPO_ROOT / "results"
EPISODES_DIR: Path = RESULTS_DIR / "episodes"
EPISODES_MSS_DIR: Path = RESULTS_DIR / "episodes_mss"
RUNS_ROOT: Path = REPO_ROOT / "artifacts" / "runs"

#: Every learned method, in table order.
LEARNED_METHODS: tuple[str, ...] = (
    "ppo",
    "sac",
    "residual_ppo",
    "ppo_forecast",
    "residual_ppo_forecast",
    "ppo_sinusoid",
)

LEARNED_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

#: The classical controllers, in table order.
BASELINES: tuple[str, ...] = (
    "pid_track_descend",
    "pid_feedforward",
    "pid_feedforward_lowvz",
    "pid_feedforward_lowvz_cut",
    "gated",
    "oracle_gated",
)

#: Forecast-gated controllers, flown on the main lists only.
FORECAST_CONTROLLERS: tuple[str, ...] = ("gated_forecast", "gated_forecast_tcn")

SHIP_LISTS: tuple[str, ...] = ("id", "unseen_seastate", "unseen_heading", "unseen_vessel")
ALL_LISTS: tuple[str, ...] = (*SHIP_LISTS, "static")

#: The Froude scale of the study, as ``1 / lambda``, and the two sensitivity points.
LAM_INVERSE: float = 25.0
LAMBDA_INVERSES: tuple[float, ...] = (15.0, 40.0)

#: MSS list -> the motion kind it is flown under.
MSS_REGIME_MOTION: dict[str, str] = {"mss_transfer": "mss", "mss_transfer_corpus": "mss_corpus"}


@dataclass(frozen=True)
class NoiseSetting:
    """Perception noise: white noise on pad position and velocity, plus latency."""

    sigma_p_m: float
    sigma_v_m_s: float
    latency_ms: float
    latency_steps: int

    @property
    def name(self) -> str:
        """Directory name, e.g. ``sigma2cm_lat1step``."""
        return f"sigma{round(self.sigma_p_m * 100)}cm_lat{self.latency_steps}step"


#: Noise levels, sigma_v = sigma_p / 0.2 s, and latencies with the control steps they round to.
_SIGMAS = ((0.0, 0.0), (0.01, 0.05), (0.02, 0.10), (0.04, 0.20))
_LATENCIES = ((0.0, 0), (33.4, 1), (66.7, 2))

#: Every noise setting except the noise-free one, which is the main evaluation.
NOISE_GRID: tuple[NoiseSetting, ...] = tuple(
    NoiseSetting(sp, sv, ms, steps)
    for ms, steps in _LATENCIES
    for sp, sv in _SIGMAS
    if sp > 0.0 or steps > 0
)


@dataclass(frozen=True)
class Condition:
    """One flown condition; its results go to ``results/<path>/``."""

    path: str
    lists: tuple[str, ...] = SHIP_LISTS
    pad: str = "aft"
    motion: str = "jonswap"
    learned: tuple[str, ...] = LEARNED_METHODS
    controllers: tuple[str, ...] = BASELINES
    noise: NoiseSetting | None = None
    lam_inverse: float = LAM_INVERSE
    episodes_dir: Path = EPISODES_DIR

    def motion_for_regime(self, regime: str) -> str:
        """Return the motion kind a list is flown under."""
        return MSS_REGIME_MOTION[regime] if self.motion == "mss" else self.motion


#: Arm name -> its conditions. ``baselines`` and ``learned`` are the main evaluation.
ARMS: dict[str, tuple[Condition, ...]] = {
    "baselines": (
        Condition(
            "baselines", ALL_LISTS, learned=(), controllers=(*BASELINES, *FORECAST_CONTROLLERS)
        ),
    ),
    "learned": (Condition("learned", ALL_LISTS, controllers=()),),
    "cg": (Condition("conditions/cg", pad="cg"),),
    "sinusoid": (Condition("conditions/sinusoid", ("id",), motion="sinusoid"),),
    "noise": tuple(Condition(f"conditions/noise/{n.name}", ("id",), noise=n) for n in NOISE_GRID),
    "lambda": tuple(
        Condition(
            f"conditions/lambda/lam{round(lam)}",
            learned=("ppo",),
            controllers=("pid_track_descend", "pid_feedforward", "oracle_gated"),
            lam_inverse=lam,
        )
        for lam in LAMBDA_INVERSES
    ),
    "mss": tuple(
        Condition(
            f"conditions/mss/{pad}",
            tuple(MSS_REGIME_MOTION),
            pad=pad,
            motion="mss",
            episodes_dir=EPISODES_MSS_DIR,
        )
        for pad in ("aft", "cg")
    ),
}


def conditions(arm: str) -> tuple[Condition, ...]:
    """Return the conditions of one arm, or of every arm for ``"all"``."""
    if arm == "all":
        return tuple(cond for conds in ARMS.values() for cond in conds)
    return ARMS[arm]
