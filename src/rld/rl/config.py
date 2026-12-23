"""Training configuration: ``configs/rl/*.yaml`` parsed into frozen dataclasses."""

import math
from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal

from rld.config import CONFIG_DIR, REPO_ROOT, load_yaml
from rld.control.tuning import TUNING_CONFIG
from rld.envs.config import RewardConfig

__all__ = [
    "FORBIDDEN_SEA_STATES",
    "REWARD_WEIGHT_KEYS",
    "RL_CONFIG_DIR",
    "RUNS_ROOT",
    "TRAINING_SEA_STATES",
    "CurriculumConfig",
    "EvalConfig",
    "ForecastObsConfig",
    "MotionKind",
    "NormalizeConfig",
    "PPOConfig",
    "PolicyConfig",
    "ResidualConfig",
    "SACConfig",
    "TrainConfig",
    "config_to_dict",
    "load_train_config",
    "train_config_from_dict",
]

#: Directory of the training configs.
RL_CONFIG_DIR: Path = CONFIG_DIR / "rl"

#: Root of every run directory, ``artifacts/runs/<run_group>/<seed>/``.
RUNS_ROOT: Path = REPO_ROOT / "artifacts" / "runs"

#: Sea states a policy may be trained on; SS6 is held out for evaluation.
TRAINING_SEA_STATES: tuple[str, ...] = ("SS3", "SS4", "SS5")
FORBIDDEN_SEA_STATES: tuple[str, ...] = ("SS6",)

#: Reward terms a training config may override. The other two fix the shape of the reward.
REWARD_WEIGHT_KEYS: tuple[str, ...] = tuple(
    f.name for f in fields(RewardConfig) if f.name not in ("v_safe_m_s", "gate_height_m")
)

#: The forecaster's lead grid (Hz) and horizon (s), full scale.
FORECAST_GRID_FULL_HZ: float = 10.0
FORECAST_HORIZON_FULL_S: float = 15.0

MotionKind = Literal["jonswap", "sinusoid"]


@dataclass(frozen=True)
class PolicyConfig:
    """The MLP shape shared by actor and critic."""

    width: int
    depth: int
    activation: Literal["tanh", "relu"]

    @property
    def net_arch(self) -> list[int]:
        """Return the hidden-layer sizes, ``[width] * depth``."""
        return [self.width] * self.depth


@dataclass(frozen=True)
class PPOConfig:
    """Stable-Baselines3 PPO hyperparameters."""

    learning_rate: float
    lr_schedule: Literal["linear", "constant"]
    n_steps: int
    batch_size: int
    n_epochs: int
    gamma: float
    gae_lambda: float
    clip_range: float
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    target_kl: float | None
    log_std_init: float


@dataclass(frozen=True)
class SACConfig:
    """Stable-Baselines3 SAC hyperparameters."""

    learning_rate: float
    buffer_size: int
    batch_size: int
    tau: float
    gamma: float
    learning_starts: int
    train_freq: int
    gradient_steps: int
    ent_coef: str | float


@dataclass(frozen=True)
class NormalizeConfig:
    """``VecNormalize`` settings."""

    norm_obs: bool
    norm_reward: bool
    clip_obs: float
    clip_reward: float


@dataclass(frozen=True)
class EvalConfig:
    """The periodic tune-pool evaluation that drives the curriculum."""

    interval_steps: int
    n_envs: int
    tuning_config: Path
    episodes_per_ss: int | None
    deterministic: bool


@dataclass(frozen=True)
class CurriculumConfig:
    """Sea-state curriculum: promote when success over the window reaches the threshold."""

    enabled: bool
    stages: tuple[str, ...]
    promote_success: float
    window_episodes: int


@dataclass(frozen=True)
class ResidualConfig:
    """Residual RL: the command is ``base + alpha * network``, clipped."""

    alpha: float
    base: str


@dataclass(frozen=True)
class ForecastObsConfig:
    """Forecast observation block: predicted pad height and vertical velocity at each lead."""

    forecaster: str
    leads_full_s: tuple[float, ...]

    @property
    def block_size(self) -> int:
        """Return the number of observation entries the block appends."""
        return 2 * len(self.leads_full_s)


@dataclass(frozen=True)
class TrainConfig:
    """One training run, up to its seed."""

    method: str
    run_group: str
    algo: Literal["ppo", "sac"]
    total_steps: int
    n_envs: int
    vec_env: Literal["subproc", "dummy"]
    device: str
    torch_threads: int
    pad: str
    policy: PolicyConfig
    ppo: PPOConfig | None
    sac: SACConfig | None
    normalize: NormalizeConfig
    eval: EvalConfig
    curriculum: CurriculumConfig
    checkpoint_interval_steps: int
    status_interval_s: float
    log_interval: int
    reward: Mapping[str, float] = field(default_factory=dict)
    prefetch_reset: bool = True
    residual: ResidualConfig | None = None
    forecast_obs: ForecastObsConfig | None = None
    motion: MotionKind = "jonswap"

    @property
    def gamma(self) -> float:
        """Return the algorithm's discount, per control step."""
        algo = self.ppo or self.sac
        assert algo is not None
        return algo.gamma


def _build(cls: type[Any], raw: Any, where: str) -> Any:
    """Build a dataclass from a mapping, rejecting missing and unknown keys."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: expected a mapping, got {type(raw).__name__}")
    required = {
        f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING
    }
    missing = sorted(required - set(raw))
    unknown = sorted(set(raw) - {f.name for f in fields(cls)})
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}")
    casts: dict[Any, Any] = {int: int, float: float, bool: bool, str: str}
    return cls(
        **{
            f.name: casts.get(f.type, lambda v: v)(raw[f.name])
            for f in fields(cls)
            if f.name in raw
        }
    )


def train_config_from_dict(raw: Mapping[str, Any], where: str = "<dict>") -> TrainConfig:
    """Parse and validate one training config."""
    top = dict(raw)
    top["run_group"] = top.get("run_group") or top.get("method")
    top["motion"] = top.get("motion") or "jonswap"
    top["reward"] = {str(k): float(v) for k, v in (top.get("reward") or {}).items()}
    blocks = {
        "policy": PolicyConfig,
        "ppo": PPOConfig,
        "sac": SACConfig,
        "normalize": NormalizeConfig,
        "eval": EvalConfig,
        "curriculum": CurriculumConfig,
        "residual": ResidualConfig,
        "forecast_obs": ForecastObsConfig,
    }
    for name, cls in blocks.items():
        if name in top:
            top[name] = _build(cls, top[name], f"{where}: {name}")
    cfg: TrainConfig = _build(TrainConfig, top, where)
    path = Path(cfg.eval.tuning_config or TUNING_CONFIG)
    cfg = replace(
        cfg,
        eval=replace(cfg.eval, tuning_config=path if path.is_absolute() else REPO_ROOT / path),
        curriculum=replace(cfg.curriculum, stages=tuple(cfg.curriculum.stages)),
    )
    if cfg.forecast_obs is not None:
        leads = tuple(float(x) for x in cfg.forecast_obs.leads_full_s)
        cfg = replace(cfg, forecast_obs=replace(cfg.forecast_obs, leads_full_s=leads))
    _validate(cfg, where)
    return cfg


def _validate(cfg: TrainConfig, where: str) -> None:
    """Reject configs that cannot train or that would leak evaluation data."""
    errors: list[str] = []
    if cfg.algo not in ("ppo", "sac"):
        errors.append(f"algo must be ppo or sac, got {cfg.algo!r}")
    if (cfg.ppo is None) == (cfg.sac is None) or (cfg.algo == "ppo") != (cfg.ppo is not None):
        errors.append("give the block of the chosen algo and leave the other one null")
    if cfg.motion not in ("jonswap", "sinusoid"):
        errors.append(f"motion must be jonswap or sinusoid, got {cfg.motion!r}")
    if cfg.vec_env not in ("subproc", "dummy"):
        errors.append(f"vec_env must be subproc or dummy, got {cfg.vec_env!r}")
    if cfg.algo == "ppo" and cfg.device != "cpu":
        errors.append("PPO trains on the CPU; set device: cpu")
    if cfg.algo == "sac" and cfg.normalize.norm_reward:
        errors.append("reward normalisation is for PPO; set normalize.norm_reward: false")
    if cfg.ppo is not None and (cfg.ppo.n_steps * cfg.n_envs) % cfg.ppo.batch_size != 0:
        errors.append(
            f"ppo.batch_size {cfg.ppo.batch_size} must divide n_steps*n_envs "
            f"{cfg.ppo.n_steps * cfg.n_envs}"
        )
    stages = cfg.curriculum.stages
    if not stages or len(set(stages)) != len(stages):
        errors.append(f"curriculum.stages must be non-empty and distinct, got {stages}")
    if outside := sorted(set(stages) - set(TRAINING_SEA_STATES)):
        errors.append(f"curriculum.stages {outside} are not training sea states")
    if not 0.0 < cfg.curriculum.promote_success <= 1.0:
        errors.append("curriculum.promote_success must be in (0, 1]")
    if unknown := sorted(set(cfg.reward) - set(REWARD_WEIGHT_KEYS)):
        errors.append(f"reward keys {unknown} are not reward weights")
    if negative := sorted(k for k, v in cfg.reward.items() if v < 0.0):
        errors.append(f"reward weights {negative} must be non-negative (penalties are magnitudes)")
    if cfg.residual is not None:
        errors += _residual_errors(cfg.residual, cfg.algo)
    if cfg.forecast_obs is not None:
        errors += _forecast_errors(cfg.forecast_obs)
    if errors:
        raise ValueError(f"{where}: " + "; ".join(errors))


def _residual_errors(res: ResidualConfig, algo: str) -> list[str]:
    from rld.control.registry import REGISTRY  # local: the registry imports every controller

    errors: list[str] = []
    if algo != "ppo":
        errors.append("residual RL is PPO-only (it zero-initialises PPO's action_net)")
    if not (math.isfinite(res.alpha) and 0.0 < res.alpha <= 1.0):
        errors.append(f"residual.alpha must be in (0, 1], got {res.alpha}")
    item = REGISTRY.get(res.base)
    if item is None:
        errors.append(f"residual.base {res.base!r} is not a registered controller")
    elif item.privileged or item.needs_motion_feed:
        errors.append(f"residual.base {res.base!r} must not be privileged or need a motion feed")
    return errors


def _forecast_errors(fc: ForecastObsConfig) -> list[str]:
    errors: list[str] = []
    if Path(fc.forecaster).name != fc.forecaster:
        errors.append(f"forecast_obs.forecaster must be a directory name, got {fc.forecaster!r}")
    leads = fc.leads_full_s
    if not leads or len(set(leads)) != len(leads):
        errors.append(f"forecast_obs.leads_full_s must be non-empty and distinct, got {leads}")
    for lead in leads:
        steps = lead * FORECAST_GRID_FULL_HZ
        if not (0.0 < lead <= FORECAST_HORIZON_FULL_S and abs(steps - round(steps)) < 1e-9):
            errors.append(
                f"forecast_obs lead {lead} s (full scale) is not on the 0.1 s grid inside "
                f"(0, {FORECAST_HORIZON_FULL_S}]"
            )
    return errors


def load_train_config(path: Path | str) -> TrainConfig:
    """Load one training config file; relative paths start at the repository root."""
    p = Path(path)
    p = p if p.is_absolute() else REPO_ROOT / p
    return train_config_from_dict(load_yaml(p), str(p))


def config_to_dict(cfg: TrainConfig) -> dict[str, Any]:
    """Return a YAML-serialisable dict that ``train_config_from_dict`` parses back."""
    out = asdict(cfg)
    tuning = cfg.eval.tuning_config
    if tuning.is_relative_to(REPO_ROOT):
        tuning = tuning.relative_to(REPO_ROOT)
    out["eval"]["tuning_config"] = str(tuning)
    out["curriculum"]["stages"] = list(cfg.curriculum.stages)
    out["reward"] = dict(cfg.reward)
    if cfg.residual is None:
        out.pop("residual")
    if cfg.forecast_obs is None:
        out.pop("forecast_obs")
    else:
        out["forecast_obs"]["leads_full_s"] = list(cfg.forecast_obs.leads_full_s)
    if cfg.motion == "jonswap":
        out.pop("motion")
    return out
