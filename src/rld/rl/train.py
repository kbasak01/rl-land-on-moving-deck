"""Train one run, and load a trained policy for evaluation."""

import json
import multiprocessing
import pickle
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import yaml
from dmf.sim.generate import RealizationSpec
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

from rld.control.tuning import TuningEpisode, draw_tuning_episodes, load_tuning
from rld.deck.splits import dev_pool, key_for_spec
from rld.envs.observation import observation_space
from rld.eval.envs import EvalConfigs, load_eval_configs
from rld.rl.callbacks import (
    CheckpointCallback,
    PeriodicEvalCallback,
    RunStatus,
    StatusCallback,
    TunePoolEvaluator,
    frozen_normalizer,
    save_checkpoint,
)
from rld.rl.config import (
    RUNS_ROOT,
    TrainConfig,
    config_to_dict,
    train_config_from_dict,
)
from rld.rl.curriculum import Curriculum
from rld.rl.forecast_obs import ForecastPolicy, ResidualForecastPolicy, forecaster_dir
from rld.rl.motion import committed_rms_full
from rld.rl.policy import LearnedPolicy
from rld.rl.residual import ResidualPolicy, build_base_controller, zero_init_action_net
from rld.rl.wrappers import EnvFactory

__all__ = [
    "LearnedPolicy",
    "LinearDecay",
    "build_env_configs",
    "build_policy",
    "checkpoint_dir",
    "eval_episodes",
    "load_policy",
    "policy_class",
    "prepare_run_dir",
    "run_config",
    "run_needs_motion_feed",
    "train",
    "training_pools",
]


class LinearDecay:
    """Picklable linear learning-rate schedule: ``lr * progress_remaining``."""

    def __init__(self, initial: float) -> None:
        self.initial = float(initial)

    def __call__(self, progress_remaining: float) -> float:
        """Return the rate at ``progress_remaining`` (1 at the start, 0 at the end)."""
        return self.initial * float(progress_remaining)


def prepare_run_dir(cfg: TrainConfig, seed: int, runs_root: Path = RUNS_ROOT) -> Path:
    """Create ``<runs_root>/<run_group>/<seed>``; an existing run is never overwritten."""
    run_dir = runs_root / cfg.run_group / str(seed)
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def build_env_configs(cfg: TrainConfig) -> EvalConfigs:
    """Load the environment configs and apply the run's reward weights."""
    cfgs = load_eval_configs()
    if cfg.reward:
        cfgs = replace(cfgs, reward=replace(cfgs.reward, **dict(cfg.reward)))
    return cfgs


def training_pools(
    cfg: TrainConfig, cfgs: EvalConfigs
) -> tuple[list[RealizationSpec], list[RealizationSpec]]:
    """Return the (train, tune) realizations a run uses."""
    train_all, tune = dev_pool(cfgs.sim)
    stages = set(cfg.curriculum.stages)
    train = [s for s in train_all if s.sea_state in stages]
    if missing := sorted(stages - {s.sea_state for s in train}):
        raise ValueError(f"no training realization at {missing}")
    return train, tune


def eval_episodes(cfg: TrainConfig, cfgs: EvalConfigs) -> list[TuningEpisode]:
    """Return the fixed tune-pool evaluation episodes."""
    tcfg = replace(load_tuning(cfg.eval.tuning_config), pad=cfg.pad)
    if cfg.eval.episodes_per_ss is not None:
        tcfg = replace(tcfg, episodes_per_sea_state=cfg.eval.episodes_per_ss)
    return draw_tuning_episodes(cfgs.sim, tcfg)


def _vec(factories: list[EnvFactory], kind: str) -> VecEnv:
    fns: list[Any] = list(factories)
    return SubprocVecEnv(fns) if kind == "subproc" else DummyVecEnv(fns)


def _build_model(cfg: TrainConfig, venv: VecEnv, seed: int, run_dir: Path) -> BaseAlgorithm:
    """Instantiate the Stable-Baselines3 model."""
    activation = torch.nn.Tanh if cfg.policy.activation == "tanh" else torch.nn.ReLU
    arch = cfg.policy.net_arch
    tb = str(run_dir / "tb")
    if cfg.ppo is not None:
        p = cfg.ppo
        lr: Any = LinearDecay(p.learning_rate) if p.lr_schedule == "linear" else p.learning_rate
        ppo = PPO(
            "MlpPolicy",
            venv,
            learning_rate=lr,
            n_steps=p.n_steps,
            batch_size=p.batch_size,
            n_epochs=p.n_epochs,
            gamma=p.gamma,
            gae_lambda=p.gae_lambda,
            clip_range=p.clip_range,
            ent_coef=p.ent_coef,
            vf_coef=p.vf_coef,
            max_grad_norm=p.max_grad_norm,
            target_kl=p.target_kl,
            policy_kwargs={
                "net_arch": {"pi": arch, "vf": arch},
                "activation_fn": activation,
                "log_std_init": p.log_std_init,
            },
            tensorboard_log=tb,
            verbose=1,
            seed=seed,
            device="cpu",
        )
        if cfg.residual is not None:
            zero_init_action_net(ppo)
        return ppo
    assert cfg.sac is not None
    s = cfg.sac
    return SAC(
        "MlpPolicy",
        venv,
        learning_rate=s.learning_rate,
        buffer_size=s.buffer_size,
        batch_size=s.batch_size,
        tau=s.tau,
        gamma=s.gamma,
        learning_starts=s.learning_starts,
        train_freq=s.train_freq,
        gradient_steps=s.gradient_steps,
        ent_coef=s.ent_coef,
        policy_kwargs={"net_arch": {"pi": arch, "qf": arch}, "activation_fn": activation},
        tensorboard_log=tb,
        verbose=1,
        seed=seed,
        device=cfg.device,
    )


def _factories(
    cfg: TrainConfig,
    cfgs: EvalConfigs,
    pool: list[RealizationSpec],
    seed: int,
    n_envs: int,
    stage: str | None,
    monitor_dir: Path | None,
) -> list[EnvFactory]:
    """Return one environment factory per worker."""
    rms: tuple[Any, ...] = ()
    if cfg.motion == "sinusoid":
        rms = tuple(committed_rms_full(key_for_spec(s) for s in pool).items())
    return [
        EnvFactory(
            cfgs,
            tuple(pool),
            cfg.pad,
            seed,
            rank,
            stage,
            monitor_dir,
            cfg.prefetch_reset,
            residual=cfg.residual,
            forecast_obs=cfg.forecast_obs,
            motion=cfg.motion,
            sinusoid_rms=rms,
        )
        for rank in range(n_envs)
    ]


def train(cfg: TrainConfig, seed: int, run_dir: Path) -> dict[str, Any]:
    """Train one run into an existing, empty run directory; return the final status."""
    torch.set_num_threads(cfg.torch_threads)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config_to_dict(cfg), sort_keys=False))
    static = {"method": cfg.method, "seed": int(seed), "algo": cfg.algo, "budget": cfg.total_steps}
    status = RunStatus(run_dir / "status.json", static, Curriculum(cfg.curriculum))
    status.write("running", 0)

    cfgs = build_env_configs(cfg)
    train_pool, tune_pool = training_pools(cfg, cfgs)
    if cfg.vec_env == "subproc":
        # The forkserver imports the heavy modules once, before it forks any worker.
        multiprocessing.set_forkserver_preload(
            ["torch", "stable_baselines3", "rld.rl.eval_workers", "rld.rl.forecast_obs"]
        )
    stage = status.curriculum.sampling_stage
    envs = _factories(cfg, cfgs, train_pool, seed, cfg.n_envs, stage, run_dir / "monitor")
    eval_envs = _factories(cfg, cfgs, tune_pool, seed, cfg.eval.n_envs, None, None)
    venv = VecNormalize(
        _vec(envs, cfg.vec_env),
        training=True,
        norm_obs=cfg.normalize.norm_obs,
        norm_reward=cfg.normalize.norm_reward,
        clip_obs=cfg.normalize.clip_obs,
        clip_reward=cfg.normalize.clip_reward,
        gamma=cfg.gamma,
    )
    evaluator = TunePoolEvaluator(
        eval_envs, eval_episodes(cfg, cfgs), cfg.vec_env, deterministic=cfg.eval.deterministic
    )
    eval_cb = PeriodicEvalCallback(
        evaluator,
        status,
        run_dir,
        cfg.eval.interval_steps,
        lambda new_stage: venv.env_method("set_stage", new_stage),
        venv,
    )
    model: BaseAlgorithm | None = None
    try:
        model = _build_model(cfg, venv, seed, run_dir)
        model.learn(
            total_timesteps=cfg.total_steps,
            callback=CallbackList(
                [
                    eval_cb,
                    CheckpointCallback(run_dir, cfg.checkpoint_interval_steps, venv, status),
                    StatusCallback(status, cfg.status_interval_s),
                ]
            ),
            log_interval=cfg.log_interval,
            tb_log_name=cfg.algo,
        )
        steps = int(model.num_timesteps)
        if eval_cb.last_eval_steps != steps:
            eval_cb.run_eval(steps)
        save_checkpoint(
            model,
            venv,
            run_dir / "final",
            {"steps": steps, "curriculum": status.curriculum.state()},
        )
        return status.write("done", steps)
    except BaseException as exc:
        steps = 0 if model is None else int(model.num_timesteps)
        status.write("failed", steps, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        eval_cb.close()
        evaluator.close()
        venv.close()


def checkpoint_dir(run_dir: Path, ckpt: str | int = "final") -> Path:
    """Return the directory of ``final`` or of the checkpoint at a step count."""
    name = str(ckpt)
    path = run_dir / "final"
    if name != "final":
        path = run_dir / "checkpoints" / (f"step_{int(name):010d}" if name.isdigit() else name)
    if not (path / "model.zip").exists():
        raise FileNotFoundError(f"no checkpoint at {path}")
    return path


def run_config(run_dir: Path) -> TrainConfig:
    """Return the config a run was trained with."""
    path = Path(run_dir) / "config.yaml"
    return train_config_from_dict(yaml.safe_load(path.read_text()), str(path))


def policy_class(cfg: TrainConfig) -> type[LearnedPolicy]:
    """Return the evaluation policy class of a run's config."""
    if cfg.residual is not None:
        return ResidualPolicy if cfg.forecast_obs is None else ResidualForecastPolicy
    return LearnedPolicy if cfg.forecast_obs is None else ForecastPolicy


def run_needs_motion_feed(run_dir: Path) -> bool:
    """Return whether a run's policy consumes the past-only ship-motion feed."""
    return policy_class(run_config(run_dir)).needs_motion_feed


def load_policy(
    run_dir: Path, ckpt: str | int = "final", *, cfgs: EvalConfigs | None = None
) -> LearnedPolicy:
    """Load a trained policy with its frozen normalisation statistics."""
    run_dir = Path(run_dir)
    cfg = run_config(run_dir)
    path = checkpoint_dir(run_dir, ckpt)
    algo_cls: Any = PPO if cfg.algo == "ppo" else SAC
    model: BaseAlgorithm = algo_cls.load(str(path / "model.zip"), device="cpu")
    with (path / "vecnormalize.pkl").open("rb") as handle:
        normalizer = frozen_normalizer(pickle.load(handle))
    steps = int(json.loads((path / "checkpoint.json").read_text())["steps"])
    kwargs: dict[str, Any] = {}
    if cfg.residual is not None:
        env_cfgs = load_eval_configs() if cfgs is None else cfgs
        kwargs["base"] = build_base_controller(cfg.residual.base, env_cfgs)
        kwargs["alpha"] = cfg.residual.alpha
    if cfg.forecast_obs is not None:
        kwargs["forecaster_dir"] = forecaster_dir(cfg.forecast_obs.forecaster)
        kwargs["leads_full_s"] = cfg.forecast_obs.leads_full_s
    return policy_class(cfg)(cfg.method, model, normalizer, run_dir, path, steps, **kwargs)


def build_policy(cfgs: EvalConfigs, *, run_dir: Path, ckpt: str | int = "final") -> LearnedPolicy:
    """Load a policy and check that it takes this environment's observation."""
    policy = load_policy(run_dir, ckpt, cfgs=cfgs)
    block = run_config(run_dir).forecast_obs
    size = int(observation_space(cfgs.observation).shape[0])
    expected = (size + (0 if block is None else block.block_size),)
    if expected != policy.model.observation_space.shape:
        raise ValueError(
            f"observation shape {expected} != policy input {policy.model.observation_space.shape}"
        )
    return policy
