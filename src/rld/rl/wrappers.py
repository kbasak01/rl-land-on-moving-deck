"""Pool sampling around the landing environment, and the per-worker environment factory."""

import copy
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import gymnasium as gym
import numpy as np
from dmf.data.splits import RealizationKey
from dmf.sim.generate import RealizationSpec
from dmf.typedefs import FloatArray

from rld.control.tuning import TuningEpisode
from rld.deck.splits import key_for_spec
from rld.envs.platform import EpisodeMotionSource
from rld.eval.envs import EvalConfigs, make_env, motion_for, pad_offset_for
from rld.rl.config import FORBIDDEN_SEA_STATES, ForecastObsConfig, MotionKind, ResidualConfig

__all__ = [
    "MONITOR_KEYWORDS",
    "PREPARED_INFO_KEY",
    "TRAIN_SALT",
    "EnvFactory",
    "PoolSamplingEnv",
]

#: Mixed into every sampler seed, so that equal integers used as episode seeds give other draws.
TRAIN_SALT: int = 0x7A1B5E

#: Reset-info key carrying the result of ``prepare_episode``.
PREPARED_INFO_KEY: str = "rld_prepared_episode"

#: Terminal-info keys ``Monitor`` writes to ``monitor/<rank>.monitor.csv``.
MONITOR_KEYWORDS: tuple[str, ...] = (
    "outcome",
    "termination_reason",
    "ss",
    "heading_deg",
    "speed_kn",
    "realization_seed",
    "episode_seed",
    "t0_model_s",
    "init_height_m",
    "init_lateral_m",
    "closing_speed_normal_m_s",
    "max_penetration_m",
    "detectors_disagree",
)


class _LandingLike(Protocol):
    """What the wrapper needs from the wrapped environment (the real one or a test fake)."""

    record: Any
    INIT_XYZS: Any

    def set_motion(
        self,
        motion: EpisodeMotionSource,
        pad: str | None = None,
        pad_offset_m: tuple[float, float, float] | None = None,
    ) -> None:
        """Point the environment at a new deck-motion source before the next reset."""
        ...


@dataclass(frozen=True)
class _Scheduled:
    """One episode to fly: its realization and its episode seed."""

    spec: RealizationSpec
    episode_seed: int
    index: int = -1
    idle: bool = False


@dataclass
class _Prefetch:
    """One episode drawn early and being reset on the standby environment."""

    scheduled: _Scheduled
    stage: str | None
    queued: bool
    rng_state: Mapping[str, Any]
    queue: list[_Scheduled] | None
    thread: threading.Thread | None = None
    result: tuple[FloatArray, dict[str, Any]] | None = None
    error: BaseException | None = field(default=None)


class PoolSamplingEnv(gym.Wrapper[FloatArray, FloatArray, FloatArray, FloatArray]):
    """Draw each episode's realization from a fixed pool, at the current curriculum stage."""

    def __init__(
        self,
        env: gym.Env[FloatArray, FloatArray],
        pool: Sequence[RealizationSpec],
        motion_factory: Callable[[RealizationSpec], EpisodeMotionSource],
        offset_factory: Callable[[str], tuple[float, float, float]],
        *,
        pad: str,
        seed: int,
        rank: int,
        stage: str | None,
        deck_origin_m: tuple[float, float, float],
        standby: gym.Env[FloatArray, FloatArray] | None = None,
        episode_motion_factory: Callable[[RealizationSpec, int], EpisodeMotionSource] | None = None,
        prepare_episode: Callable[[gym.Env[FloatArray, FloatArray]], Any] | None = None,
    ) -> None:
        super().__init__(env)
        if not pool:
            raise ValueError("PoolSamplingEnv needs a non-empty pool")
        if bad := sorted({s.sea_state for s in pool} & set(FORBIDDEN_SEA_STATES)):
            raise ValueError(f"the pool holds {bad} realizations; SS6 is never trained on")
        self._landing: _LandingLike = env  # type: ignore[assignment]
        self.pool: dict[str, list[RealizationSpec]] = {}
        for spec in pool:
            self.pool.setdefault(spec.sea_state, []).append(spec)
        self._all = list(pool)
        self._motion_factory = motion_factory
        self._episode_motion_factory = episode_motion_factory
        self._prepare_episode = prepare_episode
        self._offset_factory = offset_factory
        # One environment instance per slot; slot ``self._active`` flies the current episode.
        self._slots: list[gym.Env[FloatArray, FloatArray]] = [env]
        if standby is not None:
            self._slots.append(standby)
        self._active = 0
        # One deck-motion cache per slot, so the background reset never shares a motion object with
        # the episode in flight.
        self._motions: list[dict[RealizationKey, EpisodeMotionSource]] = [{} for _ in self._slots]
        self._pending: _Prefetch | None = None
        #: Prefetched episodes used, and discarded because the draw could have changed.
        self.prefetch_counts: dict[str, int] = {"used": 0, "discarded": 0}
        self._pad = pad
        self._train_seed = int(seed)
        self._rank = int(rank)
        self._rng = np.random.default_rng(
            np.random.SeedSequence([self._train_seed, rank, TRAIN_SALT])
        )
        self.stage: str | None = None
        self.set_stage(stage)
        self.deck_origin_m = tuple(float(v) for v in deck_origin_m)
        self._queue: list[_Scheduled] | None = None
        self._current: _Scheduled | None = None

    def set_stage(self, stage: str | None) -> None:
        """Set the sea state subsequent resets sample from (takes effect at the next reset)."""
        if stage is not None:
            if stage in FORBIDDEN_SEA_STATES:
                raise ValueError(f"stage {stage} is never trained on")
            if stage not in self.pool:
                raise ValueError(f"the pool has no realization at {stage}")
        if self._pending is not None and self._pending.stage != stage:
            self._discard_pending()
        self.stage = stage

    def load_episode_queue(self, episodes: Sequence[TuningEpisode]) -> None:
        """Switch to queue mode: the next resets fly exactly these episodes, in order."""
        keys = {key_for_spec(s) for s in self._all}
        queue: list[_Scheduled] = []
        for ep in episodes:
            spec = ep.realization
            if key_for_spec(spec) not in keys:
                raise ValueError(f"episode realization {key_for_spec(spec)} is not in the pool")
            queue.append(_Scheduled(spec, int(ep.episode_seed), int(ep.index)))
        self._discard_pending()
        self._queue = queue

    @property
    def prefetching(self) -> bool:
        """Return whether this wrapper prepares the next episode in the background."""
        return len(self._slots) > 1

    def _next(self, seed: int | None) -> _Scheduled:
        """Choose the next episode."""
        if self._queue is not None:
            if self._queue:
                return self._queue.pop(0)
            if self._current is None:
                raise RuntimeError("queue mode with an empty queue and no episode flown yet")
            last = self._current
            return _Scheduled(last.spec, last.episode_seed, last.index, idle=True)
        if seed is not None:
            self._rng = np.random.default_rng(
                np.random.SeedSequence([self._train_seed, self._rank, int(seed), TRAIN_SALT])
            )
        candidates = self._all if self.stage is None else self.pool[self.stage]
        spec = candidates[int(self._rng.integers(0, len(candidates)))]
        return _Scheduled(spec, int(self._rng.integers(0, 2**31 - 1)))

    def _motion(self, scheduled: _Scheduled, slot: int) -> EpisodeMotionSource:
        """Return the deck-motion source of one episode for one slot."""
        spec = scheduled.spec
        if self._episode_motion_factory is not None:
            return self._episode_motion_factory(spec, scheduled.episode_seed)
        key = key_for_spec(spec)
        cache = self._motions[slot]
        if key not in cache:
            cache[key] = self._motion_factory(spec)
        return cache[key]

    def _reset_slot(
        self, slot: int, scheduled: _Scheduled, options: dict[str, Any] | None
    ) -> tuple[FloatArray, dict[str, Any]]:
        """Point one slot's environment at an episode and reset it."""
        env = self._slots[slot]
        landing: _LandingLike = env  # type: ignore[assignment]
        spec = scheduled.spec
        landing.set_motion(
            self._motion(scheduled, slot), self._pad, self._offset_factory(spec.vessel)
        )
        obs, info = env.reset(seed=scheduled.episode_seed, options=options)
        if self._prepare_episode is not None:
            info = {**info, PREPARED_INFO_KEY: self._prepare_episode(env)}
        return obs, info

    def _activate(self, slot: int) -> None:
        """Make ``slot`` the environment that steps (and that ``unwrapped`` reaches)."""
        self._active = slot
        self.env = self._slots[slot]
        self._landing = self._slots[slot]  # type: ignore[assignment]

    def _start_prefetch(self) -> None:
        """Draw the next episode now and reset the standby environment in the background."""
        if not self.prefetching or (self._queue is not None and not self._queue):
            return
        rng_state = copy.deepcopy(self._rng.bit_generator.state)
        queue = None if self._queue is None else list(self._queue)
        pending = _Prefetch(
            scheduled=self._next(None),
            stage=self.stage,
            queued=queue is not None,
            rng_state=rng_state,
            queue=queue,
        )
        slot = 1 - self._active

        def work() -> None:
            try:
                pending.result = self._reset_slot(slot, pending.scheduled, None)
            except BaseException as exc:  # re-raised in the main thread when used
                pending.error = exc

        pending.thread = threading.Thread(target=work, name="rld-reset-prefetch", daemon=True)
        self._pending = pending
        pending.thread.start()

    def _join_pending(self) -> _Prefetch | None:
        """Wait for the background reset, take it out of the wrapper and return it."""
        pending, self._pending = self._pending, None
        if pending is not None and pending.thread is not None:
            pending.thread.join()
        return pending

    def _discard_pending(self) -> None:
        """Drop a prefetched episode and restore the draw state as if it was never drawn."""
        pending = self._join_pending()
        if pending is None:
            return
        self.prefetch_counts["discarded"] += 1
        self._rng.bit_generator.state = pending.rng_state
        if pending.queued:
            self._queue = pending.queue

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[FloatArray, dict[str, Any]]:
        """Point the environment at the next realization, then reset it."""
        pending = self._pending
        usable = (
            pending is not None
            and seed is None
            and options is None
            and pending.stage == self.stage
            and pending.queued == (self._queue is not None)
        )
        if usable:
            taken = self._join_pending()
            assert taken is not None
            if taken.error is not None:
                raise taken.error
            assert taken.result is not None
            self._activate(1 - self._active)
            self.prefetch_counts["used"] += 1
            scheduled = taken.scheduled
            obs, info = taken.result
        else:
            self._discard_pending()
            scheduled = self._next(seed)
            obs, info = self._reset_slot(self._active, scheduled, options)
        self._current = scheduled
        info = dict(info)
        info["ss"] = scheduled.spec.sea_state
        info["episode_seed"] = scheduled.episode_seed
        self._start_prefetch()
        return obs, info

    def close(self) -> None:
        """Wait for any background reset, then close every environment instance."""
        self._join_pending()
        for slot, env in enumerate(self._slots):
            if slot != self._active:
                env.close()
        super().close()

    def step(self, action: FloatArray) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        """Step the environment; at the terminal step, add the episode's flat record."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            info = dict(info)
            info.update(self._terminal_fields(info))
        return obs, float(reward), bool(terminated), bool(truncated), info

    def _terminal_fields(self, info: dict[str, Any]) -> dict[str, Any]:
        """Return the flat per-episode fields added to the terminal info."""
        assert self._current is not None
        spec = self._current.spec
        row: dict[str, Any] = dict(self._landing.record.as_row())
        init = np.asarray(self._landing.INIT_XYZS, dtype=np.float64).reshape(-1, 3)[0]
        origin = self.deck_origin_m
        init_height = float(init[2] - origin[2])
        init_lateral = float(np.hypot(init[0] - origin[0], init[1] - origin[1]))
        row.update(
            {
                "ss": spec.sea_state,
                "vessel": spec.vessel,
                "heading_deg": float(spec.heading_deg),
                "speed_kn": float(spec.speed_kn),
                "realization_seed": int(spec.seed),
                "episode_seed": self._current.episode_seed,
                "index": self._current.index,
                "pad": self._pad,
                "detectors_disagree": bool(info.get("detectors_disagree", False)),
                "init_height_m": init_height,
                "init_lateral_m": init_lateral,
            }
        )
        return {
            "outcome": row["outcome"],
            "termination_reason": row["termination_reason"],
            "ss": spec.sea_state,
            "heading_deg": float(spec.heading_deg),
            "speed_kn": float(spec.speed_kn),
            "realization_seed": int(spec.seed),
            "episode_seed": self._current.episode_seed,
            "t0_model_s": row["t0_model_s"],
            "init_height_m": init_height,
            "init_lateral_m": init_lateral,
            "closing_speed_normal_m_s": row["closing_speed_normal_m_s"],
            "max_penetration_m": row["max_penetration_m"],
            "detectors_disagree": row["detectors_disagree"],
            "eval_idle": self._current.idle,
            "eval_index": self._current.index,
            "episode_row": row,
        }


@dataclass(frozen=True)
class EnvFactory:
    """A picklable zero-argument factory building one wrapped worker environment."""

    cfgs: EvalConfigs
    pool: tuple[RealizationSpec, ...]
    pad: str
    seed: int
    rank: int
    stage: str | None
    monitor_dir: Path | None
    prefetch: bool = False
    residual: ResidualConfig | None = None
    forecast_obs: ForecastObsConfig | None = None
    motion: MotionKind = "jonswap"
    sinusoid_rms: tuple[tuple[RealizationKey, tuple[float, float, float]], ...] = ()

    def __post_init__(self) -> None:
        if self.motion not in ("jonswap", "sinusoid"):
            raise ValueError(f"unknown motion kind {self.motion!r}")
        if self.motion == "sinusoid":
            have = {key for key, _ in self.sinusoid_rms}
            if missing := [key_for_spec(s) for s in self.pool if key_for_spec(s) not in have]:
                raise ValueError(f"no RMS for {len(missing)} pool realizations")

    def _motion(self, spec: RealizationSpec) -> EpisodeMotionSource:
        """Return the deck-motion source of one realization."""
        return motion_for(
            self.cfgs, spec.vessel, spec.sea_state, spec.heading_deg, spec.speed_kn, spec.seed
        )

    def _offset(self, vessel: str) -> tuple[float, float, float]:
        """Return the pad lever arm for ``vessel``, metres model scale."""
        return pad_offset_for(self.cfgs, vessel, self.pad)

    def _episode_motion_factory(
        self,
    ) -> Callable[[RealizationSpec, int], EpisodeMotionSource] | None:
        """Return the per-episode sinusoid builder, or ``None`` for JONSWAP."""
        if self.motion != "sinusoid":
            return None
        from rld.rl.motion import sinusoid_motion

        table = dict(self.sinusoid_rms)
        cfgs = self.cfgs

        def build(spec: RealizationSpec, episode_seed: int) -> EpisodeMotionSource:
            return sinusoid_motion(cfgs, spec, episode_seed, table[key_for_spec(spec)])

        return build

    def _prepare_episode(self) -> Callable[[gym.Env[FloatArray, FloatArray]], Any] | None:
        """Return the forecast block's feed builder (run in the resetting thread), or None."""
        if self.forecast_obs is None:
            return None
        from rld.rl.forecast_obs import episode_feed

        pads, scale = self.cfgs.pads, self.cfgs.scaling.froude_scale()

        def prepare(env: gym.Env[FloatArray, FloatArray]) -> Any:
            return episode_feed(env, pads, scale)

        return prepare

    def __call__(self) -> gym.Env[FloatArray, FloatArray]:
        """Build the worker's environment."""
        from stable_baselines3.common.monitor import Monitor

        first = self.pool[0]
        episode_motion = self._episode_motion_factory()

        def first_source() -> EpisodeMotionSource:
            return self._motion(first) if episode_motion is None else episode_motion(first, 0)

        base = make_env(self.cfgs, first_source(), first.vessel, self.pad, self.seed)
        standby = (
            make_env(self.cfgs, first_source(), first.vessel, self.pad, self.seed)
            if self.prefetch
            else None
        )
        wrapped: gym.Env[FloatArray, FloatArray] = PoolSamplingEnv(
            base,
            self.pool,
            self._motion,
            self._offset,
            pad=self.pad,
            seed=self.seed,
            rank=self.rank,
            stage=self.stage,
            deck_origin_m=self.cfgs.landing.platform.deck_origin_m,
            standby=standby,
            episode_motion_factory=episode_motion,
            prepare_episode=self._prepare_episode(),
        )
        if self.residual is not None:
            from rld.rl.residual import ResidualActionWrapper, build_base_controller

            wrapped = ResidualActionWrapper(
                wrapped, build_base_controller(self.residual.base, self.cfgs), self.residual.alpha
            )
        if self.forecast_obs is not None:
            from rld.rl.forecast_obs import ForecastObsWrapper

            wrapped = ForecastObsWrapper(wrapped, self.cfgs, self.forecast_obs)
        if self.monitor_dir is not None:
            self.monitor_dir.mkdir(parents=True, exist_ok=True)
            wrapped = Monitor(
                wrapped,
                filename=str(self.monitor_dir / str(self.rank)),
                info_keywords=MONITOR_KEYWORDS,
            )
        return wrapped
