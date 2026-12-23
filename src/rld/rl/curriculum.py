"""The sea-state curriculum: SS3 -> SS4 -> SS5, promoted on tune-pool success."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from rld.rl.config import CurriculumConfig

__all__ = ["Curriculum", "should_promote"]


def should_promote(window: Sequence[bool], *, threshold: float, min_episodes: int) -> bool:
    """Return whether the last ``min_episodes`` outcomes reach the success threshold."""
    if min_episodes < 1 or len(window) < min_episodes:
        return False
    recent = list(window)[-min_episodes:]
    return sum(bool(x) for x in recent) >= threshold * min_episodes - 1e-9


@dataclass
class Curriculum:
    """The current stage and the rolling window of outcomes at that stage."""

    cfg: CurriculumConfig
    index: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    _window: deque[bool] = field(init=False)

    def __post_init__(self) -> None:
        self._window = deque(maxlen=self.cfg.window_episodes)

    @property
    def stage(self) -> str:
        """Return the current stage's sea state."""
        return self.cfg.stages[self.index]

    @property
    def sampling_stage(self) -> str | None:
        """Return the sea state training resets sample from; ``None`` means all stages."""
        return self.stage if self.cfg.enabled else None

    @property
    def is_final(self) -> bool:
        """Return whether the current stage is the last one."""
        return self.index == len(self.cfg.stages) - 1

    @property
    def window(self) -> tuple[bool, ...]:
        """Return the rolling window, oldest first."""
        return tuple(self._window)

    @property
    def window_success(self) -> float:
        """Return the window's success fraction, or NaN when empty."""
        return float("nan") if not self._window else sum(self._window) / len(self._window)

    def observe(self, successes: Sequence[bool], steps: int) -> bool:
        """Add one evaluation's outcomes at the current stage; return whether it was promoted."""
        self._window.extend(bool(s) for s in successes)
        if not self.cfg.enabled or self.is_final:
            return False
        if not should_promote(
            self._window,
            threshold=self.cfg.promote_success,
            min_episodes=self.cfg.window_episodes,
        ):
            return False
        old, success = self.stage, self.window_success
        self.index += 1
        self._window.clear()
        self.history.append(
            {"steps": int(steps), "from": old, "to": self.stage, "window_success": success}
        )
        return True

    def state(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary for ``status.json``."""
        return {
            "stage": self.stage,
            "index": self.index,
            "enabled": self.cfg.enabled,
            "window_n": len(self._window),
            "window_success": None if not self._window else self.window_success,
            "history": list(self.history),
        }
