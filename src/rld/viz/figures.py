"""Landing success against sea state, from the summary tables."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rld.eval.evaluate import read_rows

__all__ = ["plot_success"]

SEA_STATES: tuple[str, ...] = ("SS3", "SS4", "SS5", "SS6")
COLOURS: tuple[str, ...] = ("#2a78d6", "#eb6834", "#1baf7a")
REFERENCE = "pid_feedforward"

PANELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Pure RL", ("ppo", "sac", "ppo_sinusoid")),
    ("Residual and forecast RL", ("residual_ppo", "residual_ppo_forecast", "ppo_forecast")),
    ("PID and oracle", ("pid_track_descend", "pid_feedforward", "oracle_gated")),
    ("Other classical", ("pid_feedforward_lowvz", "pid_feedforward_lowvz_cut", "gated")),
)


def _draw(ax: Any, rows: dict[tuple[str, str], dict[str, str]], methods: Sequence[str]) -> None:
    """Draw up to three methods with their intervals, and the reference controller dashed."""
    states = [ss for ss in SEA_STATES if (REFERENCE, ss) in rows]
    x = [SEA_STATES.index(ss) for ss in states]
    if REFERENCE not in methods:
        y = [100.0 * float(rows[REFERENCE, ss]["success"]) for ss in states]
        marker = "_" if len(states) == 1 else None
        ax.plot(x, y, color="0.55", ls="--", lw=1.4, marker=marker, ms=16, label=REFERENCE)
    for k, method in enumerate(methods):
        point, lo, hi = (
            [100.0 * float(rows[method, ss][c]) for ss in states]
            for c in ("success", "success_lo", "success_hi")
        )
        err = [
            [max(p - v, 0.0) for p, v in zip(point, lo, strict=True)],
            [max(v - p, 0.0) for p, v in zip(point, hi, strict=True)],
        ]
        shifted = [i + 0.09 * (k - 1) for i in x]
        ax.errorbar(shifted, point, yerr=err, color=COLOURS[k], marker="o", ms=5, label=method)
    ax.axvspan(2.5, 3.5, color="0.94", lw=0, zorder=0)
    ax.set_xlim(-0.35, 3.35)
    ax.set_xticks(range(len(SEA_STATES)), SEA_STATES)
    ax.grid(axis="y", color="0.9")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", fontsize=7.5, frameon=False)


def plot_success(
    results_dir: Path, out: Path, regimes: Sequence[str], ylim: tuple[float, float]
) -> Path:
    """Plot success against sea state, one row of panels per regime. SS6 is shaded."""
    tables = [read_rows(results_dir / name / "summary.csv") for name in ("learned", "baselines")]
    fig, axes = plt.subplots(
        len(regimes),
        len(PANELS),
        figsize=(13.0, 3.3 * len(regimes) + 0.3),
        sharey=True,
        squeeze=False,
    )
    for r, regime in enumerate(regimes):
        rows = {
            (row["method"], row["ss"]): row
            for table in tables
            for row in table
            if row["regime"] == regime
        }
        for ax, (title, methods) in zip(axes[r], PANELS, strict=True):
            _draw(ax, rows, methods)
            ax.set_ylim(*ylim)
            if r == 0:
                ax.set_title(title, fontsize=10, loc="left")
        axes[r][0].set_ylabel(f"{regime}\nsuccess (%)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
