"""Markdown tables from the summary CSVs."""

from collections.abc import Sequence
from pathlib import Path

from rld.eval.arms import (
    ARMS,
    BASELINES,
    FORECAST_CONTROLLERS,
    LEARNED_METHODS,
    LEARNED_SEEDS,
    NOISE_GRID,
    RESULTS_DIR,
)
from rld.eval.evaluate import read_rows

__all__ = ["write_tables"]

type Summary = dict[tuple[str, str, str], dict[str, str]]

SEA_STATES = ("SS3", "SS4", "SS5", "SS6")


def _load(results_dir: Path, *paths: str) -> Summary:
    """Index summary rows by (method, regime, sea state)."""
    rows = [r for path in paths for r in read_rows(results_dir / path / "summary.csv")]
    return {(r["method"], r["regime"], r["ss"]): r for r in rows}


def _success(row: dict[str, str]) -> str:
    """``success [lo, hi]`` in percent."""
    point, lo, hi = (100.0 * float(row[c]) for c in ("success", "success_lo", "success_hi"))
    return f"{point:.1f} [{lo:.1f}, {hi:.1f}]"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(r) + " |" for r in (header, ["---"] * len(header), *rows)]
    return "\n".join(lines) + "\n"


def _success_table(data: Summary, cells: Sequence[tuple[str, str]], header: Sequence[str]) -> str:
    methods = dict.fromkeys(m for m, _, _ in data)
    rows = [
        [f"`{m}`", *(_success(data[m, *cell]) for cell in cells)]
        for m in methods
        if all((m, *cell) in data for cell in cells)
    ]
    return _table(["Method", *header], rows)


def write_tables(results_dir: Path = RESULTS_DIR) -> list[Path]:
    """Write every table to ``<results_dir>/tables/``."""
    main = _load(results_dir, "learned", "baselines")
    id_cells = [("id", ss) for ss in SEA_STATES]
    shift = ("unseen_seastate", "unseen_heading", "unseen_vessel")
    tables = {
        "success_id": _success_table(main, id_cells, SEA_STATES),
        "success_shift_ss6": _success_table(main, [(r, "SS6") for r in shift], shift),
        "success_heading": _success_table(
            main, [("unseen_heading", ss) for ss in SEA_STATES], SEA_STATES
        ),
        "success_vessel": _success_table(
            main, [("unseen_vessel", ss) for ss in SEA_STATES], SEA_STATES
        ),
        "success_sinusoid": _success_table(
            _load(results_dir, ARMS["sinusoid"][0].path), id_cells, SEA_STATES
        ),
        "success_cg": _success_table(_load(results_dir, ARMS["cg"][0].path), id_cells, SEA_STATES),
    }

    methods = (*LEARNED_METHODS, *BASELINES, *FORECAST_CONTROLLERS)
    outcomes = ("crash", "off_pad", "hard_landing", "bounce", "timeout")
    tables["outcomes_id_ss6"] = _table(
        ["Method", "Episodes", *outcomes, "p95 closing speed (m/s)"],
        [
            [
                f"`{m}`",
                row["n_episodes"],
                *(row[f"n_{o}"] for o in outcomes),
                f"{float(row['p95_closing_m_s']):.3f}" if row["p95_closing_m_s"] else "",
            ]
            for m in methods
            for row in [main[m, "id", "SS6"]]
        ],
    )

    noise = {n: _load(results_dir, f"conditions/noise/{n.name}") for n in NOISE_GRID}
    rows = []
    for m in (*LEARNED_METHODS, *BASELINES):
        for ss in ("SS3", "SS5"):
            values = [main[m, "id", ss], *(noise[n][m, "id", ss] for n in NOISE_GRID)]
            rows.append([f"`{m}`", ss, *(f"{100.0 * float(v['success']):.1f}" for v in values)])
    header = [f"{100 * n.sigma_p_m:.0f} cm, {n.latency_steps}" for n in NOISE_GRID]
    tables["success_noise"] = _table(["Method", "Sea state", "0 cm, 0", *header], rows)

    comparisons = read_rows(results_dir / "comparisons.csv")
    tables["comparisons"] = _table(
        ["Quantity", "a", "b", "Cell", "Statistic", "Estimate [95% CI]"],
        [
            [
                r["comparison"],
                f"`{r['method_a']}`",
                f"`{r['method_b']}`",
                r["cell"],
                r["statistic"],
                "{:+.1f} [{:+.1f}, {:+.1f}]".format(
                    *(100.0 * float(r[c]) for c in ("point", "ci_lo", "ci_hi"))
                ),
            ]
            for r in comparisons
        ],
    )

    latency = read_rows(results_dir / "latency" / "latency.csv")
    tables["latency"] = _table(
        ["Policy", "Backend", "Batch", "Threads", "p50 (ms)", "p99 (ms)"],
        [
            [
                f"`{r['method']}`",
                r["backend"],
                r["batch_size"],
                r["threads"],
                f"{float(r['p50_ms']):.3f}",
                f"{float(r['p99_ms']):.3f}",
            ]
            for r in latency
        ],
    )

    out_dir = results_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    note = (
        f"Success in %, 95% CI in brackets. Learned methods: interquartile mean over "
        f"{len(LEARNED_SEEDS)} seeds, bootstrap over seeds. Classical controllers: Wilson.\n"
    )
    written = []
    for name, text in tables.items():
        path = out_dir / f"{name}.md"
        path.write_text(f"{note}\n{text}" if name.startswith("success") else text, encoding="utf-8")
        written.append(path)
    return written
