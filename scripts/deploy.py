"""Export PPO policies to ONNX, check them against PyTorch and measure their latency."""

import argparse
from pathlib import Path

from dmf.deploy.parity import PARITY_SEEDS

from rld.deploy.closed_loop import closed_loop_episodes, closed_loop_parity
from rld.deploy.e2e import budget_rows, run_e2e
from rld.deploy.export import (
    DEFAULT_ONNX_DIR,
    EXPORTS,
    export_folded,
    folded_actor,
    graph_name,
    normalizer_constants,
)
from rld.deploy.latency import PROVIDERS, latency_jobs, measure
from rld.deploy.parity import check_ort, open_session, parity_draw, reference_actions
from rld.eval.arms import RESULTS_DIR, RUNS_ROOT
from rld.eval.envs import load_eval_configs
from rld.eval.evaluate import write_rows
from rld.rl.train import build_policy

STAGES = ("parity", "closed-loop", "latency", "budget")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "latency")
    parser.add_argument("--workers", type=int, default=4, help="closed-loop worker processes")
    parser.add_argument("--no-gpu", action="store_true", help="CPU providers only")
    args = parser.parse_args()
    default_out = args.out.resolve() == RESULTS_DIR / "latency"
    if default_out and (args.no_gpu or set(args.stages) != set(STAGES)):
        parser.error("--no-gpu and --stages need another --out: results/latency/ holds all rows")

    cfgs = load_eval_configs()
    providers = ["CPUExecutionProvider"] if args.no_gpu else list(PROVIDERS.values())
    episodes = closed_loop_episodes()
    parity, closed_loop, latency, budget = [], [], [], []
    for method, seed in EXPORTS:
        run_dir = args.runs_root / method / str(seed)
        policy = build_policy(cfgs, run_dir=run_dir)
        path = export_folded(folded_actor(policy), args.onnx_dir / graph_name(method, seed))
        print(f"exported {path}", flush=True)
        if "parity" in args.stages:
            for provider in providers:
                session, _ = open_session(path, provider)
                results = []
                for draw in PARITY_SEEDS:
                    x = parity_draw(normalizer_constants(policy), draw)
                    ref = reference_actions(policy, x)
                    results.append(check_ort(session, x, ref, provider, seed=draw))
                parity.append(
                    {
                        "method": method,
                        "seed": seed,
                        "provider": provider,
                        "n_obs": sum(r.n_windows for r in results),
                        "max_abs_err": max(r.max_abs_err for r in results),
                        "tolerance": results[0].tolerance,
                        "passed": all(r.passed for r in results),
                    }
                )
        if "closed-loop" in args.stages:
            closed_loop.append(
                closed_loop_parity(
                    method,
                    seed,
                    path,
                    cfgs,
                    episodes,
                    runs_root=args.runs_root,
                    workers=args.workers,
                )
            )
        if seed == EXPORTS[-1][1]:  # latency depends on the architecture, not on the weights
            if "latency" in args.stages:
                for job in latency_jobs(method, seed, path, run_dir, gpu=not args.no_gpu):
                    latency.append(measure(job))
                    print(latency[-1], flush=True)
            if "budget" in args.stages:
                steps = run_e2e(cfgs, episodes, run_dir=run_dir, onnx_path=path)
                budget += budget_rows(method, seed, steps)
    for name, rows in (
        ("parity", parity),
        ("closed_loop", closed_loop),
        ("latency", latency),
        ("step_budget", budget),
    ):
        if rows:
            write_rows(args.out / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
