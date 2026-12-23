"""Evaluate the trained policies and the classical controllers on the fixed episode lists.

python scripts/evaluate.py --arm baselines learned --workers 24
"""

import argparse
import os
import time
from pathlib import Path

from rld.eval import storage
from rld.eval.arms import ARMS, LEARNED_SEEDS, RESULTS_DIR, RUNS_ROOT, conditions
from rld.eval.envs import load_eval_configs
from rld.eval.evaluate import evaluate_condition, write_tables
from rld.eval.reproduce import count_identical


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--arm", nargs="+", choices=(*ARMS, "all"), default=["baselines", "learned"]
    )
    parser.add_argument("--methods", nargs="+", default=None, help="only these methods")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(LEARNED_SEEDS))
    parser.add_argument("--per-cell", type=int, default=None, help="only the first N episodes")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--tables-only", action="store_true", help="rebuild the tables from episodes.csv.gz"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="count the episodes that are identical to the shipped rows",
    )
    args = parser.parse_args()
    partial = args.methods or args.per_cell or set(args.seeds) != set(LEARNED_SEEDS)
    if args.results_dir.resolve() == RESULTS_DIR and (partial or args.tables_only or args.compare):
        parser.error(
            "--methods, --seeds, --per-cell, --tables-only and --compare need another "
            "--results-dir: results/ holds the summaries of the full evaluation"
        )

    # One BLAS/torch thread per worker process.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    cfgs = load_eval_configs()
    for arm in args.arm:
        for cond in conditions(arm):
            start = time.perf_counter()
            if args.tables_only:
                write_tables(args.results_dir / cond.path)
            else:
                evaluate_condition(
                    cond,
                    cfgs,
                    results_dir=args.results_dir,
                    methods=args.methods,
                    seeds=args.seeds,
                    per_cell=args.per_cell,
                    runs_root=args.runs_root,
                    workers=args.workers,
                )
            print(f"{cond.path}: {time.perf_counter() - start:.0f} s", flush=True)
            reference = RESULTS_DIR / cond.path / "episodes.csv"
            flown = args.results_dir / cond.path / "episodes.csv"
            if args.compare and storage.exists(reference) and storage.exists(flown):
                for method, (same, total) in count_identical(flown, reference).items():
                    print(f"  {method}: {same} of {total} episodes identical")


if __name__ == "__main__":
    main()
