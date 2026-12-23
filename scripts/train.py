"""Train one policy: python scripts/train.py --config configs/rl/ppo.yaml --seed 0"""

import argparse
from pathlib import Path

from rld.rl.config import RUNS_ROOT, load_train_config
from rld.rl.train import prepare_run_dir, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="configs/rl/<method>.yaml")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT, help="root of all runs")
    args = parser.parse_args()

    cfg = load_train_config(args.config)
    run_dir = prepare_run_dir(cfg, args.seed, args.runs_root)
    print(f"training {cfg.method} ({cfg.algo}) seed {args.seed} -> {run_dir}", flush=True)
    status = train(cfg, args.seed, run_dir)
    print(f"done: {status['steps']} steps, tune-pool success {status['last_eval']['success']:.3f}")


if __name__ == "__main__":
    main()
