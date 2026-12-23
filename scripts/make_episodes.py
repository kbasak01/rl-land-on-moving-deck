"""Draw the evaluation episode lists of results/episodes/ and results/episodes_mss/."""

import argparse
from pathlib import Path

from rld.eval.envs import load_eval_configs
from rld.eval.episodes import (
    DEFAULT_GENERATOR_SEED,
    MSS_GENERATOR_SEED,
    generate_lists,
    generate_mss_lists,
    write_lists,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--mss", action="store_true", help="the MSS lists instead")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.mss:
        lists, seed = generate_mss_lists(workers=args.workers), MSS_GENERATOR_SEED
    else:
        sim = load_eval_configs().sim
        lists, seed = generate_lists(sim, workers=args.workers), DEFAULT_GENERATOR_SEED
    for row in write_lists(lists, args.out, seed):
        print(f"{row.file}: {row.rows} episodes")


if __name__ == "__main__":
    main()
