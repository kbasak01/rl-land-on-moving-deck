"""Compare methods and conditions with bootstrap intervals, from the evaluated episodes."""

import argparse
from pathlib import Path

from rld.eval.arms import RESULTS_DIR
from rld.eval.contrasts import arm_effects, comparisons
from rld.eval.evaluate import write_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--main-only", action="store_true", help="skip the arm effects (minutes)")
    args = parser.parse_args()
    write_rows(args.results_dir / "comparisons.csv", comparisons(args.results_dir))
    if not args.main_only:
        write_rows(args.results_dir / "arm_effects.csv", arm_effects(args.results_dir))


if __name__ == "__main__":
    main()
