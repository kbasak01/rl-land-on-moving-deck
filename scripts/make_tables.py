"""Write the result tables and the success figures from the summary CSVs."""

import argparse
from pathlib import Path

from rld.eval.arms import RESULTS_DIR
from rld.eval.tables import write_tables
from rld.viz.figures import plot_success


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    for path in write_tables(args.results_dir):
        print(path)
    figures = args.results_dir / "figures"
    print(plot_success(args.results_dir, figures / "success_id.png", ("id",), (55.0, 101.0)))
    shift = ("unseen_seastate", "unseen_heading", "unseen_vessel")
    print(plot_success(args.results_dir, figures / "success_shift.png", shift, (35.0, 101.0)))


if __name__ == "__main__":
    main()
