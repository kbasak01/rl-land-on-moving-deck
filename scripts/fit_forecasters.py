"""Fit the deck-motion forecasters on the corpus of deck-motion-forecast."""

import argparse
from pathlib import Path

from rld.deck.forecast_fit import (
    DEFAULT_ARTIFACT_ROOT,
    DEFAULT_CORPUS_ROOT,
    FORECASTERS,
    fit_forecasters,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=FORECASTERS, default=list(FORECASTERS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="TCN seeds")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--device", default="cuda", help="device of the TCN fits")
    parser.add_argument("--num-workers", type=int, default=None, help="data-loader workers")
    args = parser.parse_args()
    fit_forecasters(
        models=args.models,
        seeds=args.seeds,
        corpus_root=args.corpus,
        out_root=args.out,
        device=args.device,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
