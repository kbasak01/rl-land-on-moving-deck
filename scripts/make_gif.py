"""Render several methods landing the same listed episode, side by side.

python scripts/make_gif.py --ss SS5 --index 125 --methods pid_feedforward ppo residual_ppo
"""

import argparse
from pathlib import Path

from rld.eval.arms import EPISODES_DIR, LEARNED_METHODS, RUNS_ROOT
from rld.eval.envs import load_eval_configs
from rld.eval.episodes import read_list
from rld.eval.evaluate import learned_spec
from rld.eval.runner import controller_spec
from rld.viz.gifs import Camera, compose_gif, fly

METHODS = ("pid_track_descend", "pid_feedforward", "pid_feedforward_lowvz", "gated", "ppo", "sac")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--regime", default="id", help="episode list in results/episodes/")
    parser.add_argument("--ss", default="SS5", help="sea state, SS3 to SS6")
    parser.add_argument("--index", type=int, default=125, help="episode index in the list")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=(*METHODS, "residual_ppo", "ppo_sinusoid"),
        default=["pid_feedforward", "ppo", "residual_ppo"],
    )
    parser.add_argument("--seed", type=int, default=0, help="training seed of the policies")
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--out", type=Path, default=Path("landing.gif"))
    args = parser.parse_args()

    cfgs = load_eval_configs()
    listed = next(
        ep
        for ep in read_list(EPISODES_DIR / f"{args.regime}.parquet")
        if (ep.ss, ep.index) == (args.ss, args.index)
    )
    stride = 2
    flights = []
    for method in args.methods:
        learned = method in LEARNED_METHODS
        spec = (
            learned_spec(method, args.seed, args.runs_root) if learned else controller_spec(method)
        )
        label = f"{method}, seed {args.seed}" if learned else method
        flights.append(fly(listed, spec, cfgs, Camera(), label=label, frame_stride=stride))
        print(f"{label}: {flights[-1].record['outcome']}")
    header = (
        f"{listed.vessel}, {listed.ss}, heading {listed.heading_deg:g} deg, "
        f"{listed.speed_kn:g} kn (episode {args.regime} {args.ss} {args.index})"
    )
    compose_gif(flights, args.out, header=header, fps=cfgs.landing.ctrl_freq_hz / stride)
    print(args.out)


if __name__ == "__main__":
    main()
