# RL Landing on a Moving Deck

This project trains reinforcement-learning (RL) policies that land a quadrotor on a heaving ship deck, and compares them
with classical controllers. A Crazyflie 2.x lands in PyBullet on a plate that follows ship motion from
[deck-motion-forecast](https://github.com/kbasak01/deck-motion-forecast), Froude-scaled to 1/25. The learned methods use
Proximal Policy Optimization (PPO) and Soft Actor-Critic (SAC). Residual variants correct a
proportional-integral-derivative (PID) controller, and forecast variants add a deck-motion forecast to the observation.
Every method flies the same fixed episode lists, with five training seeds per learned method. All results are from
simulation, with no real flight and no real deck data.

![Three methods landing in the same episode](assets/landing.gif)

*The PID with feedforward, PPO and residual PPO on one sea state 5 episode, in real time at model scale. The episode was
chosen for illustration.*

## Results

Landing success (%) by sea state (SS) on the `id` list: the training ship, a frigate, with held-out wave seeds. Each
cell has 200 episodes per seed. Brackets give 95% intervals: for the learned methods a bootstrap of the interquartile
mean over 5 seeds, for the classical controllers, with one deterministic run each, the Wilson interval. The seed
bootstrap leaves out episode sampling, so [100.0, 100.0] marks a ceiling (a 200/200 run has a Wilson interval of [98.1,
100.0]). No method trained on SS6 or on beam seas, about a quarter of each cell. The last column is the 95th percentile
(p95) of the closing speed at touchdown, along the deck normal.

| Method | SS3 | SS4 | SS5 | SS6 | p95 closing speed at SS5 (m/s) |
| --- | --- | --- | --- | --- | --- |
| `ppo` | 100.0 | 100.0 | 100.0 [100.0, 100.0] | 98.2 [98.0, 98.5] | 0.271 |
| `residual_ppo` | 100.0 | 100.0 | 99.5 [99.5, 99.8] | 96.2 [95.7, 97.8] | 0.277 |
| `ppo_forecast` | 100.0 | 100.0 | 100.0 [100.0, 100.0] | 98.0 [97.5, 98.5] | 0.272 |
| `residual_ppo_forecast` | 100.0 | 100.0 | 99.5 [99.5, 99.5] | 96.8 [96.5, 98.0] | 0.278 |
| `ppo_sinusoid` | 100.0 | 100.0 | 100.0 [100.0, 100.0] | 97.3 [96.7, 97.8] | 0.282 |
| `sac` | 99.8 | 98.2 | 87.0 [81.7, 90.3] | 72.5 [60.2, 79.3] | 0.595 |
| `pid_track_descend` | 100.0 | 96.0 | 85.0 [79.4, 89.3] | 80.0 [73.9, 85.0] | 0.525 |
| `pid_feedforward` | 100.0 | 100.0 | 99.0 [96.4, 99.7] | 90.5 [85.6, 93.8] | 0.262 |
| `pid_feedforward_lowvz` | 100.0 | 98.0 | 95.5 [91.7, 97.6] | 85.0 [79.4, 89.3] | 0.188 |
| `pid_feedforward_lowvz_cut` | 100.0 | 98.5 | 98.0 [95.0, 99.2] | 88.0 [82.8, 91.8] | 0.188 |
| `gated` | 100.0 | 98.5 | 89.5 [84.5, 93.0] | 63.0 [56.1, 69.4] | 0.250 |
| `oracle_gated` | 100.0 | 98.5 | 89.0 [83.9, 92.6] | 64.5 [57.7, 70.8] | 0.252 |

Under shift at SS6 (unpaired), the PPO methods score 95.3 to 97.5 on a separate frigate list, 85.7 to 90.7 in beam seas
and 99.0 to 99.5 on the S175, a 175 m container ship no method trained on. `pid_feedforward` scores 90.0, 77.0 and 98.5
[95.7, 99.5], so no learned method is shown to beat it on the S175. In beam seas, `pid_feedforward_lowvz_cut` scores
83.0 [77.2, 87.6]. `sac` scores 70.2, 46.5 and 81.5.

![Success against sea state](results/figures/success_id.png)

*Success on the `id` list, with the intervals of the table. SS6 is shaded. The dashed line repeats `pid_feedforward`.*

**Main comparison.** At SS6, `residual_ppo` lands 6.0 points [2.0, 10.2] more often than its base, `pid_feedforward`.
The target set beforehand was 5 points, so the margin is thin. Counting three of the base's 11 bounces as landings would
give 4.5, and rounding alone moves a seed by a similar amount (see Limitations). Plain `ppo` scores higher in this cell
(98.2 against 96.2, unpaired). The PID controllers descend at a constant rate, unlike the policies.

Secondary comparisons, with 95% paired bootstrap intervals, not corrected for multiple comparisons:

- **Residual PPO lands harder.** At SS5 its p95 closing speed is 0.276 m/s, pooled over seeds (the table's 0.277 is the
  interquartile mean of the per-seed values), against 0.188 m/s for `pid_feedforward_lowvz`: 47.0% higher [36.8, 69.6].
  It also lands harder than its own base (0.262, unpaired).
- **The forecast gives no consistent gain in closing speed.** `ppo_forecast` does not separate from `ppo` at SS5 (0.4%
  faster [-2.3, +2.3]) or SS6 (0.4% faster [-3.3, +6.3]). `residual_ppo_forecast` lands 1.9% slower than `residual_ppo`
  [0.4, 3.8] at SS6, but 2.0% faster [0.3, 3.6] on the S175 at SS5.
- **Residual PPO is not shown to be more robust.** From SS5 on the `id` list to SS6 on the separate `unseen_seastate`
  list, `ppo` loses 2.7 points and `residual_ppo` 4.2, a difference of -1.5 points [-4.5, +1.7].
- **Training on sinusoidal motion costs nothing measurable at SS5.** `ppo_sinusoid` and `ppo` land all 1,000 episodes on
  both sinusoidal and realistic motion, so this cell is at its ceiling. At SS6, `ppo_sinusoid` is below `ppo` (table,
  unpaired). The test motion matters for `gated`: on sinusoids it drops from 63.0 to 2.0 at SS6, mostly by timing out.
- **Noise reorders the methods.** With 4 cm noise on the pad position, 0.2 m/s on its velocity and no latency, success
  at SS3 is 96.3 for `ppo_forecast`, 79.8 for `ppo`, 5.0 for `residual_ppo_forecast`, 2.5 for `residual_ppo` and 0.0 for
  `pid_feedforward`. This noise exceeds the pad's own vertical motion at SS3-SS5 (standard deviation 1.0 to 3.4 cm).
  Both forecast methods keep a noise-free ship-motion input, so this is not evidence for forecasting.
- **Moving the pad to the centre of gravity** separates no PPO method from its aft-pad score in any of 13 cells. This
  non-result does not prove the pad position harmless. `sac` loses 23.8 points [11.3, 30.5] at SS6; we do not know why.

`results/tables/` and `results/conditions/` hold the rest: all regimes, forecast-gated controllers (which land less
often than `gated` at SS4-SS6), two other Froude scales, and motion from the Marine Systems Simulator (MSS).

### Deployment

Four policies are exported (`ppo` and `residual_ppo_forecast`, seeds 0 and 4). On 5,000 random observations each, ONNX
differs from PyTorch by at most 9.5e-7 in any action. The closed-loop target was the same outcome in 50 of 50 `id`
episodes. Three of the four policies missed it, each with 49. On all 200 SS6 episodes, each policy changes 4 outcomes
with the CPU provider and 3 to 6 with CUDA. Moving the PyTorch input by one unit in the last place changes 0 to 9. All
CPU changes are on episodes that this rounding also changes; 3 of the 18 CUDA changes are not. TensorRT was not flown.

On one CPU thread at batch 1, ONNX Runtime takes 0.046 ms (p50) for `ppo`, against 0.217 ms with CUDA and 0.181 ms with
TensorRT. A full control step, without the velocity tracker, takes 0.30 ms (p99) for `ppo` and 1.13 ms for
`residual_ppo_forecast`, out of a 33.3 ms period. These are single measurements under Windows (WSL2) on an i9-10980XE
and an RTX A4000. No embedded computer was measured.

## Method

- **Deck.** Heave, roll and pitch from a JONSWAP (Joint North Sea Wave Project) sea and the ship's response. At a scale
  of 1/25, one model second is five full-scale seconds. The pad sits 0.4 ship lengths aft of the centre of gravity.
- **Action.** For all methods, a world-frame velocity setpoint at 30 Hz, up to 1.5 m/s, tracked by a PID controller.
- **Observation.** 25 values: pad position and velocity relative to the drone, deck normal, relative tilt, clearance and
  the drone's own state. The forecast methods add the pad height and vertical velocity predicted 0.2, 0.4 and 0.6 s
  ahead.
- **Success.** Closing speed at most 0.5 m/s, lateral offset at most 0.10 m, relative tilt at most 15 deg, and contact
  held for 0.5 s. The other outcomes are crash, off pad, hard landing, bounce and timeout (12 s).
- **Learned methods.** `ppo` and `sac` output the setpoint. `residual_ppo` adds 0.3 of its action to `pid_feedforward`.
  `ppo_forecast` and `residual_ppo_forecast` add the forecast. `ppo_sinusoid` trains only on sinusoids matched in
  amplitude and period. The PPO methods train for 10 M steps, SAC for 2 M, with a curriculum from SS3 to SS5.
- **Classical controllers.** `pid_track_descend` tracks the pad and descends. `pid_feedforward` adds the pad velocity.
  Its variant `_lowvz` uses gains for soft landings, and `_lowvz_cut` also cuts the thrust after contact. `gated` waits
  for a quiet deck. `oracle_gated` sees the true future motion.
- **Data split.** Training uses the frigate at SS3-SS5 and headings 45, 135 and 180 deg. The evaluation lists share no
  realization with training: `id` (held-out seeds), `unseen_seastate` (SS6), `unseen_heading` (beam seas, 90 deg) and
  `unseen_vessel` (S175).
- **Tuning.** PPO, SAC, `pid_track_descend` and `pid_feedforward` each had at most 20 trials on a separate tuning pool.
  The other PPO methods reuse the PPO settings.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/rld/deck/` | Froude scaling, deck motion (JONSWAP, sinusoid, MSS), forecasting |
| `src/rld/envs/` | Landing environment, moving plate, touchdown detection, reward, noise |
| `src/rld/control/`, `src/rld/rl/` | Classical controllers; training, residual and forecast wrappers, curriculum |
| `src/rld/eval/` | Episode lists, runner, statistics, tables |
| `src/rld/deploy/` | ONNX export, parity, latency |
| `configs/`, `scripts/` | Configs and command-line entry points |
| `results/` | Episode lists, summaries, tables and figures |

## Installation

Requires Python 3.12 on Linux. PyBullet builds from source, which needs `build-essential`, `python3.12-dev` and
`python3.12-venv`. Training and evaluation run on the CPU. Only the temporal convolutional network (TCN) forecaster and
the GPU latency rows use a GPU.

```bash
git clone --recurse-submodules https://github.com/kbasak01/rl-land-on-moving-deck.git
cd rl-land-on-moving-deck
make venv
source .venv/bin/activate
```

## Usage

Download the trained policies, forecasters and ONNX graphs (218 MB) from the release:

```bash
gh release download v1.0 --repo kbasak01/rl-land-on-moving-deck --pattern policies.tar.gz
tar xzf policies.tar.gz        # -> artifacts/runs/<method>/<seed>/, artifacts/dmf/ and artifacts/onnx/
```

Render an episode, compare the first 5 episodes of each cell with the shipped rows, or rebuild the tables:

```bash
python scripts/make_gif.py --ss SS5 --index 125 --methods pid_feedforward ppo residual_ppo --out landing.gif
python scripts/evaluate.py --arm baselines learned --methods pid_feedforward ppo --per-cell 5 --workers 4 \
    --results-dir /tmp/rld --compare
make tables    # tables and figures from the shipped summaries
```

Reproduce the evaluation. The arms `baselines` and `learned` are the main one; `all` adds every other condition.

```bash
bash third_party/deck-motion-forecast/scripts/fetch_mss.sh    # MSS vessel data, for the mss arm
python scripts/evaluate.py --arm all --workers 24             # overwrites results/
python scripts/contrasts.py                                   # comparisons.csv and arm_effects.csv
python scripts/deploy.py                                      # results/latency/; without a GPU: --no-gpu --out <dir>
make tables
```

Train from scratch. The forecasters are needed only by the forecast methods. Training and fitting refuse to overwrite
existing files, so move the downloaded ones away first. `results/training_time.csv` lists the hours per seed.

```bash
mv artifacts artifacts_v1.0        # if you downloaded the release
python third_party/deck-motion-forecast/scripts/generate_corpus.py \
    --config third_party/deck-motion-forecast/configs/sim/corpus.yaml --out artifacts/dmf/corpus --workers 24
python scripts/fit_forecasters.py
for seed in 0 1 2 3 4; do python scripts/train.py --config configs/rl/ppo.yaml --seed $seed; done
# likewise sac, residual_ppo, ppo_forecast, residual_ppo_forecast and ppo_sinusoid
```

`scripts/make_episodes.py --out <dir>` redraws the episode lists. `results/learned/episodes.csv.gz` (`ppo` only) and
`results/baselines/episodes.csv.gz` (five classical controllers) are the reference rows of `--compare`. No script
rebuilds the measurements in `results/deck_motion.csv` and `results/latency/rounding_sensitivity.csv`.

## Limitations

- The ship motion is scaled, the Crazyflie is not. The results are about deck motion relative to this vehicle.
- The policies observe the relative deck state, not images, and the forecast methods also a noise-free ship-motion
  history. The noise is white, with a fixed latency.
- The deck moves in heave, roll and pitch only. deck-motion-forecast puts roll and pitch in phase with heave, while
  strip theory puts them about 90 deg apart. Every learned method except `ppo_sinusoid` trained on this motion.
- The PPO methods are at the ceiling at SS3-SS5. The evaluation lists share realizations, so they are not independent.
- The forecaster was fitted on the policies' training realizations, so its training forecasts are in-sample.
- Closing speed is recorded after the first contact step and understates the impact speed for every method.
- SS6 outcomes near the 15 deg tilt limit are sensitive to rounding. For the four exported policies, 53 of 800 SS6
  episodes change outcome under at least one of 20 one-unit perturbations, and single perturbations move the success of
  a seed by -2.5 to +1.5 points (`results/latency/rounding_sensitivity.csv`). This was not measured for `residual_ppo`.
- Bounce depends on a 50 ms allowance for contact loss and is sensitive to the physics rate. It makes up 11 of the
  base's 19 failures at SS6.
- In beam seas at SS6, 19 to 25 of 1,000 episodes counted as successes for `ppo`, `ppo_forecast` and `ppo_sinusoid` had
  more than 5 mm of contact penetration.
- SAC trained for 2 M steps against 10 M for PPO, so the PPO-SAC gap mixes algorithm and budget.

## Acknowledgements

The simulation builds on [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones) (Panerati et al.,
IROS 2021) and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (Raffin et al., JMLR 2021). The
interquartile mean follows Agarwal et al. (NeurIPS 2021). MSS is by Fossen and Perez. The closest prior work we found is
the vision-based landing of Angelis et al. ([arXiv:2605.23717](https://arxiv.org/abs/2605.23717)).
[imitation-landing-approach](https://github.com/kbasak01/imitation-landing-approach) learns camera policies from `ppo`
seed 0.

## License

Code and released policies: [MIT](LICENSE). Third-party components: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Author

Kumardip Basak
