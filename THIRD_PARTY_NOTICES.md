# Third-party notices

| Component | Use | License |
| --- | --- | --- |
| [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones) | Submodule. Quadrotor simulation, velocity tracker and Crazyflie 2.x model | MIT, Copyright (c) 2020 Jacopo Panerati |
| [deck-motion-forecast](https://github.com/kbasak01/deck-motion-forecast) | Submodule. Deck motion, vessel configs and forecasters | MIT, Copyright (c) 2026 K. Basak |
| [Marine Systems Simulator](https://github.com/cybergalactic/MSS) | Downloaded for the optional MSS evaluation | MIT, Copyright (c) 2004 Thor I. Fossen |

`DeckLandingAviary._housekeeping` in `src/rld/envs/landing_env.py` is adapted from `BaseAviary._housekeeping` of
gym-pybullet-drones. `assets/landing.gif` shows its Crazyflie model.

The Python dependencies in `pyproject.toml` keep their own licenses. `tensorrt-cu13`, a dependency of deck-motion-forecast, is under the NVIDIA
proprietary license.
