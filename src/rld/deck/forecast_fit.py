"""Fit the deck-motion forecasters of ``gated_forecast`` and of the forecast observation block.

The models, losses and training loop are deck-motion-forecast's (``dmf``). The training pool is
the one the policies train on, so no evaluation realization is seen.
"""

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
from dmf.config import (
    DataConfig,
    ModelConfig,
    SimConfig,
    TrainConfig,
    load_data,
    load_experiment,
    load_model,
    load_sim,
)
from dmf.data.dataset import DeckMotionDataset, make_dataloader
from dmf.data.splits import RealizationKey, Regime, Split
from dmf.data.windows import WindowSpec, window_spec_from_config, window_start_indices
from dmf.deploy.export_onnx import export_model
from dmf.eval.conformal import CONFORMAL_MAX_WINDOWS, MIN_HALF_WIDTH, order_statistic_index
from dmf.models.base import BaseForecaster
from dmf.sim.generate import realization_path
from dmf.train.closed_form import accumulate_training_moments, fit_residual_interval
from dmf.train.loop import fit, set_seed
from dmf.train.losses import resolve_loss
from dmf.train.registry import build_model

from rld.config import REPO_ROOT
from rld.deck.bridge import FORECAST_CHANNELS, load_vessel_cached
from rld.deck.config import PAD_CONFIG, load_pads
from rld.deck.forecast import CONFORMAL_FILE, HI, LO, POINT, OnlineForecaster, pad_vertical_band
from rld.deck.splits import dev_pool, key_for_spec, spec_for_key

__all__ = [
    "DEFAULT_ARTIFACT_ROOT",
    "DEFAULT_CORPUS_ROOT",
    "DMF_ROOT",
    "FORECASTERS",
    "calibrate_pad_vz",
    "fit_forecasters",
    "pool_keys",
    "select_seed",
]

DMF_ROOT: Path = REPO_ROOT / "third_party" / "deck-motion-forecast"
DMF_CONFIGS: Path = DMF_ROOT / "configs"

#: The corpus written by deck-motion-forecast's ``scripts/generate_corpus.py`` (about 1.1 GB).
DEFAULT_CORPUS_ROOT: Path = REPO_ROOT / "artifacts" / "dmf" / "corpus"
DEFAULT_ARTIFACT_ROOT: Path = REPO_ROOT / "artifacts" / "dmf"

#: Forecasters this project uses: DLinear-OLS with residual quantiles, and a quantile TCN.
FORECASTERS: tuple[str, ...] = ("residual_interval", "tcn_quantile")

#: Nominal miscoverage of the pad-velocity band (90 % band).
CONFORMAL_ALPHA: float = 0.1

#: The only hull in the tune pool; it sets the pads' lever arms for the calibration.
CALIBRATION_VESSEL: str = "frigate"


@dataclass(frozen=True)
class _Data:
    """The datasets and configs shared by the fits."""

    corpus_root: Path
    cfg: DataConfig
    window: WindowSpec
    train: DeckMotionDataset
    tune: DeckMotionDataset
    tune_keys: list[RealizationKey]


def pool_keys(sim_cfg: SimConfig) -> tuple[list[RealizationKey], list[RealizationKey]]:
    """Return the (train, tune) realization keys the forecasters are fitted on."""
    train, tune = dev_pool(sim_cfg)
    return sorted(key_for_spec(s) for s in train), sorted(key_for_spec(s) for s in tune)


def _load_data(corpus_root: Path) -> _Data:
    data_cfg = load_data(DMF_CONFIGS / "data" / "default.yaml")
    window = window_spec_from_config(data_cfg)
    train_keys, tune_keys = pool_keys(load_sim(DMF_CONFIGS / "sim" / "corpus.yaml"))
    split = Split(
        regime=cast(Regime, "dev_pool"),
        train_keys=frozenset(train_keys),
        val_keys=frozenset(tune_keys),
        test_keys=frozenset(),
    )
    train = DeckMotionDataset(corpus_root, split, "train", data_cfg, window)
    tune = DeckMotionDataset(corpus_root, split, "val", data_cfg, window, stats=train.norm_stats)
    return _Data(corpus_root, data_cfg, window, train, tune, tune_keys)


def select_seed(records: Mapping[int, float]) -> int:
    """Return the seed with the lowest tune loss; ties go to the lower seed."""
    return min(records, key=lambda seed: (records[seed], seed))


def _fit_closed_form(cfg: ModelConfig, data: _Data, train_cfg: TrainConfig) -> BaseForecaster:
    """Fit DLinear by ordinary least squares and its residual quantiles on the tune pool."""
    kernel = int(cfg.params["kernel_size"])
    moments = accumulate_training_moments(
        data.train, max_order=1, num_workers=train_cfg.num_workers, decompose_kernel=kernel
    )
    model, _ = fit_residual_interval(
        moments,
        data.tune,
        kernel_size=kernel,
        ridge=float(cfg.params.get("ridge", 0.0)),
        lookback=data.window.lookback,
        n_input_channels=len(data.train.input_columns),
        n_target_channels=len(data.train.target_columns),
        n_quantiles=len(cfg.quantiles),
        num_workers=train_cfg.num_workers,
    )
    return model


def _fit_sgd(
    cfg: ModelConfig,
    data: _Data,
    train_cfg: TrainConfig,
    seeds: Sequence[int],
    device: str,
    out_dir: Path,
) -> BaseForecaster:
    """Train one model per seed with early stopping and return the best on the tune pool."""

    def new_model() -> BaseForecaster:
        n_in, n_out = len(data.train.input_columns), len(data.train.target_columns)
        return build_model(cfg, data.window, n_in, n_out, revin=data.cfg.revin)

    out_dir.mkdir(parents=True, exist_ok=True)
    losses: dict[int, float] = {}
    checkpoints: dict[int, Path] = {}
    for seed in seeds:
        train_loader = make_dataloader(
            data.train,
            batch_size=train_cfg.batch_size,
            shuffle=True,
            num_workers=train_cfg.num_workers,
            seed=seed,
        )
        tune_loader = make_dataloader(
            data.tune,
            batch_size=max(train_cfg.batch_size, 1024),
            shuffle=False,
            num_workers=train_cfg.num_workers,
            seed=0,
        )
        set_seed(seed)
        result = fit(
            new_model().to(device),
            train_loader,
            tune_loader,
            train_cfg,
            seed,
            out_dir,
            loss_fn=resolve_loss(cfg.head, cfg.quantiles),
            label=cfg.label,
        )
        losses[seed] = float(result.best_val_loss)
        checkpoints[seed] = result.checkpoint_path
        print(f"{cfg.name} seed {seed}: tune loss {losses[seed]:.6f} ({result.wall_time_s:.0f} s)")
    model = new_model()
    best = checkpoints[select_seed(losses)]
    model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
    return model


def _export(name: str, cfg: ModelConfig, model: BaseForecaster, data: _Data, out_dir: Path) -> None:
    """Write the ONNX graph, the normalisation statistics and ``meta.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to("cpu").eval()
    export_model(model, data.tune[0][0][None], out_dir / "model.onnx")
    stats = data.train.norm_stats
    np.savez(
        out_dir / "norm_stats.npz",
        channels=np.asarray(stats.channels),
        scale=np.asarray(stats.scale, dtype=np.float64),
    )
    meta = {
        "model": name,
        "head": cfg.head,
        "quantiles": list(cfg.quantiles),
        "lookback": data.window.lookback,
        "max_horizon": data.window.max_horizon,
        "fs_hz": data.cfg.fs_hz,
        "input_channels": list(data.cfg.input_channels),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def fit_forecasters(
    *,
    models: Sequence[str] = FORECASTERS,
    seeds: Sequence[int] = (0, 1, 2),
    corpus_root: Path = DEFAULT_CORPUS_ROOT,
    out_root: Path = DEFAULT_ARTIFACT_ROOT,
    device: str = "cuda",
    num_workers: int | None = None,
) -> None:
    """Fit, export and calibrate the forecasters into ``<out_root>/<model>/``."""
    if existing := [str(out_root / m) for m in models if (out_root / m / "model.onnx").exists()]:
        raise FileExistsError(f"{existing} exist; choose another output directory")
    data = _load_data(corpus_root)
    train_cfg = load_experiment(DMF_CONFIGS / "experiment" / "probabilistic.yaml").train
    if num_workers is not None:
        train_cfg = replace(train_cfg, num_workers=num_workers)
    for name in models:
        start = time.perf_counter()
        cfg = load_model(DMF_CONFIGS / "model" / f"{name}.yaml")
        out_dir = out_root / name
        if name == "residual_interval":
            model = _fit_closed_form(cfg, data, train_cfg)
        else:
            model = _fit_sgd(cfg, data, train_cfg, seeds, device, out_dir / "seeds")
        _export(name, cfg, model, data, out_dir)
        calibrate_pad_vz(out_dir, corpus_root, data.window, data.tune_keys)
        print(f"{name}: fitted in {time.perf_counter() - start:.0f} s -> {out_dir}", flush=True)


def _corpus_frame(root: Path, key: RealizationKey, columns: Sequence[str]) -> pd.DataFrame:
    return pd.read_parquet(root / realization_path(spec_for_key(key)), columns=list(columns))


def _conformal_gamma(scores: np.ndarray, alpha: float) -> np.ndarray:
    """Return the split-conformal factor per column: the ``k``-th order statistic."""
    k = order_statistic_index(int(scores.shape[0]), alpha)
    picked: np.ndarray = np.partition(scores, k - 1, axis=0)[k - 1]
    return picked


def calibrate_pad_vz(
    model_dir: Path,
    corpus_root: Path,
    window: WindowSpec,
    tune_keys: Sequence[RealizationKey],
    *,
    alpha: float = CONFORMAL_ALPHA,
    threads: int = 8,
) -> dict[str, np.ndarray]:
    """Fit split-conformal factors of the pad's vertical-velocity band, per pad and per lead.

    The band is ``point +- gamma * half-width``, with gamma calibrated on the tune pool.
    """
    (model_dir / CONFORMAL_FILE).unlink(missing_ok=True)
    forecaster = OnlineForecaster(model_dir, intra_op_threads=threads)
    length_full_m = float(load_vessel_cached(CALIBRATION_VESSEL).length_m)
    pads = {spec.name: spec.r_pad_frac[0] for spec in load_pads(PAD_CONFIG).pads}
    keys = sorted(tune_keys)
    frames = {key: _corpus_frame(corpus_root, key, FORECAST_CHANNELS) for key in keys}
    starts = window_start_indices(len(next(iter(frames.values()))), window)
    # Thin the windows to the number deck-motion-forecast calibrates on.
    stride = max(1, -(-len(keys) * starts.size // CONFORMAL_MAX_WINDOWS))
    leads = np.arange(1, window.max_horizon + 1)
    scores: dict[str, list[np.ndarray]] = {pad: [] for pad in pads}
    for r, key in enumerate(keys):
        index = np.arange(r * starts.size, (r + 1) * starts.size)
        chosen = starts[(index[index % stride == 0]) - r * starts.size]
        if chosen.size == 0:
            continue
        data = frames[key][list(FORECAST_CHANNELS)].to_numpy(np.float64)
        band = forecaster.predict_windows(np.stack([data[s : s + window.lookback] for s in chosen]))
        truth = np.stack([data[s + window.lookback - 1 + leads] for s in chosen])
        for pad, frac in pads.items():
            x = frac * length_full_m
            _, vz = pad_vertical_band(band, x)
            # Pad vertical velocity: heave rate + x cos(pitch) * pitch rate.
            y = truth[..., 5] + x * np.cos(np.radians(truth[..., 1])) * np.radians(truth[..., 4])
            lo = np.maximum(vz[..., POINT] - vz[..., LO], MIN_HALF_WIDTH)
            hi = np.maximum(vz[..., HI] - vz[..., POINT], MIN_HALF_WIDTH)
            scores[pad].append(np.maximum((vz[..., POINT] - y) / lo, (y - vz[..., POINT]) / hi))
    arrays: dict[str, np.ndarray] = {"pads": np.asarray(list(pads))}
    for pad, frac in pads.items():
        arrays[f"gamma_{pad}"] = _conformal_gamma(np.concatenate(scores[pad]), alpha)
        arrays[f"x_frac_{pad}"] = np.asarray(frac)
    np.savez(model_dir / CONFORMAL_FILE, **arrays)  # type: ignore[arg-type]
    return arrays
