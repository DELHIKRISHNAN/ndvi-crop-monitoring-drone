"""Baseline (a): per-pixel gradient boosting from RGB + local texture features.

Train:  python -m agri3d.rgb2nir.baseline --seed 42
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import sobel, uniform_filter
from sklearn.ensemble import HistGradientBoostingRegressor

from agri3d.config import CONFIG, MODELS_DIR, BaselineConfig
from agri3d.rgb2nir.datasets import load_tile
from agri3d.seeding import save_run_config, set_seed

MODEL_PATH = MODELS_DIR / "baseline_hgb.joblib"
FEATURE_NAMES = ["r", "g", "b", "h", "s", "v", "gray_mean", "gray_std", "sobel_mag"]


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = mx - mn
    safe = np.where(d == 0, 1.0, d)
    h = (
        np.where(
            mx == r, ((g - b) / safe) % 6, np.where(mx == g, (b - r) / safe + 2, (r - g) / safe + 4)
        )
        / 6.0
    )
    h = np.where(d == 0, 0.0, h)
    s = np.where(mx == 0, 0.0, d / np.where(mx == 0, 1.0, mx))
    return np.stack([h, s, mx], -1).astype(np.float32)


def pixel_features(rgb: np.ndarray, window: int = CONFIG.baseline.texture_window) -> np.ndarray:
    """(H, W, 3) in [0,1] -> (H*W, 9) float32 features."""
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    mean = uniform_filter(gray, window, mode="reflect")
    std = np.sqrt(np.maximum(uniform_filter(gray * gray, window, mode="reflect") - mean**2, 0))
    mag = np.hypot(sobel(gray, 0, mode="reflect"), sobel(gray, 1, mode="reflect"))
    feats = np.concatenate(
        [rgb, rgb_to_hsv(rgb), mean[..., None], std[..., None], mag[..., None]], -1
    )
    return feats.reshape(-1, len(FEATURE_NAMES)).astype(np.float32)


def sample_training_pixels(
    tile_names: list[str], n_total: int, seed: int, loader=load_tile
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    per_tile = int(np.ceil(n_total / max(len(tile_names), 1)))
    xs, ys = [], []
    for name in tile_names:
        t = loader(name)
        idx = np.flatnonzero(t.valid.ravel())
        if idx.size == 0:
            continue
        pick = rng.choice(idx, size=min(per_tile, idx.size), replace=False)
        xs.append(pixel_features(t.rgb)[pick])
        ys.append(t.nir.ravel()[pick])
    x, y = np.concatenate(xs), np.concatenate(ys)
    if len(y) > n_total:
        keep = rng.choice(len(y), n_total, replace=False)
        x, y = x[keep], y[keep]
    return x, y


def build_model(cfg: BaselineConfig, seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=cfg.max_iter,
        learning_rate=cfg.learning_rate,
        max_leaf_nodes=cfg.max_leaf_nodes,
        random_state=seed,
        early_stopping=False,
    )


def predict_tile(model, rgb: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape
    return np.clip(model.predict(pixel_features(rgb)), 0, 1).reshape(h, w).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--n-pixels", type=int, default=CONFIG.baseline.n_train_pixels)
    ap.add_argument("--out", type=Path, default=MODEL_PATH)
    a = ap.parse_args()
    set_seed(a.seed)
    run_dir = save_run_config(
        "rgb2nir/baseline.py", CONFIG.to_dict(), {"seed_used": a.seed, "n_pixels": a.n_pixels}
    )
    split = json.loads(CONFIG.data.split_file.read_text())
    t0 = time.perf_counter()
    x, y = sample_training_pixels(split["tiles"]["train"], a.n_pixels, a.seed)
    t1 = time.perf_counter()
    model = build_model(CONFIG.baseline, a.seed).fit(x, y)
    t2 = time.perf_counter()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, a.out)
    info = {
        "n_pixels": int(len(y)),
        "sampling_s": t1 - t0,
        "fit_s": t2 - t1,
        "train_mae_on_sample": float(np.mean(np.abs(model.predict(x) - y))),
    }
    (run_dir / "train_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
