"""Evaluate RGB->NIR models on the held-out test FIELDS.

python -m agri3d.evaluate_rgb2nir --model baseline --seed 42
Models: baseline | pix2pix | diffusion | ref_const_train_mean | ref_oracle_const_tile_mean
Results are merged into results/rgb2nir_metrics.json under the model's key.

Every model also gets "oracle_rescaled" metrics: its prediction affinely rescaled to the real
NIR's per-tile mean/std. That uses the ground truth, so it is an upper bound that shows how
much error is due to the per-field intensity stretch (see results/agvision_band_stats.json).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agri3d.config import AGRI3D_DIR, CONFIG, FIGURES_DIR, MODELS_DIR, RESULTS_DIR
from agri3d.rgb2nir.datasets import Tile, load_tile
from agri3d.rgb2nir.metrics import match_moments, ndvi, tile_metrics, uncertainty_error_spearman
from agri3d.seeding import save_run_config, set_seed

METRICS_PATH = RESULTS_DIR / "rgb2nir_metrics.json"
TRAIN_STATS_PATH = RESULTS_DIR / "agvision_train_nir_mean.json"


@dataclass
class Predictor:
    """predict(tile) -> {"pred": (H,W) in [0,1], optional "std": (H,W) sample spread}."""

    fn: Callable[[Tile], dict[str, np.ndarray]]
    uses_ground_truth: bool = False  # True only for oracle reference rows
    description: str = ""
    hardware: str = field(
        default_factory=lambda: f"{platform.processor() or platform.machine()} (CPU)"
    )

    def __call__(self, tile: Tile) -> dict[str, np.ndarray]:
        return self.fn(tile)


def aggregate(per_tile: list[dict]) -> dict:
    """Tile-mean, tile-median and pixel-weighted mean of every metric."""
    keys = [k for k in per_tile[0] if k != "n_valid"]
    w = np.array([d["n_valid"] for d in per_tile], dtype=np.float64)
    out: dict[str, Any] = {}
    for k in keys:
        v = np.array([d[k] for d in per_tile], dtype=np.float64)
        f = np.isfinite(v)
        if not f.any():  # e.g. PSNR is inf on every tile for a perfect prediction
            out[k] = {
                "tile_mean": None,
                "tile_median": None,
                "tile_std": None,
                "pixel_weighted_mean": None,
                "n_non_finite": int((~f).sum()),
            }
            continue
        out[k] = {
            "n_non_finite": int((~f).sum()),
            "tile_mean": float(v[f].mean()),
            "tile_median": float(np.median(v[f])),
            "tile_std": float(v[f].std()),
            "pixel_weighted_mean": float(np.average(v[f], weights=w[f])),
        }
    for k in ("ndvi_rmse", "nir_rmse"):
        if k in out:
            out[k]["pooled"] = float(np.sqrt(np.average([d[k] ** 2 for d in per_tile], weights=w)))
    return out


def time_predictor(predict: Predictor, tile: Tile, warmup: int, repeats: int) -> dict:
    for _ in range(warmup):
        predict(tile)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict(tile)
        ts.append(time.perf_counter() - t0)
    return {
        "median_s": float(np.median(ts)),
        "p90_s": float(np.percentile(ts, 90)),
        "repeats": repeats,
        "warmup": warmup,
        "tile_px": list(tile.rgb.shape[:2]),
        "hardware": predict.hardware,
    }


def evaluate(
    predict: Predictor,
    tiles: list[str],
    loader=load_tile,
    seed: int = 0,
    unc_pixels_per_tile: int = 5000,
    cache: Path | None = None,
) -> tuple[dict, list[dict]]:
    """cache: folder of finished tiles, so an interrupted run continues where it stopped."""
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    per_tile, pooled_s, pooled_e, pooled_en = [], [], [], []
    for i, name in enumerate(tiles):
        if cache and i % 50 == 0:
            print(f"tile {i}/{len(tiles)}", flush=True)
        saved = cache / f"{name}.npz" if cache else None
        if saved and saved.exists():
            with np.load(saved) as z:
                per_tile.append(json.loads(str(z["row"])))
                if "s" in z:
                    pooled_s.append(z["s"])
                    pooled_e.append(z["e"])
                    pooled_en.append(z["en"])
            continue
        t = loader(name)
        if not t.valid.any():
            continue
        out = predict(t)
        p, red = out["pred"], t.rgb[..., 0]
        row = {"tile": name, **tile_metrics(p, t.nir, red, t.valid)}
        resc = tile_metrics(match_moments(p, t.nir, t.valid), t.nir, red, t.valid)
        row.update({f"oracle_rescaled_{k}": v for k, v in resc.items() if k != "n_valid"})
        if "std" in out:
            # seeded per tile, so results do not depend on where a run was resumed
            rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
            err = np.abs(p - t.nir)
            nerr = np.abs(ndvi(p, red) - ndvi(t.nir, red))
            rho, idx = uncertainty_error_spearman(
                out["std"], err, t.valid, unc_pixels_per_tile, rng
            )
            row["unc_spearman_vs_nir_abs_err"] = rho
            row["unc_spearman_vs_ndvi_abs_err"] = uncertainty_error_spearman(
                out["std"], nerr, t.valid, unc_pixels_per_tile, np.random.default_rng(0)
            )[0]
            row["unc_mean_std"] = float(out["std"][t.valid].mean())
            pooled_s.append(out["std"].ravel()[idx])
            pooled_e.append(err.ravel()[idx])
            pooled_en.append(nerr.ravel()[idx])
        per_tile.append(row)
        if saved:
            px = {"s": pooled_s[-1], "e": pooled_e[-1], "en": pooled_en[-1]} if "std" in out else {}
            tmp = saved.with_name("partial.tmp")
            with tmp.open("wb") as f:
                np.savez(f, row=np.array(json.dumps(row)), **px)
            tmp.replace(saved)
    summary = aggregate([{k: v for k, v in d.items() if k != "tile"} for d in per_tile])
    if pooled_s:
        from scipy.stats import spearmanr

        s = np.concatenate(pooled_s)
        summary["unc_pooled_spearman"] = {
            "vs_nir_abs_err": float(spearmanr(s, np.concatenate(pooled_e)).statistic),
            "vs_ndvi_abs_err": float(spearmanr(s, np.concatenate(pooled_en)).statistic),
            "n_pixels": int(s.size),
            "pixels_per_tile_max": unc_pixels_per_tile,
        }
    return summary, per_tile


def save_figure(
    predict: Predictor, tiles: list[str], model: str, seed: int, n: int = 4, loader=load_tile
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)  # same seed -> same tiles for every model
    pick = sorted(rng.choice(len(tiles), size=min(n, len(tiles)), replace=False))
    has_std = None
    rows = []
    for i in pick:
        t = loader(tiles[i])
        out = predict(t)
        has_std = "std" in out
        rows.append((t, out))
    ncol = 5 if has_std else 4
    fig, ax = plt.subplots(len(rows), ncol, figsize=(3 * ncol, 3 * len(rows)), squeeze=False)
    for r, (t, out) in enumerate(rows):
        p = out["pred"]
        err = np.abs(ndvi(p, t.rgb[..., 0]) - ndvi(t.nir, t.rgb[..., 0]))
        err[~t.valid] = np.nan
        panels = [
            (t.rgb, None, None, "RGB"),
            (t.nir, "gray", (0, 1), "real NIR"),
            (p, "gray", (0, 1), f"predicted NIR ({model})"),
            (err, "magma", (0, 0.5), "|NDVI error|"),
        ]
        if has_std:
            s = out["std"].copy()
            s[~t.valid] = np.nan
            panels.append((s, "viridis", (0, None), "sample std (uncertainty)"))
        for c, (img, cmap, lim, title) in enumerate(panels):
            kw = {} if lim is None else {"vmin": lim[0], "vmax": lim[1]}
            ax[r, c].imshow(img, cmap=cmap, **kw)
            ax[r, c].set_title(title if r == 0 else "", fontsize=9)
            ax[r, c].axis("off")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / f"rgb2nir_panel_{model}.png"
    fig.savefig(out_path, dpi=80, bbox_inches="tight")
    plt.close(fig)
    return out_path


def choose_test_tiles(tiles: list[str], limit: int | None, seed: int) -> list[str]:
    """All tiles, or a seeded random subset (tiles are sorted by field, so the first N
    would cover only a handful of fields)."""
    if limit is None or limit >= len(tiles):
        return list(tiles)
    if limit < 1:
        raise ValueError("limit must be at least 1")
    pick = np.random.default_rng(seed).choice(len(tiles), limit, replace=False)
    return [tiles[i] for i in sorted(pick)]


def training_info(checkpoint: Path, n_train: int) -> dict:
    """How long a checkpoint was really trained, versus the schedule in config.py."""
    import torch

    from agri3d.rgb2nir.train_torch import total_steps

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    planned = total_steps(ck["model"], n_train)
    return {
        "steps_trained": int(ck["step"]),
        "steps_planned": planned,
        "reduced_training": int(ck["step"]) < planned,
    }


def eval_cache_dir(model: str, checkpoint: Path, seed: int) -> Path:
    """Unique per weights, seed and settings, so stale tiles can never be reused."""
    h = hashlib.sha256()
    with checkpoint.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    settings = {k: CONFIG.to_dict()[k] for k in ("ndvi", "pix2pix", "diffusion")}
    h.update(json.dumps([model, seed, CONFIG.data.dataset, settings], sort_keys=True).encode())
    return MODELS_DIR / "eval_cache" / f"{model}-{h.hexdigest()[:16]}"


def load_results() -> dict:
    """Existing rows; refuses to add to a file that holds results from another dataset."""
    if not METRICS_PATH.exists():
        return {}
    results = json.loads(METRICS_PATH.read_text())
    other = [m for m, r in results.items() if r.get("dataset") != CONFIG.data.dataset]
    if other:
        raise SystemExit(f"{METRICS_PATH} has rows from another dataset: {other}. Move it first.")
    return results


def train_nir_mean(split: dict, loader=load_tile) -> float:
    """Pixel-weighted mean NIR over valid pixels of all TRAIN tiles (cached)."""
    if TRAIN_STATS_PATH.exists():
        d = json.loads(TRAIN_STATS_PATH.read_text())
        if (
            d.get("dataset") == CONFIG.data.dataset
            and d["n_tiles"] == len(split["tiles"]["train"])
            and d["seed"] == split["seed"]
        ):
            return float(d["mean"])
    s, n = 0.0, 0
    for name in split["tiles"]["train"]:
        t = loader(name)
        s += float(t.nir[t.valid].sum())
        n += int(t.valid.sum())
    mean = s / n
    TRAIN_STATS_PATH.write_text(
        json.dumps(
            {
                "dataset": CONFIG.data.dataset,
                "mean": mean,
                "n_pixels": n,
                "seed": split["seed"],
                "n_tiles": len(split["tiles"]["train"]),
            },
            indent=1,
        )
    )
    return mean


def load_predictor(
    model: str, split: dict, device: str = "cpu", checkpoint: Path | None = None
) -> Predictor:
    if model == "baseline":
        import joblib

        from agri3d.rgb2nir.baseline import MODEL_PATH, predict_tile

        m = joblib.load(checkpoint or MODEL_PATH)
        return Predictor(
            lambda t: {"pred": predict_tile(m, t.rgb)},
            description="HistGradientBoosting on RGB + texture features",
        )
    if model == "ref_const_train_mean":
        mu = train_nir_mean(split)
        return Predictor(
            lambda t: {"pred": np.full(t.nir.shape, mu, np.float32)},
            description=f"constant = training-set mean NIR ({mu:.4f}); deployable",
        )
    if model == "ref_oracle_const_tile_mean":
        return Predictor(
            lambda t: {"pred": np.full(t.nir.shape, t.nir[t.valid].mean(), np.float32)},
            uses_ground_truth=True,
            description="constant = the test tile's own mean NIR; ORACLE, not deployable",
        )
    if model in ("pix2pix", "diffusion"):
        import torch

        from agri3d.rgb2nir import torch_models

        hw = torch.cuda.get_device_name(0) if device.startswith("cuda") else None
        pred = torch_models.load_predict_fn(
            model, checkpoint or torch_models.default_checkpoint(model), device
        )
        p = Predictor(pred, description=model)
        if hw:
            p.hardware = f"{hw} (GPU)"
        return p
    raise ValueError(f"unknown model: {model}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None, help="seeded random subset of N test tiles")
    ap.add_argument("--timing-repeats", type=int, default=CONFIG.timing.repeats)
    ap.add_argument("--timing-warmup", type=int, default=CONFIG.timing.warmup)
    a = ap.parse_args()
    load_results()  # fail now, not after hours of evaluation
    set_seed(a.seed)
    run_dir = save_run_config(
        "evaluate_rgb2nir.py",
        CONFIG.to_dict(),
        {"seed_used": a.seed, "model": a.model, "limit": a.limit, "device": a.device},
    )
    split = json.loads(CONFIG.data.split_file.read_text())
    tiles = choose_test_tiles(split["tiles"]["test"], a.limit, a.seed)
    training, cache = None, None
    if a.model in ("pix2pix", "diffusion"):
        from agri3d.rgb2nir.torch_models import default_checkpoint

        ckpt = a.checkpoint or default_checkpoint(a.model)
        training = training_info(ckpt, len(split["tiles"]["train"]))
        cache = eval_cache_dir(a.model, ckpt, a.seed)
    if a.model == "baseline":
        from agri3d.rgb2nir.baseline import MODEL_PATH

        cache = eval_cache_dir(a.model, a.checkpoint or MODEL_PATH, a.seed)
    predict = load_predictor(a.model, split, a.device, a.checkpoint)
    summary, per_tile = evaluate(predict, tiles, seed=a.seed, cache=cache)
    timing = time_predictor(predict, load_tile(tiles[0]), a.timing_warmup, a.timing_repeats)
    fig = save_figure(predict, tiles, a.model, a.seed)
    (run_dir / "per_tile.json").write_text(json.dumps(per_tile))
    results = load_results()
    results[a.model] = {
        "measured": True,
        "dataset": CONFIG.data.dataset,
        "description": predict.description,
        "uses_ground_truth": predict.uses_ground_truth,
        "split": "test (held-out fields)",
        "n_tiles": len(per_tile),
        "n_fields": len({r["tile"].split("_")[0] for r in per_tile}),
        "complete_test_set": len(tiles) == len(split["tiles"]["test"]),
        "training": training,
        "seed": a.seed,
        "metrics": summary,
        "inference_time_per_tile": timing,
        "figure": fig.relative_to(AGRI3D_DIR).as_posix(),
        "run_dir": run_dir.relative_to(AGRI3D_DIR).as_posix(),
    }
    METRICS_PATH.write_text(json.dumps(results, indent=1))
    print(json.dumps({k: summary[k]["tile_mean"] for k in ("ndvi_mae", "stress_flip_share")}))


if __name__ == "__main__":
    main()
