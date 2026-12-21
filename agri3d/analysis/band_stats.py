"""Is Agriculture-Vision's NIR band stretched per field? And how much of the baseline's
error is just the per-tile intensity level?

python -m agri3d.analysis.band_stats --seed 42
Writes results/agvision_band_stats.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from agri3d.config import CONFIG, RESULTS_DIR
from agri3d.rgb2nir.datasets import load_tile
from agri3d.rgb2nir.metrics import match_moments, tile_metrics
from agri3d.seeding import save_run_config, set_seed

OUT = RESULTS_DIR / "agvision_band_stats.json"


def intraclass_correlation(values: np.ndarray, groups: np.ndarray) -> float:
    """Share of variance of per-tile values that lies BETWEEN fields (one-way ANOVA ICC(1))."""
    labels, inv = np.unique(groups, return_inverse=True)
    k = len(values) / len(labels)
    gm = np.array([values[inv == i].mean() for i in range(len(labels))])
    msb = k * np.sum((gm - values.mean()) ** 2) / (len(labels) - 1)
    msw = np.sum((values - gm[inv]) ** 2) / (len(values) - len(labels))
    return float((msb - msw) / (msb + (k - 1) * msw))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    a = ap.parse_args()
    set_seed(a.seed)
    run_dir = save_run_config("analysis/band_stats.py", CONFIG.to_dict(), {"seed_used": a.seed})
    split = json.loads(CONFIG.data.split_file.read_text())
    tiles = [t for k in ("train", "val", "test") for t in split["tiles"][k]]

    # 1. per-tile band statistics over valid pixels (all 8,345 tiles)
    rows = []
    field_px: dict[str, list[np.ndarray]] = {}
    rng = np.random.default_rng(a.seed)
    for name in tiles:
        t = load_tile(name)
        if not t.valid.any():
            continue
        nir, red = t.nir[t.valid], t.rgb[..., 0][t.valid]
        rows.append(
            {
                "field": name.split("_")[0],
                "nir_mean": float(nir.mean()),
                "nir_p5": float(np.percentile(nir, 5)),
                "nir_p95": float(np.percentile(nir, 95)),
                "red_mean": float(red.mean()),
                "nir_sat_low": float(np.mean(nir <= 1 / 255)),
                "nir_sat_high": float(np.mean(nir >= 254 / 255)),
            }
        )
        field_px.setdefault(rows[-1]["field"], []).append(
            rng.choice(nir, min(2000, nir.size), replace=False)
        )
    nir_mean = np.array([r["nir_mean"] for r in rows])
    fields = np.array([r["field"] for r in rows])
    fp = {
        f: (np.percentile(np.concatenate(v), 5), np.percentile(np.concatenate(v), 95))
        for f, v in field_px.items()
    }
    p5 = np.array([v[0] for v in fp.values()])
    p95 = np.array([v[1] for v in fp.values()])
    stats = {
        "n_tiles": len(rows),
        "n_fields": len(fp),
        "tile_nir_mean": {
            "mean": float(nir_mean.mean()),
            "std": float(nir_mean.std()),
            "p5": float(np.percentile(nir_mean, 5)),
            "p95": float(np.percentile(nir_mean, 95)),
        },
        "icc_tile_nir_mean_between_fields": intraclass_correlation(nir_mean, fields),
        "icc_tile_red_mean_between_fields": intraclass_correlation(
            np.array([r["red_mean"] for r in rows]), fields
        ),
        "corr_tile_nir_mean_vs_red_mean": float(
            np.corrcoef(nir_mean, [r["red_mean"] for r in rows])[0, 1]
        ),
        "field_nir_p5": {
            "median": float(np.median(p5)),
            "iqr": [float(np.percentile(p5, 25)), float(np.percentile(p5, 75))],
        },
        "field_nir_p95": {
            "median": float(np.median(p95)),
            "iqr": [float(np.percentile(p95, 25)), float(np.percentile(p95, 75))],
        },
        "share_valid_pixels_nir_at_0": float(np.mean([r["nir_sat_low"] for r in rows])),
        "share_valid_pixels_nir_at_255": float(np.mean([r["nir_sat_high"] for r in rows])),
    }

    # 2. baseline on test tiles: raw vs ORACLE moment-matched NIR
    import joblib

    from agri3d.evaluate_rgb2nir import aggregate
    from agri3d.rgb2nir.baseline import MODEL_PATH, predict_tile

    model = joblib.load(MODEL_PATH)
    raw, matched, const = [], [], []
    for name in split["tiles"]["test"]:
        t = load_tile(name)
        if not t.valid.any():
            continue
        p = predict_tile(model, t.rgb)
        red = t.rgb[..., 0]
        raw.append(tile_metrics(p, t.nir, red, t.valid))
        matched.append(tile_metrics(match_moments(p, t.nir, t.valid), t.nir, red, t.valid))
        # reference: predict a constant = the tile's true mean NIR (also an oracle)
        const.append(tile_metrics(np.full_like(t.nir, t.nir[t.valid].mean()), t.nir, red, t.valid))
    pick = ("nir_mae", "nir_ssim", "ndvi_mae", "stress_flip_share")
    summ = {
        k: {m: aggregate(v)[m]["tile_mean"] for m in pick}
        for k, v in (
            ("baseline_raw", raw),
            ("baseline_oracle_moment_matched", matched),
            ("oracle_constant_true_mean", const),
        )
    }
    out = {
        "measured": True,
        "seed": a.seed,
        "band_stats": stats,
        "baseline_test_tile_mean": summ,
        "note": (
            "oracle rows use the real NIR of each test tile; they bound how much error "
            "comes from the intensity level and are NOT deployable results"
        ),
        "paper_preprocessing": (
            "Chiu et al. 2020, Sec. 3.2: per field image and per channel, "
            "pixels clipped to [p5-0.4(p95-p5), p95+0.4(p95-p5)]; 2017 images "
            "were 'already stored' as 0-255. 2017 RGB and NIR came from two "
            "separate Canon SLRs at 15 cm/px."
        ),
    }
    OUT.write_text(json.dumps(out, indent=1))
    (run_dir / "band_stats.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
