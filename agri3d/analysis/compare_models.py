"""Are the differences between models larger than field-to-field variation?

python -m agri3d.analysis.compare_models --seed 42
Resamples whole test FIELDS (tiles of a field are not independent) and reports percentile
confidence intervals for each paired difference in the tile mean (a minus b).
Reads the per_tile.json behind every row of results/rgb2nir_metrics.json and writes
results/rgb2nir_comparison.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from agri3d.config import AGRI3D_DIR, CONFIG, RESULTS_DIR
from agri3d.data.split import field_id
from agri3d.evaluate_rgb2nir import load_results
from agri3d.seeding import save_run_config, set_seed

OUT = RESULTS_DIR / "rgb2nir_comparison.json"
METRICS = ("ndvi_mae", "stress_flip_share", "nir_mae", "nir_ssim", "oracle_rescaled_ndvi_mae")
HIGHER_IS_BETTER = ("nir_ssim",)
FLAT = "ref_const_train_mean"
PAIRS = (
    ("baseline", FLAT),
    ("pix2pix", FLAT),
    ("diffusion", FLAT),
    ("pix2pix", "baseline"),
    ("diffusion", "baseline"),
    ("diffusion", "pix2pix"),
)


def field_bootstrap(
    diff: np.ndarray, fields: np.ndarray, n_boot: int, seed: int, level: float = 0.95
) -> dict[str, float]:
    """Percentile interval of mean(diff) when whole fields are drawn with replacement."""
    _, inv = np.unique(fields, return_inverse=True)
    total, count = np.bincount(inv, weights=diff), np.bincount(inv)
    n = len(count)
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot)
    means = (draws @ total) / (draws @ count)
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(means, [tail, 100 - tail])
    return {"mean_difference": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def verdict(row: dict[str, float], higher_is_better: bool) -> str:
    """'better' / 'worse' for a versus b, or 'unclear' when the interval contains zero."""
    if row["ci_low"] <= 0 <= row["ci_high"]:
        return "unclear"
    return "better" if (row["mean_difference"] > 0) == higher_is_better else "worse"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args()
    set_seed(a.seed)
    save_run_config(
        "analysis/compare_models.py", CONFIG.to_dict(), {"seed_used": a.seed, "n_boot": a.n_boot}
    )
    rows = {}
    for m, r in load_results().items():
        if not r["complete_test_set"]:
            raise SystemExit(f"{m} was not evaluated on the complete test set")
        rows[m] = json.loads((AGRI3D_DIR / r["run_dir"] / "per_tile.json").read_text())
    names = [r["tile"] for r in rows[FLAT]]
    if any([r["tile"] for r in v] != names for v in rows.values()):
        raise SystemExit("models were evaluated on different tiles")
    fields = np.array([field_id(n) for n in names])
    pairs = []
    for x, y in PAIRS:
        for k in METRICS:
            d = np.array([p[k] - q[k] for p, q in zip(rows[x], rows[y], strict=True)])
            res = field_bootstrap(d, fields, a.n_boot, a.seed)
            v = verdict(res, k in HIGHER_IS_BETTER)
            pairs.append({"a": x, "b": y, "metric": k, **res, "a_is": v})
    out = {
        "measured": True,
        "dataset": CONFIG.data.dataset,
        "method": "paired percentile bootstrap over whole fields; not adjusted for multiple tests",
        "level": 0.95,
        "n_boot": a.n_boot,
        "seed": a.seed,
        "n_tiles": len(names),
        "n_fields": len(set(fields)),
        "comparisons": pairs,
    }
    OUT.write_text(json.dumps(out, indent=1))
    for p in pairs:
        print(
            f"{p['a']:>9} vs {p['b']:<20} {p['metric']:<25} {p['mean_difference']:+.4f} "
            f"[{p['ci_low']:+.4f}, {p['ci_high']:+.4f}] {p['a_is']}"
        )


if __name__ == "__main__":
    main()
