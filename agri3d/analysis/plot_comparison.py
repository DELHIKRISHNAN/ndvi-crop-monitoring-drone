"""Bar chart of the main test errors, drawn from results/rgb2nir_metrics.json.

python -m agri3d.analysis.plot_comparison --seed 42
Writes img/agri3d_model_comparison.png (scores only, no dataset imagery).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from agri3d.config import AGRI3D_DIR, CONFIG
from agri3d.evaluate_rgb2nir import load_results
from agri3d.report import NAMES
from agri3d.seeding import save_run_config, set_seed

OUT = AGRI3D_DIR.parent / "img" / "agri3d_model_comparison.png"
MODELS = ("ref_const_train_mean", "baseline", "pix2pix", "diffusion")
PANELS = (
    ("ndvi_mae", "NDVI error (mean absolute error)", "{:.3f}"),
    ("stress_flip_share", "Pixels whose stress class changes", "{:.1%}"),
)
BAR, REFERENCE = "#257de0", "#b3b3b3"
INK, INK_2 = "#191919", "#666666"


def draw(results: dict, out: Path = OUT) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, facecolor="white")
    for ax, (key, title, fmt) in zip(axes, PANELS, strict=True):
        values = [results[m]["metrics"][key]["tile_mean"] for m in MODELS]
        colours = [REFERENCE if m.startswith("ref_") else BAR for m in MODELS]
        bars = ax.barh([NAMES[m] for m in MODELS], values, color=colours, height=0.5)
        ax.bar_label(bars, [fmt.format(v) for v in values], padding=5, color=INK, fontsize=10)
        ax.set_xlim(0, max(values) * 1.18)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xticks([])
        ax.tick_params(length=0, labelcolor=INK, labelsize=10)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#d0d0d0")
    axes[0].invert_yaxis()
    r = results["baseline"]
    note = f"Lower is better. {r['n_tiles']:,} test tiles from {r['n_fields']} unseen fields,"
    note += " Agriculture-Vision 2019. Grey = reference, not a model."
    fig.text(0.01, 0.01, note, fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    a = ap.parse_args()
    set_seed(a.seed)
    save_run_config("analysis/plot_comparison.py", CONFIG.to_dict(), {"seed_used": a.seed})
    print(draw(load_results()))


if __name__ == "__main__":
    main()
