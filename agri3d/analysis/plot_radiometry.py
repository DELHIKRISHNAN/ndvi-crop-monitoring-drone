"""Raw and corrected NDVI maps of one simulated plot on two flights.

python -m agri3d.analysis.plot_radiometry --seed 42
Writes results/figures/radiometry_synthetic.png. Computer-generated, so it can be shared.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from agri3d.config import CONFIG, FIGURES_DIR, RadiometryConfig
from agri3d.evaluate_radiometry import simulate
from agri3d.seeding import save_run_config, set_seed

OUT = FIGURES_DIR / "radiometry_synthetic.png"


def draw(seed: int, out: Path = OUT, cfg: RadiometryConfig = CONFIG.radiometry) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, maps = simulate(seed, cfg)
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.2), facecolor="white")
    for row, (label, k) in enumerate((("Raw brightness", "raw"), ("Corrected", "both"))):
        first, second = maps["first"][k], maps["second"][k]
        for col, m in enumerate((first, second)):
            nd = ax[row, col].imshow(m, cmap="RdYlGn", vmin=-0.1, vmax=0.9)
        diff = ax[row, 2].imshow(abs(first - second), cmap="Blues", vmin=0, vmax=0.3)
        ax[row, 0].set_ylabel(label, fontsize=12)
    for a, t in zip(ax[0], ("Flight 1", "Flight 2", "Difference"), strict=True):
        a.set_title(t, fontsize=11)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout(rect=(0, 0.05, 0.92, 1))
    for im, y, t in ((nd, 0.56, "NDVI"), (diff, 0.12, "NDVI difference")):
        fig.colorbar(im, cax=fig.add_axes((0.93, y, 0.012, 0.34))).set_label(t, fontsize=9)
    note = "Simulated plot that does not change between flights, not a photo."
    fig.text(0.01, 0.01, note, fontsize=9, color="#666666")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    a = ap.parse_args()
    set_seed(a.seed)
    save_run_config("analysis/plot_radiometry.py", CONFIG.to_dict(), {"seed_used": a.seed})
    print(draw(a.seed * 1000))


if __name__ == "__main__":
    main()
