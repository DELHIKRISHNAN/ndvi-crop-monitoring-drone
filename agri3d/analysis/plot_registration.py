"""Before/after figure of RGB-to-NIR alignment on one simulated crop scene.

python -m agri3d.analysis.plot_registration --seed 42
Writes results/figures/registration_synthetic.png. The scene is computer-generated, so it can be shared.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from agri3d.config import CONFIG, FIGURES_DIR
from agri3d.register import register, warp_to_rgb
from agri3d.rgb2nir.metrics import ndvi
from agri3d.seeding import save_run_config, set_seed
from agri3d.synthetic import crop_pair

OUT = FIGURES_DIR / "registration_synthetic.png"


def draw(seed: int, method: str = "best", out: Path = OUT, view: int = 260) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = crop_pair("figure", seed)
    h = register(p.rgb, p.nir, method)
    if h is None:
        raise RuntimeError("the figure scene could not be aligned")
    red, truth = p.rgb[..., 0], ndvi(p.nir_true, p.rgb[..., 0])
    y, x = ((n - view) // 2 for n in p.nir.shape)
    cut = np.s_[y : y + view, x : x + view]
    fig, ax = plt.subplots(2, 3, figsize=(10, 7), facecolor="white")
    for row, (label, m) in enumerate((("Not aligned", np.eye(3)), ("Aligned", h))):
        nir = warp_to_rgb(p.nir, m, p.nir.shape, fill=0)
        both = np.dstack([red / red.max(), nir / nir.max(), nir / nir.max()])
        value = ndvi(nir, red)
        ax[row, 0].imshow(both[cut])
        ax[row, 1].imshow(value[cut], cmap="RdYlGn", vmin=-0.1, vmax=0.9)
        im = ax[row, 2].imshow(np.abs(value - truth)[cut], cmap="Blues", vmin=0, vmax=0.5)
        ax[row, 0].set_ylabel(label, fontsize=12)
    for a, t in zip(ax[0], ("Red and NIR overlaid", "NDVI", "NDVI error"), strict=True):
        a.set_title(t, fontsize=11)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout(rect=(0, 0.04, 0.93, 1))
    bar = fig.colorbar(im, cax=fig.add_axes((0.94, 0.3, 0.012, 0.4)))
    bar.set_label("NDVI error", fontsize=9)
    fig.text(0.01, 0.01, "Simulated crop scene, not a photo.", fontsize=9, color="#666666")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    a = ap.parse_args()
    set_seed(a.seed)
    save_run_config("analysis/plot_registration.py", CONFIG.to_dict(), {"seed_used": a.seed})
    print(draw(a.seed * 1000))


if __name__ == "__main__":
    main()
