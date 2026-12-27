"""Error of the simulated 3D models: straight-down photos vs both flights, markers vs GPS.

python -m agri3d.analysis.plot_sfm --seed 42
Reads results/sfm_metrics.json and writes results/figures/sfm_synthetic.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agri3d.config import CONFIG, FIGURES_DIR, RESULTS_DIR
from agri3d.seeding import save_run_config, set_seed

OUT = FIGURES_DIR / "sfm_synthetic.png"
# (label, flight, result), errors at the ground markers
ROWS = (
    ("Straight-down photos,\nGPS only", "nadir", "with_gps_only.markers.rmse_3d_m"),
    ("Both flights,\nGPS only", "nadir_oblique", "with_gps_only.markers.rmse_3d_m"),
    ("Straight-down photos,\nground markers", "nadir", "markers_left_out.rmse_3d_m"),
    ("Both flights,\nground markers", "nadir_oblique", "markers_left_out.rmse_3d_m"),
)


def draw(flights: dict, n_scenes: int, out: Path = OUT) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.6), facecolor="white")
    for i, (_, flight, key) in enumerate(ROWS):
        v = {k: 100 * x for k, x in flights[flight][key].items()}
        ax.plot([v["min"], v["max"]], [i, i], color="#2a78d6", lw=2, solid_capstyle="round")
        ax.plot(v["mean"], i, "o", ms=9, color="#2a78d6", mec="white", mew=1.5)
        ax.text(
            v["max"] * 1.08, i, f"{v['mean']:.{int(v['mean'] < 10)}f} cm", va="center", fontsize=10
        )
    ax.set_xscale("log")
    ax.set_xlim(1, 1000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.minorticks_off()
    ax.set_ylim(-0.5, len(ROWS) - 0.5)
    ax.set_yticks(range(len(ROWS)), [b[0] for b in ROWS], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Position error at markers (cm, each step is 10 times larger)", fontsize=9)
    ax.grid(axis="x", color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    note = f"Simulated flights over {n_scenes} plots. Dot: mean. Line: smallest to largest."
    fig.text(0.01, 0.01, note, fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    a = ap.parse_args()
    set_seed(a.seed)
    d = json.loads((RESULTS_DIR / "sfm_metrics.json").read_text())
    save_run_config("analysis/plot_sfm.py", CONFIG.to_dict(), {"seed_used": a.seed})
    print(draw(d["flights"], d["n_scenes"]))


if __name__ == "__main__":
    main()
