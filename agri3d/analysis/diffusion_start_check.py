"""Does the first DDIM step cause the diffusion model's overall brightness error?

python -m agri3d.analysis.diffusion_start_check --seed 42 --checkpoint <diffusion.pt>
With the cosine schedule almost no signal is left at t = T-1, and the first step divides by
that signal. This compares start timesteps on VALIDATION tiles only, with the same noise, one
sample and a centre crop, so it can guide the choice of start without touching the test set.
Writes results/diffusion_start_check.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from agri3d.config import CONFIG, RESULTS_DIR
from agri3d.data.split import field_id
from agri3d.rgb2nir.datasets import Tile, load_tile
from agri3d.rgb2nir.metrics import mae, ndvi
from agri3d.seeding import save_run_config, set_seed

OUT = RESULTS_DIR / "diffusion_start_check.json"


def centre_crop(t: Tile, size: int) -> Tile:
    y, x = ((n - size) // 2 for n in t.nir.shape)
    s = np.s_[y : y + size, x : x + size]
    return Tile(t.name, t.rgb[s], t.nir[s], t.valid[s])


def brightness_row(pred: np.ndarray, t: Tile) -> dict[str, float]:
    """Signed bias (+ = too bright) and errors with and without the tile's mean offset."""
    red, bias = t.rgb[..., 0], float((pred - t.nir)[t.valid].mean())
    return {
        "nir_bias": bias,
        "nir_mae": mae(pred, t.nir, t.valid),
        "nir_mae_offset_removed": mae(pred - bias, t.nir, t.valid),
        "ndvi_mae": mae(ndvi(pred, red), ndvi(t.nir, red), t.valid),
    }


def pick_tiles(tiles: list[str], n: int, seed: int) -> list[str]:
    """One random tile from each of n random fields."""
    rng = np.random.default_rng(seed)
    by_field: dict[str, list[str]] = {}
    for t in tiles:
        by_field.setdefault(field_id(t), []).append(t)
    fields = rng.choice(sorted(by_field), min(n, len(by_field)), replace=False)
    return [str(rng.choice(sorted(by_field[f]))) for f in fields]


def main() -> None:
    import torch

    from agri3d.rgb2nir.diffusion import Diffusion
    from agri3d.rgb2nir.torch_data import to_tensors
    from agri3d.rgb2nir.torch_models import default_checkpoint, load_checkpoint, tile_seed

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-tiles", type=int, default=24)
    ap.add_argument("--starts", type=int, nargs="+", default=[999, 979, 939, 899])
    a = ap.parse_args()
    set_seed(a.seed)
    run_dir = save_run_config(
        "analysis/diffusion_start_check.py",
        CONFIG.to_dict(),
        {"seed_used": a.seed, "n_tiles": a.n_tiles, "starts": a.starts},
    )
    split = json.loads(CONFIG.data.split_file.read_text())
    ck, nets = load_checkpoint(a.checkpoint or default_checkpoint("diffusion"), a.device)
    net, diff, cfg = nets["net"].eval(), Diffusion(ck["diffusion_T"]), CONFIG.diffusion
    rows: dict[int, list[dict]] = {s: [] for s in a.starts}
    for name in pick_tiles(split["tiles"]["val"], a.n_tiles, a.seed):
        t = centre_crop(load_tile(name), cfg.crop)
        if not t.valid.any():
            continue
        cond = to_tensors(t.rgb, t.nir, t.valid)[0][None].to(a.device)
        for s in a.starts:
            g = torch.Generator(device=a.device).manual_seed(tile_seed(name, a.seed))
            x = diff.ddim_sample(net, cond, cfg.ddim_steps, 0.0, generator=g, t_start=s)
            pred = ((x[0, 0].float().cpu().numpy() + 1) / 2).clip(0, 1)
            rows[s].append({"tile": name, **brightness_row(pred, t)})
        print(name, {s: round(rows[s][-1]["nir_bias"], 3) for s in a.starts}, flush=True)
    (run_dir / "per_tile.json").write_text(json.dumps(rows))
    keys = ("nir_bias", "nir_mae", "nir_mae_offset_removed", "ndvi_mae")
    out = {
        "measured": True,
        "dataset": CONFIG.data.dataset,
        "split": "validation fields, one tile per field",
        "crop_px": cfg.crop,
        "samples_per_tile": 1,
        "n_tiles": len(rows[a.starts[0]]),
        "seed": a.seed,
        "by_start_timestep": {
            str(s): {
                "alpha_bar": float(diff.alpha_bar[s]),
                "share_too_bright": float(np.mean([r["nir_bias"] > 0 for r in v])),
                **{k: float(np.mean([r[k] for r in v])) for k in keys},
            }
            for s, v in rows.items()
        },
        "run_dir": run_dir.relative_to(RESULTS_DIR.parent).as_posix(),
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["by_start_timestep"], indent=1))


if __name__ == "__main__":
    main()
