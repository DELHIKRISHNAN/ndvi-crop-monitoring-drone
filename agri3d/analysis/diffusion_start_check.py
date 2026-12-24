"""Does the first DDIM step cause the diffusion model's overall brightness error?

python -m agri3d.analysis.diffusion_start_check --seed 42 --checkpoint <diffusion.pt>
With the cosine schedule almost no signal is left at t = T-1, and the first step divides by
that signal. This compares start timesteps on VALIDATION tiles only, with the same noise, one
sample and a centre crop, so it can guide the choice of start without touching the test set.
Writes results/diffusion_start_check.json.
--from-run <results/runs/...> rebuilds that summary from a finished run without sampling again.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from agri3d.analysis.compare_models import field_bootstrap
from agri3d.config import AGRI3D_DIR, CONFIG, RESULTS_DIR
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


def summarise(rows: dict[str, list[dict]], seed: int, n_boot: int = 10_000) -> dict:
    """Means per start step, plus paired differences from the first start step listed."""
    base = next(iter(rows.values()))
    fields = np.array([field_id(r["tile"]) for r in base])
    keys = ("nir_bias", "nir_mae", "nir_mae_offset_removed", "ndvi_mae")
    out = {}
    for s, v in rows.items():
        out[s] = {
            "share_too_bright": float(np.mean([r["nir_bias"] > 0 for r in v])),
            "mean_abs_nir_bias": float(np.mean([abs(r["nir_bias"]) for r in v])),
            **{k: float(np.mean([r[k] for r in v])) for k in keys},
        }
        if v is not base:
            out[s]["change_from_first_start"] = {
                k: field_bootstrap(
                    np.array([x[k] - y[k] for x, y in zip(v, base, strict=True)]),
                    fields,
                    n_boot,
                    seed,
                )
                for k in ("nir_mae", "ndvi_mae")
            }
    return out


def write_summary(rows: dict[str, list[dict]], seed: int, run_dir: Path) -> dict:
    from agri3d.rgb2nir.diffusion import cosine_alpha_bar

    ab = cosine_alpha_bar(CONFIG.diffusion.train_timesteps)
    summary = summarise(rows, seed)
    out = {
        "measured": True,
        "dataset": CONFIG.data.dataset,
        "split": "validation fields, one tile per field",
        "crop_px": CONFIG.diffusion.crop,
        "samples_per_tile": 1,
        "n_tiles": len(next(iter(rows.values()))),
        "seed": seed,
        "by_start_timestep": {s: {"alpha_bar": float(ab[int(s)]), **v} for s, v in summary.items()},
        "run_dir": run_dir.resolve().relative_to(AGRI3D_DIR).as_posix(),
    }
    OUT.write_text(json.dumps(out, indent=1))
    return out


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
    ap.add_argument("--from-run", type=Path, default=None)
    a = ap.parse_args()
    set_seed(a.seed)
    if a.from_run:
        saved = json.loads((a.from_run / "per_tile.json").read_text())
        print(json.dumps(write_summary(saved, a.seed, a.from_run)["by_start_timestep"], indent=1))
        return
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
    out = write_summary({str(k): v for k, v in rows.items()}, a.seed, run_dir)
    print(json.dumps(out["by_start_timestep"], indent=1))


if __name__ == "__main__":
    main()
