"""Build, checkpoint and run the PyTorch RGB->NIR models (pix2pix, diffusion)."""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import torch

from agri3d.config import CONFIG, MODELS_DIR
from agri3d.rgb2nir.datasets import Tile
from agri3d.rgb2nir.diffusion import CondUNet, Diffusion
from agri3d.rgb2nir.pix2pix import PatchDiscriminator, UNetGenerator, init_weights
from agri3d.rgb2nir.torch_data import to_tensors


def default_checkpoint(model: str) -> Path:
    return MODELS_DIR / f"{model}.pt"


def build(model: str, small: bool = False) -> dict[str, torch.nn.Module]:
    """small=True gives tiny networks for CPU smoke tests only."""
    if model == "pix2pix":
        g = UNetGenerator(ngf=8 if small else 64, depth=5 if small else 8)
        d = PatchDiscriminator(ndf=8 if small else 64)
        g.apply(init_weights)
        d.apply(init_weights)
        return {"G": g, "D": d}
    if model == "diffusion":
        return {"net": CondUNet(base=8 if small else CONFIG.diffusion.base_channels)}
    raise ValueError(model)


def save_checkpoint(
    path: Path,
    model: str,
    nets: dict,
    opts: dict,
    step: int,
    epoch: int,
    small: bool,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model,
            "small": small,
            "step": step,
            "epoch": epoch,
            "nets": {k: v.state_dict() for k, v in nets.items()},
            "opts": {k: v.state_dict() for k, v in opts.items()},
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "config": CONFIG.to_dict(),
            **(extra or {}),
        },
        tmp,
    )
    tmp.replace(path)  # atomic: a Colab disconnect never leaves a half-written checkpoint


def check_dataset(ck: dict, path: Path) -> None:
    """Refuse a checkpoint trained on another dataset instead of silently resuming it."""
    trained_on = ck["config"]["data"].get("dataset", "an unrecorded dataset (2017 runs)")
    if trained_on != CONFIG.data.dataset:
        raise ValueError(f"{path} was trained on {trained_on}, not {CONFIG.data.dataset}")


def load_checkpoint(path: Path, device: str = "cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    check_dataset(ck, path)
    nets = build(ck["model"], small=ck["small"])
    for k, v in nets.items():
        v.load_state_dict(ck["nets"][k])
        v.to(device).eval()
    return ck, nets


def tile_seed(name: str, seed: int) -> int:
    return (zlib.crc32(name.encode()) + seed * 1_000_003) % (2**31)


def load_predict_fn(model: str, path: Path, device: str = "cpu", seed: int = CONFIG.seed):
    ck, nets = load_checkpoint(path, device)
    return make_predict_fn(
        model, nets, device, seed, ck.get("diffusion_T", CONFIG.diffusion.train_timesteps)
    )


def make_predict_fn(
    model: str,
    nets: dict,
    device: str,
    seed: int = CONFIG.seed,
    n_steps: int = CONFIG.diffusion.train_timesteps,
):
    def prep(t: Tile):
        x, _, _ = to_tensors(t.rgb, t.nir, t.valid)
        return x[None].to(device)

    if model == "pix2pix":
        gen = nets["G"].eval()

        @torch.no_grad()
        def fn(t: Tile):
            out = gen(prep(t))[0, 0].float().cpu().numpy()
            return {"pred": ((out + 1) / 2).clip(0, 1).astype(np.float32)}

        return fn

    if model == "diffusion":
        net, diff, cfg = nets["net"].eval(), Diffusion(n_steps), CONFIG.diffusion

        def fn(t: Tile):
            cond = prep(t).repeat(cfg.n_samples, 1, 1, 1)
            g = torch.Generator(device=device).manual_seed(tile_seed(t.name, seed))
            s = diff.ddim_sample(net, cond, cfg.ddim_steps, cfg.ddim_eta, generator=g)
            s = ((s[:, 0].float().cpu().numpy() + 1) / 2).clip(0, 1)
            return {
                "pred": s.mean(0).astype(np.float32),
                "std": s.std(0).astype(np.float32),
                "samples": s.astype(np.float32),
            }

        return fn
    raise ValueError(model)
