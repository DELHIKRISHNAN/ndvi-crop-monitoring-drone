"""Train pix2pix or the diffusion model (meant for the Colab T4; resumes from checkpoint).

python -m agri3d.rgb2nir.train_torch --model pix2pix --seed 42 --device cuda
python -m agri3d.rgb2nir.train_torch --model diffusion --seed 42 --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from agri3d.config import CONFIG
from agri3d.rgb2nir.datasets import load_tile
from agri3d.rgb2nir.diffusion import Diffusion
from agri3d.rgb2nir.pix2pix import pix2pix_step
from agri3d.rgb2nir.torch_data import TileCropDataset, infinite_batches
from agri3d.rgb2nir.torch_models import build, check_dataset, default_checkpoint, save_checkpoint
from agri3d.seeding import save_run_config, set_seed


def total_steps(model: str, n_train: int) -> int:
    if model == "pix2pix":
        c = CONFIG.pix2pix
        return c.epochs * math.floor(n_train / c.batch_size)
    return CONFIG.diffusion.iterations


def make_optimizers(model: str, nets: dict) -> dict:
    if model == "pix2pix":
        c = CONFIG.pix2pix
        return {
            k: torch.optim.Adam(nets[k].parameters(), lr=c.lr, betas=c.betas) for k in ("G", "D")
        }
    return {"net": torch.optim.AdamW(nets["net"].parameters(), lr=CONFIG.diffusion.lr)}


def train(
    model: str,
    names: list[str],
    seed: int,
    device: str,
    ckpt: Path,
    max_steps: int | None = None,
    small: bool = False,
    num_workers: int = 0,
    log_path: Path | None = None,
    ckpt_every: int = 1000,
    loader=load_tile,
) -> dict:
    set_seed(seed)
    nets = {k: v.to(device).train() for k, v in build(model, small).items()}
    opts = make_optimizers(model, nets)
    step, epoch = 0, 0
    if ckpt.exists():  # resume
        # Load on the CPU: RNG states must stay CPU tensors or set_rng_state fails on GPU runs.
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        check_dataset(ck, ckpt)
        for k in nets:
            nets[k].load_state_dict(ck["nets"][k])
        for k in opts:
            opts[k].load_state_dict(ck["opts"][k])
        step, epoch = ck["step"], ck["epoch"] + 1  # restart at the next epoch boundary
        torch.set_rng_state(ck["torch_rng"])
        if ck.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
    cfg = CONFIG.pix2pix if model == "pix2pix" else CONFIG.diffusion
    n_steps = max_steps if max_steps is not None else total_steps(model, len(names))
    ds = TileCropDataset(names, cfg.crop, seed, loader=loader)
    diff = Diffusion(CONFIG.diffusion.train_timesteps) if model == "diffusion" else None
    log = log_path.open("a", newline="") if log_path else None  # noqa: SIM115 (closed below)
    writer = csv.writer(log) if log else None
    t0, last = time.perf_counter(), {}
    batches = infinite_batches(ds, cfg.batch_size, seed, num_workers, epoch)
    for cur_epoch, (rgb, nir, mask) in batches:
        epoch = cur_epoch
        if step >= n_steps:
            break
        rgb, nir, mask = rgb.to(device), nir.to(device), mask.to(device)
        if model == "pix2pix":
            last = pix2pix_step(
                nets["G"], nets["D"], opts["G"], opts["D"], rgb, nir, mask, CONFIG.pix2pix.lambda_l1
            )
        else:
            opts["net"].zero_grad(set_to_none=True)
            loss = diff.loss(nets["net"], nir, rgb, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nets["net"].parameters(), 1.0)
            opts["net"].step()
            last = {"loss_eps_mse": loss.item()}
        step += 1
        if writer and (step % 50 == 0 or step == n_steps):
            writer.writerow([step, epoch, round(time.perf_counter() - t0, 1), json.dumps(last)])
            log.flush()
        if step % ckpt_every == 0 or step == n_steps:
            save_checkpoint(
                ckpt,
                model,
                nets,
                opts,
                step,
                epoch,
                small,
                {"diffusion_T": CONFIG.diffusion.train_timesteps},
            )
    if log:
        log.close()
    return {"steps": step, "last_losses": last, "seconds": time.perf_counter() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["pix2pix", "diffusion"], required=True)
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--ckpt-every", type=int, default=1000, help="steps between checkpoints")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--checkpoint", type=Path, default=None)
    a = ap.parse_args()
    split = json.loads(CONFIG.data.split_file.read_text())
    ckpt = a.checkpoint or default_checkpoint(a.model)
    run_dir = save_run_config(
        "rgb2nir/train_torch.py",
        CONFIG.to_dict(),
        {
            "seed_used": a.seed,
            "model": a.model,
            "device": a.device,
            "max_steps": a.max_steps,
            "checkpoint": str(ckpt),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    )
    info = train(
        a.model,
        split["tiles"]["train"],
        a.seed,
        a.device,
        ckpt,
        a.max_steps,
        num_workers=a.num_workers,
        ckpt_every=a.ckpt_every,
        log_path=run_dir / "train_log.csv",
    )
    (run_dir / "train_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
