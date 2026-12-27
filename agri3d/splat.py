"""Train 3D Gaussian Splatting on a COLMAP model and score it on photos it never saw.

python -m agri3d.splat --model out/georeferenced --images photos/ --out out/splat

Needs an NVIDIA GPU and gsplat (see notebooks/gsplat.ipynb). Every 8th photo is held out of
training. Camera positions were estimated by COLMAP from all photos, including the held-out ones.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image

from agri3d.config import CONFIG, RESULTS_DIR, SplatConfig
from agri3d.rgb2nir.metrics import psnr, ssim
from agri3d.seeding import save_run_config, set_seed

OUT = RESULTS_DIR / "gsplat_metrics.json"
SH_C0 = 0.28209479177387814


def split_views(names: list[str], every: int = CONFIG.sfm.holdout_every):
    """(train, held-out) by sorted name; the first photo and every `every`-th are held out."""
    names = sorted(names)
    held = names[::every]
    return [n for n in names if n not in set(held)], held


def load_views(undistorted: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """Photos with 4x4 world-to-camera matrices and intrinsics, plus sparse points and colours."""
    import pycolmap

    rec = pycolmap.Reconstruction(str(undistorted / "sparse"))
    views = {}
    for im in rec.images.values():
        if not im.has_pose:
            continue
        w2c = np.eye(4)
        w2c[:3] = im.cam_from_world().matrix()
        cam = rec.cameras[im.camera_id]
        rgb = np.asarray(Image.open(undistorted / "images" / im.name).convert("RGB"))
        if rgb.shape[:2] != (cam.height, cam.width):
            raise ValueError(f"{im.name} does not match its camera size")
        views[im.name] = (rgb, w2c.astype(np.float32), cam.calibration_matrix().astype(np.float32))
    pts = list(rec.points3D.values())
    return views, np.array([p.xyz for p in pts]), np.array([p.color for p in pts]) / 255.0


def ssim_torch(a: torch.Tensor, b: torch.Tensor, sigma: float = 1.5) -> torch.Tensor:
    """Mean SSIM of two (H, W, 3) images in [0, 1]; differentiable."""
    r = 5
    g = torch.exp(-(torch.arange(-r, r + 1, device=a.device, dtype=a.dtype) ** 2) / 2 / sigma**2)
    g = g / g.sum()
    k = (g[:, None] * g[None])[None, None].expand(3, 1, -1, -1)
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]

    def blur(z):
        return F.conv2d(F.pad(z, (r, r, r, r), mode="reflect"), k, groups=3)

    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx**2, blur(y * y) - my**2, blur(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))).mean()


def init_splats(points: np.ndarray, colours: np.ndarray, cfg: SplatConfig, device) -> dict:
    """One Gaussian per sparse point, sized by the distance to its 3 nearest neighbours."""
    from scipy.spatial import cKDTree

    d = cKDTree(points).query(points, k=4)[0][:, 1:]
    size = np.log(np.sqrt((d**2).mean(1)).clip(1e-6))
    n = len(points)
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1
    shn = torch.zeros(n, (cfg.sh_degree + 1) ** 2 - 1, 3)
    t = {
        "means": torch.tensor(points, dtype=torch.float32),
        "scales": torch.tensor(size, dtype=torch.float32)[:, None].repeat(1, 3),
        "quats": quats,
        "opacities": torch.logit(torch.full((n,), cfg.init_opacity)),
        "sh0": ((torch.tensor(colours, dtype=torch.float32) - 0.5) / SH_C0)[:, None],
        "shN": shn,
    }
    return torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(device)) for k, v in t.items()})


def render(splats, w2c, k, w: int, h: int, sh_degree: int):
    from gsplat import rasterization

    img, _, info = rasterization(
        means=splats["means"],
        quats=splats["quats"],
        scales=torch.exp(splats["scales"]),
        opacities=torch.sigmoid(splats["opacities"]),
        colors=torch.cat([splats["sh0"], splats["shN"]], 1),
        viewmats=w2c[None],
        Ks=k[None],
        width=w,
        height=h,
        sh_degree=sh_degree,
        packed=False,
    )
    return img[0], info


def train(views: dict, names: list[str], points, colours, cfg: SplatConfig, seed: int, device):
    from gsplat import DefaultStrategy

    centres = np.array([-views[n][1][:3, :3].T @ views[n][1][:3, 3] for n in names])
    extent = 1.1 * float(np.linalg.norm(centres - centres.mean(0), axis=1).max())
    splats = init_splats(points, colours, cfg, device)
    lrs = {
        "means": cfg.lr_means * extent,
        "scales": cfg.lr_scales,
        "quats": cfg.lr_quats,
        "opacities": cfg.lr_opacities,
        "sh0": cfg.lr_sh0,
        "shN": cfg.lr_shn,
    }
    opts = {k: torch.optim.Adam([splats[k]], lr=lr, eps=1e-15) for k, lr in lrs.items()}
    decay = torch.optim.lr_scheduler.ExponentialLR(
        opts["means"], cfg.lr_means_final ** (1 / cfg.steps)
    )
    strategy = DefaultStrategy()
    strategy.check_sanity(splats, opts)
    state = strategy.initialize_state(scene_scale=extent)
    rng = np.random.default_rng(seed)
    order: list[str] = []
    for step in range(cfg.steps):
        if not order:
            order = list(rng.permutation(names))
        rgb, w2c, k = views[order.pop()]
        real = torch.from_numpy(rgb).to(device).float() / 255
        img, info = render(
            splats,
            torch.from_numpy(w2c).to(device),
            torch.from_numpy(k).to(device),
            rgb.shape[1],
            rgb.shape[0],
            min(step // cfg.sh_every, cfg.sh_degree),
        )
        strategy.step_pre_backward(splats, opts, state, step, info)
        w = cfg.ssim_weight
        loss = (1 - w) * F.l1_loss(img, real) + w * (1 - ssim_torch(img, real))
        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        decay.step()
        strategy.step_post_backward(splats, opts, state, step, info, packed=False)
        if step % 1000 == 0:
            print(
                f"step {step} loss {loss.item():.4f} Gaussians {len(splats['means'])}", flush=True
            )
    return splats


def score(rendered: np.ndarray, real: np.ndarray) -> dict:
    """PSNR and SSIM of two (H, W, 3) images in [0, 1]; SSIM is averaged over the channels."""
    return {
        "psnr": psnr(rendered, real),
        "ssim": float(np.mean([ssim(rendered[..., c], real[..., c]) for c in range(3)])),
    }


@torch.no_grad()
def evaluate(splats, views: dict, names: list[str], cfg: SplatConfig, device, out: Path) -> list:
    import lpips

    net = lpips.LPIPS(net="alex").to(device)
    rows = []
    for n in names:
        rgb, w2c, k = views[n]
        img, _ = render(
            splats,
            torch.from_numpy(w2c).to(device),
            torch.from_numpy(k).to(device),
            rgb.shape[1],
            rgb.shape[0],
            cfg.sh_degree,
        )
        img = img.clamp(0, 1)
        real = torch.from_numpy(rgb).to(device).float() / 255
        d = net(img.permute(2, 0, 1)[None] * 2 - 1, real.permute(2, 0, 1)[None] * 2 - 1)
        rows.append({"photo": n, **score(img.cpu().numpy(), rgb / 255.0), "lpips": d.item()})
        Image.fromarray((img.cpu().numpy() * 255).round().astype(np.uint8)).save(out / f"{n}.png")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=CONFIG.splat.steps)
    ap.add_argument("--simulated", action="store_true", help="label the result as simulated")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Gaussian Splatting needs an NVIDIA GPU: use notebooks/gsplat.ipynb")
    import pycolmap
    from gsplat import export_splats

    set_seed(a.seed)
    cfg = SplatConfig(**{**CONFIG.splat.__dict__, "steps": a.steps})
    save_run_config("splat.py", CONFIG.to_dict(), {"seed_used": a.seed, "steps": a.steps})
    und = a.out / "undistorted"
    if not (und / "sparse").exists():
        pycolmap.undistort_images(und, a.model, a.images)
    views, pts, col = load_views(und)
    train_names, held = split_views(list(views))
    t0 = time.time()
    splats = train(views, train_names, pts, col, cfg, a.seed, "cuda")
    seconds = time.time() - t0
    (a.out / "held_out").mkdir(parents=True, exist_ok=True)
    rows = evaluate(splats, views, held, cfg, "cuda", a.out / "held_out")
    export_splats(
        **{k: splats[k].detach() for k in ("means", "scales", "quats", "opacities", "sh0", "shN")},
        save_to=str(a.out / "splats.ply"),
    )
    res = {
        "measured": True,
        "synthetic": a.simulated,
        "seed": a.seed,
        "steps": a.steps,
        "n_train": len(train_names),
        "n_held_out": len(held),
        **{k: float(np.mean([r[k] for r in rows])) for k in ("psnr", "ssim", "lpips")},
        "n_gaussians": len(splats["means"]),
        "train_minutes": seconds / 60,
        "gpu": torch.cuda.get_device_name(0),
        "per_photo": rows,
    }
    if not all(math.isfinite(res[k]) for k in ("psnr", "ssim", "lpips")):
        raise SystemExit("training diverged: scores are not finite")
    OUT.write_text(json.dumps(res, indent=1))
    print({k: res[k] for k in ("psnr", "ssim", "lpips", "n_gaussians", "train_minutes")})


if __name__ == "__main__":
    main()
