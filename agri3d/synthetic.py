"""Synthetic RGB/NIR pairs whose true alignment is known exactly.

Two kinds:
- crop scenes: a flat soil layer and a raised canopy layer, seen by two simulated cameras. The
  canopy height creates parallax, which no single homography can remove.
- warped tiles: real, already aligned Agriculture-Vision RGB and NIR, with a known warp added.

Every homography here maps RGB pixels to NIR pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from agri3d.config import CONFIG, SyntheticConfig
from agri3d.rgb2nir.datasets import Tile


@dataclass
class Pair:
    name: str
    rgb: np.ndarray  # (H, W, 3) float32 in [0, 1]
    nir: np.ndarray  # (H, W) float32 in [0, 1], NOT aligned to rgb
    nir_true: np.ndarray  # (H, W) NIR as it would look from the RGB camera
    h_true: np.ndarray  # 3x3, RGB pixel -> NIR pixel, exact for points on the ground
    valid: np.ndarray  # (H, W) bool
    altitude_m: float | None = None  # what an altimeter would report


def rotation(deg_xyz) -> np.ndarray:
    ax, ay, az = np.radians(np.asarray(deg_xyz, dtype=float))
    return (
        cv2.Rodrigues(np.array([0, 0, az]))[0]
        @ cv2.Rodrigues(np.array([0, ay, 0]))[0]
        @ cv2.Rodrigues(np.array([ax, 0, 0]))[0]
    )


def intrinsics(fx: float, w: int, h: int) -> np.ndarray:
    return np.array([[fx, 0, (w - 1) / 2], [0, fx, (h - 1) / 2], [0, 0, 1.0]])


def rig(cfg: SyntheticConfig = CONFIG.synthetic):
    """(K_rgb, K_nir, R, t) with x_nir = R x_rgb + t."""
    k_rgb = intrinsics(cfg.rgb_fx, cfg.width, cfg.height)
    k_nir = intrinsics(cfg.nir_fx, cfg.width, cfg.height)
    return k_rgb, k_nir, rotation(cfg.rig_rotation_deg), np.array(cfg.baseline_m)


def plane_homography(k_rgb, k_nir, r, t, depth: float) -> np.ndarray:
    """RGB -> NIR pixels for a plane facing the RGB camera at the given depth."""
    h = k_nir @ (r + np.outer(t, [0, 0, 1]) / depth) @ np.linalg.inv(k_rgb)
    return h / h[2, 2]


def apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.column_stack([pts, np.ones(len(pts))]) @ h.T
    return p[:, :2] / p[:, 2:]


def marker_grid(w: int, h: int, n: int, margin: float = 0.08) -> np.ndarray:
    x = np.linspace(margin * (w - 1), (1 - margin) * (w - 1), n)
    y = np.linspace(margin * (h - 1), (1 - margin) * (h - 1), n)
    return np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)


def _smooth_noise(rng, shape, sigma: float) -> np.ndarray:
    """Zero-mean, unit-variance noise with features about sigma pixels wide."""
    small = tuple(max(4, int(np.ceil(s / max(sigma, 1)))) for s in shape)
    n = cv2.resize(
        rng.standard_normal(small).astype(np.float32), shape[::-1], interpolation=cv2.INTER_CUBIC
    )
    return (n - n.mean()) / n.std()


def _textures(rng, shape, res: float):
    """Soil and canopy reflectance (R, G, B, NIR) and canopy opacity on a flat grid."""
    shared = 0.5 * _smooth_noise(rng, shape, 40) + 0.5 * _smooth_noise(rng, shape, 6)
    own = 0.6 * _smooth_noise(rng, shape, 25) + 0.4 * _smooth_noise(rng, shape, 3)
    base = np.array([0.34, 0.27, 0.20, 0.42], np.float32)
    soil = base * (1 + 0.12 * shared[..., None])
    soil[..., 3] *= 1 + 0.08 * own

    hh, ww = shape
    height = np.zeros(shape, np.float32)
    health = np.zeros(shape, np.float32)
    row_gap, plant_gap = rng.uniform(0.5, 0.75) / res, rng.uniform(0.2, 0.35) / res
    patch = _smooth_noise(rng, shape, 250)  # stress varies slowly across the field
    for y0 in np.arange(row_gap / 2, hh, row_gap):
        for x0 in np.arange(0, ww, plant_gap):
            if rng.random() < 0.08:  # missing plant
                continue
            x, y = x0 + rng.normal(0, plant_gap / 8), y0 + rng.normal(0, row_gap / 20)
            r = rng.uniform(0.07, 0.17) / res
            x1, x2 = max(0, int(x - 2 * r)), min(ww, int(x + 2 * r) + 1)
            y1, y2 = max(0, int(y - 2 * r)), min(hh, int(y + 2 * r) + 1)
            if x1 >= x2 or y1 >= y2:
                continue
            gy, gx = np.mgrid[y1:y2, x1:x2]
            bump = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / r**2).astype(np.float32)
            better = bump > height[y1:y2, x1:x2]
            plant_health = np.clip(0.65 + 0.25 * patch[int(y) % hh, int(x) % ww], 0.1, 1)
            health[y1:y2, x1:x2][better] = plant_health
            height[y1:y2, x1:x2] = np.maximum(height[y1:y2, x1:x2], bump)
    leaf = _smooth_noise(rng, shape, 4)
    opacity = np.clip((height + 0.10 * leaf - 0.42) * 12, 0, 1)
    h = health[..., None]
    healthy = np.array([0.05, 0.14, 0.04, 0.55], np.float32)
    stressed = np.array([0.24, 0.24, 0.10, 0.32], np.float32)
    canopy = h * healthy + (1 - h) * stressed
    canopy = canopy * (1 + 0.18 * leaf[..., None])
    canopy[..., 3] *= 1 + 0.10 * _smooth_noise(rng, shape, 5)
    return np.clip(soil, 0, 1), np.clip(canopy, 0, 1), opacity.astype(np.float32)


def crop_pair(name: str, seed: int, cfg: SyntheticConfig = CONFIG.synthetic) -> Pair:
    rng = np.random.default_rng([seed, 101])
    k_rgb, k_nir, r_rig, t_rig = rig(cfg)
    alt = rng.uniform(*cfg.altitude_m)
    canopy_h = rng.uniform(*cfg.canopy_height_m)
    r_cam = rotation(
        [*rng.uniform(-cfg.tilt_deg, cfg.tilt_deg, 2) / np.sqrt(2), rng.uniform(-180, 180)]
    )
    res = cfg.texture_m_per_px
    half = int(np.ceil(0.85 * np.hypot(cfg.width, cfg.height) / cfg.rgb_fx * alt / res / 1.5))
    shape = (2 * half, 2 * half)
    soil, canopy, opacity = _textures(rng, shape, res)
    to_metres = np.array([[res, 0, -res * half], [0, res, -res * half], [0, 0, 1.0]])

    def world_to_pixel(k, second: bool, depth: float) -> np.ndarray:
        m = np.column_stack([r_cam[:, 0], r_cam[:, 1], r_cam[:, 2] * depth])
        if second:
            m = r_rig @ m
            m[:, 2] += t_rig
        return k @ m

    size = (cfg.width, cfg.height)

    def render(k, second: bool, bands) -> np.ndarray:
        def warp(tex, depth):
            h = world_to_pixel(k, second, depth) @ to_metres
            return cv2.warpPerspective(tex, h, size, flags=cv2.INTER_LINEAR)

        s = warp(soil[..., bands], alt)
        c = warp(canopy[..., bands], alt - canopy_h)
        a = warp(opacity, alt - canopy_h)
        if len(bands) > 1:
            a = a[..., None]
        out = cv2.GaussianBlur(s * (1 - a) + c * a, (0, 0), 0.7)
        return np.clip(out + rng.normal(0, cfg.noise, out.shape), 0, 1).astype(np.float32)

    h_true = world_to_pixel(k_nir, True, alt) @ np.linalg.inv(world_to_pixel(k_rgb, False, alt))
    return Pair(
        name=name,
        rgb=render(k_rgb, False, [0, 1, 2]),
        nir=render(k_nir, True, [3]),
        nir_true=render(k_rgb, False, [3]),
        h_true=h_true / h_true[2, 2],
        valid=np.ones((cfg.height, cfg.width), bool),
        altitude_m=float(alt * (1 + rng.normal(0, cfg.altitude_error))),
    )


def warped_tile_pair(tile: Tile, seed: int, cfg: SyntheticConfig = CONFIG.synthetic) -> Pair:
    """Cut the centre of a real tile and resample its NIR through a known homography."""
    rng = np.random.default_rng([seed, 202])
    n, c = tile.nir.shape[0], cfg.warp_crop_px
    off = (n - c) // 2
    corners = np.array([[0, 0], [c - 1, 0], [c - 1, c - 1], [0, c - 1]], np.float64)
    ang = np.radians(rng.uniform(-cfg.warp_rotation_deg, cfg.warp_rotation_deg))
    s = 1 + rng.uniform(-cfg.warp_scale, cfg.warp_scale)
    r = s * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    mid = (c - 1) / 2
    moved = (corners - mid) @ r.T + mid
    moved += rng.uniform(-cfg.warp_shift_px, cfg.warp_shift_px, 2)
    moved += rng.uniform(-cfg.warp_corner_px, cfg.warp_corner_px, (4, 2))
    h_true = cv2.getPerspectiveTransform(corners.astype(np.float32), moved.astype(np.float32))
    shift = np.array([[1, 0, -off], [0, 1, -off], [0, 0, 1.0]])
    nir = cv2.warpPerspective(tile.nir, h_true @ shift, (c, c), flags=cv2.INTER_CUBIC)
    cut = np.s_[off : off + c, off : off + c]
    noise = rng.normal(0, cfg.noise / 2, (c, c))
    return Pair(
        name=tile.name,
        rgb=tile.rgb[cut],
        nir=np.clip(nir + noise, 0, 1).astype(np.float32),
        nir_true=tile.nir[cut],
        h_true=h_true,
        valid=tile.valid[cut],
    )


def checkerboard_views(seed: int, cfg: SyntheticConfig = CONFIG.synthetic):
    """Simulated checkerboard photos from both cameras, with lens distortion and noise.
    Returns (rgb_views, nir_views, truth): lists of uint8 images and the true parameters."""
    rng = np.random.default_rng([seed, 303])
    k_rgb, k_nir, r_rig, t_rig = rig(cfg)
    d_rgb = np.array([-0.12, 0.05, 0.0005, -0.0005, 0.0])
    d_nir = np.array([-0.15, 0.07, -0.0004, 0.0006, 0.0])
    cols, rows = cfg.board
    px = 40  # texture pixels per square
    tex = np.ones(((rows + 3) * px, (cols + 3) * px), np.float32)
    for i in range(rows + 1):
        for j in range(cols + 1):
            if (i + j) % 2 == 0:
                tex[(i + 1) * px : (i + 2) * px, (j + 1) * px : (j + 2) * px] = 0
    m_per_px = cfg.square_m / px
    # texture pixel -> board metres, origin at the first inner corner
    o = 2 * px - 0.5
    to_m = np.array([[m_per_px, 0, -m_per_px * o], [0, m_per_px, -m_per_px * o], [0, 0, 1.0]])
    centre = np.array([(cols - 1) / 2, (rows - 1) / 2, 0]) * cfg.square_m
    grid = np.stack(np.meshgrid(np.arange(cfg.width), np.arange(cfg.height)), -1)
    pix = grid.reshape(-1, 1, 2).astype(np.float64)

    def photo(k, dist, r, t, dark, light):
        h = k @ np.column_stack([r[:, 0], r[:, 1], t]) @ to_m
        und = cv2.undistortPoints(pix, k, dist, P=k).reshape(-1, 2)
        src = apply_h(np.linalg.inv(h), und).astype(np.float32).reshape(cfg.height, cfg.width, 2)
        soft = cv2.GaussianBlur(tex, (0, 0), 2.0)
        img = cv2.remap(soft, src, None, cv2.INTER_LINEAR, borderValue=0.6)
        img = dark + (light - dark) * img + rng.normal(0, cfg.noise, img.shape)
        return (np.clip(img, 0, 1) * 255).round().astype(np.uint8)

    rgb, nir = [], []
    for _ in range(cfg.n_board_views):
        r = rotation([*rng.uniform(-30, 30, 2), rng.uniform(-15, 15)])
        depth = rng.uniform(0.35, 0.6)
        reach = 0.12 * depth / 0.45
        t = np.array([rng.uniform(-reach, reach), rng.uniform(-reach, reach) * 0.7, depth])
        t = t - r @ centre
        rgb.append(photo(k_rgb, d_rgb, r, t, 0.08, 0.85))
        nir.append(photo(k_nir, d_nir, r_rig @ r, r_rig @ t + t_rig, 0.20, 0.75))
    truth = {
        "k_rgb": k_rgb,
        "d_rgb": d_rgb,
        "k_nir": k_nir,
        "d_nir": d_nir,
        "r": r_rig,
        "t": t_rig,
    }
    return rgb, nir, truth
