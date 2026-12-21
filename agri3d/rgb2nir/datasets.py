"""Agriculture-Vision tile loading: RGB, NIR, valid-pixel mask (all float32 in [0,1])."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from agri3d.config import CONFIG, DataConfig


@dataclass
class Tile:
    name: str
    rgb: np.ndarray  # (H, W, 3) float32 in [0, 1]
    nir: np.ndarray  # (H, W) float32 in [0, 1]
    valid: np.ndarray  # (H, W) bool: inside boundary AND valid mask


def load_tile(name: str, cfg: DataConfig = CONFIG.data) -> Tile:
    root = Path(cfg.agvision_root)
    rgb = (
        np.asarray(
            Image.open(root / cfg.rgb_subdir / f"{name}.jpg").convert("RGB"), dtype=np.float32
        )
        / 255.0
    )
    nir = (
        np.asarray(Image.open(root / cfg.nir_subdir / f"{name}.jpg").convert("L"), dtype=np.float32)
        / 255.0
    )
    bounds = np.asarray(Image.open(root / cfg.bounds_subdir / f"{name}.png")) > 0
    mask = np.asarray(Image.open(root / cfg.masks_subdir / f"{name}.png")) > 0
    return Tile(name, rgb, nir, bounds & mask)
