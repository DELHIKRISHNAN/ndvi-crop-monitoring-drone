import numpy as np
from PIL import Image

from agri3d.config import DataConfig
from agri3d.rgb2nir.datasets import load_tile


def test_load_tile(tmp_path):
    cfg = DataConfig(agvision_root=tmp_path)
    for sub in (cfg.rgb_subdir, cfg.nir_subdir, cfg.bounds_subdir, cfg.masks_subdir):
        (tmp_path / sub).mkdir(parents=True)
    n = "F_0-0-8-8"
    Image.fromarray(np.full((8, 8, 3), 255, np.uint8)).save(tmp_path / cfg.rgb_subdir / f"{n}.jpg")
    Image.fromarray(np.zeros((8, 8), np.uint8)).save(tmp_path / cfg.nir_subdir / f"{n}.jpg")
    b = np.full((8, 8), 255, np.uint8)
    b[0, 0] = 0
    Image.fromarray(b).save(tmp_path / cfg.bounds_subdir / f"{n}.png")
    Image.fromarray(np.full((8, 8), 255, np.uint8)).save(tmp_path / cfg.masks_subdir / f"{n}.png")
    t = load_tile(n, cfg)
    assert t.rgb.shape == (8, 8, 3) and t.nir.shape == (8, 8)
    assert t.rgb.max() <= 1.0 and t.valid.sum() == 63 and not t.valid[0, 0]
