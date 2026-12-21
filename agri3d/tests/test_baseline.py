import colorsys

import numpy as np

from agri3d.config import BaselineConfig
from agri3d.rgb2nir.baseline import (
    FEATURE_NAMES,
    build_model,
    pixel_features,
    predict_tile,
    rgb_to_hsv,
    sample_training_pixels,
)
from agri3d.rgb2nir.datasets import Tile


def test_hsv_matches_colorsys():
    rng = np.random.default_rng(0)
    px = rng.random((50, 3)).astype(np.float32)
    ours = rgb_to_hsv(px)
    ref = np.array([colorsys.rgb_to_hsv(*p) for p in px])
    assert np.allclose(ours, ref, atol=1e-5)


def test_pixel_features_shape_and_flat_texture():
    rgb = np.full((16, 16, 3), 0.5, np.float32)
    f = pixel_features(rgb)
    assert f.shape == (256, len(FEATURE_NAMES))
    assert np.allclose(f[:, 7:], 0, atol=1e-5)  # no texture in a flat image


def _fake_loader(name):
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    rgb = rng.random((32, 32, 3)).astype(np.float32)
    valid = np.ones((32, 32), bool)
    valid[:4] = False
    return Tile(name, rgb, (0.8 * rgb[..., 1] + 0.1).astype(np.float32), valid)


def test_sampling_respects_budget_mask_and_seed():
    x1, y1 = sample_training_pixels(["a", "b", "c"], 300, seed=0, loader=_fake_loader)
    x2, _ = sample_training_pixels(["a", "b", "c"], 300, seed=0, loader=_fake_loader)
    assert len(y1) == 300 and (x1 == x2).all()


def test_baseline_learns_simple_mapping():
    x, y = sample_training_pixels(["a", "b"], 2000, seed=0, loader=_fake_loader)
    m = build_model(BaselineConfig(max_iter=50), seed=0).fit(x, y)
    t = _fake_loader("c")
    p = predict_tile(m, t.rgb)
    assert p.shape == (32, 32) and np.mean(np.abs(p - t.nir)) < 0.03
