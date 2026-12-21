import numpy as np
import pytest

from agri3d.config import NDVIConfig
from agri3d.rgb2nir import metrics as m


def test_ndvi_known_values():
    assert m.ndvi(np.array([0.8]), np.array([0.2]))[0] == pytest.approx(0.6, abs=1e-5)
    assert m.ndvi(np.array([0.0]), np.array([0.0]))[0] == 0.0  # eps avoids NaN


def test_stress_class_matches_vision_module():
    from vision.classify import NDVIThresholds, classify_ndvi

    x = np.linspace(-1, 1, 401)
    t = NDVIThresholds()
    assert (m.stress_class(x) == classify_ndvi(x, t)).all()
    assert (NDVIConfig().severe_stress, NDVIConfig().moderate_stress) == (
        t.severe_stress,
        t.moderate_stress,
    )


def test_errors_basic():
    a, b = np.zeros((4, 4)), np.full((4, 4), 0.5)
    assert m.mae(a, b) == pytest.approx(0.5)
    assert m.rmse(a, b) == pytest.approx(0.5)
    assert m.psnr(a, b) == pytest.approx(10 * np.log10(4))
    assert m.psnr(a, a) == float("inf")


def test_valid_mask_excludes_pixels():
    a, b = np.zeros((2, 2)), np.array([[0.0, 9.0], [0.0, 0.0]])
    valid = np.array([[True, False], [True, True]])
    assert m.mae(a, b, valid) == 0.0


def test_ssim_identity_and_degradation():
    rng = np.random.default_rng(0)
    x = rng.random((64, 64))
    assert m.ssim(x, x) == pytest.approx(1.0)
    assert m.ssim(x + rng.normal(0, 0.2, x.shape), x) < 0.9


def test_ssim_matches_skimage_if_available():
    skm = pytest.importorskip("skimage.metrics")
    rng = np.random.default_rng(1)
    x, y = rng.random((64, 64)), rng.random((64, 64))
    ref = skm.structural_similarity(
        x, y, data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False
    )
    assert m.ssim(x, y) == pytest.approx(ref, abs=0.02)  # border handling differs slightly


def test_stress_flip_share():
    t = np.array([0.1, 0.3, 0.6, 0.6])
    p = np.array([0.1, 0.6, 0.6, 0.1])
    assert m.stress_flip_share(p, t) == pytest.approx(0.5)


def test_tile_metrics_perfect_prediction():
    rng = np.random.default_rng(2)
    nir, red = rng.random((32, 32)), rng.random((32, 32))
    out = m.tile_metrics(nir, nir, red, np.ones((32, 32), bool))
    assert out["nir_mae"] == 0 and out["ndvi_rmse"] == 0 and out["stress_flip_share"] == 0
