import numpy as np
import pytest

from agri3d.analysis.band_stats import intraclass_correlation
from agri3d.rgb2nir.metrics import match_moments


def test_match_moments():
    rng = np.random.default_rng(0)
    t = rng.random((20, 20)) * 0.5 + 0.2
    p = t * 0.3 + 0.05
    v = np.ones_like(t, bool)
    out = match_moments(p, t, v)
    assert out.mean() == pytest.approx(t.mean(), abs=1e-5)
    assert np.allclose(out, t, atol=1e-5)


def test_icc_extremes():
    g = np.repeat(["a", "b", "c"], 10)
    between = np.repeat([0.1, 0.5, 0.9], 10)
    assert intraclass_correlation(between + 1e-9 * np.arange(30), g) == pytest.approx(1, abs=1e-3)
    rng = np.random.default_rng(0)
    assert abs(intraclass_correlation(rng.random(30000), np.repeat(np.arange(300), 100))) < 0.05
