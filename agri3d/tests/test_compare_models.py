import numpy as np
import pytest

from agri3d.analysis.compare_models import field_bootstrap, verdict


def test_bootstrap_constant_difference_has_zero_width():
    r = field_bootstrap(np.full(20, 0.3), np.repeat(np.arange(5), 4), 200, 0)
    assert r["mean_difference"] == pytest.approx(0.3)
    assert r["ci_low"] == pytest.approx(0.3) and r["ci_high"] == pytest.approx(0.3)


def test_bootstrap_is_seeded_and_contains_mean():
    d, f = np.random.default_rng(0).normal(size=200), np.repeat(np.arange(20), 10)
    r = field_bootstrap(d, f, 500, 1)
    assert r == field_bootstrap(d, f, 500, 1)
    assert r["ci_low"] < r["mean_difference"] < r["ci_high"]


def test_bootstrap_resamples_fields_not_tiles():
    # identical tiles within a field: 10x more tiles must not narrow the interval
    per_field = np.random.default_rng(0).normal(size=30)
    few = field_bootstrap(per_field, np.arange(30), 2000, 0)
    many = field_bootstrap(np.repeat(per_field, 10), np.repeat(np.arange(30), 10), 2000, 0)
    width = [r["ci_high"] - r["ci_low"] for r in (few, many)]
    assert width[0] == pytest.approx(width[1])


@pytest.mark.parametrize(
    ("mean", "lo", "hi", "higher", "want"),
    [
        (-1, -2, -0.5, False, "better"),
        (-1, -2, -0.5, True, "worse"),
        (1, 0.5, 2, True, "better"),
        (1, -0.1, 2, True, "unclear"),
    ],
)
def test_verdict(mean, lo, hi, higher, want):
    assert verdict({"mean_difference": mean, "ci_low": lo, "ci_high": hi}, higher) == want
