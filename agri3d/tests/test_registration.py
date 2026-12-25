import json

import numpy as np
import pytest

from agri3d.calibrate import calibrate, errors
from agri3d.config import CONFIG, RESULTS_DIR
from agri3d.evaluate_registration import (
    choose_tiles,
    edge_band,
    evaluate_pair,
    pair_row,
    summarise,
    wilson,
)
from agri3d.register import (
    _at_scale,
    _from_scale,
    calibrated_homography,
    edge_agreement,
    mutual_information,
    plausible,
    register,
    warp_to_rgb,
)
from agri3d.rgb2nir.datasets import Tile
from agri3d.synthetic import (
    apply_h,
    checkerboard_views,
    crop_pair,
    marker_grid,
    rig,
    warped_tile_pair,
)

CFG = CONFIG.registration


@pytest.fixture(scope="module")
def pair():
    return crop_pair("t", 1)


def _err(h, p):
    q = marker_grid(p.nir.shape[1], p.nir.shape[0], 5)
    return np.median(np.linalg.norm(apply_h(h, q) - apply_h(p.h_true, q), axis=1))


def test_scene_is_reproducible_and_misaligned(pair):
    again = crop_pair("t", 1)
    assert np.array_equal(pair.rgb, again.rgb) and np.array_equal(pair.nir, again.nir)
    assert _err(np.eye(3), pair) > 5


def test_true_homography_aligns_the_scene(pair):
    def gap(h):
        w = warp_to_rgb(pair.nir, h, pair.nir.shape)
        return np.nanmean(np.abs(w - pair.nir_true)[60:-60, 60:-60])

    assert gap(pair.h_true) < 0.5 * gap(np.eye(3))


def test_warped_tile_truth_is_exact_for_a_smooth_image():
    y, x = np.mgrid[0:512, 0:512] / 512
    nir = (0.5 + 0.2 * np.sin(9 * x) * np.cos(7 * y)).astype(np.float32)
    t = Tile("F_0", np.dstack([nir] * 3), nir, np.ones((512, 512), bool))
    p = warped_tile_pair(t, 3)
    back = warp_to_rgb(p.nir, p.h_true, p.nir.shape)
    assert np.nanmean(np.abs(back - p.nir_true)) < 0.006  # noise level


@pytest.mark.parametrize("method", ["sift", "ecc", "mi"])
def test_methods_recover_a_known_shift(pair, method):
    # same band, so every method should succeed; tests the maths, not the cross-band difficulty
    shift = np.array([[1, 0, 9.0], [0, 1, -6.0], [0, 0, 1]])
    base = pair.rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    moved = warp_to_rgb(base, np.linalg.inv(shift), base.shape, fill=float(base.mean()))
    h = register(pair.rgb, moved, method)
    q = marker_grid(640, 480, 5)
    assert np.median(np.linalg.norm(apply_h(h, q) - apply_h(shift, q), axis=1)) < 0.5


def test_mi_aligns_a_cross_band_scene(pair):
    assert _err(register(pair.rgb, pair.nir, "mi"), pair) < 1


def test_no_texture_is_reported_as_failure():
    flat = np.full((120, 160), 0.5, np.float32)
    assert register(np.dstack([flat] * 3), flat, "sift") is None


def test_size_mismatch_is_rejected():
    with pytest.raises(ValueError):
        register(np.zeros((10, 10, 3), np.float32), np.zeros((10, 12), np.float32), "sift")


def test_plausible_rejects_bad_homographies():
    assert plausible(np.eye(3), 640, 480, CFG)
    assert not plausible(None, 640, 480, CFG)
    assert not plausible(np.diag([3.0, 3.0, 1.0]), 640, 480, CFG)
    assert not plausible(np.array([[1, 0, 0], [0, 1, 0], [-0.01, 0, 1.0]]), 640, 480, CFG)


def test_scale_round_trip(pair):
    assert np.allclose(_from_scale(_at_scale(pair.h_true, 4), 4), pair.h_true)


def test_mutual_information_is_higher_when_related():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 8, 5000)
    seen = np.ones(5000, bool)
    # inverted contrast still counts as related
    assert mutual_information(a, 7 - a, seen, 8) == pytest.approx(2)
    assert mutual_information(a, rng.permutation(a), seen, 8) < 1.01


def test_edge_agreement_prefers_the_true_alignment(pair):
    good = edge_agreement(pair.rgb, pair.nir, pair.h_true)
    assert good > edge_agreement(pair.rgb, pair.nir, np.eye(3))


def test_calibration_recovers_the_rig():
    rgb, nir, truth = checkerboard_views(5)
    e = errors(calibrate(rgb, nir, CONFIG.synthetic.board, CONFIG.synthetic.square_m), truth)
    assert e["rgb_focal_error_pct"] < 0.3 and e["nir_focal_error_pct"] < 0.3
    assert e["rotation_error_deg"] < 0.15 and e["baseline_error_mm"] < 1.5


def test_calibration_needs_enough_views():
    rgb, nir, _ = checkerboard_views(5)
    with pytest.raises(ValueError):
        calibrate(rgb[:3], nir[:3], CONFIG.synthetic.board, CONFIG.synthetic.square_m)


def test_calibrated_homography_with_true_rig(pair):
    k_rgb, k_nir, r, t = rig()
    h = calibrated_homography({"k_rgb": k_rgb, "k_nir": k_nir, "r": r, "t": t}, pair.altitude_m)
    assert _err(h, pair) < 1


def test_failure_counts_as_unaligned(pair):
    all_px = np.ones(pair.nir.shape, bool)
    bad = pair_row(pair, None, all_px, all_px)
    raw = pair_row(pair, np.eye(3), all_px, all_px)
    assert bad["failed"] and bad["marker_errors_px"] == raw["marker_errors_px"]


def test_edge_band_follows_the_boundary():
    x = np.full((40, 40), 0.0)
    x[:, 20:] = 0.8
    band = edge_band(x, 3)
    assert band[:, 18:21].all() and not band[:, :12].any() and not band[:, 30:].any()


def test_evaluate_and_summarise(pair, monkeypatch):
    monkeypatch.setattr("agri3d.evaluate_registration.METHODS", {"mi": None})
    r = evaluate_pair(pair, None)
    assert set(r) == {"none", "mi", "perfect"}
    s = summarise([r["mi"], r["mi"]])
    assert s["success_share"] == 1 and s["wrong_but_not_reported_share"] == 0
    n = summarise([r["none"]])
    assert n["success_share"] == 0 and n["ndvi_mae_edges"] > s["ndvi_mae_edges"]


def test_wilson_interval_is_not_certain_at_the_extremes():
    lo, hi = wilson(60, 60)
    assert 0.9 < lo < 0.97 and hi == pytest.approx(1)
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)


def test_choose_tiles_one_valid_tile_per_field():
    def loader(name):
        ok = not name.endswith("bad")
        z = np.zeros((512, 512), np.float32)
        return Tile(name, z, z, np.full((512, 512), ok))

    got = choose_tiles(["A_1", "A_bad", "B_bad", "C_1", "C_2"], 5, 0, loader)
    assert sorted(t.split("_")[0] for t in got) == ["A", "C"]


def test_own_photo_results_are_marked_unmeasured():
    assert json.loads((RESULTS_DIR / "rgb2nir_own_data.json").read_text())["measured"] is False
