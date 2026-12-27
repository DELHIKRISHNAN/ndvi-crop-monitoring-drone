import json
import sys
from dataclasses import replace

import cv2
import numpy as np
import pytest

from agri3d import radiometry
from agri3d.config import CONFIG, RESULTS_DIR
from agri3d.evaluate_radiometry import STAGES, Sensor, simulate, summarise, true_vignette
from agri3d.radiometry import (
    Vignette,
    bayer_band,
    fit_empirical_line,
    fit_vignette,
    line_at,
    panel_brightness,
    panel_drift,
    read_band,
    to_reflectance,
)

SHAPE = (120, 160)


def test_vignette_recovers_an_off_centre_falloff():
    true = true_vignette(SHAPE, 0.4, 85, 55)
    rng = np.random.default_rng(0)
    est = fit_vignette([1000 * true + rng.normal(0, 5, SHAPE) for _ in range(5)]).image()
    assert np.abs(est / est.mean() / (true / true.mean()) - 1).max() < 0.02


def test_vignette_rejects_bad_input():
    with pytest.raises(ValueError):
        fit_vignette([])
    with pytest.raises(ValueError):
        fit_vignette([np.ones((60, 80)), np.ones((60, 90))])


def test_empirical_line():
    assert fit_empirical_line([100, 300, 500], [0.1, 0.3, 0.5]) == pytest.approx((0.001, 0))
    assert fit_empirical_line([200], [0.5]) == (0.0025, 0.0)
    for x, y in (([1, 1], [0.1, 0.5]), ([5, 1], [0.1, 0.5]), ([0], [0.5]), ([], [])):
        with pytest.raises(ValueError):
            fit_empirical_line(x, y)


def test_line_at_follows_the_light():
    # brightness = light * reflectance + 7, and the light halves during the flight
    before, after = (1 / 1000, -7 / 1000), (1 / 500, -7 / 500)
    assert line_at(before, after, 0) == pytest.approx(before)
    assert line_at(before, after, 1) == pytest.approx(after)
    gain, offset = line_at(before, after, 0.5)
    assert gain * (750 * 0.3 + 7) + offset == pytest.approx(0.3)
    assert panel_drift(before, after) == pytest.approx(0.5)


def test_full_correction_returns_the_reflectance():
    vig = Vignette(80, 60, (-0.3, 0.0, 0.0), SHAPE)
    rho = np.tile(np.linspace(0.05, 0.6, SHAPE[1]), (SHAPE[0], 1))
    out = to_reflectance((800 * rho + 12) * vig.image(), (1 / 800, -12 / 800), vig)
    assert np.allclose(out, rho, atol=1e-5)


def test_panel_checks():
    img = np.full(SHAPE, 500.0)
    assert panel_brightness(img, [10, 10, 30, 30], 1000) == 500
    with pytest.raises(ValueError, match="outside"):
        panel_brightness(img, [500, 500, 600, 600])
    with pytest.raises(ValueError, match="overexposed"):
        panel_brightness(img, [10, 10, 30, 30], 505)


def test_bayer_band():
    colours = np.tile([[2, 1], [3, 0]], (2, 2))  # BGGR, as on the Pi camera
    mosaic = np.where(colours == 0, 90, 10)
    assert np.array_equal(bayer_band(mosaic, colours, "red"), np.full((2, 2), 90.0))
    assert np.array_equal(bayer_band(mosaic, colours, "nir"), np.full((2, 2), 30.0))
    with pytest.raises(ValueError):
        bayer_band(mosaic, np.ones_like(colours), "red")


def test_read_band_refuses_8_bit(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.full((8, 8), 100, np.uint8))
    with pytest.raises(ValueError, match="8-bit"):
        read_band(tmp_path / "a.png", "red", 0)
    colour = np.zeros((8, 8, 3), np.uint16)
    colour[..., 2] = 900
    cv2.imwrite(str(tmp_path / "b.png"), colour)
    assert (read_band(tmp_path / "b.png", "red", 64)[0] == 836).all()


def test_command_line_end_to_end(tmp_path, monkeypatch):
    vig = true_vignette(SHAPE, 0.3, 82, 58)

    def save(path, rho, light):
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), np.round(rho * light * 40000 * vig + 64).astype(np.uint16))

    for i in range(3):
        save(tmp_path / "flats" / f"{i}.png", np.full(SHAPE, 0.7), 1)
    panels = np.full(SHAPE, 0.1)
    panels[40:80, 20:60], panels[40:80, 100:140] = 0.05, 0.5
    boxes = [{"box": [25, 45, 55, 75], "reflectance": 0.05}]
    boxes += [{"box": [105, 45, 135, 75], "reflectance": 0.5}]
    for name, light in (("before", 1.0), ("after", 0.8)):
        save(tmp_path / f"{name}.png", panels, light)
        rows = [{**b, "file": f"{name}.png"} for b in boxes]
        (tmp_path / f"{name}.json").write_text(json.dumps(rows))
    for name, light in (("f1", 1.0), ("f2", 0.9), ("f3", 0.8)):
        save(tmp_path / "frames" / f"{name}.png", np.full(SHAPE, 0.3), light)
    out = tmp_path / "out"
    args = f"x --band red --black 64 --flats {tmp_path / 'flats'} --frames {tmp_path / 'frames'}"
    args += f" --panels {tmp_path / 'before.json'} --panels-after {tmp_path / 'after.json'}"
    monkeypatch.setattr(sys, "argv", [*args.split(), "--out", str(out)])
    radiometry.main()
    for name in ("f1", "f2", "f3"):
        assert np.allclose(np.load(out / f"{name}_red.npy"), 0.3, atol=0.006)


def test_sensor_removes_black_level_and_clips():
    cfg = CONFIG.radiometry
    s = Sensor(np.ones((50, 50)), 1.0, cfg)
    rng = np.random.default_rng(0)
    assert abs(s.photo(np.zeros((50, 50)), 1, rng).mean()) < 0.1
    assert s.photo(np.full((50, 50), 0.5), 1, rng).mean() == pytest.approx(s.full / 2, rel=0.01)
    assert s.photo(np.full((50, 50), 9.0), 1, rng).max() == s.full


def test_correction_makes_flights_agree():
    cfg = replace(CONFIG.radiometry, metres_per_px=0.08, cell_px=2, n_flats=5)
    info, maps = simulate(3, cfg)
    st = info["stages"]
    assert set(st) == set(STAGES)
    assert st["both"]["between_flights_map"] < 0.3 * st["raw"]["between_flights_map"]
    assert st["both"]["error_vs_truth"] < st["panels"]["error_vs_truth"]
    assert maps["truth"].shape == maps["first"]["both"].shape
    s = summarise([info, info], 0)
    assert s["raw"]["class_change"]["minus_raw_ci95"] == [0, 0]


def test_own_flights_are_marked_unmeasured():
    d = json.loads((RESULTS_DIR / "radiometry_metrics.json").read_text())
    assert d["synthetic"] is True and d["own_flights"]["measured"] is False
