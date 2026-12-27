import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from agri3d.config import AGRI3D_DIR, CONFIG, RESULTS_DIR
from agri3d.evaluate_sfm import _flatten, summarise, surface_error
from agri3d.scene3d import (
    _init,
    _render,
    camera_rotation,
    cast,
    gps_exif,
    intrinsics,
    make_scene,
    project,
    rays,
    write_csv,
)
from agri3d.sfm import (
    apply_similarity,
    camera_centres,
    error_summary,
    leave_one_out,
    model_summary,
    place_with_markers,
    read_clicks,
    read_markers,
    reconstruct,
    similarity,
    transform,
    triangulate,
)

CFG = replace(CONFIG.sfm, image_px=(640, 360), texture_m=0.03, margin_m=6.0, focal_error=0.0)


@pytest.fixture(scope="module")
def scene():
    return make_scene(5, CFG)


def _random_sim(rng):
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    q *= np.sign(np.linalg.det(q))
    return rng.uniform(0.2, 5), q, rng.normal(size=3) * 10


def test_similarity_recovers_a_known_transform():
    rng = np.random.default_rng(0)
    p, sim = rng.normal(size=(6, 3)), _random_sim(rng)
    s, r, t = similarity(p, apply_similarity(sim, p))
    assert s == pytest.approx(sim[0]) and np.allclose(r, sim[1]) and np.allclose(t, sim[2])


def test_similarity_never_mirrors_and_rejects_lines():
    p = np.random.default_rng(1).normal(size=(6, 3))
    assert np.linalg.det(similarity(p, p * [1, 1, -1])[1]) == pytest.approx(1)
    line = np.outer(np.arange(5.0), [1, 2, 3])
    with pytest.raises(ValueError):
        similarity(line, line)
    with pytest.raises(ValueError):
        similarity(p[:2], p[:2])


def test_triangulate():
    x = np.array([1.0, 2.0, 0.5])
    c = np.array([[0, 0, 10.0], [5, 0, 10], [0, 6, 9]])
    assert np.allclose(triangulate(c, x - c), x)
    with pytest.raises(ValueError):
        triangulate(c[:2], np.array([[0, 0, -1.0], [0, 0, -1.0]]))


def test_leave_one_out_exposes_a_bad_marker():
    p = np.array([[0, 0, 0], [20, 0, 0.2], [20, 12, 0], [0, 12, 0.1], [10, 6, 0.3]])
    bad = p.copy()
    bad[2, 2] += 0.5
    fit = error_summary(apply_similarity(similarity(p, bad), p) - bad)
    out = leave_one_out(p, bad)
    assert np.linalg.norm(out, axis=1).argmax() == 2
    assert error_summary(out)["rmse_3d_m"] > 2 * fit["rmse_3d_m"]


def test_error_summary():
    e = error_summary(np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 5.0]]))
    assert e["rmse_3d_m"] == 5 and e["max_3d_m"] == 5
    assert e["rmse_horizontal_m"] == pytest.approx(np.sqrt(12.5)) == e["rmse_vertical_m"]


def test_camera_rotation_looks_the_right_way():
    r = camera_rotation(0.0, np.radians(35))
    assert np.linalg.det(r) == pytest.approx(1)
    assert np.allclose(r[2], [np.sin(np.radians(35)), 0, -np.cos(np.radians(35))])
    assert np.allclose(camera_rotation(0, 0)[1], [-1, 0, 0])  # image bottom points backwards


@pytest.mark.parametrize("tilt", [0, 35])
def test_rendered_pixels_project_back_to_themselves(scene, tilt):
    k, dist = intrinsics(CFG)
    r, c = camera_rotation(0.4, np.radians(tilt), (0.02, -0.03, 0.01)), np.array([1.0, -2.0, 10.0])
    x, y, depth = cast(scene, r, c, rays(CFG, k, dist))
    z = scene.sample(scene.height, x, y)
    pts = np.dstack([x, y, z])[::9, ::9].reshape(-1, 3)
    grid = np.stack(np.meshgrid(np.arange(640) + 0.5, np.arange(360) + 0.5), -1)[::9, ::9]
    px, dz = project(k, dist, r, c, pts)
    assert np.percentile(np.abs(px - grid.reshape(-1, 2)), 95) < 0.3
    assert np.allclose(dz, depth[::9, ::9].ravel(), atol=0.05)


def test_scene_markers_sit_on_flat_ground(scene):
    assert scene.markers.shape == (5, 3)
    near = scene.markers[:, :2] + 0.1
    assert np.allclose(scene.height_at(near), scene.markers[:, 2], atol=0.01)
    assert scene.height.max() - scene.height.min() > CFG.canopy_m


def test_surface_error(scene):
    rng = np.random.default_rng(0)
    xy = rng.uniform(scene.plot.min(0), scene.plot.max(0), (500, 2))
    z = scene.height_at(xy)
    e = surface_error(np.column_stack([xy, z + 0.1]), scene)
    assert e["median_abs_m"] == pytest.approx(0.1, abs=1e-5)
    assert e["bare_ground_median_signed_m"] == pytest.approx(0.1, abs=1e-5)
    outside = np.column_stack([xy + 1000, z])
    assert surface_error(np.vstack([outside, np.column_stack([xy, z])]), scene)["n_points"] == 500


def test_gps_exif_round_trip(tmp_path):
    Image.new("RGB", (4, 4)).save(tmp_path / "a.jpg", exif=gps_exif(-10.5123456, 30.25, 12.5))
    gps = Image.open(tmp_path / "a.jpg").getexif().get_ifd(0x8825)
    d, m, s = map(float, gps[2])
    assert gps[1] == "S" and d + m / 60 + s / 3600 == pytest.approx(10.5123456, abs=1e-7)
    assert float(gps[6]) == 12.5


def test_csv_readers(tmp_path):
    write_csv(tmp_path / "m.csv", ["marker", "x", "y", "z"], [["m1", 1, 2, 3]])
    write_csv(tmp_path / "c.csv", ["image", "marker", "px", "py"], [["a", "m1", 4, 5]])
    assert np.array_equal(read_markers(tmp_path / "m.csv")["m1"], [1, 2, 3])
    assert read_clicks(tmp_path / "c.csv") == {"m1": [("a", 4.0, 5.0)]}


def test_colmap_end_to_end_on_a_small_flight(tmp_path):
    pytest.importorskip("pycolmap")
    _init(5, CFG)
    from agri3d.scene3d import _STATE

    markers = _STATE["scene"].markers
    (tmp_path / "images").mkdir()
    rng = np.random.default_rng(0)
    clicks: dict = {}
    truth = {}
    poses = [(x, y, t) for t in (0, 30) for y in (-3.5, 0, 3.5) for x in (-8, -5, -2, 1, 4, 7)]
    for i, (x, y, tilt) in enumerate(poses):
        c = np.array([x - 5 * (tilt > 0), y, 10.0]) + rng.normal(0, 0.2, 3)
        name = f"p{i:02d}.jpg"
        job = (name, camera_rotation(0, np.radians(tilt)), c)
        lat, lon = c[1] / 110574, c[0] / 111320  # near 0, 0
        out = _render((*job, (lat, lon, c[2]), i, tmp_path / "images" / name))
        truth[name] = c
        for m, px in out["markers"].items():
            clicks.setdefault(m, []).append((name, *px))
    focal = intrinsics(CFG)[0][0, 0]
    rec = reconstruct(tmp_path / "images", tmp_path / "sfm", focal, seed=0, cfg=CFG)
    s = model_summary(rec, len(poses))
    assert s["photos_registered"] == len(poses) and s["mean_reprojection_error_px"] < 1
    # a wrong click must be dropped, not spoil the marker
    clicks["m5"][0] = (clicks["m5"][0][0], 5.0, 5.0)
    sim, report = place_with_markers(rec, clicks, {f"m{i + 1}": p for i, p in enumerate(markers)})
    assert len(report["markers"]) >= 4 and report["left_out"]["rmse_3d_m"] < 0.15
    transform(rec, sim)
    est = camera_centres(rec)
    assert np.median([np.linalg.norm(est[n] - truth[n]) for n in est]) < 0.4
    # same photos and seed: exactly the same model
    few = sorted(truth)[:12]
    a, b = (
        reconstruct(tmp_path / "images", tmp_path / d, focal, few, seed=0, cfg=CFG) for d in "ab"
    )
    assert a.num_points3D() == b.num_points3D() > 100
    ca, cb = camera_centres(a), camera_centres(b)
    assert ca.keys() == cb.keys() and all(np.array_equal(ca[n], cb[n]) for n in ca)
    with pytest.raises(FileExistsError):
        reconstruct(tmp_path / "images", tmp_path / "sfm", focal, cfg=CFG)


def test_summarise():
    assert _flatten({"a": {"b": 1}, "c": 2}) == {"a.b": 1, "c": 2}
    s = summarise([{"nadir": {"x": 1.0}}, {"nadir": {"x": 3.0}}])
    assert s["nadir"]["x"] == {"mean": 2.0, "min": 1.0, "max": 3.0}


def test_published_results_are_honest():
    d = json.loads((RESULTS_DIR / "sfm_metrics.json").read_text())
    assert d["synthetic"] is True and d["own_flights"]["measured"] is False


def test_notebook_is_valid_and_has_no_saved_output():
    nb = json.loads((AGRI3D_DIR / "notebooks" / "gsplat.ipynb").read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] for c in code)
    text = "".join("".join(c["source"]) for c in code)
    for script in ("scene3d", "sfm", "splat", "dense"):
        assert f"python -m agri3d.{script}" in text and (AGRI3D_DIR / f"{script}.py").exists()
