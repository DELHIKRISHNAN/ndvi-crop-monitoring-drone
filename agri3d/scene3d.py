"""Simulated drone photos of a plot with known 3D shape, camera positions and markers.

python -m agri3d.scene3d --seed 42 --out agri3d/data/raw/sim_flight

The ground is a height map with raised plants, so leaves have no undersides and plant sides are
smeared. Frame: metres, x along the plot's longest side, y across it, z up.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from agri3d.config import CONFIG, RAW_DIR, FlightConfig, SfmConfig
from agri3d.flight_plan import geometry, grid_lines, photo_positions, to_latlon, to_local
from agri3d.seeding import save_run_config, set_seed
from agri3d.synthetic import _smooth_noise, _textures


@dataclass
class Scene:
    height: np.ndarray  # (H, W) float32 metres
    ground: np.ndarray  # same without plants
    colour: np.ndarray  # (H, W, 3) float32 reflectance with shading
    origin: np.ndarray  # world x, y of texture pixel (0, 0)
    res: float
    markers: np.ndarray  # (n, 3)
    plot: np.ndarray  # (k, 2) corners

    def sample(self, img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        u = ((x - self.origin[0]) / self.res).astype(np.float32)
        v = ((y - self.origin[1]) / self.res).astype(np.float32)
        return cv2.remap(img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    def height_at(self, xy: np.ndarray, ground: bool = False) -> np.ndarray:
        img = self.ground if ground else self.height
        # cv2.remap wants an image-shaped map no longer than 32767
        return np.concatenate(
            [self.sample(img, c[:, :1], c[:, 1:])[:, 0] for c in _chunks(np.asarray(xy, float))]
        )


def _chunks(a: np.ndarray, n: int = 30000):
    return [a[i : i + n] for i in range(0, max(len(a), 1), n)]


def plot_polygon(flight: FlightConfig = CONFIG.flight) -> np.ndarray:
    """Plot corners in metres, longest side along x, centred on zero."""
    c = np.asarray(flight.corners, float)
    p = to_local(c, c.mean(0))
    side = np.roll(p, -1, axis=0) - p
    d = side[np.argmax(np.linalg.norm(side, axis=1))]
    a = math.atan2(d[1], d[0])
    return p @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def make_scene(seed: int, cfg: SfmConfig = CONFIG.sfm) -> Scene:
    rng = np.random.default_rng([seed, 501])
    plot = plot_polygon()
    lo, hi = plot.min(0) - cfg.margin_m, plot.max(0) + cfg.margin_m
    res = cfg.texture_m
    shape = (int((hi[1] - lo[1]) / res), int((hi[0] - lo[0]) / res))
    soil, canopy, opacity = _textures(rng, shape, res)
    ground = cfg.terrain_m * _smooth_noise(rng, shape, 6 / res)
    ground += 0.015 * _smooth_noise(rng, shape, 0.08 / res)  # clods

    # markers near the corners and in the middle, on cleared ground
    x0, y0, x1, y1 = *plot.min(0), *plot.max(0)
    spots = [[x0 + 2, y0 + 2], [x1 - 2, y0 + 2], [x1 - 2, y1 - 2], [x0 + 2, y1 - 2], [0, 0]]
    spots = np.array(spots) + rng.uniform(-0.8, 0.8, (5, 2))
    gy, gx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    boards = []
    for s in spots:
        u, v = (s - lo) / res
        r = np.hypot(gx - u, gy - v) * res
        opacity *= np.clip((r - 0.8) / 0.2, 0, 1)
        flat = np.clip((r - 0.3) / 0.3, 0, 1)
        level = ground[int(v), int(u)]
        ground = ground * flat + level * (1 - flat)
        dx, dy = gx - u, gy - v
        half = cfg.marker_size_m / 2 / res
        boards.append(((abs(dx) <= half) & (abs(dy) <= half), (dx > 0) ^ (dy > 0)))
    plants = cv2.GaussianBlur(opacity, (0, 0), 0.02 / res)
    leaf = 1 + 0.15 * _smooth_noise(rng, shape, 0.05 / res)
    height = (ground + cfg.canopy_m * plants * leaf).astype(np.float32)

    a = opacity[..., None]
    colour = soil[..., :3] * (1 - a) + canopy[..., :3] * a
    sy, sx = np.gradient(cv2.GaussianBlur(height, (0, 0), 1.0), res)
    sun = np.array([0.35, 0.25, 0.9]) / np.linalg.norm([0.35, 0.25, 0.9])
    light = (-sx * sun[0] - sy * sun[1] + sun[2]) / np.sqrt(sx**2 + sy**2 + 1)
    colour = colour * (0.35 + 0.65 * np.clip(light, 0, 1))[..., None]
    for inside, white in boards:
        colour[inside] = np.where(white[inside], 0.75, 0.03)[:, None]
    scene = Scene(
        height,
        ground.astype(np.float32),
        colour.astype(np.float32),
        lo,
        res,
        np.zeros((5, 3)),
        plot,
    )
    scene.markers = np.column_stack([spots, scene.height_at(spots)])
    return scene


def intrinsics(cfg: SfmConfig, flight: FlightConfig = CONFIG.flight, true: bool = True):
    """(K, distortion). true=False gives what a data sheet says."""
    w, h = cfg.image_px
    f = w / 2 / math.tan(math.radians(flight.hfov_deg / 2)) * (1 + cfg.focal_error * true)
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    return k, np.array([*cfg.distortion, 0, 0, 0]) * true


def camera_rotation(heading: float, tilt: float, extra=(0.0, 0.0, 0.0)) -> np.ndarray:
    """World-to-camera rotation. heading: radians from +x; tilt: radians forward from down."""
    f = np.array([math.cos(heading), math.sin(heading), 0])
    look = math.cos(tilt) * np.array([0, 0, -1.0]) + math.sin(tilt) * f
    right = np.array([f[1], -f[0], 0])
    r = np.stack([right, np.cross(look, right), look])
    return cv2.Rodrigues(np.asarray(extra, float))[0] @ r


def flight_poses(tilt_deg: float, across: bool, rng, cfg: SfmConfig, flight=CONFIG.flight):
    """[(R, centre)] for a planned flight, with wind disturbing position and attitude."""
    geo = geometry(flight, tilt_deg)
    extend = geo["photo_spacing_m"] + geo["look_ahead_m"]
    out = []
    for line in grid_lines(plot_polygon(flight), geo["line_spacing_m"], extend, across):
        d = line[1] - line[0]
        for p in photo_positions(line[None], geo["photo_spacing_m"]):
            c = np.array([*p, flight.altitude_m]) + rng.normal(0, cfg.position_noise_m, 3)
            shake = np.radians(rng.normal(0, cfg.attitude_noise_deg, 3))
            out.append((camera_rotation(math.atan2(d[1], d[0]), math.radians(tilt_deg), shake), c))
    return out


def rays(cfg: SfmConfig, k: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """(H, W, 3) camera-frame viewing directions with z = 1. Pixel centres are at +0.5."""
    w, h = cfg.image_px
    grid = np.stack(np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5), -1).reshape(-1, 1, 2)
    xy = cv2.undistortPoints(grid, k, dist).reshape(h, w, 2)
    return np.dstack([xy, np.ones((h, w))])


def cast(scene: Scene, r: np.ndarray, c: np.ndarray, cam_rays: np.ndarray, steps: int = 56):
    """World (x, y) where each ray first meets the surface, and its depth along the axis."""
    d = (cam_rays @ r).astype(np.float32)
    if d[..., 2].max() >= -0.05:
        raise ValueError("camera sees the horizon")
    top, bottom = float(scene.height.max()) + 0.01, float(scene.height.min()) - 0.01
    t0, t1 = (top - c[2]) / d[..., 2], (bottom - c[2]) / d[..., 2]
    lo, hi = t0.copy(), t1.copy()
    found = np.zeros(t0.shape, bool)

    def above(t):
        x, y = c[0] + t * d[..., 0], c[1] + t * d[..., 1]
        h = scene.sample(scene.height, x, y)
        return c[2] + t * d[..., 2] > h

    for i in range(1, steps + 1):
        t = t0 + (t1 - t0) * (i / steps)
        hit = ~above(t) & ~found
        hi[hit] = t[hit]
        found |= hit
        lo[~found] = t[~found]
    for _ in range(6):
        mid = (lo + hi) / 2
        up = above(mid)
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    t = (lo + hi) / 2
    return c[0] + t * d[..., 0], c[1] + t * d[..., 1], t  # rays have z = 1, so t is the depth


def project(k, dist, r, c, pts) -> tuple[np.ndarray, np.ndarray]:
    """(pixels, depth). Uses COLMAP's convention: the first pixel's centre is (0.5, 0.5)."""
    pts = np.atleast_2d(np.asarray(pts, float))
    px = cv2.projectPoints(pts, cv2.Rodrigues(r)[0], -r @ c, k, dist)[0].reshape(-1, 2)
    return px, ((pts - c) @ r.T)[:, 2]


def _dms(v: float):
    v = abs(v)
    d, m = int(v), int(v % 1 * 60)
    return (float(d), float(m), round((v - d - m / 60) * 3600, 5))


def gps_exif(lat: float, lon: float, alt: float) -> Image.Exif:
    e = Image.Exif()
    e.get_ifd(0x8825).update(
        {
            1: "N" if lat >= 0 else "S",
            2: _dms(lat),
            3: "E" if lon >= 0 else "W",
            4: _dms(lon),
            5: b"\x00" if alt >= 0 else b"\x01",
            6: round(abs(alt), 3),
        }
    )
    return e


_STATE: dict = {}


def _init(seed: int, cfg: SfmConfig) -> None:
    cv2.setNumThreads(1)
    k, dist = intrinsics(cfg)
    _STATE.update(scene=make_scene(seed, cfg), rays=rays(cfg, k, dist), cam=(k, dist), cfg=cfg)


def _render(job) -> dict:
    name, r, c, latlonalt, seed, path = job
    scene, cfg, (k, dist) = _STATE["scene"], _STATE["cfg"], _STATE["cam"]
    rng = np.random.default_rng(seed)
    x, y, depth = cast(scene, r, c, _STATE["rays"])
    img = cv2.GaussianBlur(scene.sample(scene.colour, x, y), (0, 0), 0.6)
    img = np.clip(img * 1.5 + rng.normal(0, cfg.image_noise, img.shape), 0, 1)
    Image.fromarray((255 * img ** (1 / 2.2)).round().astype(np.uint8)).save(
        path, quality=95, exif=gps_exif(*latlonalt)
    )
    px, dz = project(k, dist, r, c, scene.markers)
    w, h = cfg.image_px
    seen = {}
    for i, (u, v) in enumerate(px):
        if 12 < u < w - 12 and 12 < v < h - 12 and abs(depth[int(v), int(u)] - dz[i]) < 0.1:
            seen[f"m{i + 1}"] = [float(u), float(v)]
    return {"name": name, "r": r.tolist(), "c": c.tolist(), "markers": seen}


def write_csv(path: Path, header: list[str], rows) -> None:
    with path.open("w", newline="") as f:
        csv.writer(f).writerows([header, *rows])


def simulate_flight(seed: int, out: Path, cfg: SfmConfig = CONFIG.sfm, workers: int = 4) -> dict:
    """Write images/, markers.csv (survey), clicks.csv and truth.json. Returns the truth."""
    rng = np.random.default_rng([seed, 502])
    flight = CONFIG.flight
    (out / "images").mkdir(parents=True, exist_ok=True)
    origin = np.mean(flight.corners, axis=0)
    jobs = []
    for kind, tilt, across in (("nadir", 0.0, False), ("oblique", flight.oblique_deg, True)):
        for i, (r, c) in enumerate(flight_poses(tilt, across, rng, cfg)):
            sh, sv = cfg.gps_noise_m
            seen = c + rng.normal(0, [sh, sh, sv])
            lat, lon = to_latlon(seen[:2], origin)[0]
            name = f"{kind}_{i:03d}.jpg"
            place = (lat, lon, seen[2])
            jobs.append((name, r, c, place, [seed, 503, len(jobs)], out / "images" / name))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(seed, cfg)) as ex:
        photos = list(ex.map(_render, jobs))
    scene = make_scene(seed, cfg)
    k, dist = intrinsics(cfg)
    clicks = []
    for m in range(len(scene.markers)):
        for kind in ("nadir", "oblique"):  # a person would click a few photos of each flight
            views = [
                p for p in photos if p["name"].startswith(kind) and f"m{m + 1}" in p["markers"]
            ]
            n = min(len(views), cfg.clicks_per_marker)
            for j in rng.choice(len(views), n, replace=False) if n else []:
                u, v = np.array(views[j]["markers"][f"m{m + 1}"]) + rng.normal(
                    0, cfg.click_noise_px, 2
                )
                clicks.append([views[j]["name"], f"m{m + 1}", round(u, 2), round(v, 2)])
    survey = scene.markers + rng.normal(0, cfg.marker_survey_m, scene.markers.shape)
    write_csv(
        out / "markers.csv",
        ["marker", "x", "y", "z"],
        [[f"m{i + 1}", *np.round(p, 4)] for i, p in enumerate(survey)],
    )
    write_csv(out / "clicks.csv", ["image", "marker", "px", "py"], clicks)
    truth = {
        "synthetic": True,
        "seed": seed,
        "k": k.tolist(),
        "distortion": dist.tolist(),
        "markers": scene.markers.tolist(),
        "photos": photos,
        "gps_xyz": {j[0]: _gps_xyz(j[3], origin) for j in jobs},
    }
    (out / "truth.json").write_text(json.dumps(truth))
    return truth


def _gps_xyz(place, origin) -> list[float]:
    return [*map(float, to_local(place[:2], origin)[0]), float(place[2])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--out", type=Path, default=RAW_DIR / "sim_flight")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    set_seed(a.seed)
    save_run_config("scene3d.py", CONFIG.to_dict(), {"seed_used": a.seed})
    t = simulate_flight(a.seed, a.out, workers=a.workers)
    print(f"{len(t['photos'])} simulated photos in {a.out}")


if __name__ == "__main__":
    main()
