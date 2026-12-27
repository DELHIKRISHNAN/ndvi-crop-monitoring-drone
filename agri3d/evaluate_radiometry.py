"""Raw vs corrected NDVI for the same simulated plot on two flights.

python -m agri3d.evaluate_radiometry --seed 42
The crop does not change between the two flights, so any NDVI difference is camera or light.
Two simulated cameras follow the planned straight-down grid. Alignment and position are taken as
perfect, so this tests brightness only. Writes results/radiometry_metrics.json.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from agri3d.analysis.compare_models import field_bootstrap
from agri3d.config import CONFIG, RESULTS_DIR, RadiometryConfig
from agri3d.flight_plan import geometry, grid_lines, photo_positions, to_local
from agri3d.radiometry import (
    Vignette,
    fit_empirical_line,
    fit_vignette,
    line_at,
    panel_drift,
    to_reflectance,
)
from agri3d.rgb2nir.metrics import ndvi, stress_class
from agri3d.seeding import save_run_config, set_seed
from agri3d.synthetic import _textures

OUT = RESULTS_DIR / "radiometry_metrics.json"
STAGES = ("raw", "vignette", "panels", "both", "both_8bit", "both_auto_exposure")
RED, NIR = 0, 1


def true_vignette(shape, falloff: float, cx: float, cy: float) -> np.ndarray:
    """cos^4 falloff with a shifted centre: deliberately not the polynomial that is fitted."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    r2 = ((x - cx) ** 2 + (y - cy) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    return (1 / (1 + falloff * r2)) ** 2


@dataclass
class Sensor:
    vig: np.ndarray
    sensitivity: float
    cfg: RadiometryConfig

    @property
    def full(self) -> float:
        return 2**self.cfg.bits - 1 - self.cfg.black_level

    def photo(self, light: np.ndarray, exposure: float, rng) -> np.ndarray:
        """Black-subtracted raw counts. `light` is reflectance times illumination."""
        e = np.clip(light * self.vig * self.sensitivity * exposure, 0, None) * self.cfg.full_well
        e = e + rng.normal(0, 1, e.shape) * np.sqrt(e + self.cfg.read_noise**2)
        dn = np.round(e / self.cfg.full_well * self.full + self.cfg.black_level)
        return np.clip(dn, 0, 2**self.cfg.bits - 1) - self.cfg.black_level

    def encode(self, dn: np.ndarray) -> np.ndarray:
        """What an ordinary 8-bit photo stores: gamma-encoded, 0 to 255."""
        x = np.clip(dn / self.full, 0, 1)
        s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
        return np.round(255 * s)


def make_plot(seed: int, cfg: RadiometryConfig):
    """Reflectance (H, W, 2) of a simulated plot, photo centres in pixels, and photo size."""
    flight = CONFIG.flight
    corners = np.array(flight.corners)
    poly = to_local(corners, corners.mean(0))
    poly -= poly.min(0)
    geo = geometry(flight)
    lines = grid_lines(poly, geo["line_spacing_m"], geo["photo_spacing_m"])
    scale = flight.altitude_m / (flight.altitude_m - flight.canopy_top_m)  # ground footprint
    res = cfg.metres_per_px
    size = tuple(
        round(geo[k] * scale / res / 2) * 2 for k in ("footprint_along_m", "footprint_across_m")
    )
    pad = max(geo["footprint_across_m"], geo["footprint_along_m"]) + 2
    extent = poly.max(0) + 2 * pad
    rng = np.random.default_rng([seed, 401])
    # lines run along x (the longest side), so the wide image side is along y
    size = (size[1], size[0])
    soil, canopy, opacity = _textures(rng, (int(extent[1] / res), int(extent[0] / res)), res)
    a = opacity[..., None]
    rho = (soil * (1 - a) + canopy * a)[..., [0, 3]]
    centres = (photo_positions(lines, geo["photo_spacing_m"]) + pad) / res
    lo, hi = pad / res, (poly.max(0) + pad) / res
    inside = np.s_[int(lo) : int(hi[1]), int(lo) : int(hi[0])]
    return rho.astype(np.float32), centres, size, inside


def _cells(x: np.ndarray, n: int) -> np.ndarray:
    h, w = (s // n * n for s in x.shape)
    return x[:h, :w].reshape(h // n, n, w // n, n).mean((1, 3))


def fly(plot, sensors, vigs, panel_true, rng, cfg: RadiometryConfig) -> tuple[dict, float]:
    """One flight: {stage: NDVI map of the plot} and the light change the panels showed."""
    rho, centres, (ph, pw), inside = plot
    n = len(centres)
    ratio = rng.uniform(*cfg.nir_red_ratio)
    level = rng.uniform(*cfg.light_level)
    # slow random change of the light, zero at take-off, scaled to its typical size
    walk = np.cumsum(rng.normal(0, 1, (n + 2, 2)), 0) / np.sqrt(n / 2)
    drift = 1 + cfg.drift_common * walk[:, :1] + cfg.drift_band * walk * np.array([1, -1])
    light = level * np.array([1, ratio]) * np.clip(drift, 0.3, None)
    mean_rho = rho[inside].reshape(-1, 2).mean(0)

    known = np.array(cfg.panel_reflectance)
    exposure, lines = [], {}
    for b, s in enumerate(sensors):
        auto = cfg.auto_target / (mean_rho[b] * light[0, b] * s.sensitivity)
        ev = auto * max(0.3, 1 + rng.normal(0, cfg.exposure_spread))
        # keep the brightest panel below saturation, as the protocol asks
        top = panel_true[b].max() * light[[0, -1], b].max() * s.sensitivity
        exposure.append(min(ev, 0.9 / top))
        for when, li in (("before", light[0, b]), ("after", light[-1, b])):
            read = {"plain": [], "vig": [], "8bit": []}
            box = np.s_[ph // 2 - 15 : ph // 2 + 15, pw // 2 - 15 : pw // 2 + 15]
            for r in panel_true[b]:
                img = s.photo(np.full((ph, pw), r * li), exposure[b], rng)
                read["plain"].append(np.median(img[box]))
                read["vig"].append(np.median((img / vigs[b]["raw"].image())[box]))
                enc = s.encode(img) / vigs[b]["8bit"].image()
                read["8bit"].append(np.median(enc[box]))
            for k, v in read.items():
                lines[b, when, k] = fit_empirical_line(v, known)

    total = {k: np.zeros((*rho.shape[:2], 2), np.float32) for k in STAGES}
    count = np.zeros(rho.shape[:2], np.float32)
    jitter = rng.normal(0, cfg.position_jitter_m / cfg.metres_per_px, centres.shape)
    for i, (x, y) in enumerate(centres + jitter):
        y0 = int(np.clip(y - ph / 2, 0, rho.shape[0] - ph))
        x0 = int(np.clip(x - pw / 2, 0, rho.shape[1] - pw))
        cut = np.s_[y0 : y0 + ph, x0 : x0 + pw]
        count[cut] += 1
        share = (i + 1) / (n + 1)
        for b, s in enumerate(sensors):
            scene = rho[cut][..., b] * light[i + 1, b]
            img = s.photo(scene, exposure[b], rng)
            auto = s.photo(scene, cfg.auto_target / (scene.mean() * s.sensitivity), rng)

            def fix(x, kind, vig, b=b, share=share):
                line = line_at(lines[b, "before", kind], lines[b, "after", kind], share)
                return to_reflectance(x, line, vig)

            v = vigs[b]
            done = {
                "raw": img,
                "vignette": img / v["raw"].image(),
                "panels": fix(img, "plain", None),
                "both": fix(img, "vig", v["raw"]),
                "both_8bit": fix(s.encode(img), "8bit", v["8bit"]),
                "both_auto_exposure": fix(auto, "vig", v["raw"]),
            }
            for k, val in done.items():
                total[k][cut][..., b] += val.astype(np.float32)
    seen = np.maximum(count, 1)[..., None]
    if (count[inside] == 0).any():
        raise RuntimeError("the flight left holes in the plot")
    maps = {}
    for k, t in total.items():
        m = np.clip((t / seen)[inside], 0, None)
        maps[k] = ndvi(_cells(m[..., NIR], cfg.cell_px), _cells(m[..., RED], cfg.cell_px))
    change = max(panel_drift(lines[b, "before", "vig"], lines[b, "after", "vig"]) for b in (0, 1))
    return maps, change


def simulate(seed: int, cfg: RadiometryConfig = CONFIG.radiometry) -> tuple[dict, dict]:
    """One plot flown twice. Returns (numbers per stage, maps of the plot)."""
    rng = np.random.default_rng([seed, 402])
    plot = make_plot(seed, cfg)
    rho, _, shape, inside = plot
    sensors, vigs, fit_err = [], [], []
    for sens in (1.0, rng.uniform(0.3, 0.6)):  # the filtered NIR camera is less sensitive
        cx, cy = (np.array(shape[::-1]) - 1) / 2 + rng.normal(0, 0.02 * shape[0], 2)
        s = Sensor(true_vignette(shape, rng.uniform(0.2, 0.5), cx, cy), sens, cfg)
        flats = []
        for _ in range(cfg.n_flats):  # uneven light; the camera is turned between photos
            ang = rng.uniform(0, 2 * np.pi)
            y, x = np.mgrid[-1 : 1 : shape[0] * 1j, -1 : 1 : shape[1] * 1j]
            slope = 1 + cfg.flat_unevenness * (x * np.cos(ang) + y * np.sin(ang))
            flats.append(s.photo(0.6 * slope, 1 / sens, rng))
        v: dict[str, Vignette] = {
            "raw": fit_vignette(flats),
            "8bit": fit_vignette([s.encode(f) for f in flats]),
        }
        est = v["raw"].image()
        true = s.vig
        fit_err.append(np.abs(est / est.mean() / (true / true.mean()) - 1).max())
        sensors.append(s)
        vigs.append(v)
    # the panels are the same objects on both flights, so their error is shared
    known = np.array(cfg.panel_reflectance)
    panel_true = known * (1 + rng.normal(0, cfg.panel_error, (2, len(known))))
    (a, da), (b, db) = (fly(plot, sensors, vigs, panel_true, rng, cfg) for _ in range(2))
    truth = ndvi(
        _cells(rho[inside][..., NIR], cfg.cell_px), _cells(rho[inside][..., RED], cfg.cell_px)
    )
    rows = {}
    for k in STAGES:
        both = np.stack([a[k], b[k]])
        rows[k] = {
            "between_flights_mean": float(abs(a[k].mean() - b[k].mean())),
            "between_flights_map": float(np.abs(a[k] - b[k]).mean()),
            "class_change": float((stress_class(a[k]) != stress_class(b[k])).mean()),
            "error_vs_truth": float(np.abs(both - truth).mean()),
            "class_wrong": float((stress_class(both) != stress_class(truth)).mean()),
        }
    info = {
        "stages": rows,
        "vignette_fit_max_error": float(max(fit_err)),
        "panel_drift": float(max(da, db)),
    }
    return info, {"truth": truth, "first": a, "second": b}


def _job(seed: int) -> dict:
    cv2.setNumThreads(1)
    return simulate(seed)[0]


def summarise(rows: list[dict], seed: int) -> dict:
    out = {}
    pairs = np.arange(len(rows))
    raw = {k: np.array([r["stages"]["raw"][k] for r in rows]) for k in rows[0]["stages"]["raw"]}
    for s in STAGES:
        out[s] = {}
        for k in raw:
            v = np.array([r["stages"][s][k] for r in rows])
            ci = field_bootstrap(v, pairs, 10_000, seed)
            d = field_bootstrap(v - raw[k], pairs, 10_000, seed)
            out[s][k] = {
                "mean": float(v.mean()),
                "ci95": [ci["ci_low"], ci["ci_high"]],
                "minus_raw_ci95": [d["ci_low"], d["ci_high"]],
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--n-pairs", type=int, default=CONFIG.radiometry.n_flight_pairs)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    set_seed(a.seed)
    run_dir = save_run_config(
        "evaluate_radiometry.py", CONFIG.to_dict(), {"seed_used": a.seed, "n_pairs": a.n_pairs}
    )
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, [a.seed * 1000 + i for i in range(a.n_pairs)]))
    (run_dir / "per_pair.json").write_text(json.dumps(rows))
    res = {
        "synthetic": True,
        "seed": a.seed,
        "n_flight_pairs": a.n_pairs,
        "stages": summarise(rows, a.seed),
        "vignette_fit_max_error": float(max(r["vignette_fit_max_error"] for r in rows)),
        "own_flights": {"measured": False, "reason": "no flights with our own cameras yet"},
        "run_dir": run_dir.relative_to(RESULTS_DIR.parent).as_posix(),
    }
    OUT.write_text(json.dumps(res, indent=1))
    for s, r in res["stages"].items():
        print(f"{s:20}" + " | ".join(f"{k} {v['mean']:.3f}" for k, v in r.items()))
    print("largest vignette fit error", round(res["vignette_fit_max_error"], 4))


if __name__ == "__main__":
    main()
