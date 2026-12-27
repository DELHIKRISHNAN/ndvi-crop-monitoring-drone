"""Accuracy of the 3D reconstruction on simulated flights with known truth.

python -m agri3d.evaluate_sfm --seed 42
For each simulated plot, compares straight-down photos alone with straight-down plus oblique
photos, and ground markers with photo GPS. Writes results/sfm_metrics.json. Slow: COLMAP on a CPU.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from agri3d.config import CONFIG, RESULTS_DIR, SfmConfig
from agri3d.scene3d import Scene, intrinsics, make_scene, simulate_flight
from agri3d.seeding import save_run_config, set_seed
from agri3d.sfm import (
    apply_similarity,
    camera_centres,
    error_summary,
    marker_positions,
    model_summary,
    place_with_markers,
    read_clicks,
    read_markers,
    reconstruct,
    similarity,
)

OUT = RESULTS_DIR / "sfm_metrics.json"
FLIGHTS = {"nadir": ("nadir",), "nadir_oblique": ("nadir", "oblique")}


def surface_error(points: np.ndarray, scene: Scene) -> dict:
    """Height of model points minus the true surface below them, inside the plot."""
    lo, hi = scene.plot.min(0), scene.plot.max(0)
    p = points[((points[:, :2] > lo) & (points[:, :2] < hi)).all(1)]
    top = scene.height_at(p[:, :2])
    d = p[:, 2] - top
    # plant sides are steep, so a small sideways error looks like a large height error there
    bare = np.abs(top - scene.height_at(p[:, :2], ground=True)) < 0.01
    return {
        "bare_ground_median_abs_m": float(np.median(np.abs(d[bare]))),
        "bare_ground_median_signed_m": float(np.median(d[bare])),
        "n_points": len(p),
        "median_abs_m": float(np.median(np.abs(d))),
        "p90_abs_m": float(np.percentile(np.abs(d), 90)),
        "median_signed_m": float(np.median(d)),
    }


def compare(rec, truth: dict, clicks: dict, survey: dict, scene: Scene, n_photos: int) -> dict:
    """Errors against the truth when the model is placed with markers and with GPS."""
    est = camera_centres(rec)
    names = sorted(est)
    true_c = {p["name"]: p["c"] for p in truth["photos"]}
    est_c, real_c = np.array([est[n] for n in names]), np.array([true_c[n] for n in names])
    pts = np.array([p.xyz for p in rec.points3D.values()])
    sim, report = place_with_markers(rec, clicks, survey)
    gps_sim = similarity(est_c, np.array([truth["gps_xyz"][n] for n in names]))
    model_m = marker_positions(rec, clicks)
    ids = sorted(model_m)
    real_m = np.array([truth["markers"][int(i[1:]) - 1] for i in ids])
    m = np.array([model_m[i] for i in ids])
    k = np.array(truth["k"])
    cam = next(iter(rec.cameras.values()))
    out = {
        **model_summary(rec, n_photos),
        "markers_left_out": report["left_out"],
        "focal_error_pct": float(100 * abs(cam.focal_length / k[0, 0] - 1)),
        "with_markers": {
            "camera_position": error_summary(apply_similarity(sim, est_c) - real_c),
            "surface": surface_error(apply_similarity(sim, pts), scene),
            "scale_error_pct": _scale_error(est_c, real_c, sim[0]),
        },
        "with_gps_only": {
            "markers": error_summary(apply_similarity(gps_sim, m) - real_m),
            "camera_position": error_summary(apply_similarity(gps_sim, est_c) - real_c),
            "scale_error_pct": _scale_error(est_c, real_c, gps_sim[0]),
        },
    }
    return out


def _scale_error(est: np.ndarray, real: np.ndarray, scale: float) -> float:
    return float(100 * abs(scale / similarity(est, real)[0] - 1))


def evaluate_scene(seed: int, work: Path, cfg: SfmConfig = CONFIG.sfm, workers: int = 4) -> dict:
    truth = simulate_flight(seed, work, cfg, workers)
    scene = make_scene(seed, cfg)
    clicks, survey = read_clicks(work / "clicks.csv"), read_markers(work / "markers.csv")
    sheet_focal = intrinsics(cfg, true=False)[0][0, 0]
    out = {}
    for flight, kinds in FLIGHTS.items():
        names = [p["name"] for p in truth["photos"] if p["name"].startswith(kinds)]
        t0 = time.time()
        rec = reconstruct(work / "images", work / flight, sheet_focal, names, seed, cfg)
        out[flight] = compare(rec, truth, clicks, survey, scene, len(names))
        out[flight]["seconds"] = time.time() - t0
    return out


def _job(seed: int, workers: int) -> dict:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        return evaluate_scene(seed, Path(tmp), workers=workers)


def _flatten(d: dict, prefix: str = "") -> dict[str, float]:
    out = {}
    for k, v in d.items():
        out |= _flatten(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v}
    return out


def summarise(rows: list[dict]) -> dict:
    """Mean, smallest and largest over plots. Too few plots for a confidence interval."""
    out = {}
    for flight in rows[0]:
        flat = [_flatten(r[flight]) for r in rows]
        out[flight] = {
            k: {
                "mean": float(np.mean([f[k] for f in flat])),
                "min": float(min(f[k] for f in flat)),
                "max": float(max(f[k] for f in flat)),
            }
            for k in flat[0]
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--n-scenes", type=int, default=CONFIG.sfm.n_scenes)
    ap.add_argument("--workers", type=int, default=2, help="rendering processes per plot")
    ap.add_argument("--parallel", type=int, default=3, help="plots processed at once")
    ap.add_argument("--from-run", type=Path, help="rebuild the summary from a finished run")
    a = ap.parse_args()
    set_seed(a.seed)
    if a.from_run:
        write_results(json.loads((a.from_run / "per_scene.json").read_text()), a.seed, a.from_run)
        return
    run_dir = save_run_config(
        "evaluate_sfm.py", CONFIG.to_dict(), {"seed_used": a.seed, "n_scenes": a.n_scenes}
    )
    seeds = [a.seed * 1000 + i for i in range(a.n_scenes)]
    with ProcessPoolExecutor(a.parallel) as ex:
        rows = list(ex.map(_job, seeds, [a.workers] * len(seeds)))
    (run_dir / "per_scene.json").write_text(json.dumps(rows, indent=1))
    write_results(rows, a.seed, run_dir)


def write_results(rows: list[dict], seed: int, run_dir: Path) -> None:
    res = {
        "synthetic": True,
        "seed": seed,
        "n_scenes": len(rows),
        "flights": summarise(rows),
        "own_flights": {"measured": False, "reason": "no flights with our own cameras yet"},
        "run_dir": run_dir.resolve().relative_to(RESULTS_DIR.parent).as_posix(),
    }
    OUT.write_text(json.dumps(res, indent=1))
    for f, r in res["flights"].items():
        print("RESULT", f, {k: round(v["mean"], 4) for k, v in r.items()})


if __name__ == "__main__":
    main()
