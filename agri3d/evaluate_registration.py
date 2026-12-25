"""Measure RGB-to-NIR alignment on synthetic pairs whose true alignment is known.

python -m agri3d.evaluate_registration --seed 42
Uses crop scenes (two simulated cameras) and real 2019 tiles from TEST fields with a known warp.
Settings were chosen on other scenes and on validation fields. Writes
results/registration_metrics.json and results/rgb2nir_own_data.json (not measured: no own photos).

A method that fails leaves the pair unaligned, and that error is counted, not dropped.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from agri3d.analysis.compare_models import field_bootstrap
from agri3d.config import CONFIG, RESULTS_DIR
from agri3d.data.split import field_id
from agri3d.register import METHODS, calibrated_homography, register, warp_to_rgb
from agri3d.rgb2nir.datasets import load_tile
from agri3d.rgb2nir.metrics import ndvi, stress_class
from agri3d.seeding import save_run_config, set_seed
from agri3d.synthetic import Pair, apply_h, crop_pair, marker_grid, warped_tile_pair

OUT = RESULTS_DIR / "registration_metrics.json"
OWN = RESULTS_DIR / "rgb2nir_own_data.json"
CALIBRATION = RESULTS_DIR / "calibration_synthetic.json"
SETS = {
    "crop_scenes": "simulated row crop, two simulated cameras, raised canopy",
    "warped_tiles": "real Agriculture-Vision 2019 test tiles, known warp added to the NIR",
}


def edge_band(ndvi_true: np.ndarray, half_width: int) -> np.ndarray:
    """Pixels near a boundary between stress classes, taken from the correctly aligned NDVI."""
    smooth = cv2.GaussianBlur(ndvi_true.astype(np.float32), (0, 0), 1.5)
    plants = (stress_class(smooth) > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * half_width + 1,) * 2)
    return cv2.dilate(plants, k) != cv2.erode(plants, k)


def pair_row(pair: Pair, h: np.ndarray | None, compare: np.ndarray, edges: np.ndarray) -> dict:
    """compare: pixels every method can see, so all methods are judged on the same area."""
    height, w = pair.nir.shape
    used = np.eye(3) if h is None else h
    pts = marker_grid(w, height, CONFIG.registration.marker_grid)
    err = np.linalg.norm(apply_h(used, pts) - apply_h(pair.h_true, pts), axis=1)
    red = pair.rgb[..., 0]
    aligned = warp_to_rgb(pair.nir, used, pair.nir.shape, fill=0)
    diff = np.abs(ndvi(aligned, red) - ndvi(pair.nir_true, red))
    flips = stress_class(ndvi(aligned, red)) != stress_class(ndvi(pair.nir_true, red))
    e, rest = compare & edges, compare & ~edges
    return {
        "failed": h is None,
        "marker_errors_px": err.tolist(),
        "ndvi_mae_edges": float(diff[e].mean()) if e.any() else None,
        "ndvi_mae_elsewhere": float(diff[rest].mean()) if rest.any() else None,
        "class_change_edges": float(flips[e].mean()) if e.any() else None,
    }


def evaluate_pair(pair: Pair, calibration: dict | None) -> dict[str, dict]:
    found: dict[str, np.ndarray | None] = {"none": np.eye(3)}
    seconds = {"none": 0.0}
    for m in METHODS:
        t0 = time.perf_counter()
        found[m] = register(pair.rgb, pair.nir, m)
        seconds[m] = time.perf_counter() - t0
    if calibration and pair.altitude_m:
        found["calibrated"] = calibrated_homography(calibration, pair.altitude_m)
        seconds["calibrated"] = 0.0
    found["perfect"] = pair.h_true  # the remaining NDVI error is resampling, noise and parallax
    seconds["perfect"] = 0.0

    # fixed border, wide enough that the true alignment and "none" both have data inside it
    ht, w = pair.nir.shape
    b = CONFIG.registration.search_px
    compare = np.zeros_like(pair.valid)
    compare[b : ht - b, b : w - b] = True
    compare &= pair.valid
    edges = edge_band(ndvi(pair.nir_true, pair.rgb[..., 0]), CONFIG.registration.edge_px)
    return {
        m: {**pair_row(pair, h, compare, edges), "seconds": seconds[m]} for m, h in found.items()
    }


def _job(args) -> tuple[str, str, dict]:
    kind, name, seed, calibration = args
    cv2.setNumThreads(1)
    pair = crop_pair(name, seed) if kind == "crop_scenes" else warped_tile_pair(_tile(name), seed)
    return kind, name, evaluate_pair(pair, calibration if kind == "crop_scenes" else None)


def _tile(name: str):
    return load_tile(name)


def choose_tiles(tiles: list[str], n: int, seed: int, loader=load_tile) -> list[str]:
    """One tile from each of up to n random fields; its used centre must be fully valid."""
    rng = np.random.default_rng(seed)
    by_field: dict[str, list[str]] = {}
    for t in tiles:
        by_field.setdefault(field_id(t), []).append(t)
    out: list[str] = []
    for f in rng.permutation(sorted(by_field)):
        for t in rng.permutation(sorted(by_field[f])):
            v = loader(str(t)).valid
            off = (v.shape[0] - CONFIG.synthetic.warp_crop_px) // 2
            if v[off : v.shape[0] - off, off : v.shape[1] - off].all():
                out.append(str(t))
                break
        if len(out) == n:
            break
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a share. Unlike a bootstrap it stays honest at 0% and 100%."""
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float(max(0.0, (mid - half) / d)), float(min(1.0, (mid + half) / d))


def succeeded(rows: list[dict]) -> np.ndarray:
    err = np.array([r["marker_errors_px"] for r in rows])
    return np.median(err, axis=1) < CONFIG.registration.success_px


def success_differences(methods: dict[str, list[dict]], seed: int) -> dict[str, dict]:
    """Success share of 'best' minus each single method, on the same pairs."""
    best = succeeded(methods["best"]).astype(float)
    return {
        m: field_bootstrap(best - succeeded(r), np.arange(len(best)), 10_000, seed)
        for m, r in methods.items()
        if m not in ("none", "best", "perfect")
    }


def summarise(rows: list[dict]) -> dict:
    """Marker errors are pooled over all pairs; NDVI values are means over pairs."""
    err = np.array([r["marker_errors_px"] for r in rows])
    ok = succeeded(rows)

    def mean(k):
        v = [r[k] for r in rows if r[k] is not None]
        return float(np.mean(v)) if v else None

    return {
        "n_pairs": len(rows),
        "marker_error_px": {
            "mean": float(err.mean()),
            "median": float(np.median(err)),
            "p95": float(np.percentile(err, 95)),
        },
        "success_share": float(ok.mean()),
        "success_share_ci95": list(wilson(int(ok.sum()), len(ok))),
        "reported_failure_share": mean("failed"),
        "wrong_but_not_reported_share": float(
            np.mean(~ok & ~np.array([r["failed"] for r in rows]))
        ),
        **{k: mean(k) for k in ("ndvi_mae_edges", "ndvi_mae_elsewhere", "class_change_edges")},
        "median_seconds": float(np.median([r["seconds"] for r in rows])),
    }


def write_results(saved: list[dict], seed: int, run_dir: Path) -> None:
    rows: dict[str, dict[str, list]] = {k: {} for k in SETS}
    for pair in saved:
        for m, r in pair["methods"].items():
            rows[pair["set"]].setdefault(m, []).append(r)
    out = {
        "synthetic": True,
        "seed": seed,
        "success_px": CONFIG.registration.success_px,
        "sets": {
            k: {
                "measured": bool(v),
                "description": SETS[k],
                "methods": {m: summarise(r) for m, r in v.items()},
                "best_success_minus": success_differences(v, seed) if v else {},
            }
            for k, v in rows.items()
        },
        "own_photos": {"measured": False, "reason": "no RGB/NIR photo pairs from our cameras yet"},
        "run_dir": run_dir.resolve().relative_to(RESULTS_DIR.parent).as_posix(),
    }
    OUT.write_text(json.dumps(out, indent=1))
    reason = "needs our own registered RGB/NIR photo pairs, which do not exist yet"
    OWN.write_text(json.dumps({"measured": False, "reason": reason}, indent=1))
    for k, v in out["sets"].items():
        for m, s in v["methods"].items():
            e = s["marker_error_px"]
            print(
                f"{k:13}{m:11} median {e['median']:.2f} mean {e['mean']:.2f} p95 {e['p95']:.2f} px"
                f" | ok {s['success_share']:.0%} | edge NDVI MAE {s['ndvi_mae_edges']:.3f}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--n-pairs", type=int, default=CONFIG.synthetic.n_pairs)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--from-run", type=Path, help="rebuild the summary from a finished run")
    a = ap.parse_args()
    set_seed(a.seed)
    if not CALIBRATION.exists():
        raise SystemExit("run first: python -m agri3d.calibrate --synthetic")
    calibration = json.loads(CALIBRATION.read_text())
    if a.from_run:
        write_results(json.loads((a.from_run / "per_pair.json").read_text()), a.seed, a.from_run)
        return
    run_dir = save_run_config(
        "evaluate_registration.py", CONFIG.to_dict(), {"seed_used": a.seed, "n_pairs": a.n_pairs}
    )
    jobs = [
        ("crop_scenes", f"scene{i:03d}", a.seed * 1000 + i, calibration) for i in range(a.n_pairs)
    ]
    if Path(CONFIG.data.agvision_root).exists():
        test = json.loads(CONFIG.data.split_file.read_text())["tiles"]["test"]
        names = choose_tiles(test, a.n_pairs, a.seed)
        jobs += [("warped_tiles", n, a.seed * 1000 + i, None) for i, n in enumerate(names)]
    saved = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (kind, name, res) in enumerate(ex.map(_job, jobs)):
            saved.append({"set": kind, "pair": name, "methods": res})
            if i % 20 == 0:
                print(f"pair {i}/{len(jobs)}", flush=True)
    (run_dir / "per_pair.json").write_text(json.dumps(saved))
    write_results(saved, a.seed, run_dir)


if __name__ == "__main__":
    main()
