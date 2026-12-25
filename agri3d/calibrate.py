"""Checkerboard calibration: intrinsics of each camera and the RGB-to-NIR rig geometry.

Own photos (same file names in both folders, taken at the same moment):
python -m agri3d.calibrate --rgb-dir boards/rgb --nir-dir boards/nir --square-mm 25
Test on simulated photos with known answers:
python -m agri3d.calibrate --synthetic --seed 42
Writes results/calibration.json or results/calibration_synthetic.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from agri3d.config import CONFIG, RESULTS_DIR
from agri3d.seeding import save_run_config, set_seed


def find_corners(img: np.ndarray, board: tuple[int, int]) -> np.ndarray | None:
    """Inner corners, refined to sub-pixel. The classic detector is used on purpose: on simulated
    boards findChessboardCornersSB gave a focal length biased by about half a percent."""
    ok, c = cv2.findChessboardCorners(img, board)
    if not ok:
        return None
    grid = c.reshape(board[1], board[0], 2)
    gap = min(np.linalg.norm(np.diff(grid, axis=i), axis=2).min() for i in (0, 1))
    half = int(np.clip(gap / 3, 2, 11))  # window must not reach the neighbouring corner
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
    return cv2.cornerSubPix(img, c, (half, half), (-1, -1), stop).reshape(-1, 2)


def _same_order(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A board can be read from either end. Pick the order in which both cameras agree."""
    direct = np.dot(a[-1] - a[0], b[-1] - b[0])
    return b if direct > 0 else b[::-1]


def calibrate(rgb: list, nir: list, board: tuple[int, int], square_m: float) -> dict:
    """Images are uint8 greyscale. Needs at least 5 views where both cameras see the board."""
    obj = np.zeros((board[0] * board[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0 : board[0], 0 : board[1]].T.reshape(-1, 2) * square_m
    pa, pb = [], []
    for a, b in zip(rgb, nir, strict=True):
        ca, cb = find_corners(a, board), find_corners(b, board)
        if ca is not None and cb is not None:
            pa.append(ca)
            pb.append(_same_order(ca, cb))
    if len(pa) < 5:
        raise ValueError(f"checkerboard found by both cameras in only {len(pa)} views")
    objs = [obj] * len(pa)
    size_a, size_b = rgb[0].shape[::-1], nir[0].shape[::-1]
    flags = cv2.CALIB_FIX_K3
    e_a, k_a, d_a, _, _ = cv2.calibrateCamera(objs, pa, size_a, None, None, flags=flags)
    e_b, k_b, d_b, _, _ = cv2.calibrateCamera(objs, pb, size_b, None, None, flags=flags)
    e_s, *_, r, t, _, _ = cv2.stereoCalibrate(
        objs, pa, pb, k_a, d_a, k_b, d_b, size_a, flags=cv2.CALIB_FIX_INTRINSIC
    )
    return {
        "k_rgb": k_a,
        "d_rgb": d_a.ravel(),
        "k_nir": k_b,
        "d_nir": d_b.ravel(),
        "r": r,
        "t": t.ravel(),
        "rms_rgb_px": e_a,
        "rms_nir_px": e_b,
        "rms_stereo_px": e_s,
        "n_views_used": len(pa),
        "n_views": len(rgb),
    }


def errors(est: dict, true: dict) -> dict[str, float]:
    dr = cv2.Rodrigues(est["r"] @ true["r"].T)[0]
    return {
        "rgb_focal_error_pct": float(100 * abs(est["k_rgb"][0, 0] / true["k_rgb"][0, 0] - 1)),
        "nir_focal_error_pct": float(100 * abs(est["k_nir"][0, 0] / true["k_nir"][0, 0] - 1)),
        "rotation_error_deg": float(np.degrees(np.linalg.norm(dr))),
        "baseline_error_mm": float(1000 * np.linalg.norm(est["t"] - true["t"])),
    }


def to_json(c: dict) -> dict:
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in c.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--rgb-dir", type=Path)
    ap.add_argument("--nir-dir", type=Path)
    ap.add_argument("--square-mm", type=float)
    a = ap.parse_args()
    if not a.synthetic and not (a.rgb_dir and a.nir_dir and a.square_mm):
        ap.error("give --synthetic, or all of --rgb-dir, --nir-dir and --square-mm")
    set_seed(a.seed)
    cfg = CONFIG.synthetic
    save_run_config(
        "calibrate.py", CONFIG.to_dict(), {"seed_used": a.seed, "synthetic": a.synthetic}
    )
    if a.synthetic:
        from agri3d.synthetic import checkerboard_views

        rgb, nir, truth = checkerboard_views(a.seed)
        c = calibrate(rgb, nir, cfg.board, cfg.square_m)
        out = {"measured": True, "synthetic": True, "seed": a.seed, **to_json(c)}
        out["error_vs_truth"] = errors(c, truth)
        path = RESULTS_DIR / "calibration_synthetic.json"
    else:
        names = sorted(
            {p.name for p in a.rgb_dir.iterdir()} & {p.name for p in a.nir_dir.iterdir()}
        )
        read = [
            [cv2.imread(str(d / n), cv2.IMREAD_GRAYSCALE) for n in names]
            for d in (a.rgb_dir, a.nir_dir)
        ]
        c = calibrate(*read, cfg.board, a.square_mm / 1000)
        out = {"measured": True, "synthetic": False, "seed": a.seed, **to_json(c)}
        path = RESULTS_DIR / "calibration.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in out if "rms" in k or "error" in k or "views" in k}))


if __name__ == "__main__":
    main()
