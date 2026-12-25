"""Align a NIR image to an RGB image taken by a second camera.

python -m agri3d.register --rgb a.jpg --nir b.jpg --method best --out aligned_nir.png
Methods: orb | sift | ecc | mi | best (runs sift, ecc and mi, keeps the best-scoring). Each returns a 3x3 homography that maps RGB pixels to NIR pixels,
or None when it does not trust its own result. `calibrated_homography` is the alternative that
uses checkerboard calibration plus flight height instead of image content.

A single homography is exact only for flat ground. Plants above the ground keep a small offset.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from agri3d.config import CONFIG, RegistrationConfig
from agri3d.synthetic import apply_h, plane_homography


def grey(rgb: np.ndarray) -> np.ndarray:
    return (rgb @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.float32)


def warp_to_rgb(nir: np.ndarray, h: np.ndarray, shape: tuple[int, int], fill=np.nan) -> np.ndarray:
    """Resample NIR into the RGB frame; pixels the NIR camera did not see become `fill`."""
    out = cv2.warpPerspective(
        nir.astype(np.float32),
        h,
        shape[::-1],
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderValue=-1e6,
    )
    return np.where(out < -1e3, np.float32(fill), out)


def corner_points(w: int, h: int) -> np.ndarray:
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)


def plausible(h: np.ndarray | None, w: int, ht: int, cfg: RegistrationConfig) -> bool:
    """Reject folds and corner moves far beyond anything a fixed two-camera rig can cause."""
    if h is None or not np.isfinite(h).all():
        return False
    c = corner_points(w, ht)
    denominators = np.column_stack([c, np.ones(4)]) @ h[2]
    if denominators.min() <= 0:
        return False
    return bool(np.linalg.norm(apply_h(h, c) - c, axis=1).max() < cfg.max_corner_shift * w)


def _to_u8(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, [1, 99])
    y = (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    return cv2.createCLAHE(2.0, (8, 8)).apply(y)


def _features(rgb, nir, cfg: RegistrationConfig, kind: str) -> np.ndarray | None:
    det = (
        cv2.SIFT_create(cfg.n_features)
        if kind == "sift"
        else cv2.ORB_create(cfg.n_features, fastThreshold=5)
    )
    ka, da = det.detectAndCompute(_to_u8(grey(rgb)), None)
    kb, db = det.detectAndCompute(_to_u8(nir), None)
    if da is None or db is None or len(kb) < 2:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2 if kind == "sift" else cv2.NORM_HAMMING)
    good = [
        m[0]
        for m in matcher.knnMatch(da, db, k=2)
        if len(m) == 2 and m[0].distance < cfg.ratio_test * m[1].distance
    ]
    if len(good) < cfg.min_inliers:
        return None
    a = np.float32([ka[m.queryIdx].pt for m in good])
    b = np.float32([kb[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(CONFIG.seed)
    h, inliers = cv2.findHomography(a, b, cv2.RANSAC, cfg.ransac_px, maxIters=5000)
    return h if h is not None and int(inliers.sum()) >= cfg.min_inliers else None


def edge_image(x: np.ndarray) -> np.ndarray:
    """Gradient strength relative to its surroundings, so contrast sign and level drop out."""
    s = cv2.GaussianBlur(x.astype(np.float32), (0, 0), 1.0)
    g = cv2.magnitude(cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1))
    local = cv2.GaussianBlur(g, (0, 0), 15.0)
    return g / (local + 1e-3)


def _shrink(x: np.ndarray, f: int) -> np.ndarray:
    size = (x.shape[1] // f, x.shape[0] // f)
    return x if f == 1 else cv2.resize(x, size, interpolation=cv2.INTER_AREA)


def _at_scale(h: np.ndarray, f: int) -> np.ndarray:
    """Express a full-resolution homography at 1/f resolution (pixel centres aligned)."""
    o = (f - 1) / 2
    up = np.array([[f, 0, o], [0, f, o], [0, 0, 1.0]])
    out = np.linalg.inv(up) @ h @ up
    return out / out[2, 2]


def _from_scale(h: np.ndarray, f: int) -> np.ndarray:
    o = (f - 1) / 2
    up = np.array([[f, 0, o], [0, f, o], [0, 0, 1.0]])
    out = up @ h @ np.linalg.inv(up)
    return out / out[2, 2]


def _edge_shift(a, b, search_px: int, f: int) -> np.ndarray:
    """Best pure shift between the two edge images: a safe starting point for ECC."""
    ea, eb, m = edge_image(_shrink(a, f)), edge_image(_shrink(b, f)), search_px // f
    if min(ea.shape) <= 4 * m:
        return np.eye(3)
    score = cv2.matchTemplate(eb, ea[m:-m, m:-m], cv2.TM_CCOEFF_NORMED)
    _, _, _, (x, y) = cv2.minMaxLoc(score)
    return np.array([[1, 0, (x - m) * f], [0, 1, (y - m) * f], [0, 0, 1.0]])


def _ecc(rgb, nir, cfg: RegistrationConfig) -> np.ndarray | None:
    a, b = grey(rgb), nir
    h = _edge_shift(a, b, cfg.search_px, 4)
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.ecc_iterations, cfg.ecc_eps)
    for i, f in enumerate(cfg.pyramid):
        ea, eb = edge_image(_shrink(a, f)), edge_image(_shrink(b, f))
        small = _at_scale(h, f).astype(np.float32)
        full = i >= len(cfg.pyramid) - 2  # affine on coarse levels, then homography
        try:
            if full:
                _, w = cv2.findTransformECC(ea, eb, small, cv2.MOTION_HOMOGRAPHY, stop, None, 5)
            else:
                aff = small[:2] / small[2, 2]
                _, w = cv2.findTransformECC(ea, eb, aff, cv2.MOTION_AFFINE, stop, None, 5)
                w = np.vstack([w, [0, 0, 1]])
        except cv2.error:  # did not converge
            return None
        h = _from_scale(w.astype(np.float64), f)
    return h


def _quantise(x: np.ndarray, bins: int) -> tuple[np.ndarray, float, float]:
    lo, hi = np.percentile(x, [1, 99])
    return np.clip((x - lo) / max(hi - lo, 1e-6) * bins, 0, bins - 1).astype(np.int32), lo, hi


def mutual_information(qa: np.ndarray, qb: np.ndarray, seen: np.ndarray, bins: int) -> float:
    """Normalised mutual information (Studholme et al. 1999); 1 means no relation."""
    joint = np.bincount((qa[seen] * bins + qb[seen]).ravel(), minlength=bins * bins)
    p = joint.reshape(bins, bins) / max(joint.sum(), 1)

    def entropy(q):
        q = q[q > 0]
        return -np.sum(q * np.log(q))

    hj = entropy(p.ravel())
    return float((entropy(p.sum(0)) + entropy(p.sum(1))) / hj) if hj > 0 else 0.0


def _mi(rgb, nir, cfg: RegistrationConfig) -> np.ndarray | None:
    from scipy.optimize import minimize

    a, b = grey(rgb), nir.astype(np.float32)
    ht, w = a.shape
    corners = corner_points(w, ht)
    moved = corners.copy()  # where the four RGB corners land in the NIR image
    for i, f in enumerate(cfg.pyramid):
        sa, sb = _shrink(a, f), _shrink(b, f)
        # few pixels cannot fill a large joint histogram, so coarse levels use fewer bins
        bins = int(np.clip(np.sqrt(sa.size / 25), 8, cfg.mi_bins))
        qa, _, _ = _quantise(cv2.GaussianBlur(sa, (0, 0), 0.7), bins)
        sb = cv2.GaussianBlur(sb, (0, 0), 0.7)
        _, lo, hi = _quantise(sb, bins)

        def cost(m, shape=sa.shape, qa=qa, sb=sb, lo=lo, hi=hi, f=f, bins=bins):
            if np.abs(m - corners).max() > cfg.max_corner_shift * w:
                return 0.0
            h = cv2.getPerspectiveTransform(corners.astype(np.float32), m.astype(np.float32))
            warped = warp_to_rgb(sb, _at_scale(h, f), shape, fill=np.nan)
            seen = np.isfinite(warped)
            if seen.mean() < 0.5:
                return 0.0
            level = np.where(seen, warped, lo)
            qb = np.clip((level - lo) / max(hi - lo, 1e-6) * bins, 0, bins - 1)
            return -mutual_information(qa, qb.astype(np.int32), seen, bins)

        if i == 0:  # coarse grid search over shifts, so the start need not be close
            steps = np.arange(-cfg.search_px, cfg.search_px + 1, f)
            shifts = [(x, y) for x in steps for y in steps]
            moved = moved + min(shifts, key=lambda s: cost(corners + np.array(s)))
        full = i >= len(cfg.pyramid) - 2  # affine first, homography on the finest levels
        start = moved.copy()

        def place(p, start=start, full=full):
            if full:
                return start + p.reshape(4, 2)
            d = p.reshape(3, 2)  # three free corners; the fourth completes a parallelogram
            return start + np.vstack([d, d[0] - d[1] + d[2]])

        n = 8 if full else 6
        simplex = np.vstack([np.zeros(n), 1.5 * f * np.eye(n)])
        r = minimize(
            lambda p, place=place, cost=cost: cost(place(p)),
            np.zeros(n),
            method="Nelder-Mead",
            options={"initial_simplex": simplex, "xatol": 0.05, "fatol": 1e-6, "maxfev": 60 * n},
        )
        moved = place(r.x)
    return cv2.getPerspectiveTransform(corners.astype(np.float32), moved.astype(np.float32))


def edge_agreement(rgb: np.ndarray, nir: np.ndarray, h: np.ndarray) -> float:
    """Correlation of RGB and aligned NIR edges: scores a result without knowing the truth."""
    warped = warp_to_rgb(edge_image(nir), h, nir.shape)
    seen = np.isfinite(warped)
    if seen.mean() < 0.5:
        return -1.0
    return float(np.corrcoef(edge_image(grey(rgb))[seen], warped[seen])[0, 1])


def _best(rgb, nir, cfg: RegistrationConfig) -> np.ndarray | None:
    """Run sift, ecc and mi; keep the result whose edges agree best."""
    found = [register(rgb, nir, m, cfg) for m in ("sift", "ecc", "mi")]
    found = [h for h in found if h is not None]
    return max(found, key=lambda h: edge_agreement(rgb, nir, h)) if found else None


METHODS: dict[str, Callable] = {
    "orb": lambda a, b, c: _features(a, b, c, "orb"),
    "sift": lambda a, b, c: _features(a, b, c, "sift"),
    "ecc": _ecc,
    "mi": _mi,
    "best": _best,
}


def register(
    rgb: np.ndarray, nir: np.ndarray, method: str, cfg: RegistrationConfig = CONFIG.registration
) -> np.ndarray | None:
    """Images are float32 in [0, 1] and equal in size. None means the method failed."""
    if rgb.shape[:2] != nir.shape:
        raise ValueError(f"RGB {rgb.shape[:2]} and NIR {nir.shape} must have the same size")
    h = METHODS[method](rgb, nir, cfg)
    return h if plausible(h, nir.shape[1], nir.shape[0], cfg) else None


def calibrated_homography(calibration: dict, altitude_m: float) -> np.ndarray:
    """Homography from checkerboard calibration and height, for undistorted images looking down."""
    c = {k: np.asarray(calibration[k], float) for k in ("k_rgb", "k_nir", "r", "t")}
    return plane_homography(c["k_rgb"], c["k_nir"], c["r"], c["t"], altitude_m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", type=Path, required=True)
    ap.add_argument("--nir", type=Path, required=True)
    ap.add_argument("--method", choices=list(METHODS), default="best")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rgb, nir = cv2.imread(str(a.rgb)), cv2.imread(str(a.nir), cv2.IMREAD_GRAYSCALE)
    if rgb is None or nir is None:
        raise SystemExit("could not read the images")
    h = register(rgb[..., ::-1].astype(np.float32) / 255, nir.astype(np.float32) / 255, a.method)
    if h is None:
        raise SystemExit(f"{a.method} could not align this pair")
    aligned = warp_to_rgb(nir.astype(np.float32), h, rgb.shape[:2], fill=0)
    cv2.imwrite(str(a.out), aligned.round().astype(np.uint8))
    print("RGB -> NIR homography:\n", h)


if __name__ == "__main__":
    main()
