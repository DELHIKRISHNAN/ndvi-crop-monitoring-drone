"""NIR reconstruction and NDVI error metrics, computed only over valid pixels."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from agri3d.config import CONFIG, NDVIConfig


def ndvi(nir: np.ndarray, red: np.ndarray, eps: float = CONFIG.ndvi.eps) -> np.ndarray:
    nir = nir.astype(np.float64)
    red = red.astype(np.float64)
    return (nir - red) / (nir + red + eps)


def stress_class(ndvi_arr: np.ndarray, cfg: NDVIConfig = CONFIG.ndvi) -> np.ndarray:
    """0 = stressed/bare, 1 = moderate, 2 = healthy (same rule as vision/classify.py)."""
    out = np.full(ndvi_arr.shape, 2, dtype=np.uint8)
    out[ndvi_arr < cfg.moderate_stress] = 1
    out[ndvi_arr < cfg.severe_stress] = 0
    return out


def _sel(x: np.ndarray, valid: np.ndarray | None) -> np.ndarray:
    x = x.astype(np.float64)
    return x[valid] if valid is not None else x.ravel()


def mae(pred, target, valid=None) -> float:
    return float(np.mean(np.abs(_sel(pred, valid) - _sel(target, valid))))


def rmse(pred, target, valid=None) -> float:
    return float(np.sqrt(np.mean((_sel(pred, valid) - _sel(target, valid)) ** 2)))


def psnr(pred, target, valid=None, data_range: float = 1.0) -> float:
    mse = np.mean((_sel(pred, valid) - _sel(target, valid)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(data_range**2 / mse))


def ssim(pred, target, valid=None, data_range: float = 1.0, sigma: float = 1.5) -> float:
    """Gaussian-window SSIM (Wang et al. 2004, K1=0.01, K2=0.03), mean over valid pixels."""
    x = pred.astype(np.float64)
    y = target.astype(np.float64)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mx, my = gaussian_filter(x, sigma), gaussian_filter(y, sigma)
    vx = gaussian_filter(x * x, sigma) - mx**2
    vy = gaussian_filter(y * y, sigma) - my**2
    cxy = gaussian_filter(x * y, sigma) - mx * my
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    return float(np.mean(s[valid] if valid is not None else s))


def stress_flip_share(ndvi_pred, ndvi_true, valid=None, cfg: NDVIConfig = CONFIG.ndvi) -> float:
    a, b = stress_class(ndvi_pred, cfg), stress_class(ndvi_true, cfg)
    if valid is not None:
        a, b = a[valid], b[valid]
    return float(np.mean(a != b))


def tile_metrics(nir_pred, nir_true, red, valid) -> dict[str, float]:
    """All per-tile metrics. NDVI uses the REAL red band with predicted vs real NIR."""
    n_p, n_t = ndvi(nir_pred, red), ndvi(nir_true, red)
    return {
        "nir_mae": mae(nir_pred, nir_true, valid),
        "nir_rmse": rmse(nir_pred, nir_true, valid),
        "nir_ssim": ssim(nir_pred, nir_true, valid),
        "nir_psnr": psnr(nir_pred, nir_true, valid),
        "ndvi_mae": mae(n_p, n_t, valid),
        "ndvi_rmse": rmse(n_p, n_t, valid),
        "stress_flip_share": stress_flip_share(n_p, n_t, valid),
        "n_valid": int(valid.sum()),
    }


def match_moments(pred: np.ndarray, target: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """ORACLE rescaling: affinely map pred so its valid-pixel mean/std equal the target's.
    Uses the real NIR, so metrics after it are an upper bound, not a deployable result."""
    p, t = pred[valid].astype(np.float64), target[valid].astype(np.float64)
    sd = p.std()
    scale = t.std() / sd if sd > 0 else 0.0
    return np.clip((pred - p.mean()) * scale + t.mean(), 0, 1).astype(np.float32)


def uncertainty_error_spearman(
    std: np.ndarray, abs_err: np.ndarray, valid: np.ndarray, n_max: int, rng: np.random.Generator
) -> tuple[float, np.ndarray]:
    """Spearman rho between per-pixel spread and |error| on (up to n_max) valid pixels.
    Returns (rho, indices used) so callers can pool the same pixels across tiles."""
    from scipy.stats import spearmanr

    idx = np.flatnonzero(valid.ravel())
    if idx.size > n_max:
        idx = rng.choice(idx, n_max, replace=False)
    s, e = std.ravel()[idx], abs_err.ravel()[idx]
    if s.std() == 0 or e.std() == 0:
        return float("nan"), idx
    return float(spearmanr(s, e).statistic), idx
