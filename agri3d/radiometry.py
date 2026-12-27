"""Turn raw camera brightness into reflectance, so NDVI can be compared between flights.

1. subtract the black level (raw frames only)
2. divide by the vignette, fitted on photos of an evenly lit plain surface (flat fields)
3. empirical line: map brightness to reflectance with panels of known reflectance

Needs RAW frames with fixed exposure. JPEG/PNG photos from a camera are gamma-encoded and
will give wrong reflectance.

python -m agri3d.radiometry --band red --flats flats/ --panels panels.json --frames in/ --out out/

panels.json: [{"file": "p1.dng", "box": [x0, y0, x1, y1], "reflectance": 0.25}, ...]
Boxes are pixels in the band image. For .dng that image has half the sensor's width and height.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from agri3d.config import CONFIG
from agri3d.seeding import save_run_config, set_seed

EXTENSIONS = {".dng", ".npy", ".tif", ".tiff", ".png"}


@dataclass(frozen=True)
class Vignette:
    """Relative brightness 1 + a r^2 + b r^4 + c r^6 around (cx, cy); r = 1 at half diagonal."""

    cx: float
    cy: float
    coef: tuple[float, float, float]
    shape: tuple[int, int]

    def image(self) -> np.ndarray:
        h, w = self.shape
        y, x = np.mgrid[0:h, 0:w]
        r2 = ((x - self.cx) ** 2 + (y - self.cy) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
        a, b, c = self.coef
        return 1 + r2 * (a + r2 * (b + r2 * c))


def fit_vignette(flats: list[np.ndarray]) -> Vignette:
    """Fit the brightness falloff on the average of black-subtracted flat-field frames.

    Rotate the camera between flat-field photos: uneven light then averages out.
    """
    if not flats:
        raise ValueError("no flat-field frames")
    if len({f.shape for f in flats}) != 1:
        raise ValueError("flat-field frames differ in size")
    mean = np.mean([f / np.mean(f) for f in flats], axis=0)
    h, w = mean.shape
    f = max(1, min(h, w) // 60)  # average blocks: less noise, faster fit
    hh, ww = h // f * f, w // f * f
    z = mean[:hh, :ww].reshape(hh // f, f, ww // f, f).mean((1, 3))
    y, x = np.mgrid[0 : hh // f, 0 : ww // f] * f + (f - 1) / 2
    norm = (w / 2) ** 2 + (h / 2) ** 2

    def model(p):
        r2 = ((x - p[1]) ** 2 + (y - p[2]) ** 2) / norm
        return p[0] * (1 + r2 * (p[3] + r2 * (p[4] + r2 * p[5])))

    start = [z.max(), (w - 1) / 2, (h - 1) / 2, -0.3, 0.0, 0.0]
    fit = least_squares(
        lambda p: (model(p) - z).ravel(), start, x_scale=[0.1, w / 10, h / 10, 0.1, 0.1, 0.1]
    )
    v = Vignette(float(fit.x[1]), float(fit.x[2]), tuple(map(float, fit.x[3:])), (h, w))
    if v.image().min() <= 0.05:
        raise ValueError("vignette fit failed: check that the flat fields are plain and even")
    return v


def fit_empirical_line(brightness, reflectance) -> tuple[float, float]:
    """(gain, offset) with reflectance = gain * brightness + offset.

    With one panel the line goes through zero, which is only right if the black level is
    known and haze is negligible.
    """
    x, y = np.asarray(brightness, float), np.asarray(reflectance, float)
    if len(x) != len(y) or not len(x):
        raise ValueError("need one brightness per panel")
    if len(x) == 1:
        if x[0] <= 0:
            raise ValueError("panel is black")
        return float(y[0] / x[0]), 0.0
    if np.ptp(x) < 1e-9:
        raise ValueError("panels have the same brightness")
    gain, offset = np.polyfit(x, y, 1)
    if gain <= 0:
        raise ValueError("brighter panels must have higher reflectance: check panels.json")
    return float(gain), float(offset)


def line_at(before, after, share: float) -> tuple[float, float]:
    """Line for a photo taken at `share` (0 to 1) of the way between two panel photos.

    Brightness per unit reflectance is what changes with the light, so that is interpolated.
    """
    s0, s1 = 1 / before[0], 1 / after[0]
    d0, d1 = -before[1] * s0, -after[1] * s1
    s, d = s0 + (s1 - s0) * share, d0 + (d1 - d0) * share
    return 1 / s, -d / s


def panel_drift(before, after) -> float:
    """Relative change of the light between the two panel photos."""
    return abs(before[0] / after[0] - 1)


def to_reflectance(brightness: np.ndarray, line, vignette: Vignette | None = None) -> np.ndarray:
    x = brightness if vignette is None else brightness / vignette.image()
    return (line[0] * x + line[1]).astype(np.float32)


def panel_brightness(image: np.ndarray, box, full_scale: float | None = None) -> float:
    """Median brightness inside a panel; refuses empty and overexposed panels."""
    x0, y0, x1, y1 = map(int, box)
    cut = image[max(y0, 0) : y1, max(x0, 0) : x1]
    if cut.size == 0:
        raise ValueError(f"panel box {box} is outside the image")
    if full_scale and np.mean(cut >= CONFIG.radiometry.saturation * full_scale) > 0.01:
        raise ValueError("panel is overexposed: use a shorter exposure")
    return float(np.median(cut))


def bayer_band(mosaic: np.ndarray, colours: np.ndarray, band: str) -> np.ndarray:
    """One band at half resolution from a raw mosaic (colours: 0 red, 1 and 3 green, 2 blue).

    An NIR-pass filter in front of the lens blocks visible light, so all four pixels see NIR.
    """
    h, w = (s // 2 * 2 for s in mosaic.shape)
    m, c = mosaic[:h, :w].astype(np.float64), colours[:h, :w]

    def blocks(a):
        return a.reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).reshape(h // 2, w // 2, 4)

    if band == "nir":
        return blocks(m).mean(-1)
    if band != "red":
        raise ValueError("band must be red or nir")
    is_red = blocks(c) == 0
    if not (is_red.sum(-1) == 1).all():
        raise ValueError("not a standard Bayer pattern")
    return (blocks(m) * is_red).sum(-1)


def read_band(path: Path, band: str, black: float) -> tuple[np.ndarray, float | None]:
    """(black-subtracted band, full scale). `black` is used for non-DNG files only."""
    ext = path.suffix.lower()
    if ext == ".dng":
        try:
            import rawpy
        except ImportError as e:
            raise SystemExit("reading .dng needs: pip install rawpy") from e
        with rawpy.imread(str(path)) as raw:
            col = raw.raw_colors_visible
            level = np.asarray(raw.black_level_per_channel, float)
            img = raw.raw_image_visible - level[col]
            return bayer_band(img, col, band), float(raw.white_level - level.max())
    if ext == ".npy":
        return np.load(path).astype(np.float64) - black, None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read {path.name}")
    if img.dtype == np.uint8:
        raise ValueError(f"{path.name} is 8-bit, so probably gamma-encoded: use raw frames")
    if img.ndim == 3:
        img = img[..., 2] if band == "red" else img.mean(-1)  # cv2 order is B, G, R
    return img.astype(np.float64) - black, None


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--band", choices=("red", "nir"), required=True)
    ap.add_argument("--flats", type=Path, required=True)
    ap.add_argument("--panels", type=Path, required=True, help="photo of the panels, before")
    ap.add_argument("--panels-after", type=Path, help="same panels photographed after the flight")
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--black", type=float, default=0.0, help="black level of non-DNG files")
    a = ap.parse_args()
    set_seed(a.seed)
    vig = fit_vignette([read_band(p, a.band, a.black)[0] for p in _images(a.flats)])

    def line_from(file: Path):
        x, y = [], []
        for p in json.loads(file.read_text()):
            img, full = read_band(file.parent / p["file"], a.band, a.black)
            panel_brightness(img, p["box"], full)  # checks exposure before the correction
            x.append(panel_brightness(img / vig.image(), p["box"]))
            y.append(p["reflectance"])
        return fit_empirical_line(x, y)

    before = line_from(a.panels)
    after = line_from(a.panels_after) if a.panels_after else before
    drift = panel_drift(before, after)
    if drift > CONFIG.radiometry.max_panel_drift:
        print(f"WARNING: light changed by {drift:.0%} during the flight; results are less reliable")
    frames = _images(a.frames)
    if not frames:
        raise SystemExit("no frames found")
    save_run_config(
        "radiometry.py", CONFIG.to_dict(), {"seed_used": a.seed, "band": a.band}, a.out / "runs"
    )
    for i, p in enumerate(frames):  # frames sorted by name are assumed evenly spread in time
        line = line_at(before, after, i / max(1, len(frames) - 1))
        np.save(
            a.out / f"{p.stem}_{a.band}.npy",
            to_reflectance(read_band(p, a.band, a.black)[0], line, vig),
        )
    info = {"line_before": before, "line_after": after, "panel_drift": drift}
    info |= {"vignette": {"centre": [vig.cx, vig.cy], "coef": vig.coef}}
    (a.out / f"radiometry_{a.band}.json").write_text(json.dumps(info, indent=1))
    print(f"{len(frames)} frames written to {a.out}")


if __name__ == "__main__":
    main()
