"""Fill the generated tables in the READMEs and capture protocol from results/*.json (no hand-typed numbers).

python -m agri3d.report           rewrite the tables
python -m agri3d.report --check   exit 1 if a README does not match the results files
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from agri3d.config import AGRI3D_DIR, CONFIG, RESULTS_DIR

README = AGRI3D_DIR / "README.md"
ROOT_README = AGRI3D_DIR.parent / "README.md"
PROTOCOL = AGRI3D_DIR / "docs" / "capture_protocol.md"
NAMES = {
    "ref_const_train_mean": "Flat guess (training mean)",
    "baseline": "Per-pixel baseline",
    "pix2pix": "pix2pix",
    "diffusion": "Diffusion",
    "ref_oracle_const_tile_mean": "Flat true tile mean (uses real NIR)",
}
METRIC_NAMES = {
    "ndvi_mae": "NDVI MAE",
    "stress_flip_share": "Class change share",
    "nir_mae": "NIR MAE",
    "nir_ssim": "NIR SSIM",
    "oracle_rescaled_ndvi_mae": "NDVI MAE, brightness-matched",
}


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(r) + " |" for r in lines)


def _load(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text())


def data_table() -> str:
    split, quality = _load("agvision_field_split.json"), _load("agvision_nir_overflow.json")
    rows = [
        [f"{k} set", f"{len(split['tiles'][k]):,}", f"{len(split['fields'][k]):,}"]
        for k in ("train", "val", "test")
    ]
    out = table(["2019 split", "Tiles", "Fields"], rows)
    rows = [
        [k, f"{v['n_tiles']:,}", f"{v['n_flagged']:,}", f"{v['share_flagged']:.2%}"]
        for k, v in quality.items()
    ]
    return out + "\n\n" + table(["NIR overflow screen", "Tiles", "Flagged", "Share"], rows)


def metrics_table() -> str:
    res = _load("rgb2nir_metrics.json")
    keys = ["ndvi_mae", "ndvi_rmse", "stress_flip_share", "nir_mae", "nir_rmse"]
    rows = []
    for m, label in NAMES.items():
        x = {k: v.get("tile_mean") for k, v in res[m]["metrics"].items()}
        rows.append(
            [label]
            + [f"{x[k]:.1%}" if k == "stress_flip_share" else f"{x[k]:.3f}" for k in keys]
            + [f"{x['nir_ssim']:.3f}", f"{x['nir_psnr']:.1f}"]
            + [f"{x['oracle_rescaled_ndvi_mae']:.3f}"]
        )
    head = ["Model", "NDVI MAE", "NDVI RMSE", "Class change", "NIR MAE", "NIR RMSE"]
    return table([*head, "NIR SSIM", "NIR PSNR (dB)", "NDVI MAE, brightness-matched"], rows)


def summary_table() -> str:
    res = _load("rgb2nir_metrics.json")
    rows = []
    for m in ("ref_const_train_mean", "baseline", "pix2pix", "diffusion"):
        x = {k: v.get("tile_mean") for k, v in res[m]["metrics"].items()}
        flips = f"{x['stress_flip_share']:.1%}"
        rows.append([NAMES[m], f"{x['ndvi_mae']:.3f}", flips, f"{x['nir_ssim']:.3f}"])
    r = res["baseline"]
    note = f"Mean over {r['n_tiles']:,} test tiles from {r['n_fields']} fields."
    head = ["Model", "NDVI error (MAE)", "Pixels changing stress class", "NIR structure (SSIM)"]
    return table(head, rows) + "\n\n" + note


def timing_table() -> str:
    res = _load("rgb2nir_metrics.json")
    rows = []
    for m in ("baseline", "pix2pix", "diffusion"):
        t = res[m]["inference_time_per_tile"]
        rows.append([NAMES[m], f"{t['median_s']:.3g}", f"{t['p90_s']:.3g}", t["hardware"]])
    return table(["Model", "Median s per 512x512 tile", "90th percentile", "Hardware"], rows)


def comparison_table() -> str:
    c = _load("rgb2nir_comparison.json")
    rows = [
        [
            f"{NAMES[p['a']]} vs {NAMES[p['b']]}",
            METRIC_NAMES[p["metric"]],
            f"{p['mean_difference']:+.4f}",
            f"[{p['ci_low']:+.4f}, {p['ci_high']:+.4f}]",
            p["a_is"],
        ]
        for p in c["comparisons"]
    ]
    head = ["Comparison", "Metric", "Mean difference", f"{c['level']:.0%} interval"]
    note = f"{c['n_boot']:,} resamples of {c['n_fields']} fields ({c['n_tiles']:,} tiles)."
    return table([*head, "First model is"], rows) + "\n\n" + note


def uncertainty_table() -> str:
    u = _load("rgb2nir_metrics.json")["diffusion"]["metrics"]["unc_pooled_spearman"]
    rows = [
        ["NIR absolute error", f"{u['vs_nir_abs_err']:.3f}"],
        ["NDVI absolute error", f"{u['vs_ndvi_abs_err']:.3f}"],
    ]
    return table(["Sample spread versus", "Spearman correlation"], rows)


def start_table() -> str:
    if not (RESULTS_DIR / "diffusion_start_check.json").exists():
        return "Not measured yet."
    c = _load("diffusion_start_check.json")
    rows = []
    for t, v in c["by_start_timestep"].items():
        row = [t, f"{v['alpha_bar']:.2g}", f"{v['mean_abs_nir_bias']:.3f}"]
        row += [f"{v['share_too_bright']:.0%}"]
        for k in ("nir_mae", "ndvi_mae"):
            d = v.get("change_from_first_start", {}).get(k)
            row.append(f"{v[k]:.3f}")
            row.append(f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]" if d else "-")
        rows.append(row)
    head = ["Start step", "Signal left", "Brightness error (absolute)", "Tiles too bright"]
    head += ["NIR MAE", "Change, 95% interval", "NDVI MAE", "Change, 95% interval"]
    note = f"{c['n_tiles']} validation tiles, one per field, {c['samples_per_tile']} sample each."
    return table(head, rows) + "\n\n" + note


METHOD_NAMES = {
    "none": "No alignment",
    "orb": "ORB features",
    "sift": "SIFT features",
    "ecc": "ECC on edges",
    "mi": "Mutual information",
    "best": "Best of SIFT, ECC, MI",
    "calibrated": "Calibration + flight height",
    "perfect": "True alignment (reference)",
}


def registration_table(which: str) -> str:
    s = _load("registration_metrics.json")["sets"][which]
    if not s["measured"]:
        return "Not measured yet."
    rows = []
    for m, r in s["methods"].items():
        e, (lo, hi) = r["marker_error_px"], r["success_share_ci95"]
        rows.append(
            [METHOD_NAMES[m], f"{e['median']:.2f}", f"{e['mean']:.2f}", f"{e['p95']:.2f}"]
            + [f"{r['success_share']:.0%} ({lo:.0%} to {hi:.0%})"]
            + [f"{r['wrong_but_not_reported_share']:.0%}" if m not in ("none", "perfect") else "-"]
            + [f"{r['ndvi_mae_edges']:.3f}", f"{r['ndvi_mae_elsewhere']:.3f}"]
        )
    head = ["Method", "Median error (px)", "Mean", "95th percentile", "Success (95% interval)"]
    head += ["Wrong without warning", "NDVI error at plant edges", "Elsewhere"]
    n = next(iter(s["methods"].values()))["n_pairs"]
    return table(head, rows) + f"\n\n{n} pairs."


def calibration_table() -> str:
    c = _load("calibration_synthetic.json")
    e = c["error_vs_truth"]
    rows = [
        ["Views used", f"{c['n_views_used']} of {c['n_views']}"],
        ["RGB / NIR reprojection error (px)", f"{c['rms_rgb_px']:.3f} / {c['rms_nir_px']:.3f}"],
        [
            "RGB / NIR focal length error",
            f"{e['rgb_focal_error_pct']:.2f}% / {e['nir_focal_error_pct']:.2f}%",
        ],
        ["Rotation error between cameras", f"{e['rotation_error_deg']:.3f} degrees"],
        ["Distance error between cameras", f"{e['baseline_error_mm']:.2f} mm"],
    ]
    return table(["Simulated checkerboard calibration", "Value"], rows)


def flight_table() -> str:
    r = _load("flight_plan.json")["flights"]
    rows = [
        ["Camera tilt from straight down", "camera_tilt_deg", "{:.0f} degrees"],
        ["Height", "altitude_m", "{:.0f} m"],
        ["Speed", "speed_mps", "{:.1f} m/s"],
        ["Flight lines", "n_lines", "{}"],
        ["Distance between lines", "line_spacing_m", "{:.2f} m"],
        ["Distance between photos", "photo_spacing_m", "{:.2f} m"],
        ["Time between photos", "photo_interval_s", "{:.1f} s"],
        ["Photos per camera", "n_photos", "{}"],
        ["Ground size of one pixel", "ground_px_mm", "{:.1f} mm"],
        ["Motion blur", "motion_blur_px", "{:.2f} px"],
        ["Estimated flight time", "estimated_minutes", "{:.1f} min"],
    ]
    body = [[n, f.format(r["nadir"][k]), f.format(r["oblique"][k])] for n, k, f in rows]
    return table(["Example plot", "Straight-down flight", "Oblique flight"], body)


STAGE_NAMES = {
    "raw": "Raw brightness",
    "vignette": "Vignette correction only",
    "panels": "Panels only",
    "both": "Vignette + panels",
    "both_8bit": "Vignette + panels, ordinary 8-bit photos",
    "both_auto_exposure": "Vignette + panels, auto exposure left on",
}


def radiometry_table() -> str:
    d = _load("radiometry_metrics.json")

    def cell(v, pct=False):
        lo, hi = v["ci95"]
        f = "{:.1%}" if pct else "{:.3f}"
        return f"{f.format(v['mean'])} ({f.format(lo)} to {f.format(hi)})"

    rows = [
        [name, cell(r["between_flights_map"]), cell(r["class_change"], True)]
        + [cell(r["error_vs_truth"]), cell(r["class_wrong"], True)]
        for k, name in STAGE_NAMES.items()
        for r in [d["stages"][k]]
    ]
    head = ["Method", "NDVI difference between flights", "Stress class changes between flights"]
    head += ["NDVI error vs truth", "Wrong stress class"]
    n = d["n_flight_pairs"]
    return table(head, rows) + f"\n\nMean and 95% interval over {n} simulated plots."


def sfm_table() -> str:
    d = _load("sfm_metrics.json")
    f = d["flights"]
    rows = [
        ["Photos placed", "photos_registered", 1, "{:.0f}"],
        ["Reprojection error (px)", "mean_reprojection_error_px", 1, "{:.2f}"],
        ["Photos per 3D point", "mean_track_length", 1, "{:.1f}"],
        ["Focal length error (%)", "focal_error_pct", 1, "{:.2f}"],
        ["**Marker error, marker left out (cm)**", "markers_left_out.rmse_3d_m", 100, "{:.1f}"],
        ["Marker error, GPS only (cm)", "with_gps_only.markers.rmse_3d_m", 100, "{:.0f}"],
        ["Camera position error (cm)", "with_markers.camera_position.rmse_3d_m", 100, "{:.1f}"],
        [
            "Bare-ground height error (cm)",
            "with_markers.surface.bare_ground_median_abs_m",
            100,
            "{:.1f}",
        ],
        ["Height error, all points (cm)", "with_markers.surface.median_abs_m", 100, "{:.1f}"],
    ]

    def cell(v, scale, fmt):
        m, lo, hi = (fmt.format(v[k] * scale) for k in ("mean", "min", "max"))
        return m if lo == hi else f"{m} ({lo} to {hi})"

    total = {k: f[k]["photos"]["mean"] for k in f}
    body = []
    for name, key, scale, fmt in rows:
        cells = [cell(f[k][key], scale, fmt) for k in ("nadir", "nadir_oblique")]
        if key == "photos_registered":
            cells = [
                f"{c} of {total[k]:.0f}"
                for c, k in zip(cells, ("nadir", "nadir_oblique"), strict=True)
            ]
        body.append([name, *cells])
    head = ["Simulated flights", "Straight-down photos only", "Straight-down + oblique photos"]
    return (
        table(head, body) + f"\n\nMean (smallest to largest) over {d['n_scenes']} simulated plots."
    )


def gpu_table() -> str:
    g, m = _load("gsplat_metrics.json"), _load("dense_mvs_metrics.json")
    rows = []
    if g["measured"]:
        text = f"PSNR {g['psnr']:.1f} dB, SSIM {g['ssim']:.3f}, LPIPS {g['lpips']:.3f}"
        rows.append(["3D Gaussian Splatting", f"{text} on {g['n_held_out']} unseen photos"])
    else:
        rows.append(["3D Gaussian Splatting", f"Not measured: {g['reason']}"])
    if m["measured"]:
        text = f"{m['n_points']:,} points"
        if "surface" in m:
            err = 100 * m["surface"]["bare_ground_median_abs_m"]
            text += f", bare-ground height error {err:.1f} cm"
        rows.append(["COLMAP dense point cloud", text])
    else:
        rows.append(["COLMAP dense point cloud", f"Not measured: {m['reason']}"])
    return table(["Needs a GPU", "Result"], rows)


def manifest_table() -> str:
    with (AGRI3D_DIR / "data" / "MANIFEST.csv").open(newline="") as f:
        rows = [
            [Path(r["s3_uri"]).name, f"{int(r['bytes']) / 1e9:.2f}", r["access_date"], r["licence"]]
            for r in csv.DictReader(f)
        ]
    return table(["Archive", "GB", "Accessed", "Licence"], rows)


def settings_table() -> str:
    c = CONFIG
    rows = [
        ["Seed", str(c.seed)],
        ["NDVI class limits (ours)", f"{c.ndvi.severe_stress}, {c.ndvi.moderate_stress}"],
        ["Baseline training pixels", f"{c.baseline.n_train_pixels:,}"],
        ["pix2pix epochs", str(c.pix2pix.epochs)],
        ["Diffusion training steps", f"{c.diffusion.iterations:,}"],
        ["DDIM steps / samples", f"{c.diffusion.ddim_steps} / {c.diffusion.n_samples}"],
    ]
    return table(["Setting", "Value"], rows)


BLOCKS = {
    "manifest": manifest_table,
    "data": data_table,
    "settings": settings_table,
    "metrics": metrics_table,
    "comparison": comparison_table,
    "timing": timing_table,
    "uncertainty": uncertainty_table,
    "start": start_table,
    "reg-crop": lambda: registration_table("crop_scenes"),
    "reg-tiles": lambda: registration_table("warped_tiles"),
    "calibration": calibration_table,
    "radiometry": radiometry_table,
    "sfm": sfm_table,
    "gpu3d": gpu_table,
}
FILES = {
    README: BLOCKS,
    ROOT_README: {"summary": summary_table},
    PROTOCOL: {"flight": flight_table},
}


def fill(text: str, blocks: dict[str, str]) -> str:
    """Replace what is between <!-- name:begin --> and <!-- name:end --> for every block."""
    for name, body in blocks.items():
        begin, end = f"<!-- {name}:begin -->", f"<!-- {name}:end -->"
        pattern = re.compile(re.escape(begin) + ".*?" + re.escape(end), re.DOTALL)
        if len(pattern.findall(text)) != 1:
            raise ValueError(f"README needs exactly one '{name}' block")
        text = pattern.sub(lambda _, b=begin, x=body, e=end: f"{b}\n{x}\n{e}", text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for path, blocks in FILES.items():
        old = path.read_text(encoding="utf-8")
        new = fill(old, {k: f() for k, f in blocks.items()})
        if not a.check:
            path.write_text(new, encoding="utf-8")
        elif new != old:
            raise SystemExit(f"{path} tables are out of date")


if __name__ == "__main__":
    main()
