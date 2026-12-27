"""Camera positions and a sparse 3D model from drone photos, scaled with ground markers.

python -m agri3d.sfm --images photos/ --markers markers.csv --clicks clicks.csv --out agri3d/local/sfm

markers.csv: marker,x,y,z      surveyed positions in metres, any local frame with z up
clicks.csv:  image,marker,px,py   where each marker's centre is in some photos (3 or more each)
Pixel (0.5, 0.5) is the centre of the top-left pixel.

Runs COLMAP (pycolmap) on the CPU. GPS positions in the photos' EXIF are used as a loose prior.
The dense cloud and Gaussian Splatting need a GPU: see notebooks/gsplat.ipynb.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from agri3d.config import CONFIG, SfmConfig
from agri3d.seeding import save_run_config, set_seed


def similarity(
    src: np.ndarray, dst: np.ndarray, weights=None
) -> tuple[float, np.ndarray, np.ndarray]:
    """(s, R, t) minimising |s R src + t - dst| (Umeyama 1991). Never mirrors."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 3 or len(src) != len(dst):
        raise ValueError("need at least 3 matching points")
    w = np.ones(len(src)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    ms, md = w @ src, w @ dst
    a, b = src - ms, dst - md
    if np.linalg.svd(a * np.sqrt(w)[:, None], compute_uv=False)[1] < 1e-9:
        raise ValueError("points lie on one line")
    u, d, vt = np.linalg.svd((b * w[:, None]).T @ a)
    fix = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = (u * fix) @ vt
    s = (d * fix).sum() / (w @ (a**2).sum(1))
    return float(s), r, md - s * r @ ms


def apply_similarity(sim, pts: np.ndarray) -> np.ndarray:
    s, r, t = sim
    return s * np.asarray(pts, float) @ r.T + t


def triangulate(origins: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Point closest to all viewing rays."""
    d = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    p = np.eye(3) - d[:, :, None] * d[:, None, :]
    a = p.sum(0)
    if np.linalg.cond(a) > 1e8:
        raise ValueError("viewing rays are almost parallel")
    return np.linalg.solve(a, np.einsum("nij,nj->i", p, origins))


def leave_one_out(model: np.ndarray, survey: np.ndarray) -> np.ndarray:
    """Error vector at each marker when it is NOT used to place the model."""
    out = []
    for i in range(len(model)):
        keep = np.arange(len(model)) != i
        sim = similarity(model[keep], survey[keep])
        out.append(apply_similarity(sim, model[i : i + 1])[0] - survey[i])
    return np.array(out)


def error_summary(err: np.ndarray) -> dict:
    """RMSE in metres, split into horizontal and vertical."""
    err = np.atleast_2d(err)
    return {
        "n": len(err),
        "rmse_3d_m": float(np.sqrt((err**2).sum(1).mean())),
        "rmse_horizontal_m": float(np.sqrt((err[:, :2] ** 2).sum(1).mean())),
        "rmse_vertical_m": float(np.sqrt((err[:, 2] ** 2).mean())),
        "max_3d_m": float(np.sqrt((err**2).sum(1)).max()),
    }


def _colmap():
    try:
        import pycolmap
    except ImportError as e:
        raise SystemExit("needs COLMAP: pip install pycolmap") from e
    return pycolmap


def reconstruct(
    images: Path,
    work: Path,
    focal_px: float,
    names: list[str] | None = None,
    seed: int = CONFIG.seed,
    cfg: SfmConfig = CONFIG.sfm,
):
    """Run COLMAP and return its largest model. One camera and one focus for all photos.

    The same photos and seed give the same model on the same computer.
    """
    pc = _colmap()
    from PIL import Image

    work.mkdir(parents=True, exist_ok=True)
    db_path = work / "database.db"
    if db_path.exists():
        raise FileExistsError(f"{db_path} exists: use an empty output folder")
    names = names or sorted(
        p.name for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    w, h = Image.open(images / names[0]).size
    pc.set_random_seed(seed)
    reader = pc.ImageReaderOptions(
        camera_model=cfg.camera_model, camera_params=f"{focal_px},{w / 2},{h / 2},0,0"
    )
    extract = pc.FeatureExtractionOptions()
    extract.sift.max_num_features = cfg.max_features
    # With several threads COLMAP numbers photos in random order, and results then differ per run.
    extract.num_threads = 1
    verify = pc.TwoViewGeometryOptions()
    verify.ransac.random_seed = seed
    pc.extract_features(
        db_path,
        images,
        image_names=names,
        camera_mode=pc.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=extract,
        device=pc.Device.cpu,
    )
    with pc.Database.open(db_path) as db:
        priors = [p for p in db.read_all_pose_priors() if p.has_position()]
        for p in priors:
            p.position_covariance = np.diag(np.square(cfg.gps_sigma_m))
            db.update_pose_prior(p)
    use_gps = len(priors) == len(names)
    if use_gps:
        pairs = pc.SpatialPairingOptions(max_num_neighbors=cfg.neighbours, max_distance=60)
        pc.match_spatial(
            db_path, pairing_options=pairs, verification_options=verify, device=pc.Device.cpu
        )
    else:
        print("no GPS in some photos: matching every pair, which is slow")
        pc.match_exhaustive(db_path, verification_options=verify, device=pc.Device.cpu)
    opt = pc.IncrementalPipelineOptions(
        random_seed=seed,
        num_threads=1,
        use_prior_position=use_gps,
        use_robust_loss_on_prior_position=use_gps,
    )
    models = pc.incremental_mapping(db_path, images, work / "sparse", opt)
    if not models:
        raise RuntimeError("COLMAP could not build a model")
    return max(models.values(), key=lambda m: m.num_reg_images())


def model_summary(rec, n_images: int) -> dict:
    return {
        "photos": n_images,
        "photos_registered": rec.num_reg_images(),
        "points": rec.num_points3D(),
        "mean_reprojection_error_px": rec.compute_mean_reprojection_error(),
        "mean_track_length": rec.compute_mean_track_length(),
    }


def camera_centres(rec) -> dict[str, np.ndarray]:
    return {i.name: i.projection_center() for i in rec.images.values() if i.has_pose}


def read_clicks(path: Path) -> dict[str, list[tuple[str, float, float]]]:
    out: dict[str, list] = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["marker"], []).append((r["image"], float(r["px"]), float(r["py"])))
    return out


def read_markers(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as f:
        return {r["marker"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(f)}


def marker_positions(rec, clicks: dict, cfg: SfmConfig = CONFIG.sfm) -> dict[str, np.ndarray]:
    """Marker positions in the model's frame. Clicks far from the fitted point are dropped."""
    views = {i.name: i for i in rec.images.values() if i.has_pose}
    out = {}
    for marker, rows in clicks.items():
        obs = [(views[n], np.array([x, y])) for n, x, y in rows if n in views]
        while len(obs) >= cfg.min_marker_views:
            c, d = [], []
            for im, px in obs:
                ray = np.append(rec.cameras[im.camera_id].cam_from_img(px), 1.0)
                c.append(im.projection_center())
                d.append(im.cam_from_world().rotation.matrix().T @ ray)
            p = triangulate(np.array(c), np.array(d))
            miss = []
            for im, px in obs:
                q = im.project_point(p)
                miss.append(np.inf if q is None else np.linalg.norm(q - px))
            worst = int(np.argmax(miss))
            if miss[worst] <= cfg.max_marker_px:
                out[marker] = p
                break
            obs.pop(worst)
    return out


def place_with_markers(rec, clicks: dict, survey: dict, cfg: SfmConfig = CONFIG.sfm):
    """(similarity model -> survey frame, report). The honest number is the left-out error."""
    model = marker_positions(rec, clicks, cfg)
    names = sorted(set(model) & set(survey))
    if len(names) < 3:
        raise ValueError(f"only {len(names)} usable markers; 3 are needed, 4 to check them")
    m, s = np.array([model[n] for n in names]), np.array([survey[n] for n in names])
    sim = similarity(m, s)
    report = {"markers": names, "fit": error_summary(apply_similarity(sim, m) - s)}
    if len(names) >= 4:
        report["left_out"] = error_summary(leave_one_out(m, s))
    return sim, report


def transform(rec, sim) -> None:
    pc = _colmap()
    s, r, t = sim
    rec.transform(pc.Sim3d(s, pc.Rotation3d(r), t))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--markers", type=Path)
    ap.add_argument("--clicks", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--focal-px", type=float, help="default: from hfov_deg in config.py")
    a = ap.parse_args()
    set_seed(a.seed)
    from PIL import Image

    files = [p for p in a.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not files:
        raise SystemExit("no photos found")
    width = Image.open(files[0]).size[0]
    focal = a.focal_px or width / 2 / math.tan(math.radians(CONFIG.flight.hfov_deg / 2))
    save_run_config("sfm.py", CONFIG.to_dict(), {"seed_used": a.seed}, a.out / "runs")
    t0 = time.time()
    rec = reconstruct(a.images, a.out, focal, seed=a.seed)
    report = {"measured": True, **model_summary(rec, len(files)), "seconds": time.time() - t0}
    if a.markers and a.clicks:
        sim, report["georeferencing"] = place_with_markers(
            rec, read_clicks(a.clicks), read_markers(a.markers)
        )
        transform(rec, sim)
    else:
        print("no markers given: scale and position come from photo GPS only (metres of error)")
    final = a.out / "georeferenced"
    final.mkdir(exist_ok=True)
    rec.write(final)
    rec.export_PLY(final / "points.ply")
    (a.out / "sfm_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
