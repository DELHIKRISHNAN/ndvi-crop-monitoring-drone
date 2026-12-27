"""Dense point cloud with COLMAP's multi-view stereo, for comparison with Gaussian Splatting.

python -m agri3d.dense --model out/georeferenced --images photos/ --out out/dense

Needs an NVIDIA GPU and the CUDA build of COLMAP (see notebooks/gsplat.ipynb). For a simulated
flight, --scene-seed compares the cloud with the true surface.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from agri3d.config import CONFIG, RESULTS_DIR
from agri3d.seeding import save_run_config, set_seed

OUT = RESULTS_DIR / "dense_mvs_metrics.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scene-seed", type=int, help="seed used by agri3d.scene3d")
    a = ap.parse_args()
    import pycolmap

    if not pycolmap.has_cuda:
        raise SystemExit("dense stereo needs an NVIDIA GPU: use notebooks/gsplat.ipynb")
    set_seed(a.seed)
    save_run_config("dense.py", CONFIG.to_dict(), {"seed_used": a.seed})
    t0 = time.time()
    if not (a.out / "sparse").exists():
        pycolmap.undistort_images(a.out, a.model, a.images)
    pycolmap.patch_match_stereo(a.out)
    fused = a.out / "fused"
    fused.mkdir(exist_ok=True)
    cloud = pycolmap.stereo_fusion(fused, a.out)
    cloud.export_PLY(a.out / "fused.ply")
    pts = np.array([p.xyz for p in cloud.points3D.values()])
    if not len(pts):
        raise SystemExit("the dense cloud is empty")
    res = {
        "measured": True,
        "synthetic": a.scene_seed is not None,
        "n_points": len(pts),
        "minutes": (time.time() - t0) / 60,
    }
    if a.scene_seed is not None:
        from agri3d.evaluate_sfm import surface_error
        from agri3d.scene3d import make_scene

        res["surface"] = surface_error(pts, make_scene(a.scene_seed))
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
