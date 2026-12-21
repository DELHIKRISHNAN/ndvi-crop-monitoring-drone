"""Screen Agriculture-Vision NIR for 8-bit overflow (values past 255 wrapping to 0).

python -m agri3d.analysis.nir_overflow --source agri3d/data/raw/data2017_miniscale
The thresholds in config.py are OURS. A flagged tile is suspicious, not proof of overflow.
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from agri3d.config import CONFIG, RESULTS_DIR
from agri3d.data.split import field_id
from agri3d.seeding import save_run_config, set_seed

OUT = RESULTS_DIR / "agvision_nir_overflow.json"


def jump_share(band: np.ndarray, valid: np.ndarray, min_jump: int) -> float:
    """Share of horizontally adjacent valid pixel pairs differing by more than min_jump."""
    pairs = valid[:, 1:] & valid[:, :-1]
    if not pairs.any():
        return float("nan")
    diff = np.abs(np.diff(band.astype(np.int16), axis=1))
    return float((diff[pairs] > min_jump).mean())


def summarise(shares: dict[str, float], flag_share: float) -> dict:
    v = np.array([s for s in shares.values() if np.isfinite(s)])
    return {
        "n_tiles": int(v.size),
        "n_fields": len({field_id(n) for n in shares}),
        "mean_jump_share": float(v.mean()),
        "n_flagged": int((v > flag_share).sum()),
        "share_flagged": float((v > flag_share).mean()),
    }


def _check_pair(nir_path: Path, bounds_path: Path, min_jump: int) -> tuple[str, float]:
    nir = np.asarray(Image.open(nir_path))
    valid = np.asarray(Image.open(bounds_path)) > 0
    return nir_path.stem, jump_share(nir, valid, min_jump)


def folder_shares(root: Path, min_jump: int, workers: int = 4) -> dict[str, float]:
    """Every NIR tile of an extracted archive."""
    paths = sorted((root / CONFIG.data.nir_subdir).glob("*.jpg"))
    bounds = root / CONFIG.data.bounds_subdir
    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(lambda p: _check_pair(p, bounds / f"{p.stem}.png", min_jump), paths))


def archive_shares(archive: Path, min_jump: int) -> dict[str, float]:
    """Every NIR tile of a .tar.gz, read in one pass without extracting it to disk."""
    bounds: dict[str, np.ndarray] = {}
    shares: dict[str, float] = {}
    with tarfile.open(archive, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            folder, name = Path(m.name).parent.as_posix(), Path(m.name).stem
            if folder.endswith("/" + CONFIG.data.bounds_subdir):
                img = np.asarray(Image.open(io.BytesIO(tar.extractfile(m).read())))
                bounds[name] = np.packbits(img > 0)
            elif folder.endswith("/" + CONFIG.data.nir_subdir):
                nir = np.asarray(Image.open(io.BytesIO(tar.extractfile(m).read())))
                valid = np.unpackbits(bounds[name], count=nir.size).reshape(nir.shape) > 0
                shares[name] = jump_share(nir, valid, min_jump)
    return shares


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="extracted folder or .tar.gz")
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    a = ap.parse_args()
    set_seed(a.seed)
    q = CONFIG.quality
    save_run_config(
        "analysis/nir_overflow.py", CONFIG.to_dict(), {"seed_used": a.seed, "source": str(a.source)}
    )
    read = folder_shares if a.source.is_dir() else archive_shares
    shares = read(a.source, q.min_jump)
    row = {
        "measured": True,
        "sample": "all tiles in the archive",
        "mask": "field_bounds only",
        "min_jump": q.min_jump,
        "flag_share": q.flag_share,
        **summarise(shares, q.flag_share),
    }
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[a.source.name.removesuffix(".tar.gz")] = row
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(row))


if __name__ == "__main__":
    main()
