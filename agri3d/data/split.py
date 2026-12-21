"""Field-level train/val/test split of Agriculture-Vision tiles.

Tile filenames are FIELDID_x1-y1-x2-y2.jpg; all tiles of one field go to one split.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from agri3d.config import CONFIG
from agri3d.seeding import save_run_config, set_seed


def field_id(tile_name: str) -> str:
    stem = Path(tile_name).stem
    if "_" not in stem:
        raise ValueError(f"not an Agriculture-Vision tile name: {tile_name}")
    return stem.split("_", 1)[0]


def group_by_field(tile_names: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for t in tile_names:
        groups[field_id(t)].append(Path(t).stem)
    return {k: sorted(v) for k, v in sorted(groups.items())}


def split_fields(
    fields: list[str], fractions: tuple[float, float, float], seed: int
) -> dict[str, list[str]]:
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    order = sorted(fields)
    rng = np.random.default_rng(seed)
    perm = [order[i] for i in rng.permutation(len(order))]
    n_train = int(round(fractions[0] * len(perm)))
    n_val = int(round(fractions[1] * len(perm)))
    return {
        "train": sorted(perm[:n_train]),
        "val": sorted(perm[n_train : n_train + n_val]),
        "test": sorted(perm[n_train + n_val :]),
    }


def make_split(rgb_dir: Path, fractions, seed: int) -> dict:
    groups = group_by_field([p.name for p in rgb_dir.glob("*.jpg")])
    fsplit = split_fields(list(groups), fractions, seed)
    return {
        "seed": seed,
        "fractions": list(fractions),
        "fields": fsplit,
        "tiles": {k: [t for f in v for t in groups[f]] for k, v in fsplit.items()},
        "counts": {
            k: {"fields": len(v), "tiles": sum(len(groups[f]) for f in v)}
            for k, v in fsplit.items()
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--out", type=Path, default=CONFIG.data.split_file)
    a = ap.parse_args()
    set_seed(a.seed)
    save_run_config("data/split.py", CONFIG.to_dict(), {"seed_used": a.seed})
    split = make_split(
        CONFIG.data.agvision_root / CONFIG.data.rgb_subdir, CONFIG.data.split_fractions, a.seed
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(split, indent=1))
    print(json.dumps(split["counts"]))


if __name__ == "__main__":
    main()
