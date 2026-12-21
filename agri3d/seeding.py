"""Seeding and run-config logging (ground rule 2)."""

from __future__ import annotations

import datetime as dt
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from agri3d.config import RUNS_DIR


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def save_run_config(
    script: str,
    config: dict[str, Any],
    extra: dict[str, Any] | None = None,
    runs_dir: Path = RUNS_DIR,
) -> Path:
    """Write config.yaml to results/runs/<timestamp>/ and return that folder."""
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = runs_dir / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "script": script,
        "timestamp": stamp,
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "argv": sys.argv,
        "config": config,
        **(extra or {}),
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(payload, sort_keys=False))
    return run_dir
