"""All agri3d settings in one place.

Every threshold and modelling choice here is OURS (chosen for this project), not a
published standard, unless a comment says otherwise.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

AGRI3D_DIR = Path(__file__).resolve().parent
RESULTS_DIR = AGRI3D_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"
FIGURES_DIR = RESULTS_DIR / "figures"
RAW_DIR = AGRI3D_DIR / "data" / "raw"
# 2019, not 2017: the 2017 NIR band overflows (results/agvision_nir_overflow.json).
DATASET = "data2019_miniscale"
# Set AGRI3D_DATA_ROOT to the folder that contains DATASET if it is not in data/raw/.
DATA_ROOT = Path(os.environ.get("AGRI3D_DATA_ROOT") or RAW_DIR)
MODELS_DIR = AGRI3D_DIR / "models" / DATASET  # per dataset, so runs never mix


@dataclass(frozen=True)
class DataConfig:
    dataset: str = DATASET
    agvision_root: Path = DATA_ROOT / DATASET
    rgb_subdir: str = "field_images/rgb"
    nir_subdir: str = "field_images/nir"
    bounds_subdir: str = "field_bounds"  # 255 = inside field boundary (dataset convention)
    masks_subdir: str = "field_masks"  # 255 = valid pixel (dataset convention)
    tile_size: int = 512
    # Ours: field-level split fractions (train, val, test).
    split_fractions: tuple[float, float, float] = (0.70, 0.15, 0.15)
    split_file: Path = RESULTS_DIR / "agvision_field_split.json"


@dataclass(frozen=True)
class NDVIConfig:
    eps: float = 1e-6
    # Ours; identical to vision/classify.py NDVIThresholds defaults so both modules agree.
    # NDVI < severe -> class 0 (stressed / bare), < moderate -> 1, else 2 (healthy).
    severe_stress: float = 0.2
    moderate_stress: float = 0.5


@dataclass(frozen=True)
class QualityConfig:
    # Ours: a neighbouring-pixel NIR jump above min_jump (of 255) suggests 8-bit overflow.
    min_jump: int = 200
    # Ours: flag a tile when more than this share of neighbouring pairs jump.
    flag_share: float = 0.001


@dataclass(frozen=True)
class BaselineConfig:
    n_train_pixels: int = 2_000_000
    texture_window: int = 5
    max_iter: int = 300
    learning_rate: float = 0.1
    max_leaf_nodes: int = 63


@dataclass(frozen=True)
class Pix2PixConfig:
    lambda_l1: float = 100.0  # value from Isola et al. 2017
    lr: float = 2e-4
    betas: tuple[float, float] = (0.5, 0.999)
    batch_size: int = 8
    crop: int = 256
    epochs: int = 30


@dataclass(frozen=True)
class DiffusionConfig:
    base_channels: int = 64
    train_timesteps: int = 1000
    schedule: str = "cosine"
    ddim_steps: int = 50
    ddim_eta: float = 0.0
    n_samples: int = 5
    batch_size: int = 8
    crop: int = 256
    iterations: int = 40_000
    lr: float = 2e-4


@dataclass(frozen=True)
class TimingConfig:
    warmup: int = 3
    repeats: int = 20


@dataclass(frozen=True)
class RegistrationConfig:
    """RGB-to-NIR alignment (Phase 2). All values are ours."""

    n_features: int = 4000
    ratio_test: float = 0.85  # looser than usual: RGB and NIR descriptors differ
    ransac_px: float = 3.0
    min_inliers: int = 10
    pyramid: tuple[int, ...] = (8, 4, 2, 1)
    ecc_iterations: int = 100
    ecc_eps: float = 1e-5
    mi_bins: int = 32
    search_px: int = 48  # coarse shift search radius for ecc and mi, full-resolution pixels
    max_corner_shift: float = 0.25  # reject larger corner moves (share of image width)
    success_px: float = 2.0  # a pair succeeds when its median marker error is below this
    marker_grid: int = 7  # known points per side
    edge_px: int = 3  # half-width of the "plant edge" band


@dataclass(frozen=True)
class SyntheticConfig:
    """Simulated two-camera rig over a row crop. Plausible values, not our measured rig."""

    width: int = 640
    height: int = 480
    rgb_fx: float = 500.0
    nir_fx: float = 512.0
    baseline_m: tuple[float, float, float] = (0.040, 0.003, 0.002)
    rig_rotation_deg: tuple[float, float, float] = (0.8, -1.2, 1.5)
    altitude_m: tuple[float, float] = (4.0, 8.0)
    tilt_deg: float = 4.0  # maximum tilt from looking straight down
    altitude_error: float = 0.05  # altimeter error (1 sigma, relative) for the calibrated method
    canopy_height_m: tuple[float, float] = (0.1, 0.5)
    texture_m_per_px: float = 0.008
    noise: float = 0.01
    n_pairs: int = 60
    # known warp applied to real Agriculture-Vision NIR tiles
    warp_rotation_deg: float = 3.0
    warp_scale: float = 0.03
    warp_shift_px: float = 15.0
    warp_corner_px: float = 4.0
    warp_crop_px: int = 384
    # checkerboard for the calibration test
    board: tuple[int, int] = (9, 6)
    square_m: float = 0.025
    n_board_views: int = 20


@dataclass(frozen=True)
class Config:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    ndvi: NDVIConfig = field(default_factory=NDVIConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    pix2pix: Pix2PixConfig = field(default_factory=Pix2PixConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)

    def to_dict(self) -> dict:
        def conv(v):
            if isinstance(v, Path):
                return v.as_posix()
            if isinstance(v, tuple):
                return list(v)
            if isinstance(v, dict):
                return {k: conv(x) for k, x in v.items()}
            return v

        return conv(asdict(self))


CONFIG = Config()
