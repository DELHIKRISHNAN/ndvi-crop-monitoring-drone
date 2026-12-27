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
LOCAL_DIR = AGRI3D_DIR / "local"  # git-ignored: real plot location and private outputs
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
class FlightConfig:
    """Capture flights (Phase 3). All values are ours; check them against your own drone.

    The example plot is in the open Atlantic on purpose: it is not a real field and cannot be
    flown by accident. Put real corners in agri3d/local/plot.json (git-ignored), see
    docs/capture_protocol.md.
    """

    corners: tuple[tuple[float, float], ...] = (  # (lat, lon), about 24 m x 14 m
        (10.0000000, -30.0000000),
        (10.0000000, -29.9997810),
        (10.0001266, -29.9997810),
        (10.0001266, -30.0000000),
    )
    home_offset_m: tuple[float, float] = (-6.0, -6.0)  # east, north of the first corner
    altitude_m: float = 10.0
    speed_mps: float = 1.2
    front_overlap: float = 0.75  # from the project brief
    side_overlap: float = 0.70
    oblique_deg: float = 35.0  # camera tilt away from straight down
    canopy_top_m: float = 1.0  # overlap is guaranteed at this height, not only on the ground
    # Raspberry Pi Camera Module 3 (standard lens), 2304 x 1296 mode. Assumed for both cameras.
    hfov_deg: float = 66.0
    vfov_deg: float = 41.0
    image_px: tuple[int, int] = (2304, 1296)
    shutter_s: float = 1 / 1000
    max_blur_px: float = 0.5
    min_photo_interval_s: float = 1.0  # time needed to save one raw pair; measure it on the Pi
    max_flight_min: float = 12.0
    turn_s: float = 5.0  # allowance per turn when estimating flight time
    fence_buffer_m: float = 10.0
    firmware: int = 3  # MAV_AUTOPILOT: 3 = ArduPilot, 12 = PX4
    solar_window_h: float = 2.0  # fly within this many hours of solar noon
    n_markers: int = 5


@dataclass(frozen=True)
class RadiometryConfig:
    """Brightness correction and its simulated test. Plausible values, not our cameras."""

    panel_reflectance: tuple[float, ...] = (0.05, 0.25, 0.55)
    saturation: float = 0.98  # share of full scale above which a pixel is not trusted
    max_panel_drift: float = 0.05  # warn when the before and after panel readings differ more
    n_flats: int = 20
    # simulation
    n_flight_pairs: int = 20
    metres_per_px: float = 0.02
    cell_px: int = 5  # NDVI maps are compared on cells of this many pixels
    bits: int = 10
    black_level: int = 64
    full_well: float = 6000.0  # electrons at full scale (shot noise)
    read_noise: float = 4.0  # electrons
    auto_target: float = 0.35  # mean brightness that exposure is set to, share of full scale
    exposure_spread: float = 0.10  # exposure differs between flights (1 sigma, relative)
    light_level: tuple[float, float] = (0.6, 1.0)
    nir_red_ratio: tuple[float, float] = (0.85, 1.15)  # colour of the light between flights
    drift_common: float = 0.04  # change of brightness within a flight (1 sigma)
    drift_band: float = 0.01  # part of the drift that differs between bands
    panel_error: float = 0.02  # error in the panels' known reflectance (1 sigma, relative)
    flat_unevenness: float = 0.02  # brightness slope across the flat-field target
    position_jitter_m: float = 0.3


@dataclass(frozen=True)
class SfmConfig:
    """3D reconstruction with COLMAP (Phase 4) and its simulated test. All values are ours."""

    camera_model: str = "RADIAL"
    max_features: int = 2048
    neighbours: int = 20  # photos matched with each photo, nearest by GPS
    gps_sigma_m: tuple[float, float, float] = (2.0, 2.0, 4.0)  # trust in photo GPS: east, north, up
    min_marker_views: int = 3
    max_marker_px: float = 5.0  # drop a marker click further than this from its fitted position
    holdout_every: int = 8  # Gaussian Splatting test views (from the project brief)
    # simulation
    n_scenes: int = 3
    image_px: tuple[int, int] = (960, 540)
    texture_m: float = 0.015
    margin_m: float = 12.0
    terrain_m: float = 0.3  # ground rises and falls by about this much
    canopy_m: float = 0.5
    focal_error: float = 0.02  # true focal length vs the data sheet
    distortion: tuple[float, float] = (-0.05, 0.01)
    gps_noise_m: tuple[float, float] = (1.5, 3.0)  # horizontal, vertical (1 sigma)
    attitude_noise_deg: float = 2.0
    position_noise_m: float = 0.2
    marker_size_m: float = 0.3
    marker_survey_m: float = 0.01  # tape error per axis (1 sigma)
    click_noise_px: float = 0.5
    clicks_per_marker: int = 8
    image_noise: float = 0.01


@dataclass(frozen=True)
class SplatConfig:
    """3D Gaussian Splatting with gsplat. Learning rates follow gsplat's example trainer."""

    steps: int = 30_000
    sh_degree: int = 3
    sh_every: int = 1000  # raise the colour detail after this many steps
    ssim_weight: float = 0.2
    lr_means: float = 1.6e-4
    lr_means_final: float = 0.01  # share of lr_means left at the last step
    lr_scales: float = 5e-3
    lr_quats: float = 1e-3
    lr_opacities: float = 5e-2
    lr_sh0: float = 2.5e-3
    lr_shn: float = 2.5e-3 / 20
    init_opacity: float = 0.1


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
    flight: FlightConfig = field(default_factory=FlightConfig)
    radiometry: RadiometryConfig = field(default_factory=RadiometryConfig)
    sfm: SfmConfig = field(default_factory=SfmConfig)
    splat: SplatConfig = field(default_factory=SplatConfig)

    def to_dict(self) -> dict:
        def conv(v):
            if isinstance(v, Path):
                return v.as_posix()
            if isinstance(v, tuple):
                return [conv(x) for x in v]
            if isinstance(v, dict):
                return {k: conv(x) for k, x in v.items()}
            return v

        return conv(asdict(self))


CONFIG = Config()
