# agri3d

3D multispectral crop reconstruction and generative RGB-to-NIR estimation, built phase by phase
on top of this repository.

**Status:** Phase 1 (estimating near-infrared from ordinary RGB images) is measured on a public
dataset. Phase 2 (aligning RGB and NIR photos) is measured on **synthetic pairs only**.
Phase 3 has flight plans, a capture protocol and brightness correction, measured in **simulation
only**; nothing has been flown. Phase 4 has 3D reconstruction, also measured on **simulated flights
only**; Gaussian Splatting is written but has not been run. 3D NDVI and results on our own drone images do not exist yet.

Every table below is generated from the files in `results/` by `python -m agri3d.report`.

## Phase 1: can RGB replace a NIR camera?

NDVI needs a near-infrared (NIR) band, which ordinary cameras do not record. Three models predict
NIR from RGB: a per-pixel gradient-boosting **baseline**, **pix2pix** (a conditional GAN) and a
**conditional diffusion** model with DDIM sampling. NDVI is then computed from the predicted NIR
and the real red band.

```mermaid
flowchart LR
  A[Agriculture-Vision 2019 tiles] --> B[Split by field]
  B --> C[Per-pixel baseline]
  B --> D[pix2pix]
  B --> E[Conditional diffusion]
  C & D & E --> F[Predicted NIR]
  F --> G[NDVI and stress class]
  G --> H[Errors on unseen fields]
  H --> I[Field-level confidence intervals]
```

### Results on unseen fields

![NDVI error and stress class changes for each model](../img/agri3d_model_comparison.png)

Mean over test tiles. Lower is better, except for SSIM and PSNR. "Class change" is the share of
pixels whose three-level stress label changes when predicted NIR replaces real NIR.

<!-- metrics:begin -->
| Model | NDVI MAE | NDVI RMSE | Class change | NIR MAE | NIR RMSE | NIR SSIM | NIR PSNR (dB) | NDVI MAE, brightness-matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Flat guess (training mean) | 0.168 | 0.195 | 25.5% | 0.153 | 0.174 | 0.328 | 15.6 | 0.092 |
| Per-pixel baseline | 0.100 | 0.124 | 11.8% | 0.093 | 0.111 | 0.549 | 19.9 | 0.071 |
| pix2pix | 0.114 | 0.141 | 13.4% | 0.098 | 0.119 | 0.536 | 19.5 | 0.066 |
| Diffusion | 0.173 | 0.193 | 24.3% | 0.157 | 0.171 | 0.588 | 16.5 | 0.064 |
| Flat true tile mean (uses real NIR) | 0.092 | 0.122 | 12.9% | 0.085 | 0.108 | 0.360 | 20.1 | 0.092 |
<!-- metrics:end -->

- "Flat guess" predicts one constant everywhere. A model must beat it to be useful.
- "Flat true tile mean" and "brightness-matched" use the real NIR of the test tile. They are
  diagnostics and cannot be achieved in practice.

**What this shows**

- The simple baseline and pix2pix both beat the flat guess. Diffusion, as sampled here, does not
  on NDVI error.
- pix2pix does not improve on the much simpler baseline for raw NDVI error.
- Both generative models reproduce the pattern inside a tile better than the baseline once overall
  brightness and contrast are corrected with the real NIR. Their main weakness is absolute level.

### Are the differences real?

Whole fields are resampled, because tiles from one field are not independent. "Unclear" means the
interval contains zero. The intervals are not adjusted for the number of comparisons, so treat
results close to zero with care. They cover variation between test fields, not between training
runs: each model was trained once, with one seed.

<!-- comparison:begin -->
| Comparison | Metric | Mean difference | 95% interval | First model is |
| --- | --- | --- | --- | --- |
| Per-pixel baseline vs Flat guess (training mean) | NDVI MAE | -0.0679 | [-0.0849, -0.0520] | better |
| Per-pixel baseline vs Flat guess (training mean) | Class change share | -0.1372 | [-0.1762, -0.0995] | better |
| Per-pixel baseline vs Flat guess (training mean) | NIR MAE | -0.0604 | [-0.0721, -0.0475] | better |
| Per-pixel baseline vs Flat guess (training mean) | NIR SSIM | +0.2204 | [+0.1767, +0.2682] | better |
| Per-pixel baseline vs Flat guess (training mean) | NDVI MAE, brightness-matched | -0.0211 | [-0.0285, -0.0151] | better |
| pix2pix vs Flat guess (training mean) | NDVI MAE | -0.0532 | [-0.0776, -0.0305] | better |
| pix2pix vs Flat guess (training mean) | Class change share | -0.1215 | [-0.1627, -0.0862] | better |
| pix2pix vs Flat guess (training mean) | NIR MAE | -0.0546 | [-0.0701, -0.0395] | better |
| pix2pix vs Flat guess (training mean) | NIR SSIM | +0.2079 | [+0.1596, +0.2580] | better |
| pix2pix vs Flat guess (training mean) | NDVI MAE, brightness-matched | -0.0262 | [-0.0342, -0.0195] | better |
| Diffusion vs Flat guess (training mean) | NDVI MAE | +0.0051 | [-0.0158, +0.0267] | unclear |
| Diffusion vs Flat guess (training mean) | Class change share | -0.0127 | [-0.0599, +0.0351] | unclear |
| Diffusion vs Flat guess (training mean) | NIR MAE | +0.0044 | [-0.0193, +0.0290] | unclear |
| Diffusion vs Flat guess (training mean) | NIR SSIM | +0.2599 | [+0.2063, +0.3155] | better |
| Diffusion vs Flat guess (training mean) | NDVI MAE, brightness-matched | -0.0274 | [-0.0343, -0.0217] | better |
| pix2pix vs Per-pixel baseline | NDVI MAE | +0.0147 | [-0.0007, +0.0304] | unclear |
| pix2pix vs Per-pixel baseline | Class change share | +0.0158 | [+0.0000, +0.0377] | worse |
| pix2pix vs Per-pixel baseline | NIR MAE | +0.0058 | [-0.0035, +0.0154] | unclear |
| pix2pix vs Per-pixel baseline | NIR SSIM | -0.0125 | [-0.0291, +0.0040] | unclear |
| pix2pix vs Per-pixel baseline | NDVI MAE, brightness-matched | -0.0051 | [-0.0092, -0.0019] | better |
| Diffusion vs Per-pixel baseline | NDVI MAE | +0.0730 | [+0.0427, +0.1056] | worse |
| Diffusion vs Per-pixel baseline | Class change share | +0.1246 | [+0.0666, +0.1939] | worse |
| Diffusion vs Per-pixel baseline | NIR MAE | +0.0648 | [+0.0374, +0.0938] | worse |
| Diffusion vs Per-pixel baseline | NIR SSIM | +0.0395 | [+0.0150, +0.0621] | better |
| Diffusion vs Per-pixel baseline | NDVI MAE, brightness-matched | -0.0063 | [-0.0089, -0.0037] | better |
| Diffusion vs pix2pix | NDVI MAE | +0.0583 | [+0.0226, +0.0968] | worse |
| Diffusion vs pix2pix | Class change share | +0.1088 | [+0.0414, +0.1855] | worse |
| Diffusion vs pix2pix | NIR MAE | +0.0590 | [+0.0278, +0.0920] | worse |
| Diffusion vs pix2pix | NIR SSIM | +0.0520 | [+0.0277, +0.0744] | better |
| Diffusion vs pix2pix | NDVI MAE, brightness-matched | -0.0012 | [-0.0043, +0.0024] | unclear |

10,000 resamples of 185 fields (3,030 tiles).
<!-- comparison:end -->

### Diffusion uncertainty

The spread of the diffusion samples should be larger where the prediction is wrong. It is almost
unrelated to the error here, so **the uncertainty map must not be used as a confidence map**.

<!-- uncertainty:begin -->
| Sample spread versus | Spearman correlation |
| --- | --- |
| NIR absolute error | 0.054 |
| NDVI absolute error | 0.029 |
<!-- uncertainty:end -->

### Diffusion brightness check

Diffusion often gets the overall brightness of a tile wrong. One suspect is our sampler: at the
noisiest step almost no signal is left, and the first step divides by it (Lin et al. 2024 describe
the related schedule problem). The check compares later start steps on validation tiles only. The
test results above use the original start step (the first row).

- **Partly confirmed.** Starting later lowers the NIR error on average, so the first step does
  contribute. The NDVI gain is not clear on this small sample.
- **It is not the main cause.** Large brightness errors remain at every start step, in both
  directions. Part of the level may not be recoverable from RGB at all (see Limitations).
- A later start has not been run on the test set, so it is not claimed as an improvement there.

<!-- start:begin -->
| Start step | Signal left | Brightness error (absolute) | Tiles too bright | NIR MAE | Change, 95% interval | NDVI MAE | Change, 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 999 | 2.4e-09 | 0.204 | 50% | 0.231 | - | 0.279 | - |
| 979 | 0.00097 | 0.175 | 54% | 0.194 | [-0.065, -0.010] | 0.242 | [-0.087, +0.009] |
| 939 | 0.0087 | 0.165 | 54% | 0.185 | [-0.088, -0.007] | 0.234 | [-0.110, +0.015] |
| 899 | 0.024 | 0.164 | 54% | 0.187 | [-0.088, -0.002] | 0.237 | [-0.111, +0.020] |

24 validation tiles, one per field, 1 sample each.
<!-- start:end -->

### Speed

The hardware differs, so the baseline (CPU) and the neural models (GPU) are not directly comparable.

<!-- timing:begin -->
| Model | Median s per 512x512 tile | 90th percentile | Hardware |
| --- | --- | --- | --- |
| Per-pixel baseline | 1.2 | 1.23 | AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD (CPU) |
| pix2pix | 0.0114 | 0.0119 | NVIDIA GeForce RTX 3060 (GPU) |
| Diffusion | 17.1 | 17.1 | NVIDIA GeForce RTX 3060 (GPU) |
<!-- timing:end -->

## Phase 2: aligning RGB and NIR photos

Two cameras side by side never see exactly the same picture, so red and NIR pixels do not match and
NDVI goes wrong, mostly at plant edges. `register.py` finds the homography from RGB to NIR pixels.

**These are synthetic tests, not flights.** Each pair has a known true alignment:

- **Crop scenes:** a computer-generated row crop with raised plants, seen by two simulated cameras.
- **Warped tiles:** real, aligned RGB and NIR from unseen test fields, with a known shift, rotation
  and stretch added to the NIR.

![Red and NIR overlaid, NDVI, and NDVI error before and after alignment](results/figures/registration_synthetic.png)

Errors are measured at a grid of known points. A pair succeeds when its median error is below our
own limit in `config.py`. Pairs a method gives up on are counted as unaligned, not dropped. "Wrong
without warning" is the share of pairs where a method returned a bad result as if it were good.

**Crop scenes**

<!-- reg-crop:begin -->
| Method | Median error (px) | Mean | 95th percentile | Success (95% interval) | Wrong without warning | NDVI error at plant edges | Elsewhere |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No alignment | 11.44 | 12.55 | 22.95 | 0% (0% to 6%) | - | 0.062 | 0.050 |
| ORB features | 11.47 | 12.82 | 23.30 | 0% (0% to 6%) | 2% | 0.062 | 0.051 |
| SIFT features | 0.20 | 2.52 | 17.41 | 82% (70% to 89%) | 0% | 0.021 | 0.019 |
| ECC on edges | 0.27 | 8.44 | 47.52 | 65% (52% to 76%) | 22% | 0.031 | 0.028 |
| Mutual information | 0.07 | 0.09 | 0.23 | 100% (94% to 100%) | 0% | 0.011 | 0.011 |
| Best of SIFT, ECC, MI | 0.12 | 0.15 | 0.38 | 100% (94% to 100%) | 0% | 0.011 | 0.011 |
| Calibration + flight height | 0.18 | 0.22 | 0.47 | 100% (94% to 100%) | 0% | 0.012 | 0.011 |
| True alignment (reference) | 0.00 | 0.00 | 0.00 | 100% (94% to 100%) | - | 0.012 | 0.011 |

60 pairs.
<!-- reg-crop:end -->

**Warped real tiles**

<!-- reg-tiles:begin -->
| Method | Median error (px) | Mean | 95th percentile | Success (95% interval) | Wrong without warning | NDVI error at plant edges | Elsewhere |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No alignment | 12.60 | 12.56 | 22.21 | 0% (0% to 6%) | - | 0.174 | 0.098 |
| ORB features | 1.69 | 6.54 | 22.05 | 52% (39% to 64%) | 17% | 0.130 | 0.062 |
| SIFT features | 1.10 | 5.07 | 20.48 | 63% (51% to 74%) | 12% | 0.108 | 0.054 |
| ECC on edges | 0.97 | 4.10 | 19.37 | 72% (59% to 81%) | 20% | 0.108 | 0.052 |
| Mutual information | 1.12 | 10.21 | 48.70 | 62% (49% to 73%) | 38% | 0.119 | 0.059 |
| Best of SIFT, ECC, MI | 0.88 | 2.46 | 9.01 | 78% (66% to 87%) | 22% | 0.094 | 0.044 |
| True alignment (reference) | 0.00 | 0.00 | 0.00 | 100% (94% to 100%) | - | 0.013 | 0.009 |

60 pairs.
<!-- reg-tiles:end -->

**What this shows**

- Alignment matters: without it, NDVI errors at plant edges are several times larger.
- On real tiles, running SIFT, ECC and mutual information and keeping the result whose edges agree
  best succeeded most often. Its lead over ECC alone is small but consistent (paired comparison in
  `results/registration_metrics.json`).
- It still fails on some tiles, and gives no warning when it does. Results on real flights must
  therefore be checked against ground markers.
- The crop scenes are clearly easier than the real tiles. Trust the real tiles more.
- Checkerboard calibration plus flight height works without relying on image content, but this test
  flatters it: the simulated rig is rigid, in sync and free of leftover lens distortion.

**Calibration check**

<!-- calibration:begin -->
| Simulated checkerboard calibration | Value |
| --- | --- |
| Views used | 19 of 20 |
| RGB / NIR reprojection error (px) | 0.034 / 0.045 |
| RGB / NIR focal length error | 0.01% / 0.07% |
| Rotation error between cameras | 0.015 degrees |
| Distance error between cameras | 0.28 mm |
<!-- calibration:end -->

To align your own pair, or calibrate from your own checkerboard photos:

```bash
python -m agri3d.register --rgb a.jpg --nir b.jpg --method best --out aligned_nir.png
python -m agri3d.calibrate --rgb-dir boards/rgb --nir-dir boards/nir --square-mm 25
```

## Phase 3: flying the plot and correcting brightness

- **[Capture protocol](docs/capture_protocol.md):** checklists for the cameras, panels, ground
  markers and flights.
- **Flight plans:** `flight_plan.py` writes a straight-down grid and an oblique grid for
  QGroundControl from the plot corners. The [example plans](results/flight_plans/) use a plot in the
  open ocean. A real plot goes in `agri3d/local/`, which git ignores, so its location stays private.
- **Brightness correction:** `radiometry.py` removes the darkening towards image corners (vignette)
  using flat-field photos, then converts brightness to reflectance with panels of known reflectance
  (the empirical line method).

**These are simulated flights.** Each simulated plot is flown twice under different light and exposure
while the crop stays the same, so any NDVI change comes from the camera or the light.

![NDVI maps of two simulated flights before and after correction](results/figures/radiometry_synthetic.png)

<!-- radiometry:begin -->
| Method | NDVI difference between flights | Stress class changes between flights | NDVI error vs truth | Wrong stress class |
| --- | --- | --- | --- | --- |
| Raw brightness | 0.078 (0.056 to 0.102) | 5.6% (4.0% to 7.3%) | 0.171 (0.148 to 0.193) | 16.6% (14.2% to 19.0%) |
| Vignette correction only | 0.078 (0.056 to 0.102) | 5.5% (3.9% to 7.2%) | 0.179 (0.160 to 0.197) | 17.2% (15.1% to 19.2%) |
| Panels only | 0.005 (0.004 to 0.006) | 1.0% (0.7% to 1.2%) | 0.025 (0.018 to 0.032) | 4.2% (2.8% to 5.9%) |
| Vignette + panels | 0.004 (0.003 to 0.005) | 0.6% (0.5% to 0.8%) | 0.008 (0.006 to 0.010) | 1.1% (0.8% to 1.5%) |
| Vignette + panels, ordinary 8-bit photos | 0.005 (0.004 to 0.006) | 0.6% (0.5% to 0.8%) | 0.041 (0.038 to 0.044) | 7.6% (7.1% to 8.2%) |
| Vignette + panels, auto exposure left on | 0.073 (0.052 to 0.095) | 18.9% (10.2% to 29.3%) | 0.046 (0.035 to 0.056) | 10.8% (6.6% to 15.7%) |

Mean and 95% interval over 20 simulated plots.
<!-- radiometry:end -->

**What this shows**

- Without correction, the same unchanged crop gets clearly different NDVI on two flights.
- The panels do most of the work. Vignette correction alone does not help, but added to the panels it
  brings NDVI closer to the truth.
- **Two flights agreeing does not prove NDVI is right.** Ordinary 8-bit photos agree between flights
  almost as well as raw ones, yet are several times further from the truth. Save raw photos.
- **Fixed exposure is essential.** With auto exposure left on, the flights disagree about as much as
  with no correction at all, and more of the plot changes stress class.

## Phase 4: 3D reconstruction

```mermaid
flowchart LR
  A[Drone photos with GPS] --> B[COLMAP: camera positions and sparse points]
  C[Surveyed ground markers] --> D[Scale and position]
  B --> D
  D --> E[Metric 3D model]
  E --> F[3D Gaussian Splatting, GPU]
  E --> G[Dense point cloud, GPU]
```

- **`sfm.py`** finds where every photo was taken, using photo GPS as a loose hint, then scales and
  positions the model with ground markers. It runs on an ordinary laptop, and the same photos and
  seed give the same model on the same computer.
- **`splat.py`** trains 3D Gaussian Splatting and scores it on every 8th photo, kept out of training.
  **`dense.py`** builds COLMAP's dense cloud. Both need an NVIDIA GPU:
  [`notebooks/gsplat.ipynb`](notebooks/gsplat.ipynb).
- **`scene3d.py`** simulates the Phase 3 flights over uneven ground with raised plants, a distorted
  lens, wind, noisy GPS, tape error and imprecise marker clicks. The true shape is known.

![Position error at markers for GPS and ground markers](results/figures/sfm_synthetic.png)

Marker error is the honest version: each marker is checked with a model placed using only the others.

<!-- sfm:begin -->
| Simulated flights | Straight-down photos only | Straight-down + oblique photos |
| --- | --- | --- |
| Photos placed | 85 of 85 | 256 of 256 |
| Reprojection error (px) | 0.54 (0.48 to 0.57) | 0.49 (0.47 to 0.51) |
| Photos per 3D point | 4.5 (4.5 to 4.7) | 4.3 (4.1 to 4.5) |
| Focal length error (%) | 1.09 (0.37 to 1.52) | 0.44 (0.33 to 0.53) |
| **Marker error, marker left out (cm)** | 7.1 (6.7 to 7.7) | 4.4 (3.9 to 5.0) |
| Marker error, GPS only (cm) | 110 (67 to 142) | 54 (52 to 57) |
| Camera position error (cm) | 17.3 (15.6 to 19.7) | 8.7 (7.4 to 11.4) |
| Bare-ground height error (cm) | 3.0 (2.1 to 3.5) | 3.7 (2.6 to 4.5) |
| Height error, all points (cm) | 5.4 (3.4 to 6.4) | 9.0 (7.6 to 10.0) |

Mean (smallest to largest) over 3 simulated plots.
<!-- sfm:end -->

<!-- gpu3d:begin -->
| Needs a GPU | Result |
| --- | --- |
| 3D Gaussian Splatting | Not measured: needs an NVIDIA GPU: run notebooks/gsplat.ipynb |
| COLMAP dense point cloud | Not measured: needs an NVIDIA GPU: run notebooks/gsplat.ipynb |
<!-- gpu3d:end -->

**What this shows**

- **Ground markers matter most.** Without them, the model is off by around half a metre or more,
  because it can only be as well placed as the photo GPS.
- **Oblique photos improve the camera estimate.** They pin down the focal length, which straight-down
  photos confuse with flight height, and they reduce the error at markers and camera positions.
- **Oblique photos do not improve the measured ground height here.** Heights are also much less
  accurate on plants than on bare ground, because plant sides are steep and partly hidden.

With your own photos (file formats are at the top of `agri3d/sfm.py`):

```bash
python -m agri3d.sfm --images photos/ --markers markers.csv --clicks clicks.csv \
  --out agri3d/local/sfm
```

## Data

[Agriculture-Vision](https://arxiv.org/abs/2001.01306), downloaded from the official public bucket.
The terms allow non-commercial research only and forbid redistribution, so images, image panels and
trained models are not in this repository.

<!-- manifest:begin -->
| Archive | GB | Accessed | Licence |
| --- | --- | --- | --- |
| data2017_miniscale.tar.gz | 1.88 | 2026-12-17 | Agriculture-Vision Dataset Terms of Use (IntelinAir): non-commercial research only, no redistribution |
| data2019_miniscale.tar.gz | 5.53 | 2026-12-21 | Agriculture-Vision Dataset Terms of Use (IntelinAir): non-commercial research only, no redistribution |
<!-- manifest:end -->

All tiles from one field stay in the same split.

<!-- data:begin -->
| 2019 split | Tiles | Fields |
| --- | --- | --- |
| train set | 15,789 | 864 |
| val set | 3,808 | 185 |
| test set | 3,030 | 185 |

| NIR overflow screen | Tiles | Flagged | Share |
| --- | --- | --- | --- |
| data2017_miniscale | 8,345 | 6,425 | 76.99% |
| data2019_miniscale | 22,627 | 2 | 0.01% |
<!-- data:end -->

The 2017 archive was used first and then dropped: its NIR band shows signs of 8-bit overflow (bright
pixels wrapping to black). Its results are archived in `results/2017_nir_overflow/` and are not a
fair comparison of the models.

## Settings

All settings are in `config.py`. Thresholds are our own choices, not published standards.

<!-- settings:begin -->
| Setting | Value |
| --- | --- |
| Seed | 42 |
| NDVI class limits (ours) | 0.2, 0.5 |
| Baseline training pixels | 2,000,000 |
| pix2pix epochs | 30 |
| Diffusion training steps | 40,000 |
| DDIM steps / samples | 50 / 5 |
<!-- settings:end -->

## Reproduce

Run from the repository root. Read the dataset's Terms of Use first; the archive is larger than
5 GB, which the download script only accepts with the extra flag.

```bash
pip install -r agri3d/requirements.txt
python -m agri3d.data.fetch_agvision --owner-approved-large
tar -xzf agri3d/data/raw/data2019_miniscale.tar.gz -C agri3d/data/raw
python -m agri3d.analysis.nir_overflow --source agri3d/data/raw/data2019_miniscale
python -m agri3d.data.split --seed 42

python -m agri3d.rgb2nir.baseline --seed 42
python -m agri3d.rgb2nir.train_torch --model pix2pix --seed 42 --device cuda
python -m agri3d.rgb2nir.train_torch --model diffusion --seed 42 --device cuda

python -m agri3d.evaluate_rgb2nir --model ref_const_train_mean --seed 42
python -m agri3d.evaluate_rgb2nir --model ref_oracle_const_tile_mean --seed 42
python -m agri3d.evaluate_rgb2nir --model baseline --seed 42
python -m agri3d.evaluate_rgb2nir --model pix2pix --seed 42 --device cuda
python -m agri3d.evaluate_rgb2nir --model diffusion --seed 42 --device cuda

python -m agri3d.analysis.compare_models --seed 42
python -m agri3d.analysis.diffusion_start_check --seed 42
python -m agri3d.analysis.plot_comparison --seed 42

python -m agri3d.calibrate --synthetic --seed 42
python -m agri3d.evaluate_registration --seed 42
python -m agri3d.analysis.plot_registration --seed 42

python -m agri3d.flight_plan --seed 42
python -m agri3d.evaluate_radiometry --seed 42
python -m agri3d.analysis.plot_radiometry --seed 42

python -m agri3d.evaluate_sfm --seed 42
python -m agri3d.analysis.plot_sfm --seed 42
python -m agri3d.report
python -m pytest agri3d/tests
```

Set `AGRI3D_DATA_ROOT` if the extracted dataset is stored elsewhere. Training and evaluation of the
neural models resume if interrupted. `notebooks/rgb2nir.ipynb` holds the same steps for Colab; it
has not been run, because training was done on a local GPU. Exact GPU results can vary slightly
between hardware and library versions.

## Limitations

- **Relative NDVI.** The dataset's bands were contrast-stretched per field image before release.
  NDVI computed from them is a relative index, and the stress limits have no agronomic meaning here.
- **Brightness is partly unknowable.** That stretch is not recorded, so no model can fully recover
  the absolute NIR level from RGB.
- **Different sensor and crops.** The data come from aircraft over US farms. Nothing here has been
  tested on our own drone, cameras or plot, and performance is expected to drop.
- **One season, one split, one seed.** Results use a single year and one training run per model.
- **RGB cannot measure NIR.** A model infers plausible NIR from appearance. Stress that changes NIR
  before it changes visible colour can be missed.
- **Uncertainty is not calibrated.** See above.
- **Alignment is tested on synthetic pairs only.** In the crop scenes, soil brightness patterns are
  partly shared between RGB and NIR by design, which probably favours mutual information. Real
  photos add motion blur, exposure differences, timing gaps and lens distortion.
- **The tiles' own alignment is taken as perfect.** Any small offset already in the dataset counts
  as error against every method.
- **One homography assumes flat ground.** Tall plants keep a small offset (parallax).
- **Brightness correction is tested in simulation only.** The simulated cameras respond linearly, the
  crop reflects light equally in all directions, and photo positions and alignment are perfect. Real
  leaves look brighter or darker with the viewing angle and sun, which panels cannot correct.
- **The panels' reflectance must be known near 850 nm.** An error there shifts every NDVI value and
  does not show up when two flights are compared.
- **The flight plans have not been opened in QGroundControl or flown.** They are checked by tests of
  their geometry and structure only.
- **3D accuracy is tested on simulated flights only.** The simulated plants do not move in the wind and
  look the same from every side, the lighting is constant and the photos are sharp. Real errors will
  be larger. Only a few plots were simulated, so ranges are given instead of confidence intervals.
- **Few markers.** Five markers show whether the model fits near them, not everywhere in the plot.
- **Gaussian Splatting scores will be slightly flattering.** Camera positions are estimated from all
  photos, including the held-out ones.
- **Later phases** will add limits of their own: a small plot, uncalibrated consumer cameras and few
  ground-truth points.

## Not measured yet

- Diffusion with a later start step on the full test set
- NDVI agreement between two real flights, and the vignette of our own cameras
- The flight plans on a real drone or in a flight simulator
- 3D Gaussian Splatting and the dense point cloud (need a GPU)
- 3D reconstruction from our own photos, with surveyed markers
- Alignment on our own photos, with ground markers
- NIR estimation on our own registered RGB/NIR pairs
- Variation between training seeds
- The Colab notebook, end to end

## References

- Chiu et al., Agriculture-Vision, CVPR 2020
- Isola et al., Image-to-Image Translation with Conditional Adversarial Networks (pix2pix), CVPR 2017
- Ho et al., Denoising Diffusion Probabilistic Models, NeurIPS 2020
- Nichol and Dhariwal, Improved Denoising Diffusion Probabilistic Models, ICML 2021
- Song et al., Denoising Diffusion Implicit Models, ICLR 2021
- Lin et al., Common Diffusion Noise Schedules and Sample Steps are Flawed, WACV 2024
- Lowe, Distinctive Image Features from Scale-Invariant Keypoints (SIFT), IJCV 2004
- Rublee et al., ORB: An Efficient Alternative to SIFT or SURF, ICCV 2011
- Evangelidis and Psarakis, Parametric Image Alignment Using Enhanced Correlation Coefficient
  Maximization (ECC), IEEE TPAMI 2008
- Studholme et al., An Overlap Invariant Entropy Measure of 3D Medical Image Alignment, Pattern
  Recognition 1999
- Zhang, A Flexible New Technique for Camera Calibration, IEEE TPAMI 2000
- Smith and Milton, The Use of the Empirical Line Method to Calibrate Remotely Sensed Data to
  Reflectance, International Journal of Remote Sensing 1999
- Schönberger and Frahm, Structure-from-Motion Revisited (COLMAP), CVPR 2016
- Schönberger et al., Pixelwise View Selection for Unstructured Multi-View Stereo, ECCV 2016
- Kerbl et al., 3D Gaussian Splatting for Real-Time Radiance Field Rendering, ACM TOG 2023
- Umeyama, Least-Squares Estimation of Transformation Parameters Between Two Point Patterns, IEEE
  TPAMI 1991
- Zhang et al., The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS),
  CVPR 2018
- Wang et al., Image Quality Assessment (SSIM), IEEE TIP 2004
