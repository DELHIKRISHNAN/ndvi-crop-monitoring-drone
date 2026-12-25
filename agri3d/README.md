# agri3d

3D multispectral crop reconstruction and generative RGB-to-NIR estimation, built phase by phase
on top of this repository.

**Status:** Phase 1 (estimating near-infrared from ordinary RGB images) is measured on a public
dataset. Phase 2 (aligning RGB and NIR photos) is measured on **synthetic pairs only**. 3D
reconstruction and results on our own drone images do not exist yet.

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
- **Later phases** will add limits of their own: a small plot, uncalibrated consumer cameras and few
  ground-truth points.

## Not measured yet

- Diffusion with a later start step on the full test set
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
- Wang et al., Image Quality Assessment (SSIM), IEEE TIP 2004
