# weld-seam-3dgs

Metric, photorealistic 3D surface reconstruction and automated weld-seam extraction on industrial ferromagnetic pressure vessels, captured by the **HERO 2.1** magnetic-wheel climbing robot (VISTEC × PTTEP).

The robot carries an **Intel RealSense D405** (RGB-D at ~7–10 cm standoff) and a **Livox Mid-360** LiDAR + IMU. Because COLMAP SfM fails on repetitive, specular steel, we bypass it entirely: camera poses come from **FAST-LIO2** LiDAR–inertial odometry, calibrated and refined with **LiDAR-anchored visual bundle adjustment (BA)** with forward/return loop closures. We then train Gaussian splatting models (**3DGS**, **2DGS**, **PGSR**) — including an **RGB-D-free** setup supervised only by sparse LiDAR depth and a monocular normal prior — and run downstream weld-seam centerline detection directly on rendered depth.

```text
ROS 2 bag ──► RGB-D + undistortion + robot mask ──┐
          └─► FAST-LIO2 (Apptainer) ─► 10 Hz LIO ─┼─► Hand-eye calib + exposure re-timing
                                                  │   + LiDAR-anchored visual BA (loop closures)
                                                  ▼
                         3DGS / 2DGS / PGSR ◄── Fused metric poses (1.02 px held-out)
                                 │
                                 ├─► Rendered depth & TSDF mesh ──► Seam detector (V4) & 3D oracle eval
                                 └─► PLY / .splat ──► Three.js web visualizer
```

## Folder Structure

| Path | Contents |
| :--- | :--- |
| `data/` | 12 raw ROS 2 bags (`hero_map_bags/`), videos, download links. **Not in git** (~31 GB). |
| `doc/` | Organized into `method/` (current calibration & BA docs), `iros_paper/` (original IROS 2026 paper + 1D seam detector code), and `bootstrap/` (initial onboarding & early proposal). See [`doc/README.md`](doc/README.md). |
| `preprocess/` | FAST-LIO2 config (`mid360_hero.yaml`), Apptainer/Docker recipes, fast frame extraction, bag surveys, and pose/PLY export scripts. `output/` and `fast_lio2.sif` not in git. |
| `experiments/<YYYYMMDD>_<name>/` | One folder per experiment: `README.md` (objective, commands, metrics, takeaways) + scripts/configs. Checkpoints, renders, arrays, and logs not in git. |
| `report/` | Paper figures & generation scripts (`figures/`), presentation slides/scripts (`presentation/`), and reference IROS paper sections (`iros/`). Manuscript `.tex` is maintained on Overleaf. |
| `visualizer/` | Three.js + GaussianSplats3D web inspection viewer (3D trajectory, frustums, snap-to-camera, GT vs. render curtain slider, WASD). `ply_to_splat.py` converts trained PLYs to metric-frame `.splat`. |
| `inspect_bag.py`, `extract_bag_images.py`, `download_hero_map.py` | Root utilities for bag inspection, frame extraction, and dataset download. |

See [`CLAUDE.md`](CLAUDE.md) for environment setup, conventions, and the experimentation protocol.

## Key Milestones & Results (`cir1` Circumferential Seam)

### 1. Hand-Eye Calibration, Exposure Re-timing & Visual BA
* **Folder:** [`experiments/20261125_handeye_extrinsic_calib/`](experiments/20261125_handeye_extrinsic_calib/README.md)
* Fixed four stacked pose errors: concave wall sign (`X_cam = -Y_body, Y_cam = -X_body, Z_cam = -Z_body` + 2.2°), Viterbi exposure re-timing on the D405 15 Hz grid, FAST-LIO2 local jitter, and forward/return drift.
* LiDAR-anchored visual BA (`fuse_poses_lc.py`) with forward/return loop closures reduced held-out cross-pass reprojection error from **63.6 px → 1.02 px median** (1,016 clean undistorted frames).

### 2. Gaussian Splatting Reconstruction Benchmark (Fused Poses)
* **Folder:** [`experiments/20261125_cir1_fusedpose_methods/`](experiments/20261125_cir1_fusedpose_methods/README.md)
* Evaluated on 64 held-out views (every 16th frame, robot-masked, undistorted):
  * **3DGS (MCMC 300k, RGB-only):** 25.05 dB PSNR / 0.868 SSIM / 0.341 LPIPS
  * **2DGS (`gsplat` official, D405 depth λ=2, 744k):** 24.88 dB PSNR / **0.876 SSIM** / 0.293 LPIPS / **0.91 mm** depth MAE
  * **PGSR (bug-fixed official, 10× scaled scene, D405 depth λ=20):** sharpest weld-crown geometry for downstream seam extraction and TSDF meshing (0.96M triangles)

### 3. Depth Supervision Ablation & Downstream Seam Detection
* **Folders:** [`experiments/20261129_cir1_depth_supervision_ablation/`](experiments/20261129_cir1_depth_supervision_ablation/README.md), [`experiments/20261202_rowwise_seam_metric/`](experiments/20261202_rowwise_seam_metric/README.md)
* Scored on 982 in-view `cir1` frames against the 3D weld-plane pseudo-GT oracle using the V4 seam detector (row-wise error, recall within 5 mm):

| Supervision Modality | 3DGS Recall | 2DGS Recall | PGSR Recall |
| :--- | :---: | :---: | :---: |
| None (RGB only) | 0.2% | 8.1% | 39.8% |
| Sparse LiDAR (no RGB-D) | 33.9% | 43.5% | 66.8% |
| **LiDAR + Normal Prior (ours, no RGB-D)** | 41.3% | 51.6% | **69.2%** (82.3% held-out, 1.62 mm med.) |
| RGB-D (`λ_d = 20`) | 71.6% | 69.0% | **85.1%** (82.3% held-out, 0.56 mm med.) |

* Reference baselines on the same frames: **Raw RGB-D** achieves **90.6%** recall (0.48 mm med.); **RGB-only 2D ridge** achieves **77.3%** recall (2.91 mm med., 60.95 mm P95).
* **Hybrid stability study** ([`experiments/20261202_seam_stability_and_hybrid_ridge/`](experiments/20261202_seam_stability_and_hybrid_ridge/README.md)): edge-gated fusion of 2D ridge + RGB-D-free PGSR reaches **82.8–84.3%** recall with **11.5–14.8 mm** P95 and 100% detection rate.

### 4. Earlier Baselines & Diagnostics
* `longdefect1` baseline 3DGS & bilateral-grid illumination ([`20261028_baseline_3dgs_longdefect`](experiments/20261028_baseline_3dgs_longdefect/README.md), [`20261028_illumination_bilateral_webvis`](experiments/20261028_illumination_bilateral_webvis/README.md))
* Active-light / highlight masking ablations ([`20261123_masking_highlight_ablation`](experiments/20261123_masking_highlight_ablation/README.md)), feed-forward 3DGS/VGGT tests ([`20261127_cir1_feedforward_3dgs_depth`](experiments/20261127_cir1_feedforward_3dgs_depth/README.md)), LiDAR vs. PGSR mesh comparison ([`20261127_cir1_lidar_vs_pgsr_mesh`](experiments/20261127_cir1_lidar_vs_pgsr_mesh/README.md)), and seam failure taxonomy ([`20261127_cir1_seam_failure_taxonomy`](experiments/20261127_cir1_seam_failure_taxonomy/README.md))

## Remaining TODOs

* **Multi-bag generalization:** run the calibrated BA + PGSR/2DGS + seam evaluation pipeline on additional bags (longitudinal & defect sequences) to validate beyond `cir1`.
* **Physical scale verification:** independently verify the D405 depth scale factor (`s ≈ 0.972` in BA) against a physical target / caliper measurement.
* **Seam orientation stability:** reduce frame-to-frame line-angle jitter and no-detection flips in the RGB-D-free PGSR detector (and validate edge-gated hybrid fusion on a second sequence).
* **Visualizer:** support `.ply`/`.ksplat` with full spherical harmonics and surface live evaluation metrics.
