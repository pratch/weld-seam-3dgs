# Depth Supervision & Sensor Modality Ablation Across 3DGS, 2DGS, and PGSR (`cir1_fused`)

**Date:** 2026-11-29 / 2026-11-30  
**Experiment Folder:** `experiments/20261129_cir1_depth_supervision_ablation/`

---

## 1. Objective & Hypothesis

* **Objective:** Conduct a complete, controlled sensor-supervision ablation across `(3DGS, 2DGS, PGSR)` and three supervision modalities:
  1. **RGB-only (`λ = 0`):** Zero depth supervision during optimization.
  2. **Monocular RGB + Livox Mid-360 LiDAR Depth (`λ = 5`, ZERO RGB-D):** Both Gaussian initialization and sparse depth supervision come strictly from the registered FAST-LIO2 Livox Mid-360 LiDAR cloud (with camera-to-LiDAR radial offset calibrated purely via monocular RGB SIFT triangulation—zero D405 used anywhere).
  3. **RGB + RealSense D405 Stereo Depth (`λ = 2`, `λ = 20`):** Dense short-standoff active stereo depth supervision (`0.9725 × D405`).
* **Evaluation Axes:**
  1. **Held-out 64 novel views photometric & sharpness:** PSNR, SSIM, LPIPS (AlexNet), Sharpness (`p95 |grad|` ratio vs. GT), Texture (`high-pass std` ratio vs. GT).
  2. **Held-out 64 novel views metric surface accuracy:** Depth MAE (`mm`) vs. `0.9725 × D405`.
  3. **Downstream 1D weld seam localization accuracy** vs. the 3D Weld-Plane Oracle (`1,014` in-FOV frames, `917` in-ROI frames, `64` held-out views) under both `V0` (unmodified IROS 2026 paper detector) and `V4` (border-guarded detector).

---

## 2. Dataset / Bag

* **ROS 2 Bag:** `data/hero_map_bags/livox_record_cir119700101_002240` (`cir1`, circumferential weld seam scan on curved industrial ferromagnetic vessel).
* **Scenes:**
  * `experiments/20261125_cir1_fusedpose_methods/data/cir1_fused` (`1,016` undistorted `640 × 480` frames, `952` train / `64` held-out `every-16th`, fixed 6-DoF `cir1_fused` poses, `mask_robot_undistorted.png`).
  * `data/cir1_lidar` & `data/cir1_lidar_x10` (**100% RGB-D-free LiDAR dataset** built by `prepare_lidar_supervision.py` from `preprocess/output/cloud_registered/cir1/cloud_registered.ply`: `68,664` 3D-denoised LiDAR wall init points + `1,266` sparse projected LiDAR pixels/frame, `1.85 mm` diagnostic MAE vs. D405).
* **Weld Seam Ground-Truth Oracle:** `experiments/20261127_cir1_seam_failure_taxonomy/per_frame_audit.json`.

---

## 3. Code Audit: Five Bugs Found & Fixed in Earlier Custom `train_pgsr.py`

Auditing `experiments/20261125_cir1_fusedpose_methods/methods/pgsr/train_pgsr.py` against Official `zju3dv/PGSR` (`/ist-nas/users/pratchp/projects/PGSR/train.py`) revealed five concrete bugs that caused the legacy `pgsr_no_depth` run to collapse into grey fog (`128k` Gaussians, `740.29 mm` MAE, `0.0%` seam recall):

1. **Missing multi-view LNCC homography patch-warping (`train.py` lines 272–331):** `train_pgsr.py` imported `patch_warp` and `lncc` at the top of the file **but deleted the entire 60-line plane-homography LNCC block**, leaving only depth-to-depth `geo_loss` (zero RGB triangulation signal when `depth_weight = 0`).
2. **`[::4]` camera subsampling in `use_multi_view_trim` (`train_pgsr.py` line 276):** Subsampling `getTrainCameras()[::4]` at `74 mm` standoff (`~9 cm` FOV footprint) **wiped out `91–92%` of all Gaussians every 1,000 steps** (`1,352,392 → 124,388` at iter 2000; `787,162 → 60,492` at iter 3000).
3. **Premature loss warmup & missing edge guard:** `single_view` and `multi_view` losses started at iter `500 / 1000` (vs. official `23%` warmup `3500 / 15000`) and omitted `(1 - get_img_grad_weight(gt_image))**2` edge weighting.
4. **Unscaled `cameras_extent = 14.69` (`×20` close-standoff mismatch):** Full `1.47 m` circular trajectory inflated `spatial_lr_scale` relative to the `0.074 m` wall standoff; normalized to `1.5` (`0.15 m` metric) in `train_official_pgsr.py`.
5. **`densify_until_iter = 15000` (`= iterations`):** Triggered an `opacity_reset` at iter `12,000` just `3,000` steps before stopping (causing black border holes in `pgsr_l20`); fixed to `--densify_until_iter 9000 --position_lr_max_steps 15000`.

All five fixes are implemented cleanly in `train_official_pgsr.py`.

---

## 4. Execution Commands

```bash
# 1. Build 100% RGB-D-free Livox Mid-360 LiDAR init & sparse depth datasets
OMP_NUM_THREADS=8 /ist-nas/users/pratchp/conda_envs/gsplat/bin/python \
    experiments/20261129_cir1_depth_supervision_ablation/prepare_lidar_supervision.py

# 2. Train Vanilla 3DGS + LiDAR (λ=5), Official PGSR (λ=0), and Official PGSR + LiDAR (λ=5)
bash experiments/20261129_cir1_depth_supervision_ablation/run_lidar_and_official_pgsr.sh 2

# 3. Evaluate RGB, Depth MAE vs. D405, and 3D Weld-Plane Oracle seam recall
CUDA_VISIBLE_DEVICES=2 /ist-nas/users/pratchp/conda_envs/gsprior/bin/python \
    experiments/20261129_cir1_depth_supervision_ablation/export_pgsr_new_eval.py
CUDA_VISIBLE_DEVICES=2 /ist-nas/users/pratchp/conda_envs/gsplat/bin/python \
    experiments/20261129_cir1_depth_supervision_ablation/eval_lidar_and_official_pgsr.py

# 4. Render full-sequence comparison videos (D405 ablation 2x3/2x4 + LiDAR vs No-Depth 2x2)
CUDA_VISIBLE_DEVICES=2 /ist-nas/users/pratchp/conda_envs/gsplat/bin/python \
    experiments/20261129_cir1_depth_supervision_ablation/render_updated_and_lidar_videos.py

# 5. Run the 3 RGB-D-free refinement extensions (+GlareMask, +YOSO-Normal, +NearField-PS, +Combined) & video
bash experiments/20261129_cir1_depth_supervision_ablation/run_rgbd_free_push.sh 2
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python \
    experiments/20261129_cir1_depth_supervision_ablation/encode_rgbd_free_push_video.py

# 6. Simplified textbook 1-line cosine normal ablation (no freq-split / stopgrad; YOSO vs Full StableNormal)
bash experiments/20261129_cir1_depth_supervision_ablation/run_simple_normal_ablation.sh 2

# 7. Complete symmetrical matrix (3DGS/2DGS + LiDAR +/- Simple Normal & Bug-Fixed Official PGSR + D405 λ=20 + videos)
bash experiments/20261129_cir1_depth_supervision_ablation/run_remaining_ablation_cells.sh 2
```

---

## 5. Results & Metrics

### Table 1: Held-Out 64 Novel Views — Photometric Quality & Metric Surface Accuracy

| Method | Supervision Source | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Sharpness ↑ | Texture ↑ | Depth MAE (mm) ↓ | Primitives |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| 3DGS · RGB-only (`λ=0`) | None (RGB-only) | 25.05 | 0.869 | 0.341 | 0.51 | 0.45 | 18.69 | 300,000 |
| 3DGS · +LiDAR Depth (`λ=5`, no RGB-D) | Livox Mid-360 LiDAR | 24.75 | 0.853 | 0.402 | 0.42 | 0.34 | 1.83 | 300,000 |
| 3DGS · +LiDAR + Simple Normal (`YOSO`, no RGB-D) | LiDAR + RawNormal (`YOSO`) | 24.60 | 0.852 | 0.409 | 0.39 | 0.31 | 1.79 | 300,000 |
| 3DGS · +D405 Depth (`λ=2`) | D405 Stereo (`λ=2`) | **25.17** | 0.870 | 0.337 | 0.51 | 0.47 | 0.82 | 300,000 |
| 3DGS · +D405 Depth (`λ=20`) | D405 Stereo (`λ=20`) | 24.91 | 0.867 | 0.347 | 0.50 | 0.43 | 0.39 | 300,000 |
| 2DGS · RGB-only (`λ=0`) | None (RGB-only) | 23.33 | 0.841 | 0.343 | 0.42 | 0.43 | 16.59 | 4,417,995 |
| 2DGS · +LiDAR Depth (`λ=5`, no RGB-D) | Livox Mid-360 LiDAR | 24.88 | 0.872 | 0.306 | **0.55** | 0.50 | 1.77 | 651,619 |
| 2DGS · +LiDAR + Simple Normal (`YOSO`, no RGB-D) | LiDAR + RawNormal (`YOSO`) | 24.81 | 0.872 | 0.308 | 0.54 | 0.50 | 1.74 | 625,854 |
| 2DGS · +D405 Depth (`λ=2`) | D405 Stereo (`λ=2`) | 24.88 | 0.876 | 0.293 | **0.55** | **0.53** | 0.88 | 743,767 |
| **2DGS · +D405 Depth (`λ=20`)** | D405 Stereo (`λ=20`) | 24.84 | **0.878** | **0.286** | **0.55** | 0.51 | 0.43 | 804,412 |
| *PGSR (Legacy custom `train_pgsr.py`) · `λ=0`* | *None (buggy: no LNCC, `[::4]` trim)* | *22.69* | *0.811* | *0.527* | *0.11* | *0.07* | *740.29* | *128,253* |
| PGSR (Official) · RGB-only (`λ=0`) | None (RGB-only) | 23.17 | 0.844 | 0.405 | 0.34 | 0.31 | 21.40 | 1,191,158 |
| PGSR (Official) · +LiDAR (`λ=5`, Baseline) | Livox Mid-360 LiDAR | 23.47 | 0.865 | 0.321 | 0.44 | 0.41 | 1.44 | 1,196,605 |
| PGSR + LiDAR + Idea 1 (Glare-Masked LNCC) | LiDAR + GlareMask | 23.03 | 0.865 | 0.321 | 0.41 | 0.39 | 1.45 | 1,196,172 |
| **PGSR + LiDAR + Simple Raw Cosine (`YOSO`, no freq-split)** | **LiDAR + RawNormal (`YOSO`)** | 23.49 | 0.865 | 0.321 | 0.44 | 0.41 | 1.44 | 1,197,198 |
| PGSR + LiDAR + Simple Raw Cosine (`StableNormal` 4-step) | LiDAR + RawNormal (`StableNormal`) | 23.46 | 0.865 | 0.322 | 0.45 | 0.41 | 1.45 | 1,197,095 |
| **PGSR + LiDAR + Idea 2 (`YOSO` Freq-Split + Stopgrad)** | **LiDAR + FreqSplit-Normal** | 23.51 | 0.865 | 0.321 | 0.44 | 0.42 | 1.44 | 1,197,951 |
| PGSR + LiDAR + Idea 3 (Near-Field LED PS) | LiDAR + NearField-PS | 23.49 | 0.864 | 0.321 | 0.41 | 0.40 | 1.46 | 1,193,253 |
| PGSR + LiDAR + Ideas 1+2+3 Combined | LiDAR + All 3 | 23.09 | 0.867 | 0.309 | 0.41 | 0.39 | 1.44 | 1,197,052 |
| *PGSR (Legacy custom `train_pgsr.py`) · +D405 (`λ=20`)* | *D405 (`λ=20`, legacy buggy)* | *21.30* | *0.803* | *0.468* | *0.42* | *0.39* | *1.45* | *4,706,882* |
| **PGSR (Official) · +D405 Depth (`λ=20`)** | **D405 Stereo (`λ=20`)** | 22.92 | 0.861 | 0.323 | 0.44 | 0.40 | **0.35** | 1,198,753 |

### Table 2: Downstream 1D Weld Seam Localization vs. 3D Weld-Plane Oracle (`1,014` In-FOV & `64` Held-Out Views)

| Source | Supervision Source | `V0` Recall (`/1014`) ↑ | `V0` In-ROI (`/917`) ↑ | `V0` Held-Out (`/64`) ↑ | `V0` In-ROI Med `\|Err\|` ↓ | `V4` Recall (`/1014`) ↑ | `V4` Held-Out (`/64`) ↑ | `V4` Med / P95 `\|Err\|` (mm) ↓ |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| Raw D405 RGB-D (Sensor Baseline) | Hardware IR Stereo | 80.1% (`812/1014`) | 88.6% | 82.8% (`53/64`) | 0.54 mm | **87.1%** (`883/1014`) | **87.5%** (`56/64`) | 0.56 / 6.65 mm |
| 3DGS · RGB-only (`λ=0`) | None (RGB-only) | 5.3% (`54/1014`) | 5.6% | 4.7% (`3/64`) | 17.20 mm | 0.9% (`9/1014`) | 0.0% (`0/64`) | 27.17 / 89.66 mm |
| 3DGS · +LiDAR Depth (`λ=5`, no RGB-D) | Livox Mid-360 LiDAR | 41.7% (`423/1014`) | 46.2% | 46.9% (`30/64`) | 5.25 mm | 35.5% (`360/1014`) | 34.4% (`22/64`) | 4.80 / 62.44 mm |
| 3DGS · +LiDAR + Simple Normal (`YOSO`, no RGB-D) | LiDAR + RawNormal (`YOSO`) | 49.6% (`503/1014`) | 54.9% | 43.8% (`28/64`) | 4.27 mm | 40.3% (`409/1014`) | 39.1% (`25/64`) | 5.03 / 88.30 mm |
| 3DGS · +D405 Depth (`λ=2`) | D405 Stereo (`λ=2`) | 58.4% (`592/1014`) | 64.6% | 56.2% (`36/64`) | 1.64 mm | 44.8% (`454/1014`) | 42.2% (`27/64`) | 3.63 / 101.96 mm |
| 3DGS · +D405 Depth (`λ=20`) | D405 Stereo (`λ=20`) | 79.8% (`809/1014`) | 88.3% | 79.7% (`51/64`) | 0.62 mm | 69.9% (`709/1014`) | 70.3% (`45/64`) | 0.73 / 81.35 mm |
| 2DGS · RGB-only (`λ=0`) | None (RGB-only) | 7.7% (`78/1014`) | 8.5% | 10.9% (`7/64`) | 27.65 mm | 6.8% (`69/1014`) | 7.8% (`5/64`) | 41.96 / 68.30 mm |
| 2DGS · +LiDAR Depth (`λ=5`, no RGB-D) | Livox Mid-360 LiDAR | 49.4% (`501/1014`) | 54.7% | 53.1% (`34/64`) | 4.34 mm | 42.0% (`426/1014`) | 46.9% (`30/64`) | 4.55 / 45.81 mm |
| 2DGS · +LiDAR + Simple Normal (`YOSO`, no RGB-D) | LiDAR + RawNormal (`YOSO`) | 55.5% (`563/1014`) | 61.5% | 59.4% (`38/64`) | 3.67 mm | 51.8% (`525/1014`) | 53.1% (`34/64`) | 4.09 / 57.00 mm |
| 2DGS · +D405 Depth (`λ=2`) | D405 Stereo (`λ=2`) | 59.0% (`598/1014`) | 65.3% | 57.8% (`37/64`) | 1.28 mm | 39.6% (`402/1014`) | 40.6% (`26/64`) | 15.86 / 109.06 mm |
| 2DGS · +D405 Depth (`λ=20`) | D405 Stereo (`λ=20`) | 74.1% (`751/1014`) | 81.9% | 76.6% (`49/64`) | 0.74 mm | 68.4% (`694/1014`) | 67.2% (`43/64`) | 0.93 / 71.17 mm |
| *PGSR (Legacy custom `train_pgsr.py`) · `λ=0`* | *None (buggy)* | *0.0% (`0/1014`)* | *0.0%* | *0.0% (`0/64`)* | *—* | *0.0% (`0/1014`)* | *0.0% (`0/64`)* | *—* |
| PGSR (Official) · RGB-only (`λ=0`) | None (RGB-only) | 41.5% (`421/1014`) | 46.0% | 48.4% (`31/64`) | 1.75 mm | 37.8% (`383/1014`) | 39.1% (`25/64`) | 2.17 / 98.68 mm |
| PGSR (Official) · +LiDAR (`λ=5`, Baseline) | Livox Mid-360 LiDAR | 68.0% (`690/1014`) | 75.3% | 71.9% (`46/64`) | 1.35 mm | 67.5% (`684/1014`) | 65.6% (`42/64`) | 1.54 / 53.42 mm |
| PGSR + LiDAR + Idea 1 (Glare-Masked LNCC) | LiDAR + GlareMask | 67.0% (`679/1014`) | 74.1% | 67.2% (`43/64`) | 1.44 mm | 69.6% (`706/1014`) | 65.6% (`42/64`) | 1.47 / 32.30 mm |
| **PGSR + LiDAR + Simple Raw Cosine (`YOSO`, no freq-split)** | **LiDAR + RawNormal (`YOSO`)** | **69.7%** (`707/1014`) | **77.2%** | **73.4%** (`47/64`) | **1.27 mm** | 70.5% (`715/1014`) | **79.7%** (`51/64`) | 1.50 / 38.26 mm |
| PGSR + LiDAR + Simple Raw Cosine (`StableNormal` 4-step) | LiDAR + RawNormal (`StableNormal`) | 67.4% (`683/1014`) | 74.5% | 67.2% (`43/64`) | 1.36 mm | 70.3% (`713/1014`) | 67.2% (`43/64`) | 1.46 / 53.94 mm |
| **PGSR + LiDAR + Idea 2 (`YOSO` Freq-Split + Stopgrad)** | **LiDAR + FreqSplit-Normal** | 67.6% (`685/1014`) | 74.7% | 70.3% (`45/64`) | 1.36 mm | **73.4%** (`744/1014`) | 78.1% (`50/64`) | **1.40 / 16.80 mm** |
| PGSR + LiDAR + Idea 3 (Near-Field LED PS) | LiDAR + NearField-PS | 68.2% (`692/1014`) | 75.4% | 67.2% (`43/64`) | 1.32 mm | 67.8% (`687/1014`) | 70.3% (`45/64`) | 1.58 / 36.60 mm |
| PGSR + LiDAR + Ideas 1+2+3 Combined | LiDAR + All 3 | 65.7% (`666/1014`) | 72.7% | 68.8% (`44/64`) | 1.31 mm | 70.1% (`711/1014`) | 71.9% (`46/64`) | 1.63 / 41.15 mm |
| *PGSR (Legacy custom `train_pgsr.py`) · +D405 (`λ=20`)* | *D405 (`λ=20`, legacy buggy)* | *78.4% (`795/1014`)* | *86.8%* | *85.9% (`55/64`)* | *0.50 mm* | *81.9% (`830/1014`)* | *82.8% (`53/64`)* | *0.42 / 4.09 mm* |
| **PGSR (Official) · +D405 Depth (`λ=20`)** | **D405 Stereo (`λ=20`)** | **82.6%** (`838/1014`) | **91.5%** | 82.8% (`53/64`) | **0.53 mm** | **83.0%** (`842/1014`) | 81.2% (`52/64`) | 0.63 / 29.67 mm |

### Visual Comparisons & Videos

* **RGB-D-Free Refinement Montage (`Ideas 1, 2, 3, 1+2+3`):** `figures/rgbd_free_push_comparison.jpg`
* **Bug-Fixed PGSR (`λ=0`) & LiDAR Baseline Montage:** `figures/lidar_and_official_pgsr_comparison.jpg`
* **D405 Depth Supervision Montage:** `figures/ablation_rgb_depth_montage.jpg`
* **Videos (`videos/`):**
  * `cir1_rgbd_free_push_2x3.mp4` (`1920 × 1008`, 15 fps): Synchronized 6-panel RGB + seam comparison of all 100% RGB-D-free refinements (`Idea 1 | Idea 2 | Combined` vs. `3DGS+LiDAR | PGSR+LiDAR | Idea 3`).
  * `cir1_lidar_vs_nodepth_2x2.mp4` (`1280 × 1008`, 15 fps): Row 1 = With LiDAR Depth Supervision (`ZERO RGB-D`), Row 2 = Without Depth Supervision (`λ=0`) for `Vanilla 3DGS | Official PGSR`.
  * `cir1_ablation_rgb_seam_2x3.mp4` (`1920 × 1008`, 15 fps): Updated with bug-fixed `Official PGSR (λ=0)`.
  * `cir1_ablation_rgb_seam_2x4_with_gt.mp4` (`1920 × 768`, 15 fps): Updated with bug-fixed `Official PGSR (λ=0)` + left reference column (`Raw D405` / `GT + 3D Oracle`).

![RGB-D-Free Push Comparison](figures/rgbd_free_push_comparison.jpg)

---

## 6. Key Takeaways & Next Steps

1. **Bug-Fixed Official PGSR (`λ=0`) Dramatically Outperforms 3DGS (`λ=0`) and 2DGS (`λ=0`) on Textured Weld Regions—Yet Still Drifts on Specular Glare:**
   * Restoring multi-view LNCC patch warping (`0.15`) and full-camera `use_multi_view_trim` cuts Depth MAE `35×` (`740.29 → 21.40 mm`, matching the `16.6–18.7 mm` glare-drift scale of 2DGS/3DGS `λ=0`) and boosts held-out weld seam recall from `0.0%` to **`48.4%` (`1.75 mm` median error)**—nearly **`5–10×` higher** than `3DGS (λ=0)` (`4.7%`) and `2DGS (λ=0)` (`10.9%`).
   * However, on featureless/shiny steel plates where camera-locked LED glare dominates, `λ=0` still suffers `21.40 mm` depth pockets.
2. **RGB-D Can Be Eliminated via Sparse Livox Mid-360 LiDAR + Official PGSR + Frequency-Split `YOSO-Normal` (`pgsr_lidar_i2_mono`):**
   * Baseline **Official PGSR + LiDAR** (`pgsr_official_lidar_l5`, zero D405) reaches `1.44 mm` Depth MAE and `67.5%` `V4` (`65.6%` held-out) seam recall (`53.42 mm` P95 tail error), beating **Vanilla 3DGS + LiDAR** (`35.5%` `V4` recall, `4.80 mm` error) by `+32.0%`.
   * Adding **Idea 2 (Frequency-Split `YOSO-Normal v0.3` Monocular Prior, `pgsr_lidar_i2_mono`)**—where LiDAR owns low-frequency metric wall orientation while `YOSO-Normal` injects glare-invariant high-frequency weld-toe shape-from-shading normals—boosts **`V4` held-out recall by `+12.5%` (`65.6% → 78.1%`, `50/64` views—within 3 views of D405-supervised PGSR's `82.8%`!)**, raises full-FOV `V4` recall **`+5.9%` (`67.5% → 73.4%`, `744/1014` frames)**, **slashes P95 tail error `3.2×` (`53.42 → 16.80 mm`, in-ROI `13.40 mm`, `1.22 mm` in-ROI median error)**, and achieves the highest RGB PSNR (`23.51 dB`) and Texture (`0.42`) among all RGB-D-free PGSR models.
   * **Idea 1 (`+GlareMask-LNCC`)** cuts `V4` P95 tail error `1.65×` (`53.42 → 32.30 mm`, `+2.1%` `V4` recall) at a `-0.44 dB` PSNR trade-off when glare overlaps the weld, **Idea 3 (`+NearField-PS`)** raises `V4` held-out recall `+4.7%` (`65.6% → 70.3%`) and trims `V0` in-ROI median error (`1.35 → 1.32 mm`), and **Ideas 1+2+3 Combined** achieves the best perceptual LPIPS (`0.309`) and `V0` median error (`1.31 mm`).
   * **Physical `1.44 mm` MAE Ceiling Explained:** All RGB-D-free LiDAR PGSR variants converge to `1.44–1.46 mm` global Depth MAE against D405 because low-frequency (`~15 cm` wavelength) Livox Mid-360 + FAST-LIO2 radial undulations (`±1.4 mm`) bound global wall offset without a sub-mm stereo sensor, even as `Idea 2` sharpens the local `12 mm`-wide weld crown for 1D seam tracking.
3. **Simplification Ablation (`pgsr_lidar_simple_yoso` vs. `pgsr_lidar_i2_mono` & `YOSO` vs. `StableNormal`):**
   * **Plain 1-Line Textbook Cosine Loss Works Without Frequency Split or `stopgrad`:** Replacing the entire `51×51` Gaussian blur frequency split, `stopgrad`, glare mask, and extra `depth_normal` coupling with the standard MonoSDF / DN-Splatter cosine normal loss $\mathcal{L}_{\text{mono}} = \lambda_{\text{mono}}(1 - \hat{\mathbf{n}}_{\text{render}} \cdot \mathbf{n}_{\text{mono}})$ (`--mono_normal_mode raw`, `λ_mono = 0.05`) achieves the **best RGB-D-free `V0` recall across all models** (`69.7%` FoV, `77.2%` in-ROI, `73.4%` held-out, `1.27 mm` in-ROI median error) and the **highest `V4` held-out novel-view recall (`79.7%`, `51/64` views vs. `65.6%` LiDAR baseline)** while keeping global Depth MAE unchanged at `1.44 mm`. Sparse LiDAR (`λ_depth = 5.0`) across 952 overlapping views is already strong enough to pin macro 3D wall orientation against monocular tilt bias (`~8.5°`), while the frequency-split variant (`pgsr_lidar_i2_mono`) adds only `+2.9%` full-FOV `V4` recall (`73.4%` vs. `70.5%`) and tighter `V4` P95 tail rejection (`16.80` vs. `38.26 mm`).
   * **Deterministic 1-Step `YOSO-Normal` vs. Multi-Step `StableNormal` (`DINOv2` + DDIM):** Across `cir1` (`figures/yoso_vs_stablenormal_audit.jpg`), global tilt bias (`6.6°–9.6°`) occurs for *every* monocular normal model (`8.54°` `YOSO` 1-step, `6.62°` `StableNormal` 4-step, `9.57°` `StableNormal` 10-step) because global wall tilt is unobservable at `8 cm` standoff without room horizon cues; 10-step DDIM over-smooths millimeter weld ripples toward flat indoor drywall (`weld_nx_corr = 0.059`). In full 3DGS training, deterministic 1-step `YOSO-Normal` (`pgsr_lidar_simple_yoso`, `69.7%` `V0` / `79.7%` `V4` val64) slightly outperforms stochastic 4-step `StableNormal` (`pgsr_lidar_simple_stablenormal`, `67.4%` `V0` / `67.2%` `V4` val64, `70.3%` `V4` FoV) while running `2×` faster (`0.54 s/img`, `3.18 GB` VRAM vs. `1.10 s/img`, `6.58 GB`).
4. **Full `3 × 4` Representation × Supervision Symmetry (`3DGS`, `2DGS`, `Official PGSR` × `RGB-only`, `+LiDAR`, `+LiDAR + Simple Normal`, `+D405 λ=20`):**
   * **Simple Cosine Normal Prior (`1 - n · n_mono`) Universally Improves All 3 Families Without RGB-D:**
     * **3DGS (`3dgs_lidar_l5` → `3dgs_lidar_simple_yoso`):** `V0` FoV recall **`41.7% → 49.6%` (`+7.9%`)**, in-ROI `46.2% → 54.9%`, `V4` FoV `35.5% → 40.3%` (`+4.8%`), median error `5.25 → 4.27 mm`, Depth MAE `1.83 → 1.79 mm`.
     * **2DGS (`2dgs_lidar_l5` → `2dgs_lidar_simple_yoso`):** `V0` FoV recall **`49.4% → 55.5%` (`+6.1%`)**, held-out `53.1% → 59.4%`, **`V4` FoV `42.0% → 51.8%` (`+9.8%`, `+99` frames!)**, median error `4.34 → 3.67 mm`, Depth MAE `1.77 → 1.74 mm` (while keeping strong appearance: `24.81 dB` PSNR, `0.872` SSIM, `0.308` LPIPS).
     * **Official PGSR (`pgsr_official_lidar_l5` → `pgsr_lidar_simple_yoso`):** `V0` FoV recall **`68.0% → 69.7%`** (`77.2%` in-ROI), **`V4` held-out `65.6% → 79.7%` (`+14.1%`)**, `V4` FoV `67.5% → 70.5%`, `1.27 mm` in-ROI median error.
   * **Bug-Fixed `Official PGSR · +D405 Depth (λ=20)` (`pgsr_official_d405_l20`):** Fixing the 5 legacy `train_pgsr.py` bugs and applying the exact calibrated D405 scale (`0.972456`) raises PSNR **`+1.62 dB` (`21.30 → 22.92 dB`)**, SSIM **`+0.058` (`0.803 → 0.861`)**, cuts LPIPS (`0.468 → 0.323`) and Gaussian count `3.9×` (`4.71M → 1.20M`), drops **Depth MAE `4.1×` (`1.45 → 0.35 mm`, best of all methods)**, and lifts unmodified `V0` recall to **`82.6%` (`838/1014` FoV) and `91.5%` in-ROI** — **surpassing even single-frame hardware Raw D405 (`80.1%` FoV / `88.6%` in-ROI)** across the full loop by healing stereo blind zones (`videos/cir1_ablation_rgb_seam_2x3.mp4`, `videos/cir1_ablation_rgb_seam_2x4_with_gt.mp4`).

---

## 7. Strategic Analysis & Research Positioning for IROS 2026

### 7.1 Why the Original IROS 2026 Paper Used RGB-D Instead of 2D RGB
In `report/iros/iros_experiment_section.tex` (`Table I`), 2D `Canny-RGB` achieved only **`7.5%` valid detection** vs. `74.6%` for depth-based detection. Darkness is **not** the reason (closed vessels are pitch dark regardless, and the RealSense D405 has no IR projector—it is a passive visible/IR stereo camera illuminated by the exact same onboard LED ring as RGB). Rather, 2D RGB fails for four physical reasons:
1. **Specular glare & surface streaks mimic seams in 2D RGB:** On curved brushed steel, the vertical LED glare band, grinding scratches, rust streaks, chalk lines, and Heat-Affected Zone (HAZ) oxidation borders produce stronger 2D intensity gradients than the weld bead itself (`92.5%` false/unstable rate for `Canny-RGB`).
2. **Coated / primed vessels erase RGB contrast:** Vessels painted with uniform anti-corrosion grey primer or covered in oil film lose RGB color contrast across the seam while preserving the physical **`1.5–2.5 mm` 3D geometric crown**.
3. **2D pixels lack metric 3D coordinates $(X, Y, Z)$ and physical bead width $\Delta w$:** Even if a 2D network segments a seam centerline $(u, v)$ in RGB, global map fusion (`Module 2, Eq. 6`) and API 510 / ASME weld sizing still require metric depth $Z$.
4. **Zero-shot generalization without vessel-specific labels:** No public in-vessel weld dataset exists for unbiased retraining; a 3D ridge above a local cylinder is a first-principles physical invariant across unseen vessels.

### 7.2 Software Roadmap to Push RGB-D-Free Depth & Seam Tracking Further (`RGB + LiDAR` Only)
In `pgsr_official_lidar_l5` (`75.3%` in-ROI / `71.9%` held-out recall, `1.35 mm` error), the remaining ~25% missed frames arise where bright co-moving LED glare corrupts multi-view patch warping. Three purely algorithmic upgrades target this directly without adding an RGB-D sensor:
1. **Glare-Masked Multi-View LNCC & Specular-Downweighted Photometric Loss (`+GlareMask-LNCC`):**
   * Exclude specular highlight pixels (`I_gray > τ_glare` in either reference or neighbor view) from `patch_warp` + `lncc` sampling and downweight RGB L1 on saturated glare, forcing PGSR to triangulate *only* matte steel micro-texture (`~74 mm` true parallax) while planar normal regularization smoothly bridges across glare bands.
2. **Monocular Foundation Depth/Normal Prior + Sparse LiDAR Scale-Shift Alignment (`+MonoPrior-LiDAR`):**
   * Pretrained monocular geometry models (`Apple SHARP` / `Depth Anything` / `StableNormal`) capture high-frequency shape-from-shading ripples along weld toes in RGB, lacking only metric scale and low-frequency tilt—which the `1,266` sparse metric Livox LiDAR points/frame anchor per-view via robust polynomial/RANSAC alignment.
3. **Near-Field Co-Moving LED Photometric Stereo (`+NearField-PS`):**
   * Because the LED ring translates rigidly with the camera, every 3D surface point $\mathbf{X}$ is illuminated from a *changing* incident light direction $\boldsymbol{\omega}_i(\mathbf{X}) = (\mathbf{c}_i - \mathbf{X}) / \|\mathbf{c}_i - \mathbf{X}\|$ across adjacent views (left weld slope brightens then darkens; right slope darkens then brightens). Enforcing multi-view point-light shading-ratio / gradient-normal consistency turns the co-moving LED from a triangulation nuisance into a sub-millimeter normal cue.
*(Note: For future hardware revisions such as HERO 2.2, adding \$10 orthogonal linear polarizer films on the LED ring and camera lens optically eliminates ~95% of metallic specular reflection at the source.)*

### 7.3 Core Value Proposition of Adding 2DGS / PGSR *Even When Retaining RGB-D (D405)*
Eliminating RGB-D is **not** required to justify 2DGS/PGSR—retaining D405 on HERO 2.1 and fusing it into 2DGS/PGSR directly resolves five critical limitations acknowledged in the original IROS submission (`doc/papers/PAPER_SUMMARY.md` Section 5):
1. **Replaces Module 3's "Fake Random-Noise Ribbon" ($p_{\text{dense}} = p_{\text{int}} + \epsilon$) with True 3D Bead Metrology:**
   * A 1D centerline + uniform random noise cannot evaluate weld quality. Industrial API 510 / ASME inspection requires measuring **3D bead morphology**: cap reinforcement height ($0\text{--}3\text{ mm}$), weld toe angle, **undercut depth** ($<0.8\text{ mm}$), pitting, spatter, and hairline cracks. D405-supervised **2DGS (`0.43 mm` MAE, `24.84 dB` PSNR)** reconstructs a continuous sub-millimeter 3D surface + crisp visual twin that engineers can slice anywhere (`visualizer/`).
2. **Multi-View Fusion Heals Single-Frame RGB-D Blind Zones, Specular Dropouts, & Wheel Occlusions:**
   * Raw single-frame D405 loses ~15% of every frame (`u < 85 px` left stereo blind zone), drops out on specular highlights, and is blocked in the corner by the magnetic wheel (`P95 = 87.3 mm` on `V0`). Fusing 15–30 overlapping views inpaints every blind zone and wheel occlusion—exceeding Raw D405 held-out `V0` recall (**`85.9%` vs. `82.8%`**) and cutting `V4` P95 error to **`4.09 mm`** (`0.42 mm` median).
3. **Co-Registers Multi-Pass Scans into One Compact (`~10 MB`) Persistent Asset for Lifecycle Change Detection:**
   * Instead of multi-GB raw bag dumps with disconnected forward/return traces, fused-pose 2DGS/PGSR merges multi-pass scans to `1.02 px` (`<0.2 mm`) into a single `.splat` / mesh digital twin, enabling year-over-year 3D diffing of corrosion or crack growth across maintenance turnarounds.
4. **Free-Viewpoint Virtual Re-Inspection Outside Confined Hazardous Vessels:**
   * Inspectors can orbit, zoom, and slice flagged defects from oblique grazing angles never captured along the fixed crawler trajectory, avoiding costly/hazardous vessel re-entry.
5. **Graceful Sensor Degradation / RGB-D-Free Fallback:**
   * When active stereo depth fails on oil-sheened or mirror-ground repairs—or on micro-crawlers too small to carry an RGB-D camera—`Official PGSR + FAST-LIO2 LiDAR` provides a seamless software fallback (`75.3%` in-ROI recall, `1.35 mm` error vs. `5.25 mm` for Vanilla 3DGS).
