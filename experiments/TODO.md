# HERO 2.1 3DGS Inspection — Research Roadmap & Experiment Log

**Mission:** Transform HERO 2.1 magnetic climbing robot inspection from 1D synthetic splines into photorealistic, sub-millimeter 3D Gaussian Splatting digital twins of industrial weld seams (PTTEP / VISTEC, target IROS 2026).

---

## 🚀 Active Task / Current Experiment

- [x] **Switch to Paper Circumferential Run (`cir1`):**
  - [x] Survey all 12 bags in `data/hero_map_bags/` to identify paper reference runs ([20261124_bag_and_motion_diagnostics](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_bag_and_motion_diagnostics/README.md)).
  - [x] Run FAST-LIO2 offline SLAM on `data/hero_map_bags/livox_record_cir119700101_002240` (1,788 poses, 7.348m circumferential path).
  - [x] Extract synchronized RGB images from `cir1` (1,200 frames at 6.6 fps using hardware header timestamps).
  - [x] Align poses & camera intrinsics to `transforms.json` (1,187 valid frames).
  - [x] Export registered LiDAR point cloud (`cloud_registered.ply`, 2.65M points $\to$ 150k initialization).
  - [x] Set up COLMAP format and dataset symlinks ([prepare_cir1.py](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/prepare_cir1.py)).
  - [x] Train 3DGS with SunFaded shading + chassis masking on `cir1` (15,000 steps, reached **23.46 dB** Masked PSNR, SSIM **0.8058**).
  - [x] Render continuous 7.35m inspection trajectory video ([cir1_gt_vs_3dgs_side_by_side.mp4](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/videos/cir1_gt_vs_3dgs_side_by_side.mp4)).
  - [x] **Weld Seam Line Retention & Vanilla 3DGS Benchmark on `cir1`:**
    - [x] Diagnosed SunFaded albedo collapse: neural tile shading module turned albedo into flat white (std = 0.0) and over-smoothed the physical weld seam lines.
    - [x] Discovered & fixed MCMC opacity decay bug (removed `opacity_reg = 0.02` which decayed all Gaussians to zero opacity).
    - [x] Benchmarked Vanilla 3DGS (SH=1, SH=3) with rigid FAST-LIO2 poses (`--no-pose-opt`) and robot chassis masking.
    - [x] Reached new benchmark best: **24.22 dB Masked PSNR**, **0.8156 Masked SSIM**, **0.6265 LPIPS** with Vanilla SH=3.
    - [x] Confirmed weld seam line retention: texture std matched ground truth (**43.7** vs **45.5**, compared to **0.0** in SunFaded) and 95th-percentile edge gradient doubled from 4.47 to 8.25.
    - [x] Rendered continuous GT vs Vanilla SH=3 inspection video ([cir1_gt_vs_vanilla_sh3_fixedpose.mp4](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/videos/cir1_gt_vs_vanilla_sh3_fixedpose.mp4)).
  - [x] **D405 Depth vs 3DGS Reconstructed Depth Diagnostics:**
    - [x] Extracted all 1,200 synchronized RealSense D405 hardware depth frames (`preprocess/output/depth/cir1`).
    - [x] Verified D405 hardware depth contains a **$2.65\text{ mm}$ peak-to-peak weld seam protrusion profile** when detrended against 2nd-order wall curvature.
    - [x] Rendered continuous 4-panel synchronized video ([cir1_depth_and_rgb_4panel.mp4](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/videos/cir1_depth_and_rgb_4panel.mp4)): D405 Color, D405 Sensor Depth, 3DGS Color, and 3DGS Expected Depth.
    - [x] Clarified sensor roles: Paper uses **LiDAR for FAST-LIO2 macro-odometry** and **D405 Depth for local seam detection**. Current 3DGS used only RGB; depth supervision is the missing bridge!
  - [x] **Depth-Supervised 3DGS (D405 Metric Depth Integration):**
    - [x] Discovered key discrepancy: D405 uint16 raw depth is in tenths of a millimeter ($0.1\text{ mm} = 100\ \mu\text{m}$), meaning $754\text{ raw} = 75.4\text{ mm}$ standoff, aligning with robot specs ($8\text{--}10\text{ cm}$) and registered LiDAR cloud.
    - [x] Created metric D405 depth initialization (`initial_points_d405.ply`, 148.5k points) eliminating 70k distant points from background.
    - [x] Implemented Depth-Supervised 3DGS training script (`train_depth_supervised.py`) combining photometric RGB loss and metric depth loss ($L_{\text{total}} = L_{\text{rgb}} + \lambda_d L_{\text{depth}}$) with robot chassis masking.
    - [x] Trained models on GPU 0 ($\lambda_d = 20.0$) and GPU 1 ($\lambda_d = 50.0$) to 15,000 steps in ~3.2 minutes.
    - [x] Achieved sub-2mm depth accuracy: **$1.59\text{ mm}$ mean depth error** across the entire 7.35m trajectory, **23.01 dB Masked PSNR**, and **0.8024 Masked SSIM**.
    - [x] Boosted high-frequency edge sharpness across the weld seam (Grad-95) by **+27.6% over Vanilla 3DGS (10.53 vs 8.25)** and **+135% over SunFaded (10.53 vs 4.47)**.
    - [x] Reconstructed true physical weld bead ridge profile matching D405 hardware peak-to-peak protrusion.
    - [x] Rendered 4-panel synchronized inspection video ([cir1_depth_supervised_comparison.mp4](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/videos/cir1_depth_supervised_comparison.mp4)).
  - [x] **High-Fidelity Planar Surface Reconstruction (PGSR Diagnostics):**
    - [x] Diagnosed 3DGS depth noise root cause: volumetric depth accumulation $\hat{D} = \sum T_i \alpha_i z_i$ across diffuse floaters (74.5% opacities < 0.2) causes ray random-walk speckle.
    - [x] Implemented Depth-Supervised PGSR on `cir1` with scale flattening regularization and D405 hardware depth loss ([20261125_cir1_pgsr_surface](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261125_cir1_pgsr_surface/README.md)).
    - [x] **Diagnosed PGSR Failure Mode:** Discovered scale flattening ($\min(s) \to 0$) without aspect ratio bounding causes unbounded stretching of tangent axes ($s_1, s_2 \gg 1$) under moving specularities, creating radiating needle-like shards (PSNR collapsed to 18.75 dB, SSIM 0.4252).
    - [x] Discovered numerical instability (division-by-zero / NaN gradients in CUDA) in `diff-plane-rasterization` when rays graze Gaussian planes ($n \cdot d \approx 0$).
    - [x] Evaluated GSPrior (CVPR 2026): TSDF grid is voxelized at $5\text{ mm}$, which would obliterate sub-millimeter weld seam geometry.
    - [x] Rendered 4-panel comparison video ([cir1_pgsr_inspection_4panel.mp4](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261125_cir1_pgsr_surface/videos/cir1_pgsr_inspection_4panel.mp4)).
  - [x] **Native 2D Gaussian Splatting (2DGS via `gsplat 1.5.3`):**
    - [x] Resolved JIT CUDA extension compilation for `gsplat 1.5.3` (`rasterization_2dgs`) with CUDA 11.8 on RTX 4090.
    - [x] Eliminated PGSR needle shards: 2DGS parameterizes surfels strictly with 2 in-plane scales $(s_u, s_v)$ and normal $n = u \times v$, bounding ray intersections within the planar ellipse.
    - [x] Discovered & root-caused gsplat distortion loss flaw: bipartite distortion penalty $\text{distort} \propto \text{vis} \cdot \text{depth}$ scales linearly with unnormalized depth, creating an inward gradient that dragged all surfels to the near plane ($0.01\text{ m}$). Disabled $\lambda_{\text{dist}} = 0.0$.
    - [x] Achieved sub-4mm metric precision: **$3.84\text{ mm}$ mean depth error** vs RealSense D405 hardware capture, **$21.28\text{ dB}$ Masked PSNR**, and **$0.7947$ Masked SSIM** across 75 test views (721,462 surfels).
    - [x] Resolved physical weld seam crown profile ($\sim 2.65\text{ mm}$ protrusion) with high edge sharpness ($\text{Grad-95} = 10.84$).
    - [x] Compiled 4-panel comparison video ([cir1_2dgs_inspection_4panel.mp4](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261125_cir1_2dgs_surface/videos/cir1_2dgs_inspection_4panel.mp4)).
  - [x] **DarkGS Neural Torchlight & Intrinsic Albedo Decomposition:**
    - [x] Cloned and integrated DarkGS (IROS 2024 Oral, CMU) with `lietorch 0.3` compiled for `sm_89` (RTX 4090).
    - [x] Discovered upstream zero-normal gradient bug in DarkGS when loading LiDAR/COLMAP point clouds without explicit normal vectors. Fixed by camera-centroid normal initialization and leaky Lambertian formulation (`F.leaky_relu`).
    - [x] Trained 15,000 steps with crawler chassis masking ($Y \le 745$) to isolate moving camera-attached LED torch.
    - [x] Decoupled intrinsic surface albedo ($A_i$), boosting horizontal weld seam edge gradient by **+78.9% (3.31 vs 1.85)** over Vanilla 3DGS by stripping oversaturated specular glare blooms.
    - [x] Compiled continuous 6-panel synchronized inspection video ([cir1_darkgs_comparison.mp4](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261125_cir1_darkgs/videos/cir1_darkgs_comparison_h264.mp4)) and animated GIF preview ([cir1_darkgs_preview.gif](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261125_cir1_darkgs/videos/cir1_darkgs_preview.gif)).
  - [x] **Hand-Eye Calibration (`rotZ=+90°`) + Specular Masking + Bounded PoseOpt (`cir1`):**
    - [x] Diagnosed 90° hand-eye rotation bug in `align_poses_to_3dgs.py` (`q_cam_body=Identity` vs actual `rotZ=+90°`, `+Z_body` into steel plate) via `cv2.matchTemplate` visual flow vs FAST-LIO2 prediction.
    - [x] Fixed opposite-cylinder-wall bleed-through (`far_plane=0.35 m`) and `CameraOptModule.zero_init()` bug.
    - [x] Trained 15,000 steps with dilated specular glare masking (`200/255`) + D405 depth supervision: reached **26.69 dB Non-Glare Masked PSNR**, **0.8768 SSIM**, **3.05 mm val depth error**.
    - [x] Rendered 1,187-frame 4-panel video ([cir1_calibrated_4panel.mp4](file:///home/pratch/.gemini/antigravity/brain/f4ab6c9c-f33e-486b-95cf-bbe37bf50c19/cir1_calibrated_4panel.mp4)); diagnosed remaining softness as `MCMCStrategy` low-opacity (`0.058`) / large-scale (`2.38 mm`) splats.

---

## 📋 Backlog & Upcoming Experiments

### Priority 1: Hand-Eye Calibration & Extrinsic Refinement — ✅ DONE 2026-11-25 ([20261125_handeye_extrinsic_calib](20261125_handeye_extrinsic_calib/README.md))
- [x] **Joint Visual-LiDAR Bundle Adjustment** (LiDAR-anchored visual BA + forward/return loop closures):
  - Robot runs on the **inside (concave)** of the vessel. Correct mount: `X_cam=-Y_b, Y_cam=-X_b, Z_cam=-Z_b` (+2.2°), lever arm ≈ (+51, -13, -15) mm.
  - The previous `R_z(-90°)` matrix in `20261125_cir1_calibrated_masked` is **wrong** (180° flip about the travel axis).
  - D405 `header.stamp` is host publish time; true exposures are on a 15 Hz grid → re-timed (`frame_times_cir1.npz`).
  - FAST-LIO2 jitters 0.5–2 mm locally (5–10 px) → use fused poses `preprocess/output/odometry/cir1/transforms_fused_final(_clean).json`.
  - Held-out forward↔return reprojection: **63.6 px → 1.02 px** median.
- [x] Re-trained vanilla 3DGS on fused poses + undistorted images ([20261125_cir1_fused_pose_3dgs](20261125_cir1_fused_pose_3dgs/README.md)):
  **25.06 dB / SSIM 0.872 / LPIPS 0.401** vs 22.93 / 0.804 / 0.656 with original poses (same frames, split, trainer);
  render sharpness 0.14 → 0.57 of GT. Remaining blur driven by LED specular glare and motion blur.
  Fixed `train_ablation.py` bug: `CameraOptModule` never zero-initialised (random rotations under `--pose-opt`).
- [x] Re-ran SunFaded / 2DGS / PGSR on fused poses ([20261125_cir1_fusedpose_methods](20261125_cir1_fusedpose_methods/README.md)),
  one protocol, 64 held-out views: 3DGS 25.05 dB best appearance; **2DGS + MCMC 300k: 0.52 mm held-out depth** (best
  geometry, colour over-smoothed); PGSR 21.30 dB / 1.45 mm (needed x10 scene: rasterizer near-cull z<=0.2; old eval used
  training views and inflated PSNR by 4.77 dB); SunFaded still collapses (method problem, not poses).
- [ ] 2DGS-MCMC texture recovery (lower normal weight / SH warm-up) while keeping sub-mm depth.
- [ ] Per-frame specular (LED lobe) masking on the fused-pose baseline.
- [ ] Depth-supervised 3DGS on fused poses (`depth × 0.972`) after physical D405 scale check.
- [ ] Weld-crown profile metrology from the 2DGS-MCMC surface.
- [ ] Verify D405 depth scale physically (not identifiable from cir1; BA range 0.97–1.16).
- [x] Undistort images (plumb_bob): `preprocess/output/images/cir1_undistorted` (+ depth).
- [ ] Apply the pipeline to cir2/cir3/long*/longdefect* bags; enable RealSense hardware timestamps in future recordings.

### Priority 1b: LiDAR Supervision Validity (`20261129_cir1_depth_supervision_ablation`)
- [ ] **Validate the SIFT-derived camera→LiDAR `dz` offset** (`prepare_lidar_supervision.py::estimate_rgb_sift_wall_depth_m`).
  - **Concern:** `dz` = (median wall z triangulated from RGB SIFT + fused poses) − (median raw LiDAR z in camera frame). SIFT on shiny, repetitive, glare-dominated steel may be unreliable, so `dz` could be biased. A biased `dz` shifts *all* LiDAR depth maps and the LiDAR init cloud, and then biases the GS depth supervision and the seam-recall / depth-MAE numbers.
  - **Current mitigations (not proof):** static LED-glare matches rejected (disparity > 25 px), reprojection error < 1.5 px, z gate 40–160 mm, median over 32 pairs. Only one scalar is estimated; the printed IQR is the only sanity check.
  - **Checks to run:**
    - Log the per-pair z distribution, inlier count and IQR. Check that `dz` is stable across the loop and across pair subsets (bootstrap CI).
    - Compare against `dz` from independent sources: the hand-eye BA extrinsic (`20261125_handeye_extrinsic_calib`) and, for diagnostics only, the D405 depth.
    - Sensitivity sweep: retrain one config (e.g. `pgsr_official_lidar_l5`) with `dz ± 1, 2 mm` and check how much recall and Depth MAE move.
    - Check whether the "1.44 mm Depth MAE vs D405" figure is partly absorbing the `dz` fit (it is a single-scalar fit, so a low MAE does not independently validate the full LiDAR geometry).
  - **Optional alternative (from another agent's review): plane-based alignment.** Fit the wall plane in the LiDAR cloud, get the camera-side wall plane independently of SIFT (multi-view geometry with the hand-eye BA extrinsic / fused poses), and take the plane-to-plane offset as `dz`. Caveats: a plane constrains only the offset along its normal (not all 6 extrinsic DoF); the vessel is curved, so fit locally (8–10 cm standoff is near-planar). Note the current `dz` is already effectively a plane-offset estimate, and only the camera-side distance depends on SIFT, so this only helps if the camera side comes from a non-SIFT source. Context: SIFT matches are not restricted to the wall, but at 8–10 cm standoff the whole view is vessel wall, so there are no textured background objects to fall back on.
  - **Related:** the D405 depth scale (0.972) is also unverified physically, so two scalars calibrate this comparison. Also, the claim "LiDAR supervision needs zero RGB-D" is only as strong as this calibration.

### Priority 1c: Better Seam-Localization Metric (`20261129_cir1_depth_supervision_ablation`) — ✅ re-scored 2026-12-02 ([20261202_rowwise_seam_metric](20261202_rowwise_seam_metric/README.md))
- **Result:** rankings unchanged at 5 mm (Spearman 1.00); at 2 mm the RGB-D-free gap widens (PGSR 48% vs RGB-D 75%) and the normal-prior gain over sparse LiDAR vanishes for PGSR/2DGS. Remaining: independent oracle, 2D-ridge row, paper wording.
- [ ] **Replace/augment the per-frame scalar centroid offset with row-wise seam error.**
  - **Current metric:** `err_mm = mean(inlier X) × 100` (the paper's HUD "Error center", `export_method_seams.py`), one signed scalar per frame. Recall hit = `|err_det − err_oracle| ≤ 5 mm`; median/P95 are over the same difference (`evaluate_ablation_matrix.py::score_seams_vs_oracle`).
  - **Problem:** a tilted or curved detected line can match the oracle at its centroid, so positive and negative offsets cancel. No angular error is reported, although the paper's Table I reports one (1.61° / 0.90°). Coverage is also not accounted for, and the 5 mm hit threshold is loose vs a ~12 mm seam and a 1–2 mm bead.
  - **Proposed (from another agent's review, agreed):** `e_seam = (1/H) Σ_r |x_det(r) − x_gt(r)|` over rows where both detected and oracle seams are valid; report **mean, median, P95 row-wise |error| (mm)**, plus **angular error (°)** and **coverage** (fraction of oracle rows with a valid detection), then aggregate across frames. Report recall as before, with a tighter threshold (e.g. 1, 2, 5 mm).
  - **Prerequisite:** export the oracle seam as a line or polyline per frame (the audit may store only the scalar `oracle.err_mm`), and keep the detector's `p1`/`p2` (already saved) or per-row centers.
  - Keep the old scalar and label it "tracking-offset error" so existing tables stay comparable.

### Priority 1d: Update Overleaf Paper Tables with Row-Wise Seam Metric (NOT DONE — do not apply yet)
- [ ] **Update Overleaf `sections/05_experiment.tex` seam tables (`tab:seam`, `tab:sup`) with the new row-wise numbers** from [20261202_rowwise_seam_metric](20261202_rowwise_seam_metric/paper_tables.md) (same layout; each cell there is `old → new`; use the `new` value).
  - Cells to change: Recall, Held-out, Med., P95 in `tab:seam` (all rows except the 2D ridge row) and the recall matrix in `tab:sup`. Depth MAE in `tab:sup` is unchanged.
  - Update the metric definition in the "Metrics" paragraph (Overleaf, Data and Protocol): seam quality is currently described as "the lateral offset of the detected centerline"; it must now say mean row-wise lateral deviation of the detected line from the pseudo-GT line, in mm.
  - Re-check every sentence that quotes these numbers (Seam Detection on Rendered Depth, Depth Supervision), e.g. PGSR (ours) 70.4 → 69.2, held-out 80.6 → 82.3, median 1.51 → 1.62 mm, P95 38.29 → 37.70.
  - Note: 2D ridge row is **not re-scored** (its script stores no line). Either re-score it or footnote that it uses the old scalar metric.
  - Held-out column is now over 62 views (2 of the 64 are among the 32 frames dropped for unreliable pseudo-GT); state this.
- ⚠️ **THRESHOLD DISCREPANCY — keep 5 mm everywhere in the paper.** All numbers to be used in the paper tables are **recall within 5 mm** (the paper's own definition). The new-metric experiment also computed recall within **2 mm** (and 1 mm) as a supplementary diagnostic only; those are much lower (e.g. PGSR LiDAR+normal: **69.2% @5 mm vs 48.4% @2 mm**; PGSR RGB-D 85.1% @5 mm vs 75.1% @2 mm) and **must not be mixed into the same tables** or compared against 5 mm numbers. 2 mm numbers live only in `20261202_rowwise_seam_metric/results_table.md`. If 2 mm is ever reported, label it "τ = 2 mm" and treat sub-2 mm values as relative, because the pseudo-GT is built from RGB-D and depth-supervised reconstructions (raw RGB-D itself reaches only 79% @2 mm).
- [ ] Optional wording changes suggested by the 2 mm diagnostic (decide later): say the monocular normal prior puts more frames within 5 mm rather than that it is "more accurate" (its gain over sparse LiDAR vanishes at 2 mm for PGSR/2DGS), and state the RGB-D-free gap at mm precision.

### Priority 2: Motion Blur Gating & Adaptive Keyframing
- [ ] **Velocity & Sharpness Keyframing Filter:**
  - Automatically filter out frames where robot speed $v > 3.5\text{ cm/s}$ or Laplacian sharpness $\text{Var}(\nabla^2 I) < 400$.
  - Evaluate training 3DGS on sharp keyframes only, preventing 14 px motion blur from contaminating Gaussian splat scales.

### Priority 3: Surface Geometry & Defect Metrology
- [ ] **2D Gaussian Splatting (2DGS) / SuGaR Surface Mesh Extraction:**
  - Extract true Poisson / TSDF meshes from 2D surfels to measure physical weld crown height, toe angle, and undercut depth in millimeters.
- [ ] **Quantitative Metric Evaluation against Paper Baseline:**
  - Compare 3DGS weld profile against the paper's 1D depth-filtering centerline (Table I: $0.76\text{ mm}$ longitudinal, $1.10\text{ mm}$ circumferential MAE).

---

## ✅ Completed Milestones & Findings Log

### 2026-11-24: 3DGS on Paper Circumferential Sequence (cir1)
- **Folder:** [experiments/20261124_cir1_sunfaded_3dgs/](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/README.md)
- **Key Findings:**
  1. Successfully scaled FAST-LIO2 and 3DGS to a **7.348-meter continuous circumferential trajectory** around the industrial vessel.
  2. Aligned **1,187 camera views** (over $2.5\times$ denser than `longdefect1`) at 6.6 fps using hardware sensor header timestamps.
  3. Achieved **23.46 dB Masked PSNR** and **0.8058 SSIM** with 300,000 Gaussians across 75 test views.
  4. Reduced pose optimizer translation drift by **$24\%$** (mean $24.45\text{ mm}$ vs $32.13\text{ mm}$) and maximum rotational jitter to $3.28^\circ$ (down from $4.69^\circ$).
  5. Rendered continuous 39.5-second side-by-side inspection video ([cir1_gt_vs_3dgs_side_by_side.mp4](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/videos/cir1_gt_vs_3dgs_side_by_side.mp4)).

### 2026-11-24: Root Cause Diagnostics & 12-Bag Quality Survey
- **Folder:** [experiments/20261124_bag_and_motion_diagnostics/](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_bag_and_motion_diagnostics/README.md)
- **Key Findings:**
  1. **Dual Failure Mode Discovered:** Isolated why rendered video degrades into mush from 0:02 onwards:
     - **Extrinsic Misalignment:** Nominal extrinsics ($R_c^b \approx I$) have a **$17.6\text{ px}$ Sampson epipolar error**. The pose optimizer learned camera position corrections up to **$78.3\text{ mm}$ (mean $32.1\text{ mm}$)** during movement.
     - **Motion Blur Collapse:** As robot speed accelerated to $8\text{--}10\text{ cm/s}$, exposure at $1/30\text{ s}$ caused **$13.7\text{ px}$ continuous motion blur**, dropping image sharpness by **$71.7\%$**.
  2. **Survey of 12 Bags:** Discovered that circumferential runs (`cir1`, `cir2`, `cir3`) are $2.5\times$ denser (2,400+ frames), smoother (angular jitter $< 0.8^\circ\text{/s}$ vs $> 37^\circ\text{/s}$ in `long1/2`), and `cir1` was the exact dataset used in the paper's featured video ([youtu.be/vpQ86zmROuk](https://youtu.be/vpQ86zmROuk)).

### 2026-11-23: Robot Chassis Masking & Retinex/Flashlight Glare Ablation
- **Folder:** [experiments/20261123_masking_highlight_ablation/](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261123_masking_highlight_ablation/README.md)
- **Key Findings:**
  1. Bottom-right black box identified as static robot chassis ($16.4\%$ of frame).
  2. Binary loss masking during training improved Masked PSNR to **$22.99\text{ dB}$** (SSIM **$0.8038$**).
  3. Continuous 552-frame side-by-side inspection videos rendered at 60 fps ([INSPECTION_VIDEO_SHOWCASE.md](file:///home/pratch/.gemini/antigravity/brain/f4ab6c9c-f33e-486b-95cf-bbe37bf50c19/INSPECTION_VIDEO_SHOWCASE.md)).

### 2026-11-22: SunFaded Active Lighting & Pose Optimization
- **Folder:** [experiments/20261122_sunfaded_activelight/](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261122_sunfaded_activelight/README.md)
- **Key Findings:**
  1. SunFaded neural shading decomposition successfully decoupled moving flashlight specular highlights from true steel albedo.
  2. Solved over-saturation collapse using $16 \times 16$ tile pooling and spatial TV regularization.

### 2026-10-28: Initial Pipeline & Interactive Three.js Web Visualizer
- **Folder:** [experiments/20261028_baseline_3dgs_longdefect/](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261028_baseline_3dgs_longdefect/README.md)
- **Key Findings:**
  1. Bypassed COLMAP entirely by fusing Livox Mid-360 FAST-LIO2 6-DoF odometry with D405 frames.
  2. Built interactive Three.js split-curtain visualizer in `visualizer/`.
