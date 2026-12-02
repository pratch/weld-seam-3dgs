# Experiment: 20261125_cir1_fusedpose_methods — SunFaded, 2DGS and PGSR re-run on the corrected cir1 poses

## 1. Objective & Hypothesis
Every earlier cir1 method (SunFaded, 2DGS, PGSR, DarkGS) was trained on wrong poses: identity camera-to-body extrinsic,
host-time image stamps, FAST-LIO local jitter (see `20261125_handeye_extrinsic_calib`). Vanilla 3DGS improved from
22.9 → 25.1 dB and from 14% → 57% of GT sharpness once the poses were fixed (`20261125_cir1_fused_pose_3dgs`).
**Hypothesis:** the other methods also "failed only because the pose was wrong" and recover with the fused poses.
**Design:** one shared dataset and one evaluation protocol; each method keeps its ORIGINAL cir1 hyper-parameters.
Only the inputs change: fused poses (fixed, no pose-opt), undistorted images, full robot mask, pose-consistent depth scale.

## 2. Dataset
* Bag `data/hero_map_bags/livox_record_cir119700101_002240`; 1,016 confidently-posed frames from
  `preprocess/output/odometry/cir1/transforms_fused_final_clean.json`; images/depth `preprocess/output/{images,depth}/cir1_undistorted`.
* `prepare.py` → `data/cir1_fused/` (identical frames, poses, coloured D405 init and held-out split as the 3DGS
  reference D2) and `data/cir1_fused_x10/` (PGSR only, see F3). Held-out = every 16th sorted frame (64 views), never trained on.
* Depth supervision uses D405 × 0.9725 (`depth_scale.txt`), the scale the fused poses were solved at, so depth and
  photometric losses agree (the absolute D405 scale itself is still unverified, see the calibration README).

## 3. Configuration & Code
| Method | Script (copied into `methods/`) | Original settings kept | Changes |
|---|---|---|---|
| 3DGS (reference) | `20261123_masking_highlight_ablation/train_ablation.py` | MCMC 300k, SH 3, 15k | — (result `../20261125_cir1_fused_pose_3dgs/results/D2_fused_und_robotmask`) |
| SunFaded | `20261123_masking_highlight_ablation/train_sunfaded_masked.py` | SH 1, tile 16, TV 0.01, 15k | pose-opt off (poses are correct) |
| 2DGS (legacy) | `methods/2dgs/train_2dgs.py` | depth 20, normal 0.05, dist 0, DefaultStrategy | depth scale via `D405_M_PER_UNIT` (custom agent script, buggy) |
| 2DGS (legacy MCMC) | same + `--strategy mcmc --cap_max 300000` | as above | densification = MCMC, 300k cap (buggy 11 mm init) |
| **2DGS (`gsplat` official)** | `methods/2dgs_gsplat/train_simple_2dgs.py` | `gsplat/examples/simple_trainer_2dgs.py` (30k, `prune_opa=0.05`, `dist_loss` @ 3k, `normal_loss` @ 7k) | `near_plane=0.01`, `global_scale=0.1`, PCA tangent init, robot mask, D405 depth (`λ=2.0`, `--grow-grad2d 0.0006`) |
| PGSR | `methods/pgsr/train_pgsr.py` | depth 20 from 100, single-view 500, multi-view 1000 | x10 scene (`PGSR_SCENE_SCALE=10`), held-out eval fix |

Runners: `run_method.sh <sunfaded|2dgs|pgsr> <gpu>`, `run_2dgs_mcmc.sh <gpu>`, `run_2dgs_gsplat.sh <gpu> [result_dir] [extra args]`. Evaluation: `evaluate_all.py`.

## 4. Execution
```bash
cd experiments/20261125_cir1_fusedpose_methods
PY=/ist-nas/users/pratchp/conda_envs/gsplat/bin/python
$PY prepare.py
./run_method.sh sunfaded 1 ; ./run_method.sh 2dgs 1 ; ./run_2dgs_mcmc.sh 1 ; ./run_method.sh pgsr 0
./run_2dgs_gsplat.sh 1 results_compact --grow-grad2d 0.0006
./run_2dgs_gsplat.sh 0 results
./run_2dgs_gsplat.sh 3 results_pure_rgb --no-d405-depth-loss
CUDA_VISIBLE_DEVICES=0 $PY evaluate_all.py
```
Never run two gsplat jobs for the first time with different `TORCH_CUDA_ARCH_LIST` — they JIT-rebuild the shared
`~/.cache/torch_extensions/.../gsplat_cuda` concurrently. Never edit a `run_*.sh` while an instance is executing it.

## 5. Results
Unified protocol (`evaluate_all.py`): 64 held-out views, full robot mask, undistorted images; depth MAE vs D405×0.9725.
`Sharpness` = p95 gradient of render / of GT; `Texture` = high-pass std ratio (1.0 = as sharp as the photo).

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Sharpness ↑ | Texture ↑ | Depth MAE (mm) ↓ | Primitives |
|---|---|---|---|---|---|---|---|
| 3DGS (reference: vanilla, SH3, MCMC 300k) | **25.05** | 0.868 | 0.341 | 0.51 | 0.45 | 18.69 (no depth sup.) | 300k |
| **2DGS (`gsplat` official, depth λ=2, compact)** | 24.88 | **0.876** | 0.293 | 0.55 | 0.53 | **0.91** (0.88 ED) | 744k |
| **2DGS (`gsplat` official, depth λ=2, default)** | 24.72 | 0.875 | **0.258** | **0.59** | **0.54** | 2.75 | 4.63M |
| 2DGS (`gsplat` official, no depth sup.) | 23.33 | 0.841 | 0.343 | 0.42 | 0.43 | 16.60 | 4.42M |
| PGSR (original recipe, x10 scene) | 21.30 | 0.803 | 0.468 | 0.42 | 0.39 | 1.45 | 4.71M |
| 2DGS (legacy MCMC cap 300k, buggy 11 mm init) | 23.08 | 0.816 | 0.523 | 0.12 | 0.07 | 0.52 | 300k |
| 2DGS (legacy DefaultStrategy, buggy) | 19.77 | 0.785 | 0.529 | 0.41 | 0.39 | 8.21 | 4.71M |
| SunFaded (original recipe) | 22.18 | 0.813 | 0.536 | 0.08 | 0.03 | 60.26 | 300k |

`figures/heldout_montage.jpg` shows three held-out views for every method.

### Findings
* **F1 — SunFaded still collapses with correct poses.** Renders keep 8% of GT edge strength (texture 0.03) and the
  geometry is 60 mm off: the albedo/shading collapse documented in `20261124_cir1_sunfaded_3dgs` is a property of the
  method (16×16-tile neural shading acts as a low-pass filter), not of the poses.
* **F2 — Why the legacy `train_2dgs.py` failed (and how official `gsplat` `simple_trainer_2dgs.py` fixes it).**
  `methods/2dgs/train_2dgs.py` was a custom agent-written script with four compounding bugs:
  1. *2,048-point subsampled KNN init:* subsampled 150k points to 2,048 before 3-NN, inflating initial surfel radius
     from the true `1.31 mm` to `10.95 mm` (`69×` oversized area, `~65 px` `1σ` at `74 mm` standoff).
  2. *Frozen MCMC relocation:* `2dgs_mcmc` ran `MCMCStrategy` without `opacity_reg`/`scale_reg`; `0.00%` of surfels fell
     below `opacity <= 0.005` at steps 5k/10k (`0.04%` at 15k), freezing 300k translucent `12.5 mm` pancakes (`texture 0.07`)
     while `100×` larger covariance jitter smeared RGB.
  3. *Missing close-standoff `scene_scale` in `DefaultStrategy`:* left `scene_scale = 1.0 m` (`grow_scale3d * scene_scale = 10 mm`),
     preventing any surfel `< 10 mm` from ever splitting smaller and cloning `4.71M` stacked disks up to `step = max_steps`
     with `prune_opa = 0.005` (`10×` below official `0.05`) and `dist_lambda = 0`.
  4. Adapting `gsplat`'s official `examples/simple_trainer_2dgs.py` (`methods/2dgs_gsplat/train_simple_2dgs.py`: exact
     KDTree 3-NN `1.38 mm` + local PCA tangent init, `near_plane = 0.01`, `global_scale = 0.1`, `prune_opa = 0.05`,
     30k schedule stopping densification at 15k, `dist_loss` @ 3k, `normal_loss` @ 7k, D405 depth `λ = 2.0`) recovers
     **`0.66 × 0.64 mm` opaque surfels (`median α = 0.85`), `24.88 dB` PSNR, `0.876` SSIM, `0.293` LPIPS (`0.258` at 4.6M),
     `0.53–0.54` texture (beating both PGSR `0.39` and vanilla 3DGS `0.45`), and `0.91 mm` median depth MAE**.
* **F3 — PGSR never saw the wall in the original experiment.** `diff-plane-rasterization` hard-culls Gaussians with
  view-space z ≤ 0.2 (`submodules/diff-plane-rasterization/cuda_rasterizer/auxiliary.h:154`); the D405 wall is 0.074 m
  away, so in metric units every Gaussian is culled in every view (0 visible at init; training here first collapsed to
  0 Gaussians). Fixed by training on a ×10-scaled copy of the scene (`data/cir1_fused_x10`, `PGSR_SCENE_SCALE=10`, all
  metric thresholds scaled, depth reported back in mm). Plausibly also the root of the old "needle shards".
* **F4 — The original PGSR evaluation was wrong twice:** it scored `getTrainCameras()[::16]` (training views) and its
  masked MSE divided by 3 twice (`mask_t` already has 3 channels), inflating PSNR by 10·log10(3) = **4.77 dB**. Both fixed
  in `methods/pgsr/render_and_evaluate_pgsr.py`; its in-script 26.15 dB → corrected 21.38 dB (matches the unified 21.30).
  The old PGSR numbers in `20261125_cir1_pgsr_surface` carry both errors.
* **F5 — Two other loader traps:** PGSR's COLMAP reader drops points with track length < 3 (all depth-derived init points
  vanish → placeholder tracks in `sparse/points3D.txt`); the earlier `train_ablation.py` pose-opt bug is documented in
  `20261125_cir1_fused_pose_3dgs`.
* Comparisons with the numbers in the old experiment READMEs are not like-for-like (different frames, masks, pose-opt,
  and evaluation bugs above); this table is the consistent one.

## 6. Key Takeaways & Next Steps
1. **"All past experiments failed only because the pose was wrong" is only partly true.** Correct poses were necessary
   (3DGS: +2.1 dB, 4× sharper; PGSR and 2DGS now converge to mm-accurate surfaces), but each method also had its own,
   independent failure: SunFaded's shading collapse (unchanged), 2DGS's unbounded densification, PGSR's 0.2 near-cull and
   evaluation bugs.
2. **Best appearance: vanilla 3DGS** (25.05 dB, LPIPS 0.341). **Best geometry: 2DGS with an MCMC 300k budget —
   0.52 mm depth MAE on held-out views**, but its colour is over-smoothed (texture 0.07). PGSR sits between (1.45 mm,
   texture 0.39) with a colour/exposure shift and holes at frame corners.
3. Next: (a) 2DGS-MCMC with a lower normal weight / SH3 warm-up to recover texture while keeping sub-mm depth;
   (b) depth-supervised 3DGS on fused poses; (c) per-frame specular masking for all methods (glare is the main remaining
   appearance error); (d) weld-crown profile metrology from the 2DGS-MCMC surface (after a physical D405 scale check);
   (e) drop SunFaded unless its shading module is redesigned.

## 7. Web Visualizer Export & IROS 2026 Paper 1D Seam Overlay
All methods are exported into `experiments/20261125_cir1_fused_pose_3dgs/viewer_export/` (symlinked as `visualizer/cir1`) and registered under `cir1_fused` in `visualizer/scenes.json`:
* **3D `.splat` & 2D RGB:** `export_methods_to_viewer.py` (SunFaded with `SunFadedShadingModule`, 2DGS-MCMC, PGSR top-350k unscaled ÷10) and `export_pgsr_native_to_viewer.py` (native `diff-plane-rasterization` + `AppModel` RGB).
* **Metric Depth (`55–95 mm`, Turbo colormap):** `export_depths_to_viewer.py` + `export_pgsr_native_to_viewer.py` export `gt_depth/` (D405 × 0.9725), expected mean depth for all 5 methods, **2DGS-MCMC median** (`render_median` → `depth_2dgs_mcmc_median/`), and **PGSR unbiased ray-plane** (`plane_depth / 10` → `depth_pgsr/`). Toggleable via **RGB | Depth** and **Mean | Median / Ray-Plane** in the viewer.
* **Paper 1D Seam Overlay (`Seam 1D` toggle):** `export_paper_seam_overlay.py` reproduces `doc/papers/seam_tracking_system/seam_signal_processor.py` verbatim (**no chassis mask**, `z_min = 0.7`, `z_max = 1.0` in the paper's `raw * 0.001` 10×-meter units, RANSAC plane every 5 frames, 2nd-order poly detrend + adaptive Gaussian matched filter + 2D RANSAC/TLS) across all 1,016 frames (`gt_depth_seam/` and `gt_rgb_seam/`):
  * **Detection rate:** 966 / 1,016 frames (95.1%), median detected width **12.5 mm**.
  * **Observed default-behavior artifact (top trimming):** Even without a chassis mask, the drawn blue centerline and green width band frequently stop short of the top border of the frame. This is **default original paper behavior**, caused by two factors in `seam_signal_processor.py`:
    1. *Camera tilt vs. hard `z_min = 0.7` (`70 mm`) cutoff:* Because the D405 is tilted ~8° relative to the vessel wall, top rows (`y = 0..100`) sit at median `70.8–72.1 mm` (vs. `78.7–82.0 mm` at the bottom). The raised weld bead protrudes ~1–2 mm closer and drops below `0.70`, clipping out 10–43% of top-region pixels (e.g., frame `#563`: 43.4% clipped at top).
    2. *Inlier-span endpoints & plane-rotation reprojection:* `seam_signal_processor.py` draws the line strictly between the first and last 2 px RANSAC inliers (`t_min..t_max`, lines 762–767) rather than extrapolating to frame edges, and tilting the cloud upright shifts some top rows outside `v ∈ [0, 480)`.
    *Kept unmodified for faithful baseline comparison against the IROS 2026 paper.*
