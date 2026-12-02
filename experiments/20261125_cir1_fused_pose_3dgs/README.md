# Experiment: 20261125_cir1_fused_pose_3dgs — 3DGS retrained on fused poses + undistorted images (`cir1`)

## 1. Objective & Hypothesis
`20261125_handeye_extrinsic_calib` produced camera poses that are ~1 px consistent on held-out forward/return
pairs (vs 63.6 px for the original pipeline). **Hypothesis:** the "blurry fog" in every earlier cir1 reconstruction
was caused mainly by pose error, so retraining the *same* vanilla 3DGS on the fused poses (and undistorted images)
should sharply recover weld texture.

Design: a **controlled ablation**. Same trainer and hyper-parameters as the 24.22 dB vanilla SH3 baseline
(`train_ablation.py`: MCMC cap 300k, SH 3, 15k steps, chassis mask, L1+0.2·SSIM), same **1,016 frames**
(confident frames of `transforms_fused_final_clean.json`), same split (`test_every 16` → 64 held-out views),
coloured D405 back-projected init built with each condition's own poses. Only poses / undistortion differ.

## 2. Dataset
* Bag `data/hero_map_bags/livox_record_cir119700101_002240`; frames `preprocess/output/images/cir1` (raw) and
  `preprocess/output/images/cir1_undistorted` + `depth/cir1_undistorted` (new; plumb_bob removed, same K → PINHOLE).
* Poses: A/B from FAST-LIO2 at header stamps; C/D/E/F from
  `preprocess/output/odometry/cir1/transforms_fused_final_clean.json` (depth scale 0.972 applied to the D405 init).

## 3. Configuration & Code
* `prepare_data.py` — undistorts images/depth/mask, builds `data/{A_orig,B_prevRz,C_fused_raw,D_fused_und}`
  (COLMAP sparse + coloured `points3D.bin`; note `export_to_colmap.py` writes grey points, so colours are written here).
* `run_ablation.sh <cond> <gpu> [tag] [extra trainer args]` — wraps
  `experiments/20261123_masking_highlight_ablation/train_ablation.py` with the baseline settings.
* `evaluate.py` — trainer metrics + blur metrics + `figures/val_montage.jpg`.
* **Bug fixed in `train_ablation.py`:** `CameraOptModule` was never `zero_init()`-ed, so `--pose-opt` started every camera
  from a random N(0,1) 6D-rotation offset (first F run: 14.3 dB). Kept as `results/F_und_poseopt_BUG_randominit`.
  This also explains the earlier "pose optimisation drifted" conclusion in `20261124_cir1_sunfaded_3dgs`.

## 4. Execution
```bash
PY=/ist-nas/users/pratchp/conda_envs/gsplat/bin/python
$PY experiments/20261125_cir1_fused_pose_3dgs/prepare_data.py
cd experiments/20261125_cir1_fused_pose_3dgs
./run_ablation.sh A_orig 1 ; ./run_ablation.sh B_prevRz 1 ; ./run_ablation.sh C_fused_raw 0 ; ./run_ablation.sh D_fused_und 0
./run_ablation.sh D_fused_und 0 E_und_cap1M strategy:mcmc-strategy --strategy.cap-max 1000000
./run_ablation.sh D_fused_und 1 F_und_poseopt --pose-opt --pose-opt-lr 1e-5 --pose-opt-trans-prior 0 0 0
$PY evaluate.py
```
~4 min per run on one RTX 4090 (GPUs were shared with another user's jobs).

## 5. Results (64 held-out views, step 15k)
`grad95` = p95 gradient magnitude of render / of GT; `texture` = high-pass std of render / of GT (1.0 = as sharp as the photo).

| Condition | PSNR | Masked PSNR | SSIM | Masked SSIM | LPIPS ↓ | grad95 | texture |
|---|---|---|---|---|---|---|---|
| A: original poses (identity X, header stamps) | 22.93 | 23.26 | 0.804 | 0.814 | 0.656 | 0.14 | 0.09 |
| B: previous agent's `R_z` matrix | 23.66 | 24.11 | 0.808 | 0.818 | 0.644 | 0.18 | 0.12 |
| C: fused poses, raw images | 24.83 | 25.38 | 0.855 | 0.866 | 0.443 | 0.50 | 0.44 |
| **D: fused poses, undistorted** | **25.06** | **25.57** | **0.872** | **0.882** | **0.401** | **0.57** | **0.49** |
| E: D + 1M Gaussian cap | 25.08 | 25.61 | 0.874 | 0.883 | 0.405 | 0.60 | 0.53 |
| F: D + pose-opt (lr 1e-5, zero-init) | 24.73 | 25.21 | 0.860 | 0.870 | 0.445 | 0.45 | 0.40 |

* **Poses are the dominant factor:** A → C is +1.9 dB, LPIPS 0.656 → 0.443, sharpness 0.14 → 0.50 (3.7×).
* **Undistortion helps further:** C → D +0.23 dB, SSIM +0.017, LPIPS −0.042, sharpness 0.50 → 0.57.
* **Not budget-limited:** 1M Gaussians (E) ≈ D.
* **Pose-opt is no longer useful** (F < D): the poses are already ~1 px; pose-opt mostly chases the moving light.
* `figures/val_montage.jpg`: in A the plate is grey fog; in D the diagonal weld lines and surface texture are back.
* Videos (`render_video.py`, all 1,016 frames in trajectory order, 15 fps ≈ 2.3× real time, 67.7 s, H.264;
  held-out frames carry a red HELD-OUT badge):
  * `videos/cir1_gt_vs_D_fused.mp4` — [GT (undistorted) | D]
  * `videos/cir1_gt_vs_orig_vs_fused.mp4` — [GT | A: original poses | D: fused + undistorted]
* Not directly comparable to the older 24.22 dB number (different frame subset: 1,016 vs 1,187; 64 vs 75 views; grey
  LiDAR init vs coloured D405 init). A is the like-for-like reproduction of that setting.

### What limits sharpness now (D, per held-out view; ratio ranges 0.27–0.97)
* **Specular glare** from the robot-mounted LED is the strongest driver: Spearman ρ(PSNR, glare fraction) = −0.66,
  ρ(sharpness ratio, glare fraction) = −0.49. A light that moves with the camera is not representable by static Gaussians.
* **Motion blur:** the sharpest GT frames are reproduced relatively worst (ratio 0.46–0.50 in the top two GT-sharpness
  quartiles vs 0.62 in the bottom two) — sharp frames are averaged with motion-blurred neighbours.

### Robot mask check (D2)
* The cir1 chassis mask used in every run so far (`static_chassis_mask.png`, x ≥ 542, y ≥ 381, 3.1%) covers only the
  wheel flange. A 16-frame bottom-strip survey shows two more robot-attached intrusions: a black chassis bar along the
  bottom-left edge and a swaying corrugated tether cable at the bottom centre-right.
* `make_robot_mask.py` → `mask_robot_undistorted.png` (16.4% masked: bottom band y ≥ 440, cable zone x 310–520 / y ≥ 375,
  bracket x ≥ 535 / y ≥ 360); overlay in `figures/robot_mask_check.jpg`. Condition **D2** = D + this mask (training + init):
  `./run_ablation.sh D2_fused_und_robotmask 0` after `prepare_data.py --conds D2_fused_und_robotmask`.
* Effect, on identical robot-masked pixels of the 64 held-out views: D 25.21 dB / SSIM 0.873 / sharpness 0.55 vs
  D2 25.07 / 0.869 / 0.51. Floaters in front of the lens (< 45 mm, wall at ~74 mm): D 0.3% of Gaussians, D2 0.2%
  (0.1% opacity-weighted in both) — the swaying cable/bar were already averaged away rather than baked into 3D.
* D2 is used downstream (web viewer, other methods) because those pixels are not wall; the metric cost is small.

### Web viewer
`export_viewer.py` writes `viewer_export/` (symlinked as `visualizer/cir1`): `scene_data.json` (fused metric poses,
held-out flags, D405 standoff), `fused.splat` (D2) and `orig.splat` (A) in metric FAST-LIO2 coordinates (opaque splats sit
73.5 mm in front of the cameras vs 73.4 mm D405 standoff), and a render of every frame for both. The visualizer now has a
**Scene** selector driven by `visualizer/scenes.json` (cir1 fused is the default; longdefect1 kept as before).
Run: `cd visualizer && python3 -m http.server <port>` → `http://localhost:<port>/?scene=cir1_fused`.

## 6. Key Takeaways & Next Steps
1. Use **D** (`transforms_fused_final_clean.json` + `cir1_undistorted`, fixed poses) as the new cir1 baseline: 25.06 dB /
   SSIM 0.872 / LPIPS 0.401.
2. **Per-frame specular masking** (saturated LED lobe, dilated) on top of D — the biggest remaining lever by the evidence above.
3. **Sharpness keyframing / blur-aware loss** (TODO Priority 2): down-weight motion-blurred frames.
4. **Depth supervision** with `depth × 0.972` (pose-consistent scale) — only after the D405 scale is checked physically.
5. Optional: 2DGS / PGSR surface runs on D poses for weld-crown metrology.
