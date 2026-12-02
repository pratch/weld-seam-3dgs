> ⚠️ **Correction (2026-11-25, see [20261125_handeye_extrinsic_calib](../20261125_handeye_extrinsic_calib/README.md)):**
> the `R_CV_TO_BODY` matrix used here (`Z_cam = +Z_body`) is **wrong**. The robot drives on the *inside* of the vessel and the
> data-verified mount is `X_cam=-Y_b, Y_cam=-X_b, Z_cam=-Z_b` (+2.2°, lever arm ≈ 5 cm) — which is what this script's docstring
> says, but not what its matrix does. Held-out forward/return reprojection with this matrix is ~72 px median. The PSNR gain
> reported below came largely from per-frame pose optimisation absorbing the error. Use
> `preprocess/output/odometry/cir1/transforms_fused_final_clean.json` instead.

# Experiment: Hand-Eye Calibrated + PoseOpt + Specular-Masked + Depth 3DGS (`cir1`)

## 1. Objective & Hypothesis
* **Root Cause Discovered:** Visual flow (`cv2.matchTemplate`) vs. FAST-LIO2 odometry revealed that [align_poses_to_3dgs.py](file:///ist-nas/users/pratchp/projects/robotics/preprocess/scripts/align_poses_to_3dgs.py) had `q_cam_body = (0, 0, 0, 1)`, whereas the D405 optical frame is rotated `rotZ = +90°` relative to the Livox/FAST-LIO2 body frame (`+Z_body` pointing into the steel plate).
* **Approach:**
  1. Apply `R_CV_TO_BODY` (`rotZ = +90°`, `+Z_cam = +Z_body`) in `prepare_calibrated_cir1.py`.
  2. Set `far_plane = 0.35 m` to prevent the opposite wall of the 2 m vessel cylinder (`1.8 m` away) from bleeding through sparse near-wall Gaussians.
  3. Enable zero-initialized, L2-regularized per-frame `CameraOptModule` (`pose_opt_lr = 5e-5`, `pose_reg = 0.05`) to absorb residual `~6 px` (`~1.4 mm`) odometry jitter.
  4. Dynamically mask saturated specular glare (`max(RGB) > 200/255`, dilated `9x9`) alongside the static robot chassis mask.
  5. Supervise geometry with D405 metric depth (`depth_lambda = 15.0`).

## 2. Execution
```bash
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python experiments/20261125_cir1_calibrated_masked/prepare_calibrated_cir1.py
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python experiments/20261125_cir1_calibrated_masked/train_calibrated_masked.py
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python experiments/20261125_cir1_calibrated_masked/render_comparison.py
```

## 3. Results (15,000 steps)
* **Non-Glare Masked PSNR:** **26.69 dB** (best on `cir1`, vs 24.22 dB uncalibrated Vanilla)
* **Masked SSIM:** **0.8768** (vs 0.8156)
* **Depth Error:** **3.05 mm** on held-out views (`0.4–2.1 mm` on training views)
* **4-Panel Comparison Video:** [cir1_calibrated_4panel.mp4](file:///home/pratch/.gemini/antigravity/brain/f4ab6c9c-f33e-486b-95cf-bbe37bf50c19/cir1_calibrated_4panel.mp4)

## 4. Takeaways & Next Step
* **Fixed:** Moving frames (`0092`, `0300`, `0500`, `0800`) now keep the weld seam and surface markings aligned without the fake spotlight blob.
* **Remaining Gap:** Renders remain soft because `MCMCStrategy` converged to semi-transparent (`median opacity = 0.058`) and oversized (`median scale = 2.38 mm`, `max = 368 mm`) Gaussians. Next step is switching to `DefaultStrategy` with scale regularization and `sh_degree=1` to force crisp sub-millimeter opaque splats.
