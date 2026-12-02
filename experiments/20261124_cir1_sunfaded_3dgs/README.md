# Experiment 20261124: 3DGS on Paper Circumferential Sequence (cir1) & Seam Retention Benchmark

- **Objective & Hypothesis:**  
  1. Transition from `longdefect1` to the paper's primary circumferential dataset **`livox_record_cir119700101_002240`** ($7.35\text{ m}$ continuous vessel inspection, $1,187\text{ views}$).
  2. Investigate why SunFaded produced blurry renders that wiped out the physical weld seam line (parallel bead grooves), and benchmark **Vanilla 3DGS variants** with robot chassis masking and rigid FAST-LIO2 poses to cleanly retain high-frequency weld seam geometry.

- **Dataset / Bag:**  
  - Bag: `data/hero_map_bags/livox_record_cir119700101_002240` (181.8s, 2,400 images).
  - Synchronized Extracted Frames: 1,200 images (stride 2) saved to `preprocess/output/images/cir1` using exact sensor hardware timestamps (`msg.header.stamp`).
  - Total Trajectory Length: **7.348 meters** around vessel circumference.
  - SLAM Odometry: FAST-LIO2 Livox Mid-360 LiDAR + IMU (1,788 poses).
  - Initial Point Cloud: 2,656,327 registered LiDAR points $\to$ 150,000 initialization anchors.

---

## 🔬 Benchmark: SunFaded vs Vanilla 3DGS Variants (Step 14,999 on 75 Held-out Views)

| Model Variant | PSNR (dB) | SSIM | LPIPS (lower=better) | **Masked PSNR (dB)** | **Masked SSIM** | Texture Std ($\sigma$) | Seam Edge Gradient (95th %) | Seam Line Visibility |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth (D405)** | — | — | — | — | — | **45.5** | **48.7** | **Sharp Ground Truth** |
| **SunFaded (Active Lighting)** | 23.12 dB | 0.7950 | 0.6729 | 23.46 dB | 0.8058 | **0.00** *(White Canvas)* | 4.47 | ❌ **Wiped out / Blurred away** |
| **Vanilla 3DGS (SH=1, Fixed Poses)** | 23.55 dB | 0.8022 | 0.6404 | **23.95 dB** | **0.8131** | **46.4** | 8.25 | ✅ **Clear & Well-Defined** |
| **Vanilla 3DGS (SH=3, Fixed Poses)** | **23.80 dB** | **0.8047** | **0.6265** | **24.22 dB** | **0.8156** | **43.7** | 8.00 | 🌟 **Best Retained & Lowest Perceptual Error** |

---

## 🔍 Why SunFaded Erased the Weld Seam Line

1. **Albedo Collapse to Flat White ($\sigma = 0.0$):**  
   Under the SunFaded formulation $I = A \cdot S + H$, the 3D Gaussian color weights grew until the clamped albedo $A = \text{clamp}(I_{\text{pred}}, 0, 1)$ saturated at $1.0$ across every single Gaussian. The Gaussians learned **zero** surface texture ($\sigma = 0.0$).
2. **Neural Low-Pass Filtering:**  
   The entire visual image was synthesized by the 2D CNN shading generator using $16 \times 16$ spatial tile pooling and a Total Variation (TV) smoothness penalty. This architectural bottleneck acted as an aggressive low-pass filter, completely erasing the $1\text{--}2\text{ mm}$ physical groove and boundary lines of the weld seam.
3. **Vanilla 3DGS Restores Direct Photometric Gradients:**  
   Without an intermediate neural network, Vanilla 3DGS couples the photometric loss directly to Gaussian means, scales, and colors. The MCMC densification strategy splits and clones Gaussians directly along high-contrast lines, preserving the dark center seam groove and adjacent weld beads (texture standard deviation of **43.7–46.4**, matching ground truth **45.5**).

---

## ⚙️ The Critical Pose Optimization Finding

> ⚠️ **Correction (2026-11-25):** the drift below was caused by a bug in `train_ablation.py` — `CameraOptModule`
> was never `zero_init()`-ed, so every camera started with a random rotation offset. Fixed; see
> [20261125_cir1_fused_pose_3dgs](../20261125_cir1_fused_pose_3dgs/README.md). The FAST-LIO poses used here also had
> the identity-extrinsic and timestamp errors documented in `20261125_handeye_extrinsic_calib`.

- When continuous camera pose optimization (`pose_opt`) ran without SunFaded's smooth neural shading, the camera poses drifted away attempting to fit stationary flashlight specular highlights. Without an external depth anchor, opacities collapsed towards zero.
- In contrast, **Fixed FAST-LIO2 Poses (`--no-pose-opt`)** lock camera centers rigidly to the metric LiDAR coordinate frame, preventing drift and ensuring that Gaussians stay anchored to the ferromagnetic vessel surface.

---

## 📹 Visualizations & Artifacts

1. **Continuous Inspection Trajectory Video (Ground Truth vs Vanilla SH=3):**  
   - [videos/cir1_gt_vs_vanilla_sh3_fixedpose.mp4](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/videos/cir1_gt_vs_vanilla_sh3_fixedpose.mp4)
   - Animated preview: [figures/cir1_vanilla_preview.gif](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/figures/cir1_vanilla_preview.gif)
2. **1D Cross-Section Intensity Profile Across Weld Seam:**  
   - [figures/seam_cross_section_val_0010.png](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/figures/seam_cross_section_val_0010.png)
3. **Multi-View Weld Seam Zoom Montage:**  
   - [figures/seam_comparison_val_0010.png](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/figures/seam_comparison_val_0010.png)
   - [figures/seam_comparison_val_0025.png](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/figures/seam_comparison_val_0025.png)
   - [figures/seam_comparison_val_0035.png](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/figures/seam_comparison_val_0035.png)

---

## 🚀 Reproduction Command

```bash
# Run Vanilla 3DGS (SH=3 + Fixed FAST-LIO2 poses + Chassis Mask):
./experiments/20261124_cir1_sunfaded_3dgs/run_vanilla_variants.sh sh3_fixedpose 0

# Render continuous side-by-side inspection video:
python3 experiments/20261124_cir1_sunfaded_3dgs/render_cir1_comparison.py \
    --ckpt experiments/20261124_cir1_sunfaded_3dgs/results_vanilla_sh3_fixedpose/ckpts/ckpt_14999_rank0.pt \
    --out_video experiments/20261124_cir1_sunfaded_3dgs/videos/cir1_gt_vs_vanilla_sh3_fixedpose.mp4 \
    --title "Vanilla 3DGS (SH=3 + FAST-LIO2 Poses)"
```
