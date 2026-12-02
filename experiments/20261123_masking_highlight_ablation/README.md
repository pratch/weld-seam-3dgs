# Experiment: Robot Chassis Masking & Specular Glare Ablation

**Date:** 2026-11-23  
**Location:** `experiments/20261123_masking_highlight_ablation/`  
**Target:** HERO 2.1 Magnetic Climbing Robot Weld Seam Inspection (IROS 2026)  
**Dataset:** `data/hero_map_bags/livox_record_longdefect1_2024-10-18-12-07-35` (`data_forward`, 552 frames)  

---

## 1. Objective & Hypothesis

### Core Issues Identified by Robot Inspection Operator:
1. **Camera-Fixed Robot Chassis Occlusion:**
   * In the lower-right corner of every camera frame ($y \ge 380, x \ge 540$), part of the robot's front chassis bracket protrudes into the Intel RealSense D405 FOV.
   * Because it is rigidly bolted to the camera, it moves through 3D world space as the crawler traverses the 7-meter vessel.
   * This violates the multi-view consistency assumption of 3DGS, dragging dark "floaters" along the trajectory and carving hollows or smudges onto the real weld plate.
2. **Central Flashlight Specular Hotspot:**
   * Because the onboard LED flashlight is co-axially mounted with the camera, a blinding specular highlight persists near the center of every frame.
   * On shiny, curved steel surfaces, this highlight saturates pixels ($I \approx 255$) and bakes moving glare into Gaussian representations.

### Hypotheses Tested:
1. **Static Chassis Masking ($M_{\text{chassis}}$):** Zeroing out the lower-right corner in the photometric loss will eliminate floater formation along the camera trajectory and prevent chassis pixels from corrupting $\mathfrak{se}(3)$ camera pose gradients.
2. **2D Retinex Beam Flattening:** Dividing each frame by a smooth Gaussian-blurred illumination profile will normalize the radial spotlight falloff prior to 3DGS training.
3. **Dynamic Specular Loss Masking ($M_{\text{specular}}$):** By ignoring saturated glare pixels ($I > 220$), 3DGS will reconstruct the surface exclusively from clean off-axis frames.
4. **SunFaded Active Lighting + Chassis Masking:** Physics-guided active shading ($(d_0/d)^2$ distance prior + tile-based shader) combined with static chassis masking will completely eliminate chassis floaters while cleanly decoupling the moving specular highlight into an independent channel, yielding a pristine **de-lit intrinsic digital twin**.

---

## 2. Experimental Setup & Configurations

All runs trained for 15,000 steps with continuous $\mathfrak{se}(3)$ camera pose refinement ($+6.1\text{ mm}$ standoff prior) and MCMC densification (300k cap).

* **Static Chassis Mask:** $480 \times 640$ binary mask zeroed for $y \ge 380, x \ge 540$ (96.7% valid scene area).
* **Retinex Dataset:** Generated via multi-scale Gaussian beam division ($I_{\text{flat}} = I / \text{beam} \times \text{mean}$).
* **Dynamic Specular Mask:** Masking pixels where $\max(R, G, B) > 220/255$.
* **Evaluation Split:** 69 held-out validation frames (every 8th frame).

---

## 3. Quantitative Results & Comprehensive Comparison

| Method / Configuration | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | CC_PSNR (dB) ↑ | Masked PSNR (dB) ↑ | Primitive Count | Key Takeaway / Defect Visibility |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Pure 3DGS (SH=1) + Chassis Mask** | 11.64 | 0.6237 | 0.734 | 8.15 | 11.86 | 300,000 | **Fails completely:** Moving flashlight violates static world radiance assumption |
| **Retinex 2D Division + Chassis Mask** | 15.91 | 0.7030 | 0.685 | 6.44 | 16.16 | 300,000 | 2D beam division ignores 3D depth; distorts metallic color balance |
| **MCMC + App32 (2D Conv) + Chassis Mask** | 16.49 | 0.7589 | 0.663 | 12.54 | 16.62 | 300,000 | 2D image-space convnet fails to interpolate across novel validation views |
| **MCMC + App32 + Chassis + Specular Mask** | 15.36 | 0.7533 | 0.693 | 10.26 | 15.49 | 300,000 | Hard glare threshold under-fits validation views that contain the highlight |
| **SunFaded Active Lighting + Chassis Mask** | **22.71** | **0.7941** | **0.657** | **22.22** | **22.99** | 300,000 | **Optimal Industrial Digital Twin:** Zero chassis floaters, sharp parallel seam lines, authentic de-lit metal reflectance |
| *Reference: Raw Baseline (No PoseOpt, SH=3)* | 16.76 | 0.7410 | 0.692 | 15.65 | 16.50 | 5,228 | LiDAR sparse surfel initialization only |
| *Reference: PoseOpt Continuous $\mathfrak{se}(3)$* | 20.89 | 0.7932 | 0.548 | 19.42 | 20.75 | 5,228 | Metric trajectory refinement with LiDAR standoff prior |
| *Reference: SunFaded (Unmasked Baseline)* | 22.98 | 0.7965 | 0.671 | 22.40 | 22.89 | 300,000 | High PSNR but bakes lower-right robot chassis into camera-path floaters |
| *Reference: MCMC + App32 (Unmasked Baseline)* | 23.50 | 0.8251 | 0.481 | 21.84 | 23.42 | 184,512 | Black-box latent; cannot provide intrinsic de-lit twin |

---

## 4. Visual Comparison Analysis

![Ablation Comparison Grid](ablation_comparison_val0035.png)

![Zoomed Defect Comparison](defect_zoom_comparison.png)

### Key Observations on Validation Frame 35 (Transverse Weld Seam Defect):
1. **Chassis Masking Eliminates Floaters:**
   * In the unmasked baseline, a dark cluster of floating Gaussians formed directly in front of the camera in the bottom-right corner ($x \ge 540, y \ge 380$), dragging along the 7-meter crawling path.
   * With $M_{\text{chassis}}$, this region is completely clean: Gaussians in the lower-right corner are freed to reconstruct only the real underlying steel hull when viewed from adjacent poses.
2. **Why Pure 3DGS Fails (11.64 dB):**
   * As the robot advances, every physical point on the seam transitions from total darkness ($d > 0.5\text{ m}$) to blinding highlight ($d \approx 0.08\text{ m}$) to darkness.
   * Pure 3DGS tries to average this moving hotspot into static spherical harmonics, resulting in a blown-out, over-densified, noisy reconstruction.
3. **Why Retinex 2D Division is Insufficient (15.91 dB):**
   * While 2D Gaussian beam division removes the low-frequency illumination gradient, it treats the image as a flat 2D photograph. It does not account for metric standoff distance $d(\mathbf{r})$ or surface normals $\mathbf{n} \cdot \mathbf{l}$, resulting in unnatural color shifts and a low CC_PSNR of 6.44 dB.
4. **Why SunFaded Active Lighting is the Clear Winner:**
   * SunFaded models the physics of camera-mounted illumination: distance attenuation $(d_0/d)^2$ and an image-space neural tile shader predict the moving flashlight beam and specular highlight.
   * Crucially, the Gaussians themselves store only the **pure de-lit intrinsic albedo**. The blinding central glare is cleanly separated into the specular channel, leaving the transverse weld defect, surface toe angles, and weld ripples clearly visible and glare-free.

---

## 5. Execution Commands to Reproduce

```bash
# 1. Generate Retinex flattened dataset
python3 experiments/20261123_masking_highlight_ablation/generate_retinex_dataset.py

# 2. Train SunFaded + Chassis Mask (Best Physical Model)
CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
python3 experiments/20261123_masking_highlight_ablation/train_ablation.py \
    --sunfaded_opt --mask_chassis --no-mask_specular \
    --data_dir experiments/20261123_masking_highlight_ablation/data_forward \
    --result_dir experiments/20261123_masking_highlight_ablation/results_sunfaded_chassis

# 3. Train Pure 3DGS + Chassis Mask
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
python3 experiments/20261123_masking_highlight_ablation/train_ablation.py \
    --no-sunfaded_opt --no-app_opt --sh_degree 1 --mask_chassis --no-mask_specular \
    --data_dir experiments/20261123_masking_highlight_ablation/data_forward \
    --result_dir experiments/20261123_masking_highlight_ablation/results_mcmc_chassis_pure3dgs

# 4. Generate comparison figures & summary table
python3 experiments/20261123_masking_highlight_ablation/generate_ablation_comparison_figure.py
python3 experiments/20261123_masking_highlight_ablation/evaluate_all.py
```
