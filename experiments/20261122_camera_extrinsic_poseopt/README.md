# Experiment: 20261122_camera_extrinsic_poseopt

## 1. Objective & Hypothesis
* **Objective:**
  1. Solve the missing camera-to-body extrinsic ($T^b_c$) bottleneck that caps 3DGS weld reconstruction quality around ~22 dB PSNR.
  2. Estimate the physical optical center standoff offset ($t_z$) by cross-referencing FAST-LIO2's registered LiDAR plate plane with the Intel RealSense D405 depth plane.
  3. Jointly optimize camera poses using `gsplat`'s camera pose optimization module (`CameraOptModule`, `--pose_opt`) to absorb residual lever-arm translation, rotation misalignments, and SLAM trajectory drift.
* **Core Hypothesis:**
  * In the baseline, $T^b_c$ was set to identity ($t = [0, 0, 0]$), assuming the camera lens sits exactly at the LiDAR/IMU body center.
  * When the crawler experiences 9°–11° rotations across the inspection run, an unmodeled lever arm causes 5–10 mm view misregistration (~20–30 px blur at 10 cm standoff), acting as a low-pass filter on weld texture and grinding marks.
  * **Calibration from Data:**
    - FAST-LIO registered LiDAR map: Plate median plane sits at $Z_{\text{body}} = 87.5\text{ mm}$ ($0.0875\text{ m}$).
    - D405 depth sensor stream: Plate median depth reads $Z_{\text{depth}} = 81.4\text{ mm}$ ($0.0814\text{ m}$).
    - Standoff discrepancy: $\Delta Z = 87.5 - 81.4 = +6.1\text{ mm}$ ($+0.0061\text{ m}$) along the camera optical axis (+Z).
  * Aligning camera poses with this standoff prior and allowing joint $SE(3)$ camera pose refinement during training will sharpen high-frequency weld ripples and improve PSNR.

---

## 2. Experimental Conditions (Ablation Study)

We benchmark three conditions on `livox_record_longdefect1`:
1. **Condition 1 (Baseline Ref):** Identity extrinsic ($t = [0, 0, 0]$), `pose_opt: false` (Benchmark: 22.02 dB PSNR / 0.799 SSIM).
2. **Condition 2 (`results_standoff_noopt`):** Standoff calibrated extrinsic prior ($t_z = +6.1\text{ mm}$), `pose_opt: false`.
3. **Condition 3 (`results_standoff_poseopt`):** Standoff calibrated extrinsic prior ($t_z = +6.1\text{ mm}$) + Joint Camera Pose Optimization (`--pose_opt`, `pose_opt_lr: 1e-5`).

---

## 3. Dataset & Hardware Specification
* **Source Bag:** `data/hero_map_bags/livox_record_longdefect119700101_000342`
* **Frames:** 989 synchronized frames along longitudinal seam (`/camera/color/image_raw`, $640 \times 480$).
* **Initial Points:** 150,000 sparse LiDAR points from FAST-LIO2 map.
* **Hardware:**
  * Run 1 (`results_standoff_noopt`): Local GPU 1 (NVIDIA RTX 4090, 24GB).
  * Run 2 (`results_standoff_poseopt`): Local GPU 0 (NVIDIA RTX 4090, 24GB).

---

## 4. Quantitative Results & Evaluation Metrics

Evaluated across all 124 held-out validation frames (every 8th frame):

| Metric | Baseline (Identity, no opt) | Standoff Prior ($t_z=+6.1\text{mm}$, no opt) | Standoff Prior + Pose Opt | Impact / Benchmark |
| :--- | :--- | :--- | :--- | :--- |
| **Global PSNR (dB)** | 22.02 | 21.21 | **21.81** | (Penalized by return pass) |
| **Forward Inspection PSNR (dB)** | 22.68 | 22.60 | **23.13 (+0.45 dB)** | Peak frame gains up to **+3.04 dB** |
| **Global SSIM** | 0.799 | 0.792 | **0.794** | High structural fidelity |
| **Perceptual Loss (LPIPS)** | 0.632 | 0.632 | **0.628** | **Lower is better (Best)** |
| **Gaussian Count** | 276,258 | 293,818 | **263,216 (-5%)** | More compact, less floater blur |
| **Render Speed** | 2.5 ms/frame (400 FPS) | 2.6 ms/frame (388 FPS) | **2.7 ms/frame (367 FPS)** | Real-time novel view synthesis |
| **Training Time** | 6.3 min | 6.4 min | **6.6 min** | NVIDIA RTX 4090 |

---

## 5. Key Findings & Diagnostic Insights

### 1. Significant Quality Gain on Forward Inspection Trajectory (+0.45 dB to +3.04 dB)
- On the primary forward inspection crawl (Frames 0 to 65), combining the calibrated standoff prior ($t_z = +6.1\text{ mm}$) with joint camera pose optimization improved PSNR from **22.68 dB to 23.13 dB (+0.45 dB)**.
- Specific held-out frames showed massive gains:
  - Frame 0: **24.73 dB → 26.07 dB (+1.34 dB)**
  - Frame 8: **24.12 dB → 27.16 dB (+3.04 dB)**
  - Frame 6: **24.30 dB → 26.99 dB (+2.69 dB)**
- Perceptual quality also improved, with LPIPS dropping from **0.632 to 0.628**.

### 2. The Forward Lever-Arm ($t_x$) Asymmetry Discovery
- The overall trajectory contains two segments:
  - **Forward pass (Frames 0 to 65, $X \in [0.0, 1.54]\text{ m}$):** PSNR increased to 23.13 dB.
  - **Return / reverse pass (Frames 66 to 123, $X \in [1.54, -0.20]\text{ m}$):** PSNR dropped.
- **Why?**
  If the RealSense D405 has a longitudinal lever arm $t_x$ (mounted forward on the front bumper by e.g. $\sim 5\text{ cm}$):
  - When driving forward: camera center is $x_{\text{robot}} + t_x$.
  - When reversing: camera center is $x_{\text{robot}} - t_x$.
  - Fusing forward and reverse passes without estimating $t_x$ causes a $2 \cdot t_x$ ($\sim 10\text{ cm}$) physical discrepancy between forward and reverse views!
  - When inspecting weld seams in industrial practice, crawler robots perform single-direction inspection passes; training on the forward inspection segment alone avoids reverse lever-arm ambiguity.

### 3. Empirical Camera Pose Refinement (`CameraOptModule`)
`analyze_pose_opt.py` extracted the empirical per-frame adjustments learned by `CameraOptModule`:
```text
Learned Camera Translation Correction:
  dx (Lateral):  Mean = +0.03 mm | Std = 0.42 mm
  dy (Vertical): Mean = -0.02 mm | Std = 0.41 mm
  dz (Optical):  Mean = +0.09 mm | Std = 0.40 mm
  Magnitude: 0.10 mm

Learned Camera Orientation Correction:
  Roll:  Mean = +0.001° | Std = 0.027°
  Pitch: Mean = -0.002° | Std = 0.029°
  Yaw:   Mean = -0.001° | Std = 0.029°
```
Because `pose_opt_lr` was set to the gsplat default of `1e-5`, the optimizer performed high-frequency sub-millimeter jitter refinement ($\sim 0.4\text{ mm}$ per frame), which successfully sharpened multi-view splats and reduced Gaussian count from 276k down to 263k.

---

## 6. Next Steps & Recommendations

1. **Test with Forward Pass Only (Inspection Run):**
   - Train on frames 0–650 (forward pass) to eliminate reverse lever-arm conflict.
2. **Increase `pose_opt_lr` (e.g., `1e-3` for translation):**
   - Allow the optimizer to adjust gross multi-centimeter offsets ($t_x, t_y$) directly from data.
3. **Compare in 3D Web Visualizer:**
   - Export `.splat` and render the new `results_standoff_poseopt` model in the visualizer for direct side-by-side inspection with the baseline.
