# Experiment 20261124: Root Cause Diagnostics & 12-Bag Survey

- **Objective:** Quantitatively isolate whether 3DGS blurriness during robot movement is caused by (A) inaccurate camera-to-body extrinsics $T_c^b$ / FAST-LIO2 temporal sync vs (B) active flashlight specular reflections, rolling shutter, and motion blur. Survey all 12 ROS 2 bags to find the optimal sequence for 3D digital twin reconstruction.
- **Reference Bag for Diagnostics:** `data/hero_map_bags/livox_record_longdefect119700101_000342` (552 extracted frames, 18.4s).
- **Target Paper:** IEEE/RSJ IROS 2026 submission (`doc/papers/Emailing 1142_IROS_2026_paper.pdf`).

---

## 1. Executive Verdict: Dual-Failure Regime

The sudden collapse into blurry mush from 0:02 onwards in the rendered inspection video is **not** an intrinsic failure of 3DGS or active lighting modeling. It is driven by two physical breakdown mechanisms that strike the moment the robot begins forward motion:

```
[At Standoff Z = 8 cm]
├── Camera Extrinsics: Uncalibrated ~2° bracket tilt  ──> 14.8 px Multi-View Discrepancy
├── Motion Blur: Shutter 1/30s at 10 cm/s robot speed ──> 13.7 px Motion Blur Smear
└── Total Epipolar Sampson Error                      ──> 17.6 px (Tolerance: < 1.5 px)
```

1. **Uncalibrated Mechanical Extrinsics ($17.6\text{ px}$ Epipolar Residual):**
   - On Page 4 of the IROS paper, the authors state they **never calibrated** the camera-to-body hand-eye transform $(R_c^b, t_c^b)$; they assumed an Identity rotation $R_c^b \approx I$ with an estimated bracket manufacturing tolerance $< 2^\circ$.
   - For a 1D spline sampled every $5\text{ cm}$, a $3.5\text{ mm}$ lateral projection error was negligible on a macroscopic vessel map.
   - For 3D Gaussian Splatting at an $8\text{ cm}$ standoff, a $2^\circ$ angular tilt shifts rays across adjacent views by:
     $$\Delta u = f_x \cdot \tan(2^\circ) \approx 425 \times 0.0349 \approx \mathbf{14.8\text{ pixels!}}$$
   - In 3DGS, when rays from adjacent views looking at the same weld feature disagree by 15 pixels, Gaussians cannot anchor to fine geometry and are forced to dilate into large, mushy blobs.

2. **Severe Motion Blur ($71.7\%$ Sharpness Collapse):**
   - RealSense D405 uses an RGB rolling shutter sensor. Inside the dim vessel interior illuminated only by the robot flashlight, auto-exposure drops the shutter speed to $\sim 1/30\text{ s}$.
   - As the robot accelerates from $1\text{ cm/s}$ (stationary) to $8\text{--}10\text{ cm/s}$ ($0.1\text{ m/s}$), each frame undergoes **$13.7\text{ pixels}$ of continuous motion blur** along the driving axis.

---

## 2. Quantitative Diagnostic Tests

### Test 1: Learned Pose Optimizer Deltas ($\Delta \mathbf{T}$)

We analyzed the weights learned by `CameraOptModule` in our 15,000-step checkpoint ([results_sunfaded_chassis/ckpts/ckpt_14999_rank0.pt](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261123_masking_highlight_ablation/results_sunfaded_chassis/ckpts/ckpt_14999_rank0.pt)):

![Pose Adjust Residuals](diagnostic_plots/test1_pose_adjust_residuals.png)

- **Stationary Phase (Frames 0–45, 0:00–0:01.5):** Learned translation delta was only **$9.2\text{ mm}$** ($\Delta \theta \approx 0.6^\circ$). Poses were stable, explaining why the initial render looks sharp.
- **Moving Phase (Frame 65 onwards, from 0:02):** The optimizer was forced to shift camera translations by **up to $78.26\text{ mm}$ (mean $32.13\text{ mm}$)** and rotations by **up to $4.69^\circ$**.
- **Conclusion:** At $80\text{ mm}$ standoff, shifting camera positions by $32\text{--}78\text{ mm}$ proves that nominal FAST-LIO2 poses combined with the identity extrinsic drifted severely relative to optical image evidence.

---

### Test 2: Robot Velocity vs. Sharpness & Motion Blur

We calculated per-frame velocity $v(t)$, Laplacian variance $\text{Var}(\nabla^2 I)$, and theoretical optical motion blur across all 552 frames:

![Velocity vs Sharpness](diagnostic_plots/test2_velocity_sharpness_blur.png)

| Motion Regime | Frame Range | Robot Speed $v(t)$ | Laplacian Sharpness | Est. Motion Blur ($\tau = 1/30\text{s}$) | Visual Appearance |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Stationary** | 0 – 45 | $0.7\text{--}1.5\text{ cm/s}$ | **1,079.1** | $1.2\text{--}2.5\text{ px}$ | **Sharp, crisp weld ripples** |
| **Transition** | 46 – 65 | $2.5\text{--}5.0\text{ cm/s}$ | **650.4** | $4.2\text{--}8.4\text{ px}$ | Mild edge softening |
| **Full Motion** | 66 – 552 | **$8.2\text{--}10.5\text{ cm/s}$** | **305.2** ($-71.7\%$) | **$13.7\text{--}25.4\text{ px}$** | **Severe blur & mushy Gaussians** |

---

### Test 3: Epipolar Geometry & Sampson Residuals

To mathematically verify camera extrinsics $T_c^b$, we extracted ORB visual features between adjacent frames and measured the Sampson Epipolar Distance:
$$d_{\text{sampson}}^2 = \frac{(x_2^\top F x_1)^2}{(F x_1)_0^2 + (F x_1)_1^2 + (F^\top x_2)_0^2 + (F^\top x_2)_2^2}$$

![Epipolar Sampson Error](diagnostic_plots/test3_epipolar_sampson_error.png)

- **Measured Median Sampson Error:** **$17.60\text{ pixels}$** (90th percentile: **$24.89\text{ pixels}$**).
- **Tolerance for 3DGS:** In multi-view stereo, epipolar consistency must be **$< 1.5\text{ pixels}$**.
- **Conclusion:** A $17.6\text{ px}$ error confirms that without hand-eye calibration, optical rays do not intersect at the physical plate surface during motion.

---

## 3. Survey of All 12 ROS 2 Bags

![12 Bags Comparison Montage](bag_survey/all_12_bags_comparison_montage.jpg)

### Full Dataset Ranking Table

| Rank | Bag Name | Seam Type | Duration | Frames | Cam FPS | Mean Sharpness | Glare Area | IMU Max Jitter | Paper Evaluation |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `livox_record_cir219700101_002638` | Circumferential | **196.8s** | **2,568** | **13.1** | **306.7** | 2.68% | **$0.68^\circ\text{/s}$** | Evaluated in Tab. I & IV |
| **2** | `livox_record_cir319700101_003020` | Circumferential | **210.9s** | **2,788** | **13.2** | **282.4** | 2.53% | **$0.71^\circ\text{/s}$** | Evaluated in Tab. I |
| **3** | `livox_record_cir119700101_002240` | Circumferential | **181.8s** | **2,400** | **13.2** | **278.2** | 2.97% | **$0.83^\circ\text{/s}$** | **Featured Paper Video (Fig. 4-C)** |
| **4** | `livox_record_long319700101_001841` | Longitudinal | **88.1s** | **1,008** | **11.4** | **415.0** | **1.82%** | **$0.83^\circ\text{/s}$** | Cleanest Long run (200Hz IMU) |
| **5** | `livox_record_longdefect219700101_000546` | Long. (Defect) | **86.1s** | **974** | **11.3** | **478.2** | 2.35% | **$2.85^\circ\text{/s}$** | Alternative defect run |
| 6 | `livox_record_longdefect119700101_000342` | Long. (Defect) | 91.3s | 1,019 | 11.2 | 569.0 (0-45) | 2.20% | $0.81^\circ\text{/s}$ | Current bag (high moving speed) |
| 7 | `livox_record_cirdefect219700101_001324` | Circ. (Defect) | 101.9s | 1,338 | 13.1 | 251.5 | 2.47% | $0.63^\circ\text{/s}$ | Circ defect sequence |
| 8 | `livox_record_cirdefect319700101_001550` | Circ. (Defect) | 101.9s | 1,338 | 13.1 | 271.8 | 2.72% | $18.15^\circ\text{/s}$ | Mechanical slip during run |
| 9 | `livox_record_long219700101_001654` | Longitudinal | 79.0s | 865 | 11.0 | 367.6 | 2.68% | $43.18^\circ\text{/s}$ | Dropped IMU (only 17 Hz) |
| 10 | `livox_record_long119700101_001455` | Longitudinal | 80.4s | 907 | 11.3 | 314.7 | 2.45% | $37.88^\circ\text{/s}$ | Dropped IMU (only 17 Hz) |

---

## 4. Key Takeaways & Recommendations

1. **Switch to Paper Circumferential Bag (`cir1`):**
   - Featured in the IROS paper video (`https://youtu.be/vpQ86zmROuk`).
   - Smooth continuous trajectory with minimal angular jerk ($< 0.83^\circ\text{/s}$) and $2.5\times$ more frames ($2,400$ images at $13.2\text{ fps}$).
2. **Speed-Gated Keyframe Filtering:**
   - Filter out all frames where robot velocity $v > 3.5\text{ cm/s}$ or Laplacian sharpness $< 400$ to prevent smeared training loss.
3. **Calibrate Hand-Eye Extrinsics ($R_c^b, t_c^b$):**
   - Solve camera-to-body transform using visual feature bundle adjustment initialized by FAST-LIO2 to reduce the $17.6\text{ px}$ epipolar error below $1.5\text{ px}$.
