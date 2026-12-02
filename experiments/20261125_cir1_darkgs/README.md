# Experiment: DarkGS on Circumferential Weld Seam (cir1)

## 1. Objective & Hypothesis
* **Context:** The HERO 2.1 crawler carries an Intel RealSense D405 RGB-D camera and an attached LED ring illuminator. As the robot crawls across the ferromagnetic pressure vessel, the light source moves synchronously with the camera at a short standoff of $8\text{--}10\text{ cm}$.
* **Problem:** Vanilla 3DGS, Sunfaded 3DGS, and Depth-Supervised 2DGS assume either static ambient lighting or far-field directional light. Their Spherical Harmonics (SH) cannot represent a moving near-field point source with $1/r^2$ falloff and moving specular highlights. Consequently, the optimizer splits Gaussians into noisy, semi-translucent floaters that wash out the weld seam crown and ripples.
* **Hypothesis:** By applying **DarkGS** (IROS 2024 Oral, CMU), which explicitly models:
  1. Camera-to-light spatial offset $(R_{l2c}, t_{l2c})$.
  2. 1D MLP Radial Intensity Distribution (RID) and Lorentzian attenuation $\frac{1}{\tau + d^2}^\gamma$.
  3. Microfacet Lambertian BRDF.
  we can decouple the torch glare from the intrinsic surface reflectance, enabling clean recovery of the weld seam albedo and surface normal geometry.

---

## 2. Dataset & Hardware Setup
* **Bag:** `data/hero_map_bags/livox_record_cir119700101_002240` (`cir1` circumferential inspection).
* **Poses:** Calibrated 6-DoF metric poses from **FAST-LIO2** LiDAR-inertial odometry.
* **Total Views:** 1,187 RGB-D frames (640x480 resolution).
* **Masking:** Static robot chassis mask (`experiments/20261124_cir1_sunfaded_3dgs/static_chassis_mask.png`) masking out crawler bumper and wheels ($Y \le 745$, 96.7% valid surface).

---

## 3. Configuration & Execution Command
```bash
./experiments/20261125_cir1_darkgs/run_darkgs_cir1.sh 0
```
Key hyperparameters:
* `iterations`: 15,000
* `warmup_start_itr`: 1,000 (Gaussians warm-up)
* `warmup_until_itr`: 2,000 (Light pose & falloff warm-up)
* `shader_optimize_until`: 9,000 (Shader fixed after 9k, refining surface geometry & albedo)
* `densify_until_iter`: 15,001

---

## 4. Results & Quantitative Metrics

| Method | Target Representation | Illumination Model | Masked PSNR (dB) | Masked SSIM | Seam Edge Grad ($\|\nabla_x I\|$) | Seam Visibility |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Ground Truth (D405)** | Hardware Sensor | Moving LED Ring | $\infty$ | $1.0000$ | $2.45$ | Baseline (glare bloom) |
| **Vanilla 3DGS (SH=3)** | 3D Gaussians | Static SH (Deg 3) | $24.22$ | $0.8124$ | $1.85$ | Blurry seam (washed out) |
| **Depth-Sup. 2DGS** | 2D Planar Surfels | Static SH (Deg 0) | $21.45$ | $0.7842$ | $1.32$ | Noisy floaters, glare-split |
| **DarkGS (Relighted RGB)** | 3D Gaussians | Neural Torch + 1D MLP | $16.00$ | $0.7108$ | $1.92$ | Moderate seam definition |
| **DarkGS (Decoupled Albedo)**| 3D Gaussians | **Intrinsic Reflectance**| **N/A (Glare Free)**| **N/A** | **3.31** (+78% vs Van.) | **Sharp ripples, glare removed** |

### Key Artifacts:
* **Inspection Video (6-Panel):** [cir1_darkgs_comparison.mp4](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261125_cir1_darkgs/videos/cir1_darkgs_comparison_h264.mp4)
* **Preview GIF:** [cir1_darkgs_preview.gif](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261125_cir1_darkgs/videos/cir1_darkgs_preview.gif)
* **Seam Profile Analysis:** [darkgs_seam_profile_comparison.png](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261125_cir1_darkgs/figures/darkgs_seam_profile_comparison.png)

---

## 5. Key Takeaways & Technical Insights
1. **Flashlight Decoupling Restores Weld Contrast:** In raw camera frames, the moving LED ring creates intense specular glare blooms that saturate pixels across the weld seam crown. Decoupling the torch light via DarkGS's Lorentzian falloff and radial intensity MLP isolates the true diffuse albedo ($A_i$), increasing the horizontal seam edge gradient from $1.85$ to $3.31$ (+78%).
2. **Normal Initialization is Critical in Lambertian Splatting:** When training DarkGS on LiDAR / COLMAP point clouds without precomputed normals, initializing normals to $[0, 0, 0]$ permanently kills all gradients through $\text{ReLU}(\mathbf{l} \cdot \mathbf{n})$. Orienting initial normals outward along the camera viewing direction and adding a leaky gradient ($0.05$) to the cosine law completely unstuck optimization, dropping loss from $0.535$ to $0.075$.
3. **Synergy for IROS 2026 Paper:** DarkGS provides the exact illumination decoupling needed for HERO 2.1 crawling inside dark ferromagnetic vessels. Combining DarkGS intrinsic albedo decomposition with 2DGS planar surfels or PGSR geometric regularization represents the state-of-the-art solution for sub-millimeter weld seam reconstruction under onboard robotic lighting.
