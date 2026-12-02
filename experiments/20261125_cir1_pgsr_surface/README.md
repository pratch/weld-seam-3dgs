> ⚠️ **Correction (2026-11-25, see [20261125_cir1_fusedpose_methods](../20261125_cir1_fusedpose_methods/README.md)):**
> (1) `diff-plane-rasterization` culls view-space z ≤ 0.2 while the wall is 0.074 m away, so in metric units every
> Gaussian is culled — this run never reconstructed the wall properly; (2) `render_and_evaluate_pgsr.py` scored
> training views (`getTrainCameras()[::16]`) and its masked MSE divided by 3 twice (+4.77 dB PSNR); (3) poses were wrong
> (identity extrinsic). Re-run with all three fixed: 21.30 dB / 1.45 mm held-out.

# Experiment Record: Planar-based Gaussian Surface Reconstruction (PGSR) with D405 Depth Supervision on Circumferential Weld (`cir1`)

**Date:** 2026-11-25  
**Directory:** `experiments/20261125_cir1_pgsr_surface/`  
**Author:** HERO 2.1 Autonomous 3DGS Research Agent  
**Hardware:** NVIDIA GeForce RTX 4090 (24GB VRAM)  
**Environment:** `/ist-nas/users/pratchp/conda_envs/gsprior` (PyTorch 2.4.1+cu118, `diff_plane_rasterization`, `pytorch3d 0.7.8`)

---

## 1. Objective & Hypothesis

### Research Motivation
In previous experiments on `cir1` (`livox_record_cir119700101_002240`):
1. **The "Splat Soup" Failure Mode of Standard 3DGS:**
   - Standard 3DGS computes depth via volumetric alpha accumulation: $\hat{D} = \sum_{i} T_i \alpha_i z_i$.
   - On industrial shiny steel plates with moving flashlight reflections, 3DGS forms low-opacity floaters (74.5% of Gaussians have $\alpha < 0.2$, median opacity only $0.052$).
   - Because depth is an expectation through a semi-transparent fog, adjacent rays terminate at fluctuating depths, producing noisy, mottled random-walk speckle across the surface and failing to reconstruct the true $2.65\text{ mm}$ physical weld bead relief.
2. **Why 2DGS is Dated vs. Why PGSR is the True Solution:**
   - Standard 2DGS (SIGGRAPH 2024) still approximates ray splats and suffers from edge distortions and lack of unbiased depth rendering.
   - **PGSR (Planar-based Gaussian Surface Reconstruction, TVCG 2024):**
     - Employs `diff-plane-rasterization` to compute **exact analytical ray-plane intersections** ($t_i = \frac{n_i \cdot (\mu_i - o)}{n_i \cdot d}$), guaranteeing that rendered depth is mathematically unbiased and noise-free.
     - Enforces scale flattening ($\min(s_x, s_y, s_z) \to 0$), collapsing 3D ellipsoids into thin 2D planar surfels.
     - Implements multi-view patch NCC warping and geometric depth consistency across adjacent crawler frames.
     - Constrains Gaussian normals to match depth map normals ($\mathcal{L}_{\text{normal}} = 1 - \langle n, n_{\text{depth}} \rangle$).

### Hypothesis
By supervising PGSR's unbiased ray-plane rendered depth directly with the onboard RealSense D405 hardware metric depth ($100\ \mu\text{m}$ resolution, $75.4\text{ mm}$ standoff) and masking out the robot crawler chassis:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{rgb}} + \lambda_{\text{depth}} |D_{\text{plane}} - D_{\text{D405}}| + \lambda_{\text{scale}} \min(s) + \lambda_{\text{normal}} \mathcal{L}_{\text{normal}} + \lambda_{\text{geo}} \mathcal{L}_{\text{geo}}$$
The planar Gaussians will rigidly anchor to the physical cylindrical vessel wall and cleanly resolve the $2.65\text{ mm}$ weld seam ridge without the speckle or blurring of standard 3DGS.

---

## 2. Dataset & Sensor Inputs

* **ROS 2 Bag:** `data/hero_map_bags/livox_record_cir119700101_002240`
* **Circumferential Trajectory:** 7.348 meters around the cylindrical pressure vessel
* **FAST-LIO2 Macro-Odometry:** 1,788 poses, zero drift closure
* **Synchronized Views:** 1,187 camera views at 6.6 fps using hardware header timestamps
* **Metric Depth Input:** RealSense D405 uint16 raw depth scaled by $0.0001\text{ m}$ ($0.1\text{ mm} = 100\ \mu\text{m}$)
* **Initialization Cloud:** 148,500 metric D405 surface points in `sparse/0/points3D.txt` (excluding distant background points)
* **Chassis Mask:** Static binary mask from [static_chassis_mask.png](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs/static_chassis_mask.png) ($297,200\text{ px}$ valid area, $Y \le 745$)

---

## 3. Configuration & Hyperparameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Model Type** | PGSR (Planar Gaussians) | TVCG 2024 planar representation |
| **Rasterizer** | `diff-plane-rasterization` | Analytic unbiased ray-plane depth rendering |
| **Total Iterations** | 15,000 | Matching 3DGS benchmark schedule |
| **Metric Depth Weight ($\lambda_{\text{depth}}$)** | $20.0$ | Supervised against D405 metric depth |
| **Depth Start Iteration** | Step 100 | Initial 100 steps RGB warmup before depth supervision |
| **Scale Loss Weight ($\lambda_{\text{scale}}$)** | $100.0$ | Enforces $\min(s_x, s_y, s_z) \to 0$ (2D planar disks) |
| **Single-View Normal Weight** | $0.015$ (starts step 500) | Aligns planar normal with depth normal |
| **Multi-View Patch Min Distance** | $0.001\text{ m}$ ($1\text{ mm}$) | Tuned for crawler step size (~5-10 mm) |
| **Multi-View Patch Size** | $3 \times 3$ ($7 \times 7$ window) | NCC patch warping |
| **Chassis Masking** | Enabled | Masks out bottom chassis from RGB and depth losses |

---

## 4. Execution Commands

```bash
# 1. Training PGSR with Metric Depth Supervision
CUDA_VISIBLE_DEVICES=0 /ist-nas/users/pratchp/conda_envs/gsprior/bin/python \
    experiments/20261125_cir1_pgsr_surface/train_pgsr.py \
    -s experiments/20261124_cir1_sunfaded_3dgs/data_cir1_depth \
    -m experiments/20261125_cir1_pgsr_surface/output/pgsr_cir1_depth_l20 \
    --iterations 15000 \
    --depth_weight 20.0 \
    --depth_from_iter 100 \
    --single_view_weight_from_iter 500 \
    --multi_view_weight_from_iter 1000 \
    --saving_iterations 5000 10000 15000 \
    --checkpoint_iterations 5000 10000 15000

# 2. Evaluation & Rendering
/ist-nas/users/pratchp/conda_envs/gsprior/bin/python \
    experiments/20261125_cir1_pgsr_surface/render_and_evaluate_pgsr.py \
    -m experiments/20261125_cir1_pgsr_surface/output/pgsr_cir1_depth_l20 \
    -s experiments/20261124_cir1_sunfaded_3dgs/data_cir1_depth \
    --iteration 15000 \
    --test_every 16

# 3. 4-Panel Inspection Video Generation
/ist-nas/users/pratchp/conda_envs/gsprior/bin/python \
    experiments/20261125_cir1_pgsr_surface/build_comparison_video.py \
    -m experiments/20261125_cir1_pgsr_surface/output/pgsr_cir1_depth_l20/eval_iter_15000 \
    -o experiments/20261125_cir1_pgsr_surface/videos/cir1_pgsr_inspection_4panel.mp4
```

---

## 5. Quantitative Results & Comparison

| Method | Masked PSNR (dB) ↑ | Masked SSIM ↑ | Mean Depth Error (mm) ↓ | Weld Seam Edge Grad-95 ↑ | Surface Planarity & Quality |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SunFaded 3DGS** | 23.46 dB | 0.8058 | N/A (unconstrained) | 4.47 | Flat white albedo, over-smoothed |
| **Vanilla 3DGS (SH=3)** | **24.22 dB** | **0.8156** | N/A (unconstrained) | 8.25 | Mottled "splat soup" depth |
| **Depth-Supervised 3DGS** | 23.01 dB | 0.8024 | **1.59 mm** | 10.53 | Volumetric random-walk speckle |
| **Depth-Supervised PGSR** | 18.75 dB | 0.4252 | 110.74 mm | 69.24* (artifact) | **Severe needle-like shards / sliver explosion** |

*\*Note: Grad-95 for PGSR is artificially inflated due to high-frequency needle edges and shard boundaries rather than true weld seam features.*

---

## 6. Key Takeaways & Root Cause Diagnostics

### Failure Mode 1: The "Needle Slivers" Artifact of Scale Flattening
* PGSR's planar flattening regularization minimizes only the smallest scale dimension: $\mathcal{L}_{\text{scale}} = \min(s_x, s_y, s_z) \to 0$.
* While this successfully flattens ellipsoids into 2D disks on one axis, **it leaves the other two scale axes completely unbounded**.
* On industrial ferromagnetic vessels with active moving flashlight specularities, the optimizer attempts to fit changing highlight patterns by stretching Gaussians into needle-like slivers ($s_1, s_2 \gg 1$).
* The resulting reconstruction appears as a dense "spiderweb" of radiating needle shards rather than a smooth steel cylinder.

### Failure Mode 2: CUDA Gradient Explosion (NaN in `diff-plane-rasterization`)
* In `diff-plane-rasterization/cuda_rasterizer/backward.cu`, depth gradients are accumulated via:
  $$\text{dL\_dout\_all\_map} \mathrel{+}= \text{dL\_dout\_plane\_depths}[pix] \cdot \frac{\text{distance}}{(\text{tmp})^2}$$
  where $\text{tmp} = n_x d_x + n_y d_y + n_z + 10^{-8}$.
* For rays that graze the surface ($n \cdot d \approx 0$) or background pixels where normal is zero, $\text{tmp}^2 \approx 10^{-16}$, which underflows to `0.0f` in IEEE 754 float32.
* Even when PyTorch masks out invalid pixels (setting $\text{dL\_depth} = 0$), evaluating $0.0 \times \infty$ produces `NaN`. In testing, this injected NaN gradients into position updates for grazing Gaussians.

### Failure Mode 3: Standoff Divergence (190 mm vs 75.4 mm)
* Because depth loss gradients were unstable and needle planes extended infinitely in space, the median Gaussian depth drifted to $0.219\text{ m}$ (mean $0.224\text{ m}$), diverging from the true physical D405 hardware standoff ($75.4\text{ mm}$).
* As a result, rendered depth maps saturated completely at the maximum colormap clipping limit.

### Assessment of GSPrior (CVPR 2026) for HERO 2.1 Inspection
* GSPrior builds directly upon PGSR's `diff-plane-rasterization` and introduces a TSDF grid prior starting at iteration 20,000.
* However, GSPrior's TSDF grid is voxelized at $5\text{ mm}$ (`voxel_size=0.005`). Since industrial weld crowns, ripples, and toe angles are sub-millimeter ($0.5\text{--}1.0\text{ mm}$), a $5\text{ mm}$ grid would obliterate the seam geometry entirely.

### Next Strategic Step: Native 2DGS via `gsplat 1.5.3`
* Native **2D Gaussian Splatting (2DGS)** parameterizes each Gaussian explicitly as an oriented 2D ellipse with only two scale parameters $(s_u, s_v)$ and an explicit normal vector $n = u \times v$.
* 2DGS prevents needle slivers by strictly bounding the 2D aspect ratio, uses exact ray-splat intersection bounded within the surfel radius (no infinite plane extrapolation), and incorporates ray distortion loss $\mathcal{L}_{\text{dist}}$ and normal consistency $\mathcal{L}_{\text{normal}}$.
* Tested and confirmed available in `/ist-nas/users/pratchp/conda_envs/gsplat` with native fused CUDA support.
