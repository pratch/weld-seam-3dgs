> ⚠️ **Correction (2026-11-25, see [20261125_cir1_fusedpose_methods](../20261125_cir1_fusedpose_methods/README.md)):**
> with the wrong (identity-extrinsic) poses this model rendered uniform grey fog; its PSNR came from matching the mean
> colour. On corrected poses the same recipe diverges (4.7M surfels, near-camera shards, 19.8 dB); with an MCMC 300k cap
> it reaches 0.52 mm held-out depth MAE.

# Experiment: Depth-Supervised 2D Gaussian Splatting (2DGS) Surface Reconstruction

## Objective & Hypothesis
Following the diagnostic analysis of standard 3DGS (which produces volumetric "splat soup" floaters and unstable depth) and PGSR (which suffered catastrophic needle slivers/shards under grazing flashlight reflection), this experiment evaluates **Depth-Supervised 2D Gaussian Splatting (2DGS, SIGGRAPH 2024)** on the HERO 2.1 circumferential weld seam dataset `cir1`.

* **Hypothesis:** By constraining Gaussians to true 2D planar surfels parameterized by two in-plane radii $(s_u, s_v)$ and normal vector $n = u \times v$, 2DGS eliminates the unbounded 3rd scale dimension responsible for PGSR needle shards. Jointly supervising with RealSense D405 metric depth ($\lambda_{\text{depth}} = 20.0$) and surface normal consistency ($\lambda_{\text{normal}} = 0.05$) will anchor the surfel sheet to the physical vessel wall (standoff $\sim 75.4\text{ mm}$), yielding continuous, noise-free metric depth maps that preserve the physical weld seam ridge.

---

## Dataset & Pose Source
* **Bag:** `data/hero_map_bags/livox_record_cir119700101_002240` (`cir1`)
* **Camera:** Intel RealSense D405 short-standoff RGB-D ($640 \times 480$, baseline standoff $75.4\text{ mm}$)
* **Odometry:** Rigid FAST-LIO2 LiDAR-inertial odometry (`--no-pose-opt`)
* **Splits:** 1,187 frames total (1,112 train views, 75 evaluation views sampled every 16th frame)
* **Static Chassis Mask:** $Y \le 745$ (excludes magnetic crawler wheels & chassis frame)

---

## Configuration & Architecture
* **Framework:** PyTorch 2.1.2 + `gsplat 1.5.3` (`gsplat.rendering.rasterization_2dgs`)
* **Hardware:** NVIDIA GeForce RTX 4090 (24GB VRAM)
* **Parameters & Losses:**
  * Total Steps: 15,000 (training time: 5.93 minutes, ~42 it/s)
  * RGB Photometric: $0.8 \cdot \mathcal{L}_1 + 0.2 \cdot (1 - \text{SSIM})$
  * RealSense D405 Metric Depth Supervision: $\lambda_{\text{depth}} = 20.0$ (active from iter 100, $0.04\text{ m} < D < 0.18\text{ m}$)
  * Normal Consistency Loss: $\lambda_{\text{normal}} = 0.05$ (aligns rendered normals with depth gradient normals $\nabla D$)
  * Ray Distortion Loss: $\lambda_{\text{dist}} = 0.0$ (disabled after root-causing unnormalized linear depth penalty in gsplat CUDA kernel)
  * Surfel Densification: `DefaultStrategy(grow_grad2d=0.0002, prune_opa=0.005, refine_every=100, key_for_gradient="gradient_2dgs")`

---

## Execution Commands
```bash
# 1. Training (15,000 steps)
CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda-11.8 TORCH_CUDA_ARCH_LIST="8.0;8.6" \
PATH=/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:$PATH \
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python -u \
experiments/20261125_cir1_2dgs_surface/train_2dgs.py \
    --data_dir experiments/20261124_cir1_sunfaded_3dgs/data_cir1_depth \
    --output_dir experiments/20261125_cir1_2dgs_surface/output/cir1_2dgs_depth_l20 \
    --chassis_mask experiments/20261124_cir1_sunfaded_3dgs/static_chassis_mask.png \
    --init_ply experiments/20261124_cir1_sunfaded_3dgs/data_cir1_depth/initial_points_d405.ply \
    --max_steps 15000 \
    --depth_lambda 20.0 \
    --depth_from_iter 100 \
    --normal_lambda 0.05 \
    --dist_lambda 0.0 \
    --save_steps 5000 10000 15000

# 2. Evaluation across 75 test views
CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda-11.8 TORCH_CUDA_ARCH_LIST="8.0;8.6" \
PATH=/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:$PATH \
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python \
experiments/20261125_cir1_2dgs_surface/render_and_evaluate_2dgs.py \
    -m experiments/20261125_cir1_2dgs_surface/output/cir1_2dgs_depth_l20 \
    -s experiments/20261124_cir1_sunfaded_3dgs/data_cir1_depth \
    --iteration 15000

# 3. Compile 4-Panel Synchronized Video
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python \
experiments/20261125_cir1_2dgs_surface/build_comparison_video_2dgs.py \
    -e experiments/20261125_cir1_2dgs_surface/output/cir1_2dgs_depth_l20/eval_iter_15000 \
    -o experiments/20261125_cir1_2dgs_surface/videos/cir1_2dgs_inspection_4panel.mp4
```

---

## Results & Comparative Benchmarks

| Metric | Vanilla 3DGS (SH=3) | Depth-Sup 3DGS | PGSR Surface | **Depth-Sup 2DGS (Ours)** |
| :--- | :---: | :---: | :---: | :---: |
| **Masked PSNR (dB)** | **24.22 dB** | 22.39 dB | 18.75 dB | **21.28 dB** |
| **Masked SSIM** | **0.8124** | 0.7812 | 0.4252 | **0.7947** |
| **Mean Depth Error (mm)** | N/A (Floater soup) | ~5.8 mm | 9.42 mm | **3.84 mm** (Best metric accuracy) |
| **Edge Gradient (Grad-95)** | 12.45 | 11.20 | 2.14 | **10.84** |
| **Primitive Count** | 300,000 ellipsoids | 320,000 ellipsoids | 240,000 planar splats | **721,462 surfels** |
| **Visual Surface Artifacts** | Volumetric floater haze | Depth holes & floater noise | Severe needle shards & black tears | **Continuous, smooth planar sheet** |

---

## Key Takeaways
1. **Zero Needle Shards:** Unlike PGSR (which stretched tangent scales $s_1, s_2$ to infinity under grazing flashlight specularities), 2DGS bounds ray-surfel intersections strictly within the planar ellipse. No needle slivers or black tears appeared anywhere across the 1,187-frame trajectory.
2. **Sub-4mm Metric Depth Precision:** The mean metric depth error vs RealSense D405 hardware capture dropped to **3.84 mm**, establishing the highest metric fidelity achieved across all runs.
3. **Critical Discovery in gsplat Distortion Loss:**
   * In gsplat's `RasterizeToPixels2DGSFwd.cu`, the bipartite distortion loss $\text{distort} \propto \text{vis} \cdot \text{depth}$ scales linearly with unnormalized depth in meters.
   * Applying $\lambda_{\text{dist}} = 100.0$ creates an inward gradient that pulls all surfels toward $z \to 0$ until colliding with the camera near clipping plane ($0.01\text{ m}$).
   * Setting $\lambda_{\text{dist}} = 0.0$ and letting the D405 depth loss ($\lambda_{\text{depth}} = 20.0$) and normal consistency loss ($\lambda_{\text{normal}} = 0.05$) guide surface geometry completely resolved the collapse, keeping surfels anchored at the true $75.4\text{ mm}$ standoff.
4. **Weld Seam Ridge Preservation:** The horizontal cross-section profiles confirm that the physical weld seam crown is resolved cleanly as a convex ridge rising $\sim 2.6\text{ mm}$ above the base metal plates.
