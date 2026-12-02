# Gaussian Surface Reconstruction (3DGS, 2DGS & PGSR)

This document covers **Stages 3–4** of the pipeline: training metric Gaussian surface models on the fixed fused poses, comparing RGB-only / RGB-D-free (LiDAR + Normal Prior) / RGB-D supervision regimes, and rendering depth maps and TSDF meshes for downstream weld-seam extraction.

---

## 1. Shared Training Setup & Loss

All models share the same **1,016 undistorted `cir1` frames** (952 train / 64 held-out every-16th), **fixed 6-DoF fused poses** (no pose optimization during splat training), and **static robot mask** $\mathbf{M}$. They minimize:

$$\mathcal{L} = \mathcal{L}_{\mathrm{rgb}} + \lambda_d\,\big\|\mathbf{M} \odot (\hat{D} - D_{\mathrm{sup}})\big\|_1 + \lambda_n\,\mathcal{L}_{\mathrm{normal}} + \mathcal{L}_{\mathrm{geo}}$$

where:
* $\mathcal{L}_{\mathrm{rgb}} = 0.8\,\mathcal{L}_1 + 0.2\,(1 - \mathrm{SSIM})$ over masked pixels.
* $D_{\mathrm{sup}}$ is either absent ($\lambda_d = 0$), sparse projected **Livox LiDAR depth** ($\lambda_d = 5$, 100% RGB-D-free), or dense **D405 depth $\times 0.9725$** ($\lambda_d = 2$ or $20$).
* $\mathcal{L}_{\mathrm{normal}}$ combines self-supervised depth-normal consistency (2DGS/PGSR) and—in our RGB-D-free method—a **monocular normal prior** (`YOSO-Normal v0.3`, deterministic 1-step):
  $$\mathcal{L}_{\mathrm{mono}} = \lambda_{\mathrm{mono}}\,\big(1 - \hat{\mathbf{n}}_{\mathrm{render}} \cdot \mathbf{n}_{\mathrm{mono}}\big), \qquad \lambda_{\mathrm{mono}} = 0.05$$
  Sparse LiDAR across 952 overlapping views pins the low-frequency macro wall orientation (overcoming the ~8.5° monocular global tilt bias), while `YOSO-Normal` injects glare-invariant high-frequency shape-from-shading ripples along the weld crown and toes.

---

## 2. Models & Close-Standoff Engineering Fixes

### A. Official PGSR (Best for Weld-Crown Geometry & Seam Detection)
Script: `experiments/20261129_cir1_depth_supervision_ablation/train_official_pgsr.py` (planar Gaussians with unbiased ray–plane depth):
$$\hat{D}_{\mathrm{plane}}(\mathbf{p}) = \frac{\hat{d}}{\hat{\mathbf{n}}^{\top}\mathbf{K}^{-1}\tilde{\mathbf{p}}}$$

Adapting official `zju3dv/PGSR` to a **74 mm standoff** required fixing five critical issues from earlier prototypes:
1. **10× scene scaling (`cir1_fused_x10` / `cir1_lidar_x10`):** `diff-plane-rasterization` culls primitives closer than `0.2` scene units; scaling by `10×` moves the wall to `0.74` units and avoids near-plane clipping.
2. **Full multi-view LNCC homography patch-warping (`0.15`):** Restores photometric multi-view triangulation on matte steel micro-texture (without it, `λ_d = 0` collapses to 740 mm MAE).
3. **Full-camera `use_multi_view_trim`:** Removing `[::4]` camera subsampling prevents wiping out >90% of Gaussians at close standoff where the FOV footprint is only ~9 cm wide.
4. **Normalized `cameras_extent = 1.5` (`0.15 m` metric):** Prevents the 1.47 m circular trajectory diameter from inflating `spatial_lr_scale` by `20×` relative to the 74 mm wall standoff.
5. **Proper warmup & densification schedule:** Edge-weighted single/multi-view losses start after warmup (`3500 / 15000`), and densification stops at `9000` (before `max_steps = 15000`), avoiding late opacity-reset holes (`1.20M` clean primitives instead of `4.71M`).

### B. Official `gsplat` 2DGS (Best Overall Appearance + Compact Surfels)
Script: `experiments/20261125_cir1_fusedpose_methods/methods/2dgs_gsplat/train_simple_2dgs.py`
* Exact 3-NN KDTree scale init (`1.38 mm`) + local PCA tangent-disk orientation (fixes an earlier 2,048-point subsample bug that inflated surfels to 11 mm).
* Close-standoff settings: `near_plane = 0.01`, `global_scale = 0.1`, `prune_opa = 0.05`, 30k steps (densification stops at 15k), `dist_loss` at 3k, `normal_loss` at 7k, `--grow-grad2d 0.0006` (`625k–804k` opaque surfels).

### C. Vanilla 3DGS (Appearance Reference)
Script: `experiments/20261123_masking_highlight_ablation/train_ablation.py`
* Standard 3D Gaussians, SH degree 3, MCMC densification capped at `300k` primitives. Renders crisp RGB (`25.05–25.17 dB`) but has blurry expected depth without dense depth supervision.

---

## 3. Benchmark Results (64 Held-Out Novel Views)

| Method & Supervision | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Depth MAE (mm) ↓ | Primitives |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3DGS** · RGB-only (`λ=0`) | 25.05 | 0.869 | 0.341 | 18.69 | 300k |
| **3DGS** · LiDAR + YOSO Normal *(no RGB-D)* | 24.60 | 0.852 | 0.409 | 1.79 | 300k |
| **3DGS** · D405 (`λ=20`) | 24.91 | 0.867 | 0.347 | 0.39 | 300k |
| **2DGS** · RGB-only (`λ=0`) | 23.33 | 0.841 | 0.343 | 16.59 | 4.42M |
| **2DGS** · LiDAR + YOSO Normal *(no RGB-D)* | 24.81 | 0.872 | 0.308 | 1.74 | 626k |
| **2DGS** · D405 (`λ=20`) | 24.84 | **0.878** | **0.286** | 0.43 | 804k |
| **PGSR** · RGB-only (`λ=0`) | 23.17 | 0.844 | 0.405 | 21.40 | 1.19M |
| **PGSR** · Sparse LiDAR (`λ=5`, no RGB-D) | 23.47 | 0.865 | 0.321 | 1.44 | 1.20M |
| **PGSR** · **LiDAR + YOSO Normal** *(ours, no RGB-D)* | 23.49 | 0.865 | 0.321 | 1.44 | 1.20M |
| **PGSR** · **D405 (`λ=20`)** | 22.92 | 0.861 | 0.323 | **0.35** | 1.20M |

*Note on the `1.44 mm` RGB-D-free MAE floor:* All LiDAR-supervised PGSR variants converge to ~1.44 mm global MAE vs. D405 due to low-frequency (~15 cm wavelength) Livox + FAST-LIO radial undulations, while the `YOSO-Normal` prior sharpens the local 12 mm-wide weld crown needed for seam detection.

---

## 4. Depth Rendering & TSDF Surface Mesh

* **Per-frame rendered depth:** Rendered at every camera pose and saved in the exact `uint16` (`0.1 mm` units) D405 format so the downstream seam detector runs unmodified.
* **TSDF Surface Mesh:** Fusing PGSR unbiased ray–plane depth maps via TSDF integration at **1.2 mm** voxel resolution yields a continuous **0.96M-triangle** metric surface mesh of the vessel wall and weld crown (which agrees with 52,083 FAST-LIO2 corridor points to **3.1 mm median** after removing the constant 18.9 mm radial offset; see `experiments/20261127_cir1_lidar_vs_pgsr_mesh/`).

---

## 5. Code Reference

| Script | Role |
| :--- | :--- |
| `experiments/20261129_cir1_depth_supervision_ablation/train_official_pgsr.py` | Bug-fixed official PGSR with LiDAR / D405 depth & YOSO normal prior |
| `experiments/20261125_cir1_fusedpose_methods/methods/2dgs_gsplat/train_simple_2dgs.py` | Official `gsplat` 2DGS with PCA tangent init & depth/normal supervision |
| `experiments/20261129_cir1_depth_supervision_ablation/run_remaining_ablation_cells.sh` | Full `3 × 4` representation × supervision ablation runner |
| `experiments/20261129_cir1_depth_supervision_ablation/eval_lidar_and_official_pgsr.py` | Unified photometric, depth MAE, and seam evaluation |
| `visualizer/ply_to_splat.py` | Converts trained PLYs into metric-frame `.splat` for the Three.js viewer |
