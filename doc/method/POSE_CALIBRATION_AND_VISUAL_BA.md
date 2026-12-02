# Camera–LiDAR Calibration & LiDAR-Anchored Visual Bundle Adjustment

This document explains how we produce sub-pixel-consistent, metric 6-DoF camera poses for 3DGS / 2DGS / PGSR reconstruction without running COLMAP SfM.

see: https://chatgpt.com/c/6b104da7-766c-83ec-b1c7-d0cae16a5a0f

All implementation scripts live in `experiments/20261125_handeye_extrinsic_calib/`.

---

## 1. Why Raw FAST-LIO2 Poses Are Not Enough

At the D405's ~74 mm working standoff, **1 mm of pose error shifts the image by ~5 pixels**, so sharp weld-scale reconstruction requires poses accurate to ~0.2 mm (~1 px). Chaining raw FAST-LIO2 odometry with a nominal mounting fails (63.6 px held-out error) because of **four stacked errors**:

1. **Wrong hand-eye extrinsic & wall sign:** The robot climbs the **inside (concave)** wall of the vessel, so the camera axes are $X_c = -Y_b,\; Y_c = -X_b,\; Z_c = -Z_b$ (plus a ~2.2° bracket offset and ~5 cm lever arm), not identity.
2. **Host-time image timestamps:** D405 `header.stamp` records host receive time (~13.1 Hz, artificially regular), whereas the sensor actually exposes on a **15 Hz grid ($T = 66.75\text{ ms}$)** and drops ~1 in 8 frames. This causes up to $\pm 60\text{ ms}$ timing error (1–3 mm → 5–15 px).
3. **FAST-LIO2 local jitter:** FAST-LIO2 is globally drift-free over the 7.35 m trajectory, but its 10 Hz positions jitter by 0.5–2 mm between scans (5–10 px).
4. **Forward vs. return pass drift:** Even after local visual smoothing, the forward and return passes over the same seam disagree by 4–10 mm without loop closures.

---

## 2. Pipeline Overview

```text
Undistorted RGB + D405 Depth + FAST-LIO2 Odometry
        │
        ├──► 1. Initial Extrinsic Seed  (wall_curvature.py, solve_rotation.py, calibrate_handeye.py)
        ├──► 2. Exposure Re-timing      (retime_frames.py — Viterbi on 15 Hz grid)
        ├──► 3. Feature Match Graph     (build_matches.py, add_depth_j.py, build_crosspass.py)
        │
        ▼
4. Stage-1 Visual BA (fuse_poses.py)        — sequential matches only (warm start)
        │
        ▼
5. Stage-2 Visual BA (fuse_poses_lc.py)     — sequential + forward/return loop closures + depth scale s
        │
        ▼
6. Quality Filtering & Export               (frame_quality.py, export_transforms.py)
        │
        ▼
transforms_fused_final_clean.json  (1,016 fixed metric poses for 3DGS / 2DGS / PGSR)
```

---

## 3. Prerequisites Before BA

### A. Initial Extrinsic Seed (`solve_rotation.py`, `calibrate_handeye.py`)
* Three timing-independent geometric cues—visual-odometry translation direction, VO rotation axis, and D405 depth-plane normal—agree on the concave nominal rotation:
  $$\mathbf{R}_{\text{nom}} = \begin{bmatrix} 0 & -1 & 0 \\ -1 & 0 & 0 \\ 0 & 0 & -1 \end{bmatrix}$$
* `calibrate_handeye.py` refines this nominal seed into an initial 6-DoF extrinsic $\mathbf{T}_{b}^{c}$ and clock offset $\delta t$.

### B. Exposure Re-timing (`retime_frames.py`)
* Because stride-2 frames span either 2 or 3 true exposure periods (133 ms or 200 ms), visual frame-to-frame displacement ratios are cleanly bimodal at $1.0\times / 1.5\times$.
* A Viterbi decoder recovers the integer number of 15 Hz periods between consecutive frames, anchored to the host timestamps, producing true exposure times $\tau_k$ (`frame_times_cir1.npz`).

### C. Match Graph (`build_matches.py`, `build_crosspass.py`)
* Keypoints are undistorted using the factory `plumb_bob` calibration and matched with SIFT + homography RANSAC (completely pose-independent). Every match $(i, j, \mathbf{u}_i, \mathbf{u}_j)$ also records its D405 depths $(z_i, z_j)$.
* **Sequential matches (`matches_cir1_long_zj.npz`):** frame gaps `1, 2, 3, 5, 8, 11`, subsampled to at most 25 matches/pair (pairs with $<15$ matches dropped).
* **Cross-pass loop closures (`matches_crosspass_cir1.npz`):** each forward-pass frame ($t \in [5, 88]\text{ s}$) is paired with the nearest return-pass frame ($t \in [93, 170]\text{ s}$) whose calibrated-LIO camera center is within 3.5 cm (up to 60 matches/pair).
* **Train / Held-out split:** Cross-pass pairs are split **alternately**—half (`train`) enter the BA as loop closures, while the other half (`heldout`, 126 pairs / 10,102 matches) are never used in any fit and serve strictly for validation.

---

## 4. How the LiDAR-Anchored Visual BA Works

### Key Difference from Classic COLMAP BA
Standard COLMAP BA jointly optimizes camera poses **and** millions of free 3D point coordinates. Because we have dense short-standoff D405 depth at every keypoint, we eliminate 3D points as free variables: each matched pixel $\mathbf{u}_i$ in frame $i$ is lifted directly to 3D via its scaled D405 depth $s\,z_i$ and reprojected into frame $j$, while FAST-LIO2 anchors the trajectory globally.

### State Vector ($6N + 8$ unknowns)
Implemented in `fuse_poses_lc.py`:

| Parameter | Dim | Description |
| :--- | :---: | :--- |
| $\{\mathbf{r}_k, \mathbf{c}_{w,k}\}_{k=1}^N$ | $6N$ | Per-frame camera-to-world pose: 3-DoF rotation vector ($\mathbf{R}_{wc,k} = \exp([\mathbf{r}_k]_\times)$) and 3-DoF camera center ($N = 1{,}185$). |
| $\boldsymbol{\omega}_X$ | $3$ | Small 3-DoF rotation correction to the nominal extrinsic: $\mathbf{R}_X = \mathbf{R}_{\text{nom}} \exp([\boldsymbol{\omega}_X]_\times)$. |
| $\mathbf{t}_X$ | $3$ | Camera-to-body lever arm in FAST-LIO2 body coordinates (meters). |
| $\delta t$ | $1$ | Constant camera-to-LiDAR clock offset (seconds), evaluated as $\tau_k + \delta t$. |
| $\log s$ | $1$ | Log global D405 depth scale factor ($s = e^{\log s}$). |

### Forward Projection
For a matched pair $(i, j)$ with undistorted pixel $\mathbf{u}_i$, D405 depth $z_i$, and normalized ray $\mathbf{d}_i = \mathbf{K}^{-1}\tilde{\mathbf{u}}_i$:
$$\mathbf{P}_w = \mathbf{R}_{wc,i}\,(s\,z_i\,\mathbf{d}_i) + \mathbf{c}_{w,i}, \qquad \mathbf{P}_{c,j} = \mathbf{R}_{wc,j}^\top (\mathbf{P}_w - \mathbf{c}_{w,j})$$
yielding predicted pixel $\hat{\mathbf{u}}_j = \pi(\mathbf{P}_{c,j})$ and predicted depth $\hat{z}_j = (\mathbf{P}_{c,j})_z$.

### Residual Blocks (`residual_fn` in `fuse_poses_lc.py`)
The optimizer minimizes a robust sum of five residual blocks:

1. **2D Reprojection Residual (`r_ba`, in pixels):**
   $$r_{\text{ba}} = w_{ij}\,(\hat{\mathbf{u}}_j - \mathbf{u}_j)$$
   Drives local sub-pixel consistency (sequential pairs) and closes the forward/return gap (loop-closure pairs). $w_{ij} \in \{0, 1\}$ is the iterative outlier gate.

2. **Frame-$j$ Depth Consistency Residual (`r_z`, normalized by $\sigma_z = 0.5\text{ mm}$):**
   $$r_z = w_{ij}\,\frac{\hat{z}_j - s\,z_j}{\sigma_z} \quad (\text{when } z_j > 0)$$
   *Why this is essential:* Using frame-$i$ depth alone on a nearly planar wall lets the return pass "orbit" the wall patch with 7–19° twists. Enforcing depth consistency in frame $j$ pins the wall tilt and removes this ambiguity.

3. **FAST-LIO2 Rotation Prior (`r_rot`, normalized by $\sigma_R = 0.15^\circ$):**
   $$r_{\text{rot},k} = \frac{1}{\sigma_R}\,\log\!\Big(\big(\mathbf{R}_{wb}(\tau_k + \delta t)\,\mathbf{R}_X\big)^\top \mathbf{R}_{wc,k}\Big)$$
   Keeps global orientation drift-free via LiDAR–IMU odometry (final median deviation from LIO is $0.06^\circ$).

4. **FAST-LIO2 Position Prior (`r_pos`, normalized by $\sigma_t = 3.0\text{ mm}$):**
   $$r_{\text{pos},k} = \frac{1}{\sigma_t}\,\Big(\mathbf{c}_{w,k} - \big(\mathbf{R}_{wb}(\tau_k + \delta t)\,\mathbf{t}_X + \mathbf{p}_{wb}(\tau_k + \delta t)\big)\Big)$$
   Anchors the 7.35 m trajectory globally while being loose enough for visual matches to smooth out FAST-LIO's 0.5–2 mm local jitter.

5. **Depth Scale Regularizer (`r_s`):**
   $$r_s = \frac{\log s}{\sigma_{\log s}}$$
   Weakly anchors $s \approx 1$ ($\sigma_{\log s} = 0.0005$ in the anchored pass, $0.05$ in the refinement pass).

### Solver, Sparsity & Coarse-to-Fine Outlier Gating
* **Solver:** `scipy.optimize.least_squares` (Trust-Region Reflective) with `loss="soft_l1"` and `x_scale="jac"`.
* **Exact Block Sparsity (`sparsity()`):** Each match residual depends only on the 12 pose variables of frames $(i, j)$ plus $\log s$; each LIO prior depends only on frame $k$'s 6 pose variables plus the 7 extrinsic/time variables. Passing this sparse matrix to `jac_sparsity` makes finite-difference Jacobian computation fast for all ~7,118 variables.
* **Two-stage execution & gating schedule:**
  1. **Warm start (`fuse_poses.py`):** Solves sequential-only BA (`s = 1` fixed) to get clean initial poses.
  2. **Loop-closure BA (`fuse_poses_lc.py`):** Warm-starts from Stage 1 and runs 4 passes with progressively tighter robust scales and hard reprojection gates:
     `(f_scale=5.0, no gate)` → `(2.0, <10 px)` → `(1.0, <5 px)` → `(0.7, <3 px)`.
  3. **Refinement continuation (`fuse_poses_lc.py --refine --max-nfev 80`):** Continues from the converged solution with `(1.0, <5 px)` → `(0.7, <3 px)` → `(0.7, <3 px)` to reach final convergence.

---

## 5. Post-BA Filtering & Export

After BA converges, `frame_quality.py` evaluates every frame's inlier count and median reprojection error. Frames with **`< 20` inlier matches or `> 2 px` median residual** (169 of 1,185 frames—mostly robot stops or motion blur) are flagged. `export_transforms.py --drop-flagged` removes them and writes the **1,016** clean poses to:

```text
preprocess/output/odometry/cir1/transforms_fused_final_clean.json
```

All downstream 3DGS, 2DGS, and PGSR models train with these poses **fixed** (no per-step pose optimization during splat training).

---

## 6. Quantitative Results (`cir1`)

Evaluated on **126 held-out forward ↔ return pairs (10,102 matches)** never used in any fit:

| Pose Source | Median (px) ↓ | P90 (px) ↓ | < 2 px ↑ | < 5 px ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Original pipeline (identity extrinsic, header stamps) | 63.6 | 151.5 | 0.2% | 1.0% |
| Correct nominal extrinsic, header stamps | 44.8 | 72.3 | 0% | 0% |
| Calibrated extrinsic + re-timed exposures, raw FAST-LIO | 21.6 | 37.8 | 0.05% | 0.6% |
| Stage-1 Visual BA (VO + LIO, no loop closures) | 43.1 | 67.0 | 0% | 0.1% |
| Stage-2 Visual BA + loop closures (anchored, $s = 1.053$) | 1.09 | 2.97 | 79% | 93% |
| **Final BA (refined, converged, $s = 0.972$)** | **1.02** | **2.74** | **82%** | **94%** |

* **Sequential within-pass error (gaps 1–11):** **0.74 px** median (93% < 2 px).
* **Calibrated extrinsic (`extrinsic_final_cir1.json`):**
  * Rotation: nominal concave axes + `2.18°` correction.
  * Lever arm: `t_body_cam = [+51.4, -12.5, -14.5] mm` (~5 cm ahead along $+X_b$, ~1.5 cm toward the wall).
  * Clock offset: `dt = -82 ms` (`t_LIO = tau_retimed - 0.082 s`).

---

## 7. Known Limitations

* **Depth scale ($s$) vs. clock offset ($\delta t$) trade-off:** On a single-axis back-and-forth trajectory, $s$, $\delta t$, and along-track position weakly co-vary ($s$ landed at `1.158`, `1.053`, and `0.972` across runs with nearly identical ~1.0–1.1 px held-out error). The poses and relative geometry are robust to $s$, but absolute metric depth should be verified against a physical reference target.
* **FAST-LIO2 speed spikes:** Fused camera centers agree with FAST-LIO to 3.0 mm median, but depart by up to 105 mm in three short segments (103–113 s, 133–143 s, 157–162 s) where FAST-LIO exhibits speed spikes. In those segments, held-out cross-pass reprojection stays at 1.0–1.3 px, confirming that the visual BA poses are consistent while FAST-LIO drifted locally.

---

## 8. Code Reference

All scripts are in `experiments/20261125_handeye_extrinsic_calib/`:

| Script | Role | Key Output |
| :--- | :--- | :--- |
| `wall_curvature.py` | Verifies concave wall geometry from D405 depth | Diagnostic print |
| `solve_rotation.py` | 3-cue Kabsch rotation check (VO trans, VO rot, wall normal) | Nominal $\mathbf{R}_{\text{nom}}$ check |
| `retime_frames.py` | Viterbi recovery of 15 Hz D405 exposure timestamps | `frame_times_cir1.npz` |
| `build_matches.py` | SIFT + homography sequential matches (gaps 1–11) | `matches_cir1_long.npz` |
| `add_depth_j.py` | Attaches frame-$j$ D405 depth $z_j$ to sequential matches | `matches_cir1_long_zj.npz` |
| `calibrate_handeye.py` | Initial LIO-only hand-eye extrinsic seed | `extrinsic_cir1_retimed.json` |
| `fuse_poses.py` | Stage-1 LiDAR-anchored visual BA (no loop closures) | `fused_poses_cir1.npz` |
| `build_crosspass.py` | Forward/return loop-closure matches + 50/50 held-out split | `matches_crosspass_cir1.npz` |
| `fuse_poses_lc.py` | **Final BA** with loop closures & free depth scale | `fused_poses_final_cir1.npz`, `extrinsic_final_cir1.json` |
| `frame_quality.py` | Flags low-confidence frames (`<20` inliers or `>2 px` err) | `frame_quality_final_cir1.npz` |
| `export_transforms.py` | Exports clean poses to `transforms.json` | `transforms_fused_final_clean.json` |
