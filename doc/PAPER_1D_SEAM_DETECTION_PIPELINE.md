# IROS 2026 Paper 1D Weld Seam Detection Pipeline (Centerline & Width Band)

This document explains in detail how the **blue centerline**, **yellow RANSAC inlier dots**, **green ±half-width band**, **yellow vertical reference line**, and **tracking HUD** are computed from raw Intel RealSense D405 depth frames.

* **Original ROS 2 implementation:** [seam_signal_processor.py](file:///ist-nas/users/pratchp/projects/robotics/doc/papers/seam_tracking_system/seam_signal_processor.py) (`DepthDisplayNode`)
* **Offline viewer exporter (faithful port):** [export_paper_seam_overlay.py](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261125_cir1_fusedpose_methods/export_paper_seam_overlay.py)

---

## 1. Overview of the Pipeline

```mermaid
flowchart TD
    A["16-bit D405 Depth Frame (640x480)"] --> B["Depth Scaling & Range Filter (z in 0.7..1.0)"]
    B --> C["Unproject to 3D Camera Point Cloud (pts_raw)"]
    C --> D["3D RANSAC Plane Fit + Rodrigues Tilt Compensation + 180° X-Flip"]
    D --> E["Re-project Rotated Cloud to 2D Mean z_map"]
    E --> F["Row-wise 1D Profile (every 2 rows): NaN Interp + Deg-2 Poly Detrend"]
    F --> G["Adaptive Gaussian Matched Filter + Parabolic Sub-pixel Valley Peak"]
    G --> H["Per-row Width Measurement (10% Peak Depth Threshold) + Sigma EMA"]
    G --> I["2D RANSAC (80 iters, 2 px) + Total Least Squares (SVD) Line Fit"]
    I --> J["Lift Inliers to 3D -> Inverse-Rotate to GT Frame -> Draw Overlay"]
```

---

## 2. Step-by-Step Mathematical & Implementation Breakdown

### Step 1: Depth Unit Scaling & Hard Range Filter
* **Reference:** `seam_signal_processor.py` lines 128–129, 231–249.
* The RealSense D405 outputs `16UC1` depth where `1 unit ≈ 0.1 mm` (`1e-4 m`).
* The original paper code multiplies raw integers by `0.001`:
  $$z = \text{raw}_{16\text{U}} \times 0.001$$
  Because `1 unit = 0.1 mm`, multiplying by `0.001` puts `z` in **10× meters** (i.e. `70 mm` physical standoff becomes `z = 0.70`, `80 mm` becomes `z = 0.80`).
* Pixels are kept only if they fall inside the hard depth gate:
  $$0.7 < z < 1.0 \quad (\text{physically } 70\text{ mm} < d < 100\text{ mm})$$
  No explicit chassis mask is used in the original code; chassis brackets closer than `70 mm` are rejected naturally by `z > 0.7`.
* Valid pixels `(u, v)` are unprojected into 3D camera coordinates using the calibrated pinhole intrinsics `(fx, fy, cx, cy)`:
  $$X = \frac{u - c_x}{f_x} z, \qquad Y = \frac{v - c_y}{f_y} z, \qquad Z = z$$

---

### Step 2: 3D RANSAC Dominant Plane Fit & Tilt Compensation
* **Reference:** `seam_signal_processor.py` lines 290–314, 406–494 (`_rotate_dominant_plane`).
* **Goal:** Make the curved/tilted steel vessel plate parallel to the camera image plane so horizontal image rows slice cleanly across the weld bead at constant baseline depth.
* **Caching:** Recomputed every **5 frames** (`update_plane_every = 5`); intermediate frames reuse the cached `(R, c)` for speed.
* **3D RANSAC Plane Fit:**
  1. Downsample `pts_raw` (`voxel_size = 0.03` in Open3D, or ~4,000 random points in NumPy).
  2. Run `200` iterations sampling 3 points `(p_0, p_1, p_2)`, computing plane normal $\vec{n} = \frac{(p_1 - p_0) \times (p_2 - p_0)}{\|(p_1 - p_0) \times (p_2 - p_0)\|}$ and offset $d = -\vec{n}^\top p_0$.
  3. Count inliers satisfying $|\vec{n}^\top x + d| < 0.01$ (`distance_threshold = 0.01`, i.e., `1 mm`).
  4. Select the plane with the most inliers and refine $\vec{n}$ via SVD on the inlier set (oriented with $n_z > 0$).
* **Rodrigues Alignment + 180° X-Axis Flip:**
  1. Compute the Rodrigues rotation $R_{\text{align}}$ that rotates the plane normal $\vec{n}$ onto $\vec{k} = [0, 0, 1]^\top$:
     $$v = \vec{n} \times \vec{k}, \quad s = \|v\|, \quad c = \vec{n}^\top \vec{k}, \quad R_{\text{align}} = I + [v]_\times + [v]_\times^2 \frac{1 - c}{s^2}$$
  2. Multiply by a 180° rotation about the X-axis:
     $$R_x(180^\circ) = \operatorname{diag}(1, -1, -1), \qquad R = R_{\text{align}} R_x(180^\circ)$$
  3. Rotate the point cloud about its centroid $c_{\text{rot}} = \bar{p}_{\text{raw}}$:
     $$p_{\text{rot}} = R (p_{\text{raw}} - c_{\text{rot}}) + c_{\text{rot}}$$
* **Critical sign consequence:** Because $R_x(180^\circ)$ negates $(Z - c_z)$ around the centroid, a **convex weld bead** (which is *closer* to the camera in raw depth, $z < z_{\text{plate}}$) becomes a **local depth maximum / groove** ($z_{\text{rot}} > z_{\text{plate}}$) in `pts_rot`. This is why Step 4 searches for a **minimum** in `y_corr`.

---

### Step 3: Re-Projection to 2D Mean Depth Map (`z_map`)
* **Reference:** `seam_signal_processor.py` lines 531–565.
* Every rotated 3D point `(x, y, z)` with `z > 0` is projected back to integer image coordinates:
  $$u = \left\lfloor \frac{x f_x}{z} + c_x \right\rfloor, \qquad v = \left\lfloor \frac{y f_y}{z} + c_y \right\rfloor$$
* All points landing in pixel `(u, v)` are averaged to form `z_map[v, u]`; empty pixels are set to `NaN`.

---

### Step 4: Row-Wise 1D Signal Processing (Every 2nd Row)
* **Reference:** `seam_signal_processor.py` lines 570–711.
* The detector scans horizontal rows `row = 0, 2, 4, ..., 478` (`ROW_STEP = 2`):
  1. **Dropout rejection:** Skip the row if `> 70%` of pixels are `NaN` (`np.isnan(row_vals).mean() > 0.7`) or fewer than 20 valid pixels exist.
  2. **1D NaN interpolation:** Linearly interpolate missing pixels along `u` using `np.interp`.
  3. **Quadratic curvature detrending:** Fit a 2nd-order polynomial across the entire row to remove cylindrical vessel wall curvature:
     $$\hat{z}_{\text{trend}}(u) = a_2 u^2 + a_1 u + a_0$$
     $$y_{\text{detrend}}(u) = -\bigl(z(u) - \hat{z}_{\text{trend}}(u)\bigr)$$
     *(Because the rotated weld bead has $z > \hat{z}_{\text{trend}}$, the weld appears as a **negative dip** in $y_{\text{detrend}}$.)*
  4. **Adaptive Gaussian matched filter:** Convolve `y_detrend` with a 1D Gaussian kernel of width `kernel_size = 6 * sigma` (rounded to odd):
     $$G(\xi) = \exp\!\left(-\frac{\xi^2}{2\sigma^2}\right), \qquad y_{\text{corr}} = y_{\text{detrend}} * G$$
     where `sigma` starts at `12.0 px` and adapts smoothly across frames (see Step 5).
  5. **Peak (valley) localization + sub-pixel parabolic refinement:**
     * Ignore `edge_ignore = kernel_size // 2 + 10` pixels at the left and right borders to avoid convolution edge artifacts.
     * Find the global minimum inside the ROI: `center_col = argmin(y_corr[edge_ignore:-edge_ignore]) + edge_ignore`.
     * Fit a 3-point parabola $a u^2 + b u + c$ to `y_corr[center_col-1 : center_col+2]`; if concave up ($a > 0$) and the vertex $-b/(2a)$ is within `1.0 px` of `center_col`, refine `center_col = round(-b / (2a))`.
     * Append `(center_col, row)` to `centers`.

---

### Step 5: Per-Row Seam Width (`avg_width_px`) & Adaptive $\sigma$
* **Reference:** `seam_signal_processor.py` lines 690–711, 806–816.
* On each row where `peak_val = y_detrend[center_col] < 0`:
  1. Set a threshold at **10% of peak amplitude**: `half_val = peak_val * 0.1` *(note: despite the variable name `half_val` and FWHM comment in the paper code, the actual multiplier in line 695 is `0.1`, measuring the near-base width of the bead)*.
  2. Walk left (`w_left`) and right (`w_right`) from `center_col` while `y_detrend[u] < half_val`.
  3. Compute `measured_w = w_right - w_left`. Keep if `2.0 < measured_w < 100.0 px`.
* Across all valid rows in the frame:
  $$\overline{w}_{\text{px}} = \frac{1}{M} \sum_{j=1}^{M} w_j$$
* **Feedback update for next frame's matched filter $\sigma$:**
  $$\sigma_{\text{target}} = \frac{\overline{w}_{\text{px}}}{2.355}, \qquad \sigma_k = \operatorname{clip}\!\bigl(0.9\,\sigma_{k-1} + 0.1\,\sigma_{\text{target}},\; 3.0,\; 20.0\bigr)$$
* **Physical seam width** (in mm):
  $$\Delta w_{\text{mm}} = \frac{\overline{w}_{\text{px}} \cdot \bar{z}_{\text{rot}}}{f_x} \times 100.0$$
  *(Multiplying by `100.0` converts from the paper's 10×-meter `z` units to millimeters.)*

---

### Step 6: 2D RANSAC + Total Least Squares (SVD) Centerline Fit
* **Reference:** `seam_signal_processor.py` lines 724–770.
* Row-wise peaks `centers` (up to 240 points) contain outliers wherever glare, dropouts, or flat rows fool the matched filter. A straight 2D line is fit robustly:
  1. **2D RANSAC (80 iterations):**
     * Sample 2 random candidate points `(p_a, p_b)` from `centers`.
     * Compute their midpoint $c_{\text{tmp}}$ and unit direction $d_{\text{tmp}}$.
     * Compute perpendicular distance from every candidate point $p_i$ to the line:
       $$\text{dist}_i = \left|(p_i - c_{\text{tmp}}) \times d_{\text{tmp}}\right|$$
     * Mark points with `dist_i < 2.0 px` as inliers. Keep the largest inlier set `best_inliers`.
  2. **Final Total Least Squares (TLS) via SVD:**
     * Compute centroid $\bar{c} = \text{mean}(\text{best\_inliers})$.
     * Run SVD on `best_inliers - c`; the first right singular vector $d_{\text{final}} = V_0^\top$ is the orthogonal-regression line direction.
  3. **Endpoints (`p1`, `p2`):**
     * Project every inlier onto the line: $t_i = (p_i - \bar{c})^\top d_{\text{final}}$.
     * Set endpoints strictly to the **first and last inlier** (not the image borders):
       $$p_1 = \bar{c} + t_{\min} d_{\text{final}}, \qquad p_2 = \bar{c} + t_{\max} d_{\text{final}}$$

---

### Step 7: Lifting to 3D, Inverse-Rotating to GT Frame, and Drawing the Overlay
* **Reference:** `seam_signal_processor.py` lines 330–391, 772–802; `export_paper_seam_overlay.py` lines 250–347.
* Each 2D inlier `(u, v)` is lifted to 3D in the rotated frame using `z_map[v, u]`:
  $$p_{\text{rot}, i} = \left[\frac{u - c_x}{f_x} z,\; \frac{v - c_y}{f_y} z,\; z\right]^\top$$
* To overlay pixels in the **original unrotated GT RGB / Depth frame** (pixel-aligned with 2DGS / PGSR / 3DGS in the web visualizer), the 3D inliers are inverse-rotated back to the original camera frame:
  $$p_{\text{gt}, i} = R^\top (p_{\text{rot}, i} - c_{\text{rot}}) + c_{\text{rot}}$$
  and projected to `(u_gt, v_gt)` using `(fx, fy, cx, cy)`, where the final TLS line `(p1_gt, p2_gt)` and perpendicular unit vector $\vec{n}_\perp = (-d_y, d_x)$ are computed.
* **What each visual element in the viewer means:**
  | Visual Element | Meaning | How It's Drawn |
  |---|---|---|
  | **Blue line** (white halo) | Fitted 1D weld seam centerline | Segment from `p1_gt` to `p2_gt` (RANSAC inlier span `t_min..t_max`) |
  | **Green translucent band + green edge lines** | Detected weld seam width (`Δw_seam`) | Quad formed by offsetting `p1_gt` and `p2_gt` by `± avg_width_px / 2` along $\vec{n}_\perp$ |
  | **Yellow dots** | Per-row 2D RANSAC inliers | Every 2nd inlier in `inliers_gt_uv` (`dist < 2.0 px` from fitted line) |
  | **Yellow vertical line** (`x = 320`) | Robot camera optical center reference | Target centerline for swerve steering (`Error center = 0 mm` when blue line aligns with yellow line) |
  | **HUD (`Error center`, `Seam width`)** | Lateral tracking error & physical bead width | `c3_gt[0] * 100` mm and `(avg_width_px * c3_rot[2] / fx) * 100` mm |

---

## 3. Known Edge Cases & Artifacts in Original Paper Behavior (`cir1`)

When running the unmodified paper detector on `cir1` (1,016 frames → **966/1,016 detected = 95.1%**, median width **12.5 mm**):

1. **Top-of-frame trimming:**
   * The D405 is tilted ~8° relative to the steel plate, so top rows (`y = 0..100`) are closer (`70.8–72.1 mm`) than bottom rows (`78.7–82.0 mm`).
   * Because the raised weld bead protrudes ~1–2 mm closer than the plate, the top of the bead frequently drops below the paper's hard `z_min = 0.7` (`70 mm`) cutoff (clipping 10–43% of top pixels), leaving no inliers near `y = 0`.
   * Additionally, rotating the ~8°-tilted cloud upright shifts some top pixels outside `v ∈ [0, 480)`, and endpoints are drawn strictly across `[t_min, t_max]` rather than extrapolated to the frame edges.
2. **Specular stereo dropouts:**
   * Where active LED glare causes D405 stereo matching to return `0` across >70% of a row or along the bead crown, those rows fail the 2 px RANSAC inlier test and shorten or drop the detected segment.
3. **1D straight-line assumption:**
   * The output is strictly a 1D straight line segment + single scalar width per frame — it does not reconstruct 3D bead height, ripples, toe angle, undercuts, or cracks (which is the motivation for our 2DGS / PGSR / 3DGS surface reconstruction pipeline).
