# Experiment: 20261125_handeye_extrinsic_calib — data-driven camera↔LiDAR calibration & fused poses (`cir1`)

## 1. Objective & Hypothesis
Every 3DGS / 2DGS / PGSR / DarkGS run on `cir1` turned to fog once the robot moved. The previous
agent attributed this to an identity camera-to-body extrinsic and patched it with a hand-derived
`R_z(-90°)` matrix (`20261125_cir1_calibrated_masked/prepare_calibrated_cir1.py`).

**Goal:** determine the D405 → FAST-LIO2 body extrinsic *from data*, verify it on held-out
evidence, and produce camera poses that are geometrically consistent at the pixel level.

**Result in one line:** the previous matrix was wrong (180° flipped about the travel axis),
but the extrinsic was only one of **four** stacked pose errors. All four are now fixed, and
forward-vs-return held-out reprojection drops from **63.6 px → ~1.1 px median**.

## 2. Dataset
* Bag: `data/hero_map_bags/livox_record_cir119700101_002240` (cir1, 1,200 extracted colour + depth frames, stride 2)
* Odometry: `preprocess/output/odometry/cir1/odometry.csv` (FAST-LIO2, 10 Hz, 1,788 poses, 7.35 m path)
* Images / depth: `preprocess/output/images/cir1`, `preprocess/output/depth/cir1` (D405 uint16, 1e-4 m/unit)
* Intrinsics + plumb_bob distortion from `/camera/depth/camera_info` (fx 386.71, fy 386.51, cx 313.59, cy 241.18,
  k1 −0.0530, k2 0.0587, p1 0.0007, p2 0.0012, k3 −0.0186). There is **no** `/tf_static`; `/tf` is identity throughout.

## 3. Findings (in the order they were uncovered)

### F1 — The robot drives on the **inside** (concave side) of the vessel
* `wall_curvature.py`: quadratic fit to D405 depth along the travel direction is **concave in 120/120 frames**,
  radius ≈ 1.17 m (raw depth). FAST-LIO body path is a circle of radius **1.135 m** (fit rms 2.3 mm), camera path 1.162 m.
* The previous agent (and my own first derivation) assumed a convex wall (robot outside) → wrong sign of the wall normal.

### F2 — Correct extrinsic rotation: `X_cam = −Y_body, Y_cam = −X_body, Z_cam = −Z_body` (+ ~2.5° refinement)
* `solve_rotation.py` uses three timing-independent cues (VO translation direction, VO rotation axis, depth-plane normal).
  With the concave sign all three agree with this nominal; the previous matrix is off by **166°** on both the
  rotation-axis and wall-normal cues.
* Irony: the previous agent's **docstring** stated exactly this mapping; the **matrix they typed** maps
  `Z_cam = +Z_body` instead. Over 1–3-frame baselines the flip barely changes along-track flow, which is why it
  still reached a misleading "7.8 px".
* Held-out confirmation: with the calibrated rotation the forward/return relative rotation error is **≈0.1°**;
  identity / previous matrix give **2.5°**.

### F3 — D405 `header.stamp` is host publish time, not exposure time
* Colour/depth stamps = receive time − 1–3 ms, artificially regular (76 ± 1 ms ≈ 13.1 Hz).
* The sensor actually exposes on a **15 Hz grid (T = 66.75 ms)** and drops ~1 in 8 frames. After stride-2
  extraction each interval is 2 or 3 periods (133/200 ms): the visual displacement ratio is perfectly **bimodal at 1.0× / 1.5×**
  while header intervals differ by only 3 ms. Per-frame timing error up to ±60 ms → 1–3 mm → 5–15 px.
* `retime_frames.py` recovers integer period counts by Viterbi (visual ratio + stamp anchoring): 868×2, 313×3, 15×1, 3×4 periods;
  97% agreement with the visual ratio. See `figures/speed_retimed.png` (camera speed becomes flat at ~49 mm/s).

### F4 — FAST-LIO2 is drift-free globally but jitters locally (±10–20 mm/s at 10 Hz)
* Even smoothed, FAST-LIO position disagrees with D405 visual odometry by 0.5–0.7 mm per frame interval and wanders
  by several mm over ~1 s (`figures/speed_camera_vs_lidar.png`, `figures/speed_retimed.png`). At 77 mm standoff 1 mm ≈ 5 px.
  No extrinsic can remove this → poses for weld-scale 3DGS must fuse VO (local) with LIO (global).

### F5 — Planar-wall ambiguity & forward/return inconsistency need depth + loop closures
* A BA with only frame-i depth let the return pass "orbit" the wall patch (7–19° twists). Adding the **frame-j depth residual**
  and a 0.15° LIO rotation prior removed it (rotation deviation from LIO: median 0.06°).
* Even then the two passes disagreed by 4–10 mm (VO/LIO scale tug-of-war, clock offset). **Loop closures** between forward
  and return frames (train half) + a free D405 depth scale fixed it; the other half is held out for validation.

### F6 — The D405 depth scale is NOT identifiable from this bag (open question)
* Across BA runs the free depth scale s landed at 1.158, 1.053 and finally 0.972 with essentially the same held-out error
  (1.12 / 1.09 / 1.02 px). The clock offset dt co-varies (−68 … −127 ms). Along-track position, dt and s trade off on a
  single-axis back-and-forth trajectory.
* Weak independent hint: wall radius from D405 curvature (1.17 m raw) vs ≈1.24–1.25 m expected from the camera path radius
  + standoff suggests s ≈ 1.07, but the sagitta is only ~1 mm so this is noisy.
* **The poses are robust to s** (that is the point of the held-out test). Absolute D405 metric depth (and quantities like the
  "2.65 mm weld crown") should be verified physically before being reported in the paper.

### F7 — Where fused poses depart from FAST-LIO, FAST-LIO is the outlier
* Final fused camera centres deviate from FAST-LIO (through X) by 3.0 mm median but up to 105 mm in three segments
  (103–113 s, 133–143 s, 157–162 s), almost entirely along-track. In those segments the fused poses still have
  0.9–1.1 px sequential and 1.0–1.3 px **held-out cross-pass** error — the same as clean segments (0.89 / 1.04 px) — i.e. the
  images from *both* passes agree with the fused poses. These coincide with FAST-LIO speed spikes (e.g. ~105–115 s).
* 169/1,185 frames are flagged low-confidence (< 20 inlier matches or median residual > 2 px; mostly stops/blur) in
  `frame_quality_final_cir1.npz`; `transforms_fused_final_clean.json` drops them (1,016 frames).

### Also noted
* Images are distorted (plumb_bob); all 3DGS runs so far used PINHOLE on raw images (~1–2 px at mid-radius, ~4 px at corners).
  The calibration here works on undistorted keypoints; training images should be undistorted too.
* An earlier session crash was likely caused by `np.linalg.svd` on an (N×3) array with `full_matrices=True` (N×N U);
  fixed (3×3 covariance eigendecomposition).

## 4. Pipeline & Execution
All commands from the repo root; Python = `/ist-nas/users/pratchp/conda_envs/gsplat/bin/python`; cap threads
(`OMP_NUM_THREADS=8`) — the 48-core box was destabilised by unconstrained BLAS threads.

```bash
cd experiments/20261125_handeye_extrinsic_calib
PY=/ist-nas/users/pratchp/conda_envs/gsplat/bin/python
$PY build_matches.py --workers 16 --gaps 1 2 3 5 8 11 --out matches_cir1_long.npz   # SIFT + homography, ~1 min
$PY build_matches.py --workers 16 --gaps 1 2 3 --out matches_cir1.npz
$PY visual_pnp.py matches_cir1.npz pnp_cir1.npz && $PY visual_pnp.py matches_cir1_long.npz pnp_cir1_long.npz
$PY wall_curvature.py                       # F1
$PY solve_rotation.py                       # F2 (three-cue Kabsch)
$PY retime_frames.py                        # F3 -> frame_times_cir1.npz
$PY calibrate_handeye.py --matches matches_cir1_long.npz --no-frame-times \
    --frame-times frame_times_cir1.npz --out extrinsic_cir1_retimed.json   # LIO-only extrinsic seed
$PY add_depth_j.py matches_cir1_long.npz    # -> matches_cir1_long_zj.npz
$PY fuse_poses.py                           # v1 fused BA (no loop closures), ~45 min
$PY build_crosspass.py                      # forward/return matches, alternate pairs held out
$PY fuse_poses_lc.py --sigma-logscale 0.0005 --out fused_poses_lc_s1_cir1.npz --out-extrinsic extrinsic_lc_s1_cir1.json
$PY fuse_poses_lc.py --refine --max-nfev 80 --init-poses fused_poses_lc_s1_cir1.npz \
    --init-extrinsic extrinsic_lc_s1_cir1.json --out fused_poses_final_cir1.npz --out-extrinsic extrinsic_final_cir1.json
$PY export_transforms.py                    # -> preprocess/output/odometry/cir1/transforms_fused_final.json
$PY export_transforms.py --drop-flagged --out ../../preprocess/output/odometry/cir1/transforms_fused_final_clean.json
$PY frame_quality.py                         # F7 -> frame_quality_final_cir1.npz (run before the two exports)
$PY make_crosspass_figure.py                # figures/crosspass_checkerboard.jpg
```

LIO-only alternative (no BA): `preprocess/scripts/align_poses_to_3dgs.py` now accepts
`--extrinsic extrinsic_final_cir1.json --frame-times frame_times_cir1.npz` (and warns when called without an extrinsic).

## 5. Results

### Held-out forward ↔ return reprojection (126 pairs, 10,102 matches never used in any fit)
| Pose source | median px | p90 px | < 2 px | < 5 px |
|---|---|---|---|---|
| Original pipeline (identity X, header stamps) | 63.6 | 151.5 | 0.2% | 1.0% |
| Previous agent's `R_z` matrix, header stamps | 71.8 | 198.3 | 0.1% | 0.1% |
| Correct nominal X, header stamps | 44.8 | 72.3 | 0% | 0% |
| Calibrated X + re-timed exposures, raw FAST-LIO | 21.6 | 37.8 | 0.05% | 0.6% |
| Fused BA v1 (VO + LIO, no loop closures) | 43.1 | 67.0 | 0% | 0.1% |
| Fused BA + loop closures, free depth scale (s → 1.158) | 1.12 | 20.7 | 76% | 89% |
| Fused BA + loop closures, s anchored (s → 1.053) | 1.09 | 2.97 | 79% | 93% |
| **Final (continuation of the above, converged; s → 0.972)** | **1.02** | **2.74** | **82%** | **94%** |

Within-pass (sequential gaps 1–11, inliers): **0.74 px** median (93% < 2 px). Loop-closure train pairs: 1.04 px.
Fused vs FAST-LIO camera centres: 3.0 mm median (see F7 for the tail).

### Extrinsic `T_body_cam` (final, `extrinsic_final_cir1.json`)
Maps OpenCV camera coords → FAST-LIO2 body/IMU coords.
```
R_body_cam = [[-0.03432, -0.99934, -0.01163],
              [-0.99935,  0.03419,  0.01177],
              [-0.01137,  0.01203, -0.99986]]        # nominal [[0,-1,0],[-1,0,0],[0,0,-1]] + 2.18°
t_body_cam = [ 0.0514, -0.0125, -0.0145 ] m          # camera ~5 cm ahead along +X_body, ~1.5 cm toward the wall
q_body_cam (xyzw) = [-0.69487, 0.71909, 0.00827, -0.00009]
time offset: LIO time = re-timed exposure + (-0.082 s)
```
Stage-to-stage spread (honest uncertainty): rotation 2.2–2.7° from nominal across all fused runs;
lever arm ≈ (+52 ± 2, −12.5 ± 0.5, −16 ± 2) mm (the 2.7 cm camera-vs-IMU path-radius difference agrees);
dt between −68 and −127 ms (weakly identified, see F6). The formal Gauss-Newton std (0.02°, 0.3 mm) is optimistic.
Cross-check: `align_poses_to_3dgs.py --extrinsic extrinsic_final_cir1.json --frame-times frame_times_cir1.npz`
(LIO-only) is within 3.0 mm / 0.08° (median) of the fused poses.

### Figures
* `figures/speed_camera_vs_lidar.png` — header-stamp camera speed (periodic 1.5× spikes) vs FAST-LIO jitter.
* `figures/speed_retimed.png` — re-timed camera speed is flat; FAST-LIO is the noisy one.
* `figures/crosspass_checkerboard.jpg` — held-out forward frame vs warped return frame (4×4 checker) for
  original / previous / fused-LC poses: weld lines and yellow markers are continuous only with the fused poses.

## 6. Outputs
* `extrinsic_final_cir1.json` — recommended `T_body_cam`, dt, depth scale, full report.
* `fused_poses_final_cir1.npz` — per-frame OpenCV c2w (1,185 valid frames), `tau`, `depth_scale`.
* `frame_times_cir1.npz` — re-timed exposure times for all 1,200 frames.
* `preprocess/output/odometry/cir1/transforms_fused_final.json` — drop-in transforms.json (OpenCV c2w, PINHOLE,
  per-frame `pose_low_confidence`), 1,185 frames; `transforms_fused_final_clean.json` — 1,016 confident frames.
* `preprocess/output/odometry/cir1/transforms_calibX_lio.json` — LIO-only alternative (calibrated X + re-timing).
* `frame_quality_final_cir1.npz` — per-frame residual / inlier count / deviation from LIO / flag.
* The old `transforms.json` is untouched.

## 7. Key Takeaways & Next Steps
1. **Use `transforms_fused_final.json` for all cir1 3DGS work**; keep CameraOptModule off or at a very low LR
   at first — the poses are already ~1 px consistent, and pose-opt previously masked the wrong extrinsic.
2. **Undistort images** (plumb_bob) before training, or train with an OPENCV camera model.
3. **Verify the D405 depth scale** physically (realsense-viewer `Depth Units`, or a gauge-block test at ~8 cm); this bag
   cannot pin it down (F6). For depth-supervised 3DGS use `depth × depth_scale_d405` from the transforms file so the
   depth loss is consistent with the poses.
4. **Fix timestamps at the source** for future bags: enable RealSense global/hardware timestamps
   (`enable_sync`, metadata), or record `/camera/color/metadata` so exposure times need not be inferred.
5. Apply the same pipeline to cir2/cir3 and the long/longdefect bags (different motion → better-conditioned dt).
6. Re-run the vanilla / depth-supervised 3DGS baselines with the fused poses and compare against the 24.22 dB / 26.69 dB numbers.
