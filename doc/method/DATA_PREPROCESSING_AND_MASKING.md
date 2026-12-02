# Data Preprocessing, Undistortion, Masking & LiDAR Supervision Prep

This document covers **Stage 1** of the pipeline: turning a raw ROS 2 bag into undistorted RGB/depth frames, offline FAST-LIO2 odometry and registered LiDAR cloud, a static robot mask, and the formatted training datasets (both RGB-D and 100% RGB-D-free LiDAR).

---

## 1. Raw Sensor Streams

Each ROS 2 bag in `data/hero_map_bags/` (e.g., `livox_record_cir119700101_002240`) contains:
* **Intel RealSense D405 RGB:** `/camera/color/image_raw` (`640×480` BGR, ~15 Hz native, ~13.1 Hz received due to dropped frames).
* **Intel RealSense D405 Aligned Depth:** `/camera/aligned_depth_to_color/image_raw` (`640×480` `uint16`, `0.1 mm` per unit, i.e., `1e-4 m`).
* **Camera Calibration:** `/camera/depth/camera_info` (`plumb_bob` model: `fx=386.71`, `fy=386.51`, `cx=313.59`, `cy=241.18`, `k1=-0.0530`, `k2=0.0587`, `p1=0.0007`, `p2=0.0012`, `k3=-0.0186`).
* **Livox Mid-360 LiDAR + IMU:** 3D point clouds and high-rate IMU messages.
* *(Note: There is no `/tf_static` and `/tf` is identity — the camera-to-body extrinsic is estimated from data in [POSE_CALIBRATION_AND_VISUAL_BA.md](POSE_CALIBRATION_AND_VISUAL_BA.md).)*

---

## 2. Offline FAST-LIO2 & Frame Extraction

1. **Extract RGB & Depth frames (stride 2):**
   Exports synchronized colour and aligned depth frames (`1,200` frames on `cir1`) into `preprocess/output/images/<run_id>/` and `preprocess/output/depth/<run_id>/` using `extract_bag_images.py` or `preprocess/scripts/extract_images_fast.py`.
2. **Run FAST-LIO2 offline in Apptainer:**
   ```bash
   ./preprocess/scripts/run_fast_lio_offline.sh data/hero_map_bags/<bag_name> <run_id>
   ```
   Uses `preprocess/config/mid360_hero.yaml` inside `preprocess/fast_lio2.sif` to produce:
   * `preprocess/output/odometry/<run_id>/odometry.csv` — 10 Hz body-to-world poses $\mathbf{T}_{b}^{W}(t)$ (`1,788` poses over a 7.35 m circumferential path on `cir1`).
   * `preprocess/output/cloud_registered/<run_id>/cloud_registered.ply` — globally registered Livox Mid-360 point cloud.

---

## 3. Undistortion & Static Robot Masking

* **Undistortion:** Raw D405 images have ~1–2 px radial distortion at mid-radius and ~4 px at corners. Both RGB and depth frames are undistorted with the factory `plumb_bob` intrinsics into `preprocess/output/{images,depth}/cir1_undistorted/` so downstream pinhole splatting matches the undistorted BA poses (`experiments/20261125_cir1_fused_pose_3dgs/prepare_data.py`).
* **Static Robot Mask (`mask_robot_undistorted.png`):** Removes the stationary robot chassis, magnetic-wheel bracket, and swaying umbilical tether—**16.4% of image pixels**. This mask is applied to:
  * Every photometric, depth, and normal training loss,
  * Gaussian point-cloud initialization, and
  * Held-out photometric & depth evaluation metrics.

---

## 4. Training Dataset Variants (COLMAP Format, No COLMAP SfM)

After Stage 2 produces the **1,016** clean fused poses (`transforms_fused_final_clean.json`) and calibrated depth scale (`s = 0.9725`), datasets are exported in COLMAP binary/text format (`cameras.bin`, `images.bin`, `points3D.bin`) with an **every-16th-frame held-out split** (952 train / 64 held-out views):

### A. RGB-D Dataset (`cir1_fused` / `cir1_fused_x10`)
Built by `experiments/20261125_cir1_fusedpose_methods/prepare.py`:
* **Point init:** Back-projects masked, undistorted D405 depth (scaled by `s = 0.9725`) through the fused poses into a coloured metric wall cloud (~150k points).
* **`x10` variant (`cir1_fused_x10`):** Multiplies all camera translations, point coordinates, and depth maps by `10×` for PGSR, whose `diff-plane-rasterization` kernel hard-culls geometry closer than `0.2` scene units (which would otherwise clip the entire vessel wall at `0.074 m`). Results are rescaled back by `0.1×` at evaluation.

### B. 100% RGB-D-Free LiDAR Dataset (`cir1_lidar` / `cir1_lidar_x10`)
Built by `experiments/20261129_cir1_depth_supervision_ablation/prepare_lidar_supervision.py` using **zero RealSense D405 depth anywhere**:
1. **Monocular radial offset calibration (`dz_cam_lidar`):** Because visual BA leaves a constant ~18.9 mm radial offset between the Livox wall and camera wall unconstrained (depth scale vs. lever arm), we triangulate SIFT matches across 32 undistorted frame pairs (rejecting zero-disparity LED glare with `disp > 25 px`) using the fused poses and align the LiDAR cloud's radial offset purely from monocular RGB.
2. **3D LiDAR wall denoising:** Filters `cloud_registered.ply` to the camera corridor and applies a local 3D plane/median filter (`r = 15 mm`) to suppress single-beam Livox range scatter, producing **68,664** denoised wall init points coloured from undistorted RGB.
3. **Sparse per-frame LiDAR depth maps (`depth_lidar/`):** Projects the denoised LiDAR wall cloud into each camera frame as `uint16` `0.1 mm` PNGs (**~1,266 sparse valid pixels/frame**, diagnostic MAE `1.85 mm` vs. D405).

---

## 5. Code Reference

| Script | Role |
| :--- | :--- |
| `extract_bag_images.py` / `preprocess/scripts/extract_images_fast.py` | Export RGB + aligned depth frames from ROS 2 bags |
| `preprocess/scripts/run_fast_lio_offline.sh` | Run offline FAST-LIO2 in Apptainer (`odometry.csv`, `cloud_registered.ply`) |
| `experiments/20261125_cir1_fused_pose_3dgs/prepare_data.py` | Undistort RGB/depth, build `mask_robot_undistorted.png` |
| `experiments/20261125_cir1_fusedpose_methods/prepare.py` | Export COLMAP-format `cir1_fused` and `cir1_fused_x10` datasets |
| `experiments/20261129_cir1_depth_supervision_ablation/prepare_lidar_supervision.py` | Build 100% RGB-D-free `cir1_lidar` / `cir1_lidar_x10` datasets from Livox LiDAR |
