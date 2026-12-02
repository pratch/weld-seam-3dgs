# Preprocessing Pipeline: FAST-LIO2 Odometry & Sensor Alignment for 3DGS

This folder houses the complete offline SLAM and sensor preprocessing pipeline for the **HERO 2.1** robotics inspection dataset. It processes raw Livox Mid-360 LiDAR + IMU streams using **FAST-LIO2** to produce drift-free, 6-DoF metric camera trajectories and registered point clouds for Gaussian Splatting (3DGS).

---

## 1. Directory Structure

```text
preprocess/
├── README.md                      # Pipeline guide & documentation
├── config/
│   └── mid360_hero.yaml           # Tuned FAST-LIO2 config for Livox Mid-360 on HERO 2.1
├── scripts/
│   ├── run_fast_lio_offline.sh    # Automated runner (launches FAST-LIO2, plays bag, records outputs)
│   ├── export_odometry.py         # Converts recorded /Odometry to TUM & CSV trajectory formats
│   ├── align_poses_to_3dgs.py     # Interpolates poses to camera timestamps & outputs transforms.json
│   └── export_pcd_to_ply.py       # Converts registered PCD point clouds to PLY for 3DGS initialization
├── docker/
│   ├── Dockerfile                 # Self-contained ROS 2 Humble + FAST-LIO2 + Livox driver environment
│   └── docker-compose.yml         # One-command Docker execution setup
└── output/                        # Default output destination
    ├── odometry/                  # 6-DoF trajectories (TUM format, CSV, transforms.json)
    ├── cloud_registered/          # Global registered point clouds (.pcd, .ply)
    └── images/                    # Extracted synchronized RGB/depth frames
```

---

## 2. Environment Setup Options

FAST-LIO2 requires ROS 2 Humble, PCL, and `livox_ros_driver2`. Choose the option matching your system:

### Option A: Apptainer / Singularity (Recommended for IST-NAS)
Because `apptainer` is installed on the NAS and runs without `sudo` / root permissions:
```bash
# 1. Build or pull the ROS 2 Humble image
apptainer build fast_lio2.sif docker://osrf/ros:humble-desktop

# 2. Run an interactive shell inside the container with NAS mounted
apptainer shell --nv --bind /ist-nas:/ist-nas fast_lio2.sif
```

### Option B: Docker (Local Workstations)
If you have Docker daemon access:
```bash
cd preprocess/docker
docker compose build
docker compose run --rm fast_lio2
```

### Option C: Native ROS 2 Humble
If running on a system with native ROS 2 Humble installed:
```bash
# Clone and build FAST-LIO2 in your colcon workspace
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/Livox-SDK/livox_ros_driver2.git
git clone https://github.com/Ericsii/FAST_LIO_ROS2.git fast_lio
cd ~/ros2_ws && colcon build --symlink-install
source install/setup.bash
```

---

## 3. End-to-End Processing Workflow

### Step 1: Run FAST-LIO2 on the Bag File
Run the automated offline script on any bag file:
```bash
./preprocess/scripts/run_fast_lio_offline.sh \
    data/hero_map_bags/livox_record_longdefect119700101_000342 \
    longdefect1
```
This executes:
1. Launches the FAST-LIO2 node with [mid360_hero.yaml](file:///ist-nas/users/pratchp/projects/robotics/preprocess/config/mid360_hero.yaml).
2. Plays the Livox LiDAR (`/livox/lidar`) and IMU (`/livox/imu`) streams.
3. Records the resulting `/Odometry` and `/cloud_registered` topics into `preprocess/output/odometry/longdefect1/`.
4. Converts the odometry into standard TUM format (`trajectory_tum.txt`) and CSV (`odometry.csv`).

---

### Step 2: Extract RGB Video Frames
Extract synchronized RGB frames from the bag into the images folder:
```bash
python3 extract_bag_images.py \
    data/hero_map_bags/livox_record_longdefect119700101_000342 \
    /camera/color/image_raw \
    preprocess/output/images/longdefect1 \
    1000 1
```

---

### Step 3: Align Odometry Poses to Camera Frames (`transforms.json`)
> **Important:** Do **not** run `align_poses_to_3dgs.py` without `--extrinsic` and `--frame-times` (or without VO+LIO fusion). Calling it with default identity extrinsics and raw ROS header stamps introduces **>60 px** reprojection error (see Section 5 below).

Synchronize camera frames with FAST-LIO2 odometry using calibrated extrinsics and re-timed exposure timestamps (LIO-only option):
```bash
python3 preprocess/scripts/align_poses_to_3dgs.py \
    preprocess/output/images/cir1 \
    preprocess/output/odometry/cir1/odometry.csv \
    preprocess/output/odometry/cir1/transforms_calibX_lio.json \
    --extrinsic experiments/20261125_handeye_extrinsic_calib/extrinsic_final_cir1.json \
    --frame-times experiments/20261125_handeye_extrinsic_calib/frame_times_cir1.npz
```
For **sub-pixel (~1 px) weld-scale 3DGS**, use the fused VO+LIO bundle-adjusted poses (see Section 5) and undistorted images (`preprocess/output/images/cir1_undistorted`):
* `preprocess/output/odometry/cir1/transforms_fused_final.json` (all 1,185 valid frames with `pose_low_confidence` flags)
* `preprocess/output/odometry/cir1/transforms_fused_final_clean.json` (1,016 confident frames — **recommended default**)

The generated `transforms.json` contains:
- Exact camera intrinsics ($f_x, f_y, c_x, c_y$, resolution $640 \times 480$, `PINHOLE` after `plumb_bob` undistortion).
- Metric $4 \times 4$ OpenCV camera-to-world (`c2w`) transformation matrix for every frame.
- Direct drop-in compatibility with 3DGS frameworks (`gaussian-splatting`, `gsplat`, `nerfstudio`).

---

### Step 4: Convert Point Cloud Map for 3DGS Initialization
Convert the saved FAST-LIO registered `.pcd` point cloud into `.ply`:
```bash
python3 preprocess/scripts/export_pcd_to_ply.py \
    preprocess/output/cloud_registered/longdefect1/scans.pcd \
    preprocess/output/cloud_registered/longdefect1/initial_points.ply
```
This provides the **true metric sparse point cloud** used to initialize 3D Gaussian centers, eliminating the need for COLMAP point clouds!

---

## 4. Output Data Format Reference

| Output File | Format | Purpose |
|---|---|---|
| `odometry.csv` | CSV | Raw time-series position $[x,y,z]$, quaternion $[q_x,q_y,q_z,q_w]$, and velocities |
| `trajectory_tum.txt` | TUM ASCII | Standard format for trajectory evaluation (via `evo`) |
| `transforms.json` | JSON | Standard NeRF/3DGS format containing intrinsics & frame poses |
| `initial_points.ply` | PLY | Registered sparse 3D point cloud for 3D Gaussian initialization |
| `images/*.png` | PNG ($640 \times 480$) | Synchronized RGB inspection frames |

---

## 5. Camera Pose Calibration & Root-Cause Postmortem (`cir1`)

Early 3DGS, 2DGS, PGSR, and DarkGS runs on `cir1` collapsed into blurry fog whenever the robot moved. Data-driven calibration in [20261125_handeye_extrinsic_calib](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261125_handeye_extrinsic_calib/README.md) revealed **four stacked pose errors** (plus lens distortion) and reduced held-out forward↔return reprojection error from **63.6 px → 1.02 px median**:

### The Four Pose Bugs
1. **Wrong Camera-to-Body Extrinsic (`Identity` / 180° flipped):**
   * The ROS bag has no `/tf_static` and `/tf` is identity. Leaving `q_cam_body = [0, 0, 0, 1]` rotated camera motion ~90° off.
   * An intermediate `R_z` patch assumed a convex outer wall and mapped `Z_cam = +Z_body`, which was **166° off** on the rotation axis and wall normal (masked on 1-frame baselines because along-track flow barely changed).
   * **True geometry:** HERO 2.1 drives on the **inside (concave)** wall of the vessel. The nominal OpenCV camera-to-body mapping is `X_cam = -Y_body, Y_cam = -X_body, Z_cam = -Z_body` (`[[0,-1,0],[-1,0,0],[0,0,-1]]`), refined by `+2.18°` with lever arm `t_body_cam ≈ [+51.4, -12.5, -14.5] mm` (`extrinsic_final_cir1.json`).
2. **D405 `header.stamp` is Host Publish Time, Not Exposure Time:**
   * RealSense D405 exposes on a **15 Hz grid (`66.75 ms`)** and drops ~1 in 8 frames, while ROS `header.stamp` recorded receive time (`76 ± 1 ms`). After stride-2 extraction, real intervals alternated between 2 and 3 periods (`133 ms` vs `200 ms`, a 1.5× bimodal displacement jump) while stamps differed by only 3 ms — causing up to **±60 ms** error (`5–15 px`).
3. **FAST-LIO2 Local Jitter:**
   * FAST-LIO2 is globally drift-free but jitters locally (`±10–20 mm/s` at 10 Hz, with up to `105 mm` along-track spikes in 3 segments). At `77 mm` standoff, `1 mm ≈ 5 px`, so raw LIO cannot deliver sub-pixel poses without local visual fusion.
4. **Cross-Pass Drift & Lens Distortion:**
   * Without forward↔return loop closures and two-view depth residuals, forward and return passes disagreed by `4–10 mm`.
   * Raw images contain `plumb_bob` distortion (`~1–2 px` mid-radius, `~4 px` corners) while 3DGS assumed `PINHOLE`.

### How Each Bug Was Found & Fixed
1. **Wall Curvature (`wall_curvature.py`):** Quadratic fit to D405 depth along travel was concave in **120/120 frames** (radius `≈ 1.17 m`, matching the `1.135 m` FAST-LIO2 body circle), proving the robot drives inside the vessel.
2. **Three-Cue Rotation Solve (`solve_rotation.py`):** Kabsch alignment over three timing-independent cues (VO translation direction, VO rotation axis, and D405 depth-plane normal) agreed on `Z_cam = -Z_body` and cut forward/return rotation error from `2.5° → ~0.1°`.
3. **Viterbi Exposure Re-Timing (`retime_frames.py`):** Decoded integer 15 Hz period counts from the bimodal `1.0× / 1.5×` visual displacement ratios + stamp anchoring (`frame_times_cir1.npz`), flattening camera speed to `~49 mm/s`.
4. **Fused VO + LIO Bundle Adjustment with Loop Closures (`fuse_poses_lc.py`):** Jointly optimized poses and extrinsic using SIFT+homography matches (gaps 1–11), frame-$i$ & frame-$j$ D405 depth residuals, LIO rotation/position priors, and half of the cross-pass loop closures (holding out 126 pairs / 10,102 matches for blind validation).
5. **Undistortion & Quality Filtering:** Undistorted images/depth/masks (`cir1_undistorted`) and dropped 169 low-confidence frames (`transforms_fused_final_clean.json`).

### Verification & Downstream Impact
* **Held-out cross-pass reprojection:** `63.6 px` (original) / `71.8 px` (flipped `R_z`) → **`1.02 px` median** (`82% < 2 px`).
* **Controlled 3DGS ablation ([20261125_cir1_fused_pose_3dgs](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261125_cir1_fused_pose_3dgs/README.md)):** Vanilla 3DGS improved from `22.93 → 25.06 dB`, LPIPS `0.656 → 0.401`, and sharpness (`grad95` vs GT) `0.14 → 0.57` (4× sharper).
* **Multi-method re-evaluation ([20261125_cir1_fusedpose_methods](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261125_cir1_fusedpose_methods/README.md)):** Best appearance = Vanilla 3DGS (`25.05 dB`), best geometry = 2DGS-MCMC (`0.52 mm` held-out depth MAE), PGSR fixed via `×10` scene scaling (`1.45 mm` depth MAE).
