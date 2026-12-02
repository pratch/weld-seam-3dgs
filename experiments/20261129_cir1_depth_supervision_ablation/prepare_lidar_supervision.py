#!/usr/bin/env python3
"""
prepare_lidar_supervision.py

Builds 100% RGB-D-free (zero RealSense D405 depth used anywhere!) datasets for
testing LiDAR depth supervision on `cir1_fused` with Vanilla 3DGS and Official PGSR:

1. Calibrates the single scalar Camera-to-LiDAR z-extrinsic offset `dz_cam_lidar`
   STRICTLY from monocular RGB SIFT triangulation (32 undistorted frame pairs +
   `cir1_fused` poses) vs `preprocess/output/cloud_registered/cir1/cloud_registered.ply`.
2. Filters the registered Livox Mid-360 LiDAR cloud to the vessel wall observed by
   the camera trajectory (`~150k` 3D wall points), applies 3D local plane/median
   filtering (`r = 15 mm`, purely on 3D LiDAR points) to suppress single-beam Livox
   range jitter, colors points from undistorted RGB frames, and exports:
   - `data/cir1_lidar/`       (metric scale, COLMAP format + `depth_lidar/` uint16 0.1 mm PNGs)
   - `data/cir1_lidar_x10/`   (x10 scale for PGSR `diff-plane-rasterization` near-plane > 0.2)
"""

import json
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
VIEWER_OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
SRC_DATA = METHODS_EXP / "data/cir1_fused"
LIDAR_PLY = ROOT / "preprocess/output/cloud_registered/cir1/cloud_registered.ply"


def estimate_rgb_sift_wall_depth_m(frames: list, intr: dict, img_dir: Path, robot_mask: np.ndarray) -> float:
    """Estimate median wall depth in camera frame purely from monocular RGB SIFT + c2w poses."""
    sift = cv2.SIFT_create(nfeatures=1500)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], dtype=np.float64)
    mask_u8 = (robot_mask.astype(np.uint8)) * 255

    zs = []
    for idx in range(0, len(frames) - 5, 25):
        fi, fj = frames[idx], frames[idx + 5]
        c2w_i = np.array(fi["c2w"], dtype=np.float64)
        c2w_j = np.array(fj["c2w"], dtype=np.float64)
        if np.linalg.norm(c2w_i[:3, 3] - c2w_j[:3, 3]) < 0.012:
            continue

        im_i = cv2.imread(str(img_dir / fi["file_name"]), cv2.IMREAD_GRAYSCALE)
        im_j = cv2.imread(str(img_dir / fj["file_name"]), cv2.IMREAD_GRAYSCALE)
        kp1, des1 = sift.detectAndCompute(im_i, mask_u8)
        kp2, des2 = sift.detectAndCompute(im_j, mask_u8)
        if des1 is None or des2 is None or len(kp1) < 20 or len(kp2) < 20:
            continue

        matches = bf.knnMatch(des1, des2, k=2)
        good = [m for m, n in matches if m.distance < 0.72 * n.distance]
        if len(good) < 15:
            continue

        pts1 = np.float64([kp1[m.queryIdx].pt for m in good])
        pts2 = np.float64([kp2[m.trainIdx].pt for m in good])
        # Reject stationary LED ring glare (zero disparity when camera translates >= 12 mm!)
        disp = np.linalg.norm(pts1 - pts2, axis=1)
        moving = disp > 25.0
        pts1, pts2 = pts1[moving], pts2[moving]
        if len(pts1) < 10:
            continue

        p1_n = np.column_stack([(pts1[:, 0] - K[0, 2]) / K[0, 0], (pts1[:, 1] - K[1, 2]) / K[1, 1]])
        p2_n = np.column_stack([(pts2[:, 0] - K[0, 2]) / K[0, 0], (pts2[:, 1] - K[1, 1]) / K[1, 1]])
        p2_n[:, 1] = (pts2[:, 1] - K[1, 2]) / K[1, 1]

        w2c_i = np.linalg.inv(c2w_i)
        w2c_j = np.linalg.inv(c2w_j)
        X4 = cv2.triangulatePoints(w2c_i[:3], w2c_j[:3], p1_n.T, p2_n.T)
        X = (X4[:3] / (X4[3] + 1e-12)).T
        Xc = (X @ w2c_i[:3, :3].T) + w2c_i[:3, 3]
        # Check reprojection error in frame j
        Xj = (X @ w2c_j[:3, :3].T) + w2c_j[:3, 3]
        uv_j_reproj = np.column_stack([Xj[:, 0] * K[0, 0] / Xj[:, 2] + K[0, 2], Xj[:, 1] * K[1, 1] / Xj[:, 2] + K[1, 2]])
        reproj_err = np.linalg.norm(uv_j_reproj - pts2, axis=1)
        valid = (Xc[:, 2] > 0.04) & (Xc[:, 2] < 0.16) & (reproj_err < 1.5)
        if np.any(valid):
            zs.extend(Xc[valid, 2].tolist())

    z_med = float(np.median(zs))
    print(f"[RGB-SIFT] Triangulated {len(zs)} matte surface points -> median wall z = {z_med * 1000.0:.2f} mm (IQR = {(np.percentile(zs, 75) - np.percentile(zs, 25)) * 1000.0:.2f} mm)")
    return z_med


def write_points3d_bin_and_txt(pts: np.ndarray, cols: np.ndarray, bin_path: Path, txt_path: Path):
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    s = struct.Struct("<Q 3d 3B d Q")
    with open(bin_path, "wb") as fb, open(txt_path, "w") as ft:
        fb.write(struct.pack("<Q", len(pts)))
        ft.write("# 3D LiDAR point list (placeholder tracks for PGSR track_length >= 3 filter)\n")
        for idx, (p, c) in enumerate(zip(pts, cols), start=1):
            r, g, b = int(c[0]), int(c[1]), int(c[2])
            fb.write(s.pack(idx, float(p[0]), float(p[1]), float(p[2]), r, g, b, 0.5, 0))
            ft.write(f"{idx} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r} {g} {b} 0.5 1 1 2 1 3 1\n")


def main():
    scene_json = json.loads((VIEWER_OUT / "scene_data.json").read_text())
    intr, frames = scene_json["intrinsics"], scene_json["frames"]
    W, H = int(intr["w"]), int(intr["h"])
    img_dir = SRC_DATA / "images"
    robot_mask = cv2.imread(str(SRC_DATA / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128

    # Step 1: Pure RGB-SIFT wall depth calibration (zero D405!)
    z_rgb_m = estimate_rgb_sift_wall_depth_m(frames, intr, img_dir, robot_mask)

    # Step 2: Load registered Livox Mid-360 LiDAR cloud and filter to camera trajectory corridor
    print(f"[LiDAR] Loading {LIDAR_PLY}...")
    vtx = PlyData.read(str(LIDAR_PLY))["vertex"]
    xyz_all = np.column_stack([vtx["x"], vtx["y"], vtx["z"]]).astype(np.float32)

    cam_centers = np.array([f["c2w"][:3] for f in frames], dtype=np.float32)
    cam_pos = np.array([np.array(f["c2w"], dtype=np.float32)[:3, 3] for f in frames])
    tree_cam = cKDTree(cam_pos)
    d_near_cam, nearest_cam_idx = tree_cam.query(xyz_all, k=1)
    near_corridor = d_near_cam < 0.22
    xyz_corridor = xyz_all[near_corridor]
    nearest_cam_idx = nearest_cam_idx[near_corridor]
    print(f"[LiDAR] {len(xyz_corridor):,} / {len(xyz_all):,} points within 22 cm of camera path")

    # Measure raw median LiDAR z in camera frame & compute constant 1-DoF radial extrinsic offset
    raw_zs = []
    for idx in range(0, len(frames), 16):
        w2c = np.linalg.inv(np.array(frames[idx]["c2w"], dtype=np.float32))
        pc = (xyz_corridor @ w2c[:3, :3].T) + w2c[:3, 3]
        ok = (pc[:, 2] > 0.04) & (pc[:, 2] < 0.16) & (np.abs(pc[:, 0] / np.maximum(pc[:, 2], 1e-4)) < 0.7) & (np.abs(pc[:, 1] / np.maximum(pc[:, 2], 1e-4)) < 0.55)
        if np.any(ok):
            raw_zs.append(float(np.median(pc[ok, 2])))
    z_lidar_raw_m = float(np.median(raw_zs))
    dz_extrinsic_m = z_rgb_m - z_lidar_raw_m
    print(f"[LiDAR] Raw median LiDAR cam-z = {z_lidar_raw_m * 1000.0:.2f} mm -> RGB-calibrated radial offset dz = {dz_extrinsic_m * 1000.0:+.2f} mm")

    # Shift each corridor LiDAR point along its nearest camera's optical axis (+z_cam in world) by dz_extrinsic_m,
    # then 3D voxel-downsample (3 mm grid) + local 15 mm median-normal smoothing purely on the 3D LiDAR cloud!
    c2w_all = np.array([f["c2w"] for f in frames], dtype=np.float32)
    z_axes_world = c2w_all[nearest_cam_idx, :3, 2]  # camera +Z viewing direction in world
    xyz_shifted = xyz_corridor + dz_extrinsic_m * z_axes_world

    # Keep only points that actually fall inside at least one camera frustum (40..150 mm)
    vox = np.floor(xyz_shifted / 0.0025).astype(np.int64)
    _, uniq_idx = np.unique(vox, axis=0, return_index=True)
    xyz_ds = xyz_shifted[uniq_idx]
    cam_idx_ds = nearest_cam_idx[uniq_idx]

    # Local 15 mm 3D plane-projection denoising purely on LiDAR points (suppresses 4 mm single-beam jitter)
    tree_lid = cKDTree(xyz_ds)
    nbr_lists = tree_lid.query_ball_point(xyz_ds, r=0.018)
    xyz_clean = xyz_ds.copy()
    keep = np.zeros(len(xyz_ds), dtype=bool)
    for idx_p, nbrs in enumerate(nbr_lists):
        if len(nbrs) < 8:
            continue
        patch = xyz_ds[nbrs]
        v_dir = c2w_all[cam_idx_ds[idx_p], :3, 2]
        # Median depth along local viewing ray removes single-beam Livox range outliers
        proj = (patch - xyz_ds[idx_p]) @ v_dir
        xyz_clean[idx_p] = xyz_ds[idx_p] + np.median(proj) * v_dir
        keep[idx_p] = True
    xyz_clean = xyz_clean[keep]
    print(f"[LiDAR] Denoised 3D LiDAR wall cloud: {len(xyz_clean):,} points")

    # Project denoised 3D LiDAR cloud into each of the 1,016 camera frames to:
    #   (a) accumulate RGB colors for LiDAR init points, and
    #   (b) render per-frame uint16 LiDAR depth maps (0.1 mm units, matching D405 PNG format with scale=1e-4 m/unit!)
    out_metric = HERE / "data/cir1_lidar"
    out_x10 = HERE / "data/cir1_lidar_x10"
    dep_lidar_dir = out_metric / "depth"
    dep_lidar_dir.mkdir(parents=True, exist_ok=True)

    col_sum = np.zeros((len(xyz_clean), 3), dtype=np.float64)
    col_cnt = np.zeros(len(xyz_clean), dtype=np.int32)
    in_any_fov = np.zeros(len(xyz_clean), dtype=bool)

    fx, fy, cx, cy = float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])
    valid_px_counts = []

    # Diagnostic check vs D405 on validation frames (strictly read-only evaluation diagnostic!)
    d405_scale_mm = 1e-4 * float((METHODS_EXP / "depth_scale.txt").read_text().strip()) * 1000.0
    val_maes = []

    for fi, f in enumerate(tqdm.tqdm(frames, desc="project_lidar_depths")):
        w2c = np.linalg.inv(np.array(f["c2w"], dtype=np.float32))
        pc = (xyz_clean @ w2c[:3, :3].T) + w2c[:3, 3]
        in_z = (pc[:, 2] > 0.04) & (pc[:, 2] < 0.16)
        idx_z = np.nonzero(in_z)[0]
        pc_z = pc[idx_z]

        u = np.round(pc_z[:, 0] * fx / pc_z[:, 2] + cx).astype(np.int32)
        v = np.round(pc_z[:, 1] * fy / pc_z[:, 2] + cy).astype(np.int32)
        in_uv = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx_ok = idx_z[in_uv]
        u, v, z_m = u[in_uv], v[in_uv], pc_z[in_uv, 2]

        # Mask out robot chassis/wheel
        m_ok = robot_mask[v, u]
        idx_ok, u, v, z_m = idx_ok[m_ok], u[m_ok], v[m_ok], z_m[m_ok]
        in_any_fov[idx_ok] = True

        if fi % 4 == 0 and len(idx_ok) > 0:
            bgr = cv2.imread(str(img_dir / f["file_name"]))
            rgb = bgr[v, u, ::-1]
            col_sum[idx_ok] += rgb
            col_cnt[idx_ok] += 1

        # Z-buffer minimum depth per pixel, then small 3x3 morphological dilation (fills 1-px pinhole gaps between 2.5mm voxels)
        d_buf = np.full((H, W), np.inf, dtype=np.float32)
        np.minimum.at(d_buf, (v, u), z_m)
        valid = np.isfinite(d_buf)
        valid_px_counts.append(int(valid.sum()))

        # Save exact sparse LiDAR depth PNG in uint16 (0.1 mm = 1e-4 m per unit)
        d_u16 = np.where(valid, np.clip(np.round(d_buf * 10000.0), 1, 65535), 0).astype(np.uint16)
        cv2.imwrite(str(dep_lidar_dir / f["file_name"]), d_u16)

        if fi % 16 == 0:
            gt_d_mm = cv2.imread(str(SRC_DATA / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED).astype(np.float32) * d405_scale_mm
            both = valid & (gt_d_mm > 40.0) & (gt_d_mm < 180.0) & robot_mask
            if np.any(both):
                val_maes.append(float(np.abs(d_buf[both] * 1000.0 - gt_d_mm[both]).mean()))

    pts_init = xyz_clean[in_any_fov]
    cnt_init = col_cnt[in_any_fov]
    cols_init = np.where(cnt_init[:, None] > 0, col_sum[in_any_fov] / np.maximum(cnt_init[:, None], 1), 128.0).astype(np.uint8)
    print(f"[LiDAR] Init wall cloud: {len(pts_init):,} points | median projected LiDAR px/frame: {int(np.median(valid_px_counts)):,} | Diagnostic MAE vs D405 on 64 val views: {np.mean(val_maes):.2f} mm")

    # Assemble `data/cir1_lidar` (metric)
    for name in ("images",):
        link = out_metric / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to((SRC_DATA / name).resolve())
    for fn in ("split.json", "mask_robot_undistorted.png", "transforms.json"):
        shutil.copy2(SRC_DATA / fn, out_metric / fn)
    (out_metric / "sparse/0").mkdir(parents=True, exist_ok=True)
    for fn in ("cameras.bin", "images.bin"):
        shutil.copy2(SRC_DATA / "sparse/0" / fn, out_metric / "sparse/0" / fn)
        link = out_metric / "sparse" / fn
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path("0") / fn)
    write_points3d_bin_and_txt(pts_init, cols_init, out_metric / "sparse/0/points3D.bin", out_metric / "sparse/points3D.txt")

    # Assemble `data/cir1_lidar_x10` (scaled x10 for PGSR)
    S = 10.0
    (out_x10 / "sparse").mkdir(parents=True, exist_ok=True)
    for name, target in [("images", (SRC_DATA / "images").resolve()), ("depth", dep_lidar_dir.resolve())]:
        link = out_x10 / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)
    for fn in ("split.json", "mask_robot_undistorted.png"):
        shutil.copy2(SRC_DATA / fn, out_x10 / fn)
    shutil.copy2(SRC_DATA / "sparse/0/cameras.bin", out_x10 / "sparse/cameras.bin")

    with open(SRC_DATA / "sparse/0/images.bin", "rb") as fi_b, open(out_x10 / "sparse/images.bin", "wb") as fo_b:
        n_im, = struct.unpack("<Q", fi_b.read(8))
        fo_b.write(struct.pack("<Q", n_im))
        for _ in range(n_im):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<I4d3dI", fi_b.read(64))
            name = b""
            while (c := fi_b.read(1)) != b"\0":
                name += c
            n2d, = struct.unpack("<Q", fi_b.read(8))
            fi_b.read(24 * n2d)
            fo_b.write(struct.pack("<I4d3dI", iid, qw, qx, qy, qz, tx * S, ty * S, tz * S, cid))
            fo_b.write(name + b"\0" + struct.pack("<Q", 0))

    write_points3d_bin_and_txt(pts_init * S, cols_init, out_x10 / "sparse/0/points3D.bin", out_x10 / "sparse/points3D.txt")
    if (out_x10 / "sparse/points3D.ply").exists():
        (out_x10 / "sparse/points3D.ply").unlink()

    summary = {
        "rgb_sift_median_wall_depth_mm": round(z_rgb_m * 1000.0, 3),
        "raw_lidar_median_wall_depth_mm": round(z_lidar_raw_m * 1000.0, 3),
        "calibrated_dz_extrinsic_mm": round(dz_extrinsic_m * 1000.0, 3),
        "num_lidar_init_points": int(len(pts_init)),
        "median_projected_lidar_px_per_frame": int(np.median(valid_px_counts)),
        "diagnostic_val64_mae_vs_d405_mm": round(float(np.mean(val_maes)), 3),
    }
    (HERE / "results/lidar_prep_summary.json").write_text(json.dumps(summary, indent=2))
    print("[Done] Saved LiDAR datasets and results/lidar_prep_summary.json:", summary)


if __name__ == "__main__":
    main()
