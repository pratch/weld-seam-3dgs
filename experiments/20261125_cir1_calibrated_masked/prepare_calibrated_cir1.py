#!/usr/bin/env python3
"""
prepare_calibrated_cir1.py

Prepares the hand-eye calibrated cir1 dataset for 3DGS:
1. Applies the calibrated OpenCV camera-to-body rotation R_cv_to_body:
     X_cam (Right)   = -Y_body
     Y_cam (Down)    = -X_body
     Z_cam (Forward) = -Z_body
   fixing the 90-deg rotation bug in align_poses_to_3dgs.py.
2. Back-projects synchronized D405 metric depth (0.1 mm -> meters) using the
   calibrated poses, filtering out robot chassis and saturated glare pixels.
3. Exports COLMAP sparse binary model (cameras.bin, images.bin, points3D.bin).
"""

import sys
import shutil
import json
from pathlib import Path
import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR / "preprocess" / "scripts"))
from export_to_colmap import export_to_colmap


R_CV_TO_BODY = np.array([
    [ 0.0, -1.0,  0.0, 0.0],
    [ 1.0,  0.0,  0.0, 0.0],
    [ 0.0,  0.0,  1.0, 0.0],
    [ 0.0,  0.0,  0.0, 1.0],
], dtype=np.float64)


def create_ply_file(points: np.ndarray, colors: np.ndarray, out_ply_path: Path):
    num_points = len(points)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {num_points}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    with open(out_ply_path, "w") as f:
        f.write(header)
        for i in range(num_points):
            p = points[i]
            c = colors[i]
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
    print(f"Wrote {num_points} points to {out_ply_path}")


def main():
    exp_dir = Path(__file__).resolve().parent
    data_dir = exp_dir / "data_cir1_cal"
    data_dir.mkdir(parents=True, exist_ok=True)

    raw_transforms = ROOT_DIR / "preprocess" / "output" / "odometry" / "cir1" / "transforms.json"
    images_dir = ROOT_DIR / "preprocess" / "output" / "images" / "cir1"
    depth_dir = ROOT_DIR / "preprocess" / "output" / "depth" / "cir1"
    mask_path = ROOT_DIR / "experiments" / "20261124_cir1_sunfaded_3dgs" / "static_chassis_mask.png"

    # Symlinks
    for name, target in [("images", images_dir), ("depth", depth_dir)]:
        link = data_dir / name
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(target)

    # Apply R_cv_to_body to every transform_matrix
    with open(raw_transforms, "r") as f:
        meta = json.load(f)

    for frame in meta["frames"]:
        T_body_w = np.array(frame["transform_matrix"], dtype=np.float64)
        T_cam_w = T_body_w @ R_CV_TO_BODY
        frame["transform_matrix"] = T_cam_w.tolist()

    cal_json = data_dir / "transforms.json"
    with open(cal_json, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved hand-eye calibrated transforms.json ({len(meta['frames'])} frames) -> {cal_json}")

    # Build clean D405 metric point cloud using calibrated poses (no glare, no chassis)
    fx, fy, cx, cy = meta["fl_x"], meta["fl_y"], meta["cx"], meta["cy"]
    c_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 128

    all_pts, all_rgbs = [], []
    sample_frames = meta["frames"][::4]
    pts_per_frame = 600

    for f in sample_frames:
        c2w = np.array(f["transform_matrix"], dtype=np.float64)
        img_name = Path(f["file_path"]).name
        rgb_file = images_dir / img_name
        depth_file = depth_dir / img_name
        if not rgb_file.exists() or not depth_file.exists():
            continue

        rgb = cv2.imread(str(rgb_file))
        depth_raw = cv2.imread(str(depth_file), cv2.IMREAD_UNCHANGED)
        depth_m = depth_raw.astype(np.float32) * 0.0001

        not_glare = rgb.max(axis=-1) < 225
        valid = (depth_m > 0.04) & (depth_m < 0.18) & c_mask & not_glare
        v_idx, u_idx = np.where(valid)
        if len(v_idx) < pts_per_frame:
            continue

        choice = np.random.choice(len(v_idx), pts_per_frame, replace=False)
        u_s, v_s = u_idx[choice], v_idx[choice]
        z_s = depth_m[v_s, u_s]
        x_s = (u_s - cx) * z_s / fx
        y_s = (v_s - cy) * z_s / fy

        pts_cam = np.stack([x_s, y_s, z_s, np.ones_like(z_s)], axis=1)
        pts_w = (c2w @ pts_cam.T).T[:, :3]
        rgbs = rgb[v_s, u_s, ::-1]

        all_pts.append(pts_w)
        all_rgbs.append(rgbs)

    all_pts = np.vstack(all_pts)
    all_rgbs = np.vstack(all_rgbs)
    ply_path = data_dir / "initial_points_d405_cal.ply"
    create_ply_file(all_pts, all_rgbs, ply_path)

    sparse_dir = data_dir / "sparse" / "0"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    export_to_colmap(str(cal_json), str(sparse_dir), str(ply_path))
    print(f"Exported calibrated COLMAP sparse model to {sparse_dir}")


if __name__ == "__main__":
    main()
