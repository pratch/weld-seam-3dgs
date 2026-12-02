#!/usr/bin/env python3
"""
prepare_depth_cir1.py

Prepares cir1 dataset specifically for Depth-Supervised 3DGS:
1. Samples synchronized D405 RGB-D frames across the entire 7.35m trajectory.
2. Back-projects valid depth pixels into metric 3D space to construct initial_points_d405.ply.
3. Exports clean COLMAP binary representation (cameras.bin, images.bin, points3D.bin).
4. Symlinks images and depth maps into data_cir1_depth.
"""

import sys
import os
import shutil
import json
from pathlib import Path
import cv2
import numpy as np

root_dir = Path(__file__).resolve().parents[2]
sys.path.append(str(root_dir / "preprocess" / "scripts"))
from export_to_colmap import export_to_colmap


def create_ply_file(points: np.ndarray, colors: np.ndarray, out_ply_path: Path):
    """Write binary or ASCII PLY point cloud with RGB."""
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
    data_dir = exp_dir / "data_cir1_depth"
    data_dir.mkdir(parents=True, exist_ok=True)

    transforms_json = root_dir / "preprocess" / "output" / "odometry" / "cir1" / "transforms.json"
    images_dir = root_dir / "preprocess" / "output" / "images" / "cir1"
    depth_dir = root_dir / "preprocess" / "output" / "depth" / "cir1"
    mask_path = exp_dir / "static_chassis_mask.png"

    print("==========================================================")
    print(" Preparing D405 Depth-Supervised cir1 Dataset             ")
    print(f" Target: {data_dir}")
    print("==========================================================")

    # 1. Symlinks
    img_link = data_dir / "images"
    if img_link.exists() or img_link.is_symlink():
        img_link.unlink()
    img_link.symlink_to(images_dir)

    depth_link = data_dir / "depth"
    if depth_link.exists() or depth_link.is_symlink():
        depth_link.unlink()
    depth_link.symlink_to(depth_dir)

    # 2. Copy transforms.json
    dest_json = data_dir / "transforms.json"
    shutil.copy2(transforms_json, dest_json)

    # 3. Load camera params
    with open(transforms_json, "r") as f:
        meta = json.load(f)
    fx = meta["fl_x"]
    fy = meta["fl_y"]
    cx = meta["cx"]
    cy = meta["cy"]
    frames = meta["frames"]

    c_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 128

    # 4. Sample RGB-D point cloud from D405
    all_pts = []
    all_rgbs = []
    sample_frames = frames[::4] # Sample every 4th frame (approx 297 frames)
    pts_per_frame = 500

    print(f"Sampling {len(sample_frames)} frames ({pts_per_frame} points/frame) from D405 depth...")
    for f in sample_frames:
        c2w = np.array(f["transform_matrix"])
        img_name = Path(f["file_path"]).name
        rgb_file = images_dir / img_name
        depth_file = depth_dir / img_name

        if not rgb_file.exists() or not depth_file.exists():
            continue

        rgb = cv2.imread(str(rgb_file))
        depth_raw = cv2.imread(str(depth_file), cv2.IMREAD_UNCHANGED)
        depth_m = depth_raw.astype(np.float32) * 0.0001 # 0.1 mm -> meters

        valid = (depth_m > 0.04) & (depth_m < 0.18) & c_mask
        v_idx, u_idx = np.where(valid)
        if len(v_idx) < pts_per_frame:
            continue

        choice = np.random.choice(len(v_idx), pts_per_frame, replace=False)
        u_s = u_idx[choice]
        v_s = v_idx[choice]
        z_s = depth_m[v_s, u_s]
        x_s = (u_s - cx) * z_s / fx
        y_s = (v_s - cy) * z_s / fy

        pts_cam = np.stack([x_s, y_s, z_s, np.ones_like(z_s)], axis=1)
        pts_w = (c2w @ pts_cam.T).T[:, :3]
        rgbs = rgb[v_s, u_s, ::-1] # BGR to RGB

        all_pts.append(pts_w)
        all_rgbs.append(rgbs)

    all_pts = np.vstack(all_pts)
    all_rgbs = np.vstack(all_rgbs)

    ply_path = data_dir / "initial_points_d405.ply"
    create_ply_file(all_pts, all_rgbs, ply_path)

    # 5. Export to COLMAP binary representation
    sparse_dir = data_dir / "sparse" / "0"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    export_to_colmap(str(dest_json), str(sparse_dir), str(ply_path))
    print(f"COLMAP sparse model exported to: {sparse_dir}")
    print("Done preparing D405 depth dataset!")


if __name__ == "__main__":
    main()
