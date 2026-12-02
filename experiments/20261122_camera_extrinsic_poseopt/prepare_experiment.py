import sys
import os
import json
from pathlib import Path
import numpy as np

# Add preprocess scripts to path
sys.path.append(str(Path(__file__).resolve().parents[2] / "preprocess" / "scripts"))
from align_poses_to_3dgs import generate_transforms_json
from export_to_colmap import export_to_colmap

exp_dir = Path(__file__).resolve().parent
images_dir = Path("/ist-nas/users/pratchp/projects/robotics/preprocess/output/images/longdefect1")
odom_csv = Path("/ist-nas/users/pratchp/projects/robotics/preprocess/output/odometry/longdefect1/odometry.csv")
initial_ply = Path("/ist-nas/users/pratchp/projects/robotics/experiments/20261028_baseline_3dgs_longdefect/initial_points.ply")

# 1. Setup symlinks
img_link = exp_dir / "images"
if not img_link.exists():
    img_link.symlink_to(images_dir)
    print(f"Created symlink: {img_link} -> {images_dir}")

ply_dest = exp_dir / "initial_points.ply"
if not ply_dest.exists():
    import shutil
    shutil.copy2(initial_ply, ply_dest)
    print(f"Copied initial_points.ply to {ply_dest}")

# 2. Condition 1 & 3: Standoff calibrated dataset (t_z = +0.0061 m)
print("\n--- Generating Standoff Calibrated Dataset (t_z = +6.1mm) ---")
dir_standoff = exp_dir / "data_standoff"
dir_standoff.mkdir(parents=True, exist_ok=True)
transforms_standoff = dir_standoff / "transforms.json"
generate_transforms_json(
    images_dir_str=str(images_dir),
    odometry_csv_str=str(odom_csv),
    output_json_str=str(transforms_standoff),
    t_cam_body=(0.0, 0.0, 0.0061),
    q_cam_body=(0.0, 0.0, 0.0, 1.0)
)
export_to_colmap(str(transforms_standoff), str(dir_standoff / "sparse" / "0"), str(ply_dest))
if not (dir_standoff / "images").exists():
    (dir_standoff / "images").symlink_to(images_dir)

# 3. Condition 2: Identity dataset (t = [0,0,0])
print("\n--- Generating Identity Dataset (t = [0,0,0]) ---")
dir_identity = exp_dir / "data_identity"
dir_identity.mkdir(parents=True, exist_ok=True)
transforms_identity = dir_identity / "transforms.json"
generate_transforms_json(
    images_dir_str=str(images_dir),
    odometry_csv_str=str(odom_csv),
    output_json_str=str(transforms_identity),
    t_cam_body=(0.0, 0.0, 0.0),
    q_cam_body=(0.0, 0.0, 0.0, 1.0)
)
export_to_colmap(str(transforms_identity), str(dir_identity / "sparse" / "0"), str(ply_dest))
if not (dir_identity / "images").exists():
    (dir_identity / "images").symlink_to(images_dir)

print("\nExperiment datasets prepared successfully!")
