import sys
import os
import json
from pathlib import Path
import numpy as np

# Add preprocess scripts to path
sys.path.append(str(Path(__file__).resolve().parents[2] / "preprocess" / "scripts"))
from export_to_colmap import export_to_colmap

exp_dir = Path(__file__).resolve().parent
src_transforms = Path("/ist-nas/users/pratchp/projects/robotics/experiments/20261122_camera_extrinsic_poseopt/data_standoff/transforms.json")
src_ply = Path("/ist-nas/users/pratchp/projects/robotics/experiments/20261028_baseline_3dgs_longdefect/initial_points.ply")
images_dir = Path("/ist-nas/users/pratchp/projects/robotics/preprocess/output/images/longdefect1")

# 1. Symlink images
img_link = exp_dir / "images"
if not img_link.exists():
    img_link.symlink_to(images_dir)
    print(f"Created symlink: {img_link} -> {images_dir}")

# 2. Filter initial points to forward corridor
print("Filtering initial LiDAR points to forward corridor [X in -0.2..1.8, Y in -0.5..0.5, Z in -0.05..0.20]...")
pts = []
with open(src_ply, "r") as f:
    header = True
    for line in f:
        if header:
            if line.strip() == "end_header":
                header = False
            continue
        parts = line.split()
        if len(parts) >= 3:
            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
            if -0.2 <= x <= 1.8 and -0.5 <= y <= 0.5 and -0.05 <= z <= 0.20:
                pts.append([x, y, z])

pts = np.array(pts)
print(f"Filtered {len(pts)} corridor points from raw LiDAR map.")

corridor_ply = exp_dir / "initial_points_corridor.ply"
with open(corridor_ply, "w") as f:
    f.write("ply\nformat ascii 1.0\n")
    f.write(f"element vertex {len(pts)}\n")
    f.write("property float x\nproperty float y\nproperty float z\n")
    f.write("end_header\n")
    for p in pts:
        f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
print(f"Saved corridor pointcloud to {corridor_ply}")

# 3. Filter transforms to forward pass (552 frames)
with open(src_transforms, "r") as f:
    data = json.load(f)

# Keep first 552 frames
forward_frames = data["frames"][:552]
# Fix relative paths to point to images_dir
for f in forward_frames:
    img_name = Path(f["file_path"]).name
    f["file_path"] = f"images/{img_name}"

data["frames"] = forward_frames

dataset_dir = exp_dir / "data_forward"
dataset_dir.mkdir(parents=True, exist_ok=True)
forward_json = dataset_dir / "transforms.json"
with open(forward_json, "w") as f:
    json.dump(data, f, indent=2)
print(f"Saved forward transforms ({len(forward_frames)} frames) to {forward_json}")

# Symlink images inside dataset_dir
if not (dataset_dir / "images").exists():
    (dataset_dir / "images").symlink_to(images_dir)

# 4. Export to COLMAP sparse/0
sparse_dir = dataset_dir / "sparse" / "0"
export_to_colmap(str(forward_json), str(sparse_dir), str(corridor_ply))
print("COLMAP export complete!")
