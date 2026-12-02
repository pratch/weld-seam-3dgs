#!/usr/bin/env python3
"""
Prepare cir1 dataset for 3DGS training:
- Sets up data directory: experiments/20261124_cir1_sunfaded_3dgs/data_cir1
- Symlinks extracted images
- Converts transforms.json and cloud_registered.ply to COLMAP sparse representation
"""

import sys
import os
import shutil
from pathlib import Path

# Add preprocess scripts to path
root_dir = Path(__file__).resolve().parents[2]
sys.path.append(str(root_dir / "preprocess" / "scripts"))
from export_to_colmap import export_to_colmap

def main():
    exp_dir = Path(__file__).resolve().parent
    data_cir1 = exp_dir / "data_cir1"
    data_cir1.mkdir(parents=True, exist_ok=True)
    
    images_dir = root_dir / "preprocess" / "output" / "images" / "cir1"
    transforms_json = root_dir / "preprocess" / "output" / "odometry" / "cir1" / "transforms.json"
    cloud_ply = root_dir / "preprocess" / "output" / "cloud_registered" / "cir1" / "cloud_registered.ply"
    chassis_mask = root_dir / "experiments" / "20261123_masking_highlight_ablation" / "static_chassis_mask.png"
    
    print("--- Preparing cir1 3DGS Dataset ---")
    print(f"Images Dir:      {images_dir}")
    print(f"Transforms JSON: {transforms_json}")
    print(f"Cloud PLY:       {cloud_ply}")
    
    # 1. Symlink images
    img_link = data_cir1 / "images"
    if img_link.exists() or img_link.is_symlink():
        img_link.unlink()
    img_link.symlink_to(images_dir)
    print(f"Symlinked images: {img_link} -> {images_dir}")
    
    # 2. Copy transforms.json
    dest_json = data_cir1 / "transforms.json"
    shutil.copy2(transforms_json, dest_json)
    print(f"Copied transforms.json to {dest_json}")
    
    # 3. Copy chassis mask
    dest_mask = exp_dir / "static_chassis_mask.png"
    if chassis_mask.exists() and not dest_mask.exists():
        shutil.copy2(chassis_mask, dest_mask)
        print(f"Copied chassis mask to {dest_mask}")
        
    # 4. Export to COLMAP binary format for Parser
    sparse_dir = data_cir1 / "sparse" / "0"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    export_to_colmap(str(dest_json), str(sparse_dir), str(cloud_ply))
    print(f"Exported COLMAP sparse model to {sparse_dir}")

if __name__ == "__main__":
    main()
