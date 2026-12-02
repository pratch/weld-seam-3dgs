#!/usr/bin/env python3
"""Generate Retinex illumination-flattened dataset for HERO 2.1 inspection frames."""
import os
import json
import glob
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from tqdm import tqdm

def process_frame(src_path, dst_path):
    img = cv2.imread(str(src_path))
    if img is None:
        return
    img_f = img.astype(float)
    # Estimate smooth flashlight spotlight profile
    beam = cv2.GaussianBlur(img_f, (121, 121), 40)
    mean_val = np.mean(beam)
    # Divide out smooth illumination gradient
    flat = (img_f / (beam + 1e-3)) * mean_val
    flat = np.clip(flat, 0, 255).astype(np.uint8)
    cv2.imwrite(str(dst_path), flat)

def main():
    base_dir = Path("experiments/20261123_masking_highlight_ablation")
    out_dir = base_dir / "data_forward_retinex"
    out_images = out_dir / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    
    src_data = base_dir / "data_forward"
    with open(src_data / "transforms.json") as f:
        meta = json.load(f)
    
    tasks = []
    for fr in meta["frames"]:
        rel_path = fr["file_path"] # e.g. "images/frame_00029_225861152640.png"
        src_file = src_data / rel_path
        dst_file = out_dir / rel_path
        tasks.append((src_file, dst_file))
    
    print(f"Generating Retinex flattened frames for {len(tasks)} images...")
    with ProcessPoolExecutor(max_workers=8) as ex:
        futures = [ex.submit(process_frame, s, d) for s, d in tasks]
        for f in tqdm(futures):
            f.result()
            
    # Copy transforms.json and symlink sparse
    with open(out_dir / "transforms.json", "w") as f:
        json.dump(meta, f, indent=2)
    os.symlink(str(src_data.resolve() / "sparse"), str(out_dir / "sparse"))
    print("Done! Retinex dataset ready at", out_dir)

if __name__ == "__main__":
    main()
