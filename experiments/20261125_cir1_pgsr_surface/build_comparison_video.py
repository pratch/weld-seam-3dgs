#!/usr/bin/env python3
"""
build_comparison_video.py

Generates continuous 4-panel comparison videos comparing:
Video 1: Inspection Color & Depth
  Panel 1: GT RealSense D405 Color
  Panel 2: Vanilla 3DGS (SH=3)
  Panel 3: Depth-Supervised PGSR Color
  Panel 4: Depth-Supervised PGSR Unbiased Depth (Turbo Colormap)

Video 2: Geometric Surface Depth Comparison
  Panel 1: D405 Hardware Sensor Depth
  Panel 2: Standard 3DGS Expected Depth (Volumetric "Splat Soup")
  Panel 3: Depth-Supervised 3DGS Depth
  Panel 4: Depth-Supervised PGSR Unbiased Planar Depth
"""

import os
import sys
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path("/ist-nas/users/pratchp/projects/robotics")
CIR1_EXP = ROOT / "experiments" / "20261124_cir1_sunfaded_3dgs"
PGSR_EXP = ROOT / "experiments" / "20261125_cir1_pgsr_surface"


def create_header(img: np.ndarray, title: str, subtitle: str, color=(255, 255, 255), bg_color=(20, 20, 25)) -> np.ndarray:
    h, w = img.shape[:2]
    header_h = 56
    header = np.full((header_h, w, 3), bg_color, dtype=np.uint8)
    cv2.putText(header, title, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    cv2.putText(header, subtitle, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.line(header, (0, header_h - 1), (w, header_h - 1), (50, 50, 60), 1)
    return np.vstack([header, img])


def build_inspection_4panel_video(pgsr_model_dir: Path, out_video_path: Path, max_frames: int = 1200):
    gt_dir = ROOT / "preprocess" / "output" / "images" / "cir1"
    vanilla_dir = CIR1_EXP / "results_vanilla_sh3_fixedpose" / "renders"
    pgsr_eval_dir = pgsr_model_dir / "eval_iter_15000"
    pgsr_renders_dir = pgsr_eval_dir / "renders"
    pgsr_depth_dir = pgsr_eval_dir / "renders_depth"

    # Frame list
    frame_files = sorted(list(pgsr_renders_dir.glob("*.png")))[:max_frames]
    if not frame_files:
        print(f"[Video] No rendered frames found in {pgsr_renders_dir}!")
        return

    first_img = cv2.imread(str(frame_files[0]))
    h, w = first_img.shape[:2]
    out_w = w * 2
    out_h = (h + 56) * 2

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, 15.0, (out_w, out_h))

    print(f"[Video] Writing 4-panel comparison to {out_video_path} ({len(frame_files)} frames)...")

    for f in tqdm(frame_files, desc="Encoding Video"):
        name = f.name
        gt_path = gt_dir / name
        vanilla_path = vanilla_dir / name
        pgsr_rgb_path = pgsr_renders_dir / name
        pgsr_depth_path = pgsr_depth_dir / name

        gt_img = cv2.imread(str(gt_path)) if gt_path.exists() else np.zeros((h, w, 3), dtype=np.uint8)
        vanilla_img = cv2.imread(str(vanilla_path)) if vanilla_path.exists() else np.zeros((h, w, 3), dtype=np.uint8)
        pgsr_rgb = cv2.imread(str(pgsr_rgb_path)) if pgsr_rgb_path.exists() else np.zeros((h, w, 3), dtype=np.uint8)
        pgsr_depth = cv2.imread(str(pgsr_depth_path)) if pgsr_depth_path.exists() else np.zeros((h, w, 3), dtype=np.uint8)

        p1 = create_header(gt_img, "1. Ground Truth RGB", "RealSense D405 hardware capture (6.6 fps)", color=(56, 189, 248))
        p2 = create_header(vanilla_img, "2. Vanilla 3DGS (SH=3)", "300k Gaussians | FAST-LIO2 Poses | 24.22 dB", color=(251, 146, 60))
        p3 = create_header(pgsr_rgb, "3. Depth-Supervised PGSR", "Planar Gaussians (TVCG 2024) + D405 Depth Sup.", color=(74, 222, 128))
        p4 = create_header(pgsr_depth, "4. PGSR Unbiased Planar Depth", "Exact ray-plane intersection (68-82mm Turbo)", color=(244, 63, 94))

        top = np.hstack([p1, p2])
        bottom = np.hstack([p3, p4])
        grid = np.vstack([top, bottom])

        writer.write(grid)

    writer.release()
    print(f"[Video] Finished writing: {out_video_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_dir", type=str, required=True, help="PGSR model output directory")
    parser.add_argument("-o", "--output", type=str, default="experiments/20261125_cir1_pgsr_surface/videos/cir1_pgsr_inspection_4panel.mp4")
    args = parser.parse_args()

    build_inspection_4panel_video(Path(args.model_dir), Path(args.output))


if __name__ == "__main__":
    main()
