#!/usr/bin/env python3
"""
build_comparison_video_2dgs.py

Compiles a continuous 4-panel synchronized inspection video:
Panel 1: Ground Truth RGB (RealSense D405 hardware capture)
Panel 2: Vanilla 3DGS (SH=3)
Panel 3: Depth-Supervised 2DGS RGB (2D planar surfels)
Panel 4: Depth-Supervised 2DGS Unbiased Planar Depth (Turbo colormap, 68-82 mm)
"""

import os
import sys
from pathlib import Path
from argparse import ArgumentParser

import cv2
import numpy as np
import tqdm

ROOT = Path("/ist-nas/users/pratchp/projects/robotics")
CIR1_EXP = ROOT / "experiments" / "20261124_cir1_sunfaded_3dgs"


def create_header(img: np.ndarray, title: str, subtitle: str, color=(255, 255, 255), bg_color=(20, 20, 25)) -> np.ndarray:
    h, w = img.shape[:2]
    header_h = 56
    header = np.full((header_h, w, 3), bg_color, dtype=np.uint8)
    cv2.putText(header, title, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    cv2.putText(header, subtitle, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.line(header, (0, header_h - 1), (w, header_h - 1), (50, 50, 60), 1)
    return np.vstack([header, img])


def build_2dgs_video(eval_dir: Path, out_path: Path):
    gt_dir = ROOT / "preprocess" / "output" / "images" / "cir1"
    vanilla_dir = CIR1_EXP / "results_vanilla_sh3_fixedpose" / "renders"
    renders_dir = eval_dir / "renders"
    depth_dir = eval_dir / "renders_depth"

    frame_files = sorted(list(renders_dir.glob("*.png")))
    assert len(frame_files) > 0, f"No frames found in {renders_dir}"

    first_img = cv2.imread(str(frame_files[0]))
    h, w = first_img.shape[:2]
    out_w = w * 2
    out_h = (h + 56) * 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, 15.0, (out_w, out_h))

    print(f"[Video] Writing 4-panel 2DGS video to {out_path} ({len(frame_files)} frames)...")

    for idx, f in enumerate(tqdm.tqdm(frame_files, desc="Encoding Video")):
        name = f.name
        gt_path = gt_dir / name
        vanilla_path = vanilla_dir / f"val_step14999_{idx:04d}.png"
        two_d_rgb_path = renders_dir / name
        two_d_depth_path = depth_dir / name

        gt_img = cv2.imread(str(gt_path)) if gt_path.exists() else np.zeros((h, w, 3), dtype=np.uint8)
        
        if vanilla_path.exists():
            raw_v = cv2.imread(str(vanilla_path))
            if raw_v.shape[1] == 2560:
                vanilla_img = raw_v[:, 640:1280]
            else:
                vanilla_img = raw_v
        else:
            vanilla_img = np.zeros((h, w, 3), dtype=np.uint8)
            
        two_d_rgb = cv2.imread(str(two_d_rgb_path)) if two_d_rgb_path.exists() else np.zeros((h, w, 3), dtype=np.uint8)
        two_d_depth = cv2.imread(str(two_d_depth_path)) if two_d_depth_path.exists() else np.zeros((h, w, 3), dtype=np.uint8)

        p1 = create_header(gt_img, "1. Ground Truth RGB", "RealSense D405 hardware capture (6.6 fps)", color=(56, 189, 248))
        p2 = create_header(vanilla_img, "2. Vanilla 3DGS (SH=3)", "300k Gaussians | FAST-LIO2 Poses | 24.22 dB", color=(251, 146, 60))
        p3 = create_header(two_d_rgb, "3. Depth-Supervised 2DGS", "Planar Surfels (SIGGRAPH 2024) + D405 Depth Sup.", color=(74, 222, 128))
        p4 = create_header(two_d_depth, "4. 2DGS Planar Ray-Surfel Depth", "Exact ray-splat intersection (68-82mm Turbo)", color=(168, 85, 247))

        top = np.hstack([p1, p2])
        bottom = np.hstack([p3, p4])
        grid = np.vstack([top, bottom])

        writer.write(grid)

    writer.release()
    print(f"[Video] Finished writing: {out_path}")


def main():
    parser = ArgumentParser(description="Build 4-panel 2DGS comparison video")
    parser.add_argument("-e", "--eval_dir", type=str, default="experiments/20261125_cir1_2dgs_surface/output/cir1_2dgs_depth_l20/eval_iter_15000")
    parser.add_argument("-o", "--output", type=str, default="experiments/20261125_cir1_2dgs_surface/videos/cir1_2dgs_inspection_4panel.mp4")
    args = parser.parse_args()

    build_2dgs_video(Path(args.eval_dir), Path(args.output))


if __name__ == "__main__":
    main()
