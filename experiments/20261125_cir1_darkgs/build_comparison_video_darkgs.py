#!/usr/bin/env python3
"""
build_comparison_video_darkgs.py

Compiles a 6-panel 2x3 full-HD inspection comparison video (1920x1080):
Top Row:
  Panel 1: Ground Truth RGB (Intel RealSense D405)
  Panel 2: Vanilla 3DGS (SH=3, FAST-LIO2 Poses)
  Panel 3: Depth-Supervised 2DGS (Planar Surfels)
Bottom Row:
  Panel 4: DarkGS Reconstructed RGB (Learned Moving Torch Shader)
  Panel 5: DarkGS Decoupled Albedo (Intrinsic Surface Reflectance, Glare-Free)
  Panel 6: DarkGS Surface Normals (Learned Local Surface Geometry)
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
TWO_D_EXP = ROOT / "experiments" / "20261125_cir1_2dgs_surface"
DARK_EXP = ROOT / "experiments" / "20261125_cir1_darkgs"


def create_header(img: np.ndarray, title: str, subtitle: str, color=(255, 255, 255), bg_color=(20, 20, 25)) -> np.ndarray:
    h, w = img.shape[:2]
    header_h = 50
    header = np.full((header_h, w, 3), bg_color, dtype=np.uint8)
    cv2.putText(header, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    cv2.putText(header, subtitle, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.line(header, (0, header_h - 1), (w, header_h - 1), (50, 50, 60), 1)
    return np.vstack([header, img])


def build_darkgs_comparison(eval_dir: Path, out_path: Path):
    gt_dir = ROOT / "preprocess" / "output" / "images" / "cir1"
    vanilla_vid_path = CIR1_EXP / "videos" / "cir1_gt_vs_vanilla_sh3_fixedpose.mp4"
    vanilla_cap = cv2.VideoCapture(str(vanilla_vid_path)) if vanilla_vid_path.exists() else None
    two_d_dir = TWO_D_EXP / "output" / "cir1_2dgs_depth_l20" / "eval_iter_15000" / "renders"

    rgb_dir = eval_dir / "renders_rgb"
    albedo_dir = eval_dir / "renders_albedo"
    normal_dir = eval_dir / "renders_normal"

    frame_files = sorted(list(rgb_dir.glob("*.png")))
    assert len(frame_files) > 0, f"No frames found in {rgb_dir}"

    first_img = cv2.imread(str(frame_files[0]))
    h, w = first_img.shape[:2]

    # Target: 640x480 per tile + 50px header = 640x530
    # 3 cols = 1920, 2 rows = 1060
    tile_w = 640
    tile_h = 480
    header_h = 50
    total_w = tile_w * 3
    total_h = (tile_h + header_h) * 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, 15.0, (total_w, total_h))

    print(f"[Video] Writing 6-panel DarkGS video to {out_path} ({len(frame_files)} frames)...")

    last_two_d_img = None
    for idx, f in enumerate(tqdm.tqdm(frame_files, desc="Encoding Video")):
        name = f.name
        gt_path = gt_dir / name
        two_d_path = two_d_dir / name
        dark_rgb_path = rgb_dir / name
        dark_alb_path = albedo_dir / name
        dark_nrm_path = normal_dir / name

        # 1. Ground truth
        gt_img = cv2.imread(str(gt_path)) if gt_path.exists() else np.zeros((h, w, 3), dtype=np.uint8)

        # 2. Vanilla 3DGS (exact matching frame from 1187-frame Vanilla render video)
        vanilla_img = np.zeros((h, w, 3), dtype=np.uint8)
        if vanilla_cap is not None:
            # eval_15000 frames are every 8th frame starting at transforms.json[0] (frame_00012)
            vanilla_cap.set(cv2.CAP_PROP_POS_FRAMES, idx * 8)
            ret_v, raw_v = vanilla_cap.read()
            if ret_v and raw_v.shape[1] >= 1280:
                vanilla_img = raw_v[:, 640:1280]

        # 3. 2DGS (persisting frames to prevent flicker on intermediate views)
        if two_d_path.exists():
            last_two_d_img = cv2.imread(str(two_d_path))
        two_d_img = last_two_d_img.copy() if last_two_d_img is not None else np.zeros((h, w, 3), dtype=np.uint8)

        # 4. DarkGS Relighted RGB
        dark_rgb = cv2.imread(str(dark_rgb_path)) if dark_rgb_path.exists() else np.zeros((h, w, 3), dtype=np.uint8)

        # 5. DarkGS Decoupled Albedo
        dark_alb = cv2.imread(str(dark_alb_path)) if dark_alb_path.exists() else np.zeros((h, w, 3), dtype=np.uint8)

        # 6. DarkGS Normal
        dark_nrm = cv2.imread(str(dark_nrm_path)) if dark_nrm_path.exists() else np.zeros((h, w, 3), dtype=np.uint8)

        # Resize to standard tile size if needed
        def prep(img):
            if img.shape[0] != tile_h or img.shape[1] != tile_w:
                return cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            return img

        p1 = create_header(prep(gt_img), "1. Ground Truth RGB", "RealSense D405 hardware capture (6.6 fps)", color=(56, 189, 248))
        p2 = create_header(prep(vanilla_img), "2. Vanilla 3DGS (SH=3)", "300k Gaussians | FAST-LIO2 Poses | 24.22 dB", color=(251, 146, 60))
        p3 = create_header(prep(two_d_img), "3. Depth-Supervised 2DGS", "Planar Surfels (SIGGRAPH 2024) + D405 Sup.", color=(74, 222, 128))
        p4 = create_header(prep(dark_rgb), "4. DarkGS Relighted RGB", "Learned Torch Shader + 1D MLP Falloff", color=(236, 72, 153))
        p5 = create_header(prep(dark_alb), "5. DarkGS Decoupled Albedo", "Intrinsic Surface Albedo (Zero Glare)", color=(250, 204, 21))
        p6 = create_header(prep(dark_nrm), "6. DarkGS Surface Normal", "Learned 3D Surface Orientation", color=(168, 85, 247))

        row1 = np.hstack([p1, p2, p3])
        row2 = np.hstack([p4, p5, p6])
        grid = np.vstack([row1, row2])

        writer.write(grid)

    writer.release()
    print(f"[Video] Video written successfully to {out_path}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--eval_dir", type=str, default=str(DARK_EXP / "output" / "darkgs_cir1" / "eval_15000"))
    parser.add_argument("--out_video", type=str, default=str(DARK_EXP / "videos" / "cir1_darkgs_comparison.mp4"))
    args = parser.parse_args()

    build_darkgs_comparison(Path(args.eval_dir), Path(args.out_video))
