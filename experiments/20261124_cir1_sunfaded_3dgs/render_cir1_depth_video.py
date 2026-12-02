#!/usr/bin/env python3
"""
render_cir1_depth_video.py

Streams and encodes a continuous 4-panel synchronized inspection video for cir1:
- Top-Left:  RealSense D405 Ground Truth Color
- Top-Right: RealSense D405 Hardware Sensor Depth Map (Colormapped Turbo)
- Bot-Left:  Vanilla 3DGS Digital Twin Color Render (SH=3 + Fixed FAST-LIO2 Poses)
- Bot-Right: Vanilla 3DGS Reconstructed Surface Depth Map (Colormapped Turbo)

Pipes raw video directly into FFmpeg for maximum throughput.
"""

import os
import sys
import argparse
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import tqdm
import subprocess

EXP_DIR = Path(__file__).parent.resolve()
ROOT_DIR = EXP_DIR.parent.parent
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"

sys.path.insert(0, str(ROOT_DIR / "experiments" / "20261123_masking_highlight_ablation"))
sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
sys.path.insert(0, GSPLAT_ROOT)

os.environ["CUDA_HOME"] = "/usr/local/cuda-11.8"
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

from datasets.colmap import Parser
from gsplat.rendering import rasterization

def main():
    parser_arg = argparse.ArgumentParser()
    parser_arg.add_argument("--ckpt", type=str, default=str(EXP_DIR / "results_vanilla_sh3_fixedpose" / "ckpts" / "ckpt_14999_rank0.pt"))
    parser_arg.add_argument("--out_video", type=str, default=str(EXP_DIR / "videos" / "cir1_depth_and_rgb_4panel.mp4"))
    parser_arg.add_argument("--device", type=str, default="cuda:0")
    args = parser_arg.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    data_dir = str(EXP_DIR / "data_cir1")
    depth_dir = ROOT_DIR / "preprocess" / "output" / "depth" / "cir1"
    out_video_path = Path(args.out_video)
    out_video_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading dataset parser...")
    parser = Parser(
        data_dir=data_dir,
        factor=1,
        normalize=True,
        test_every=16,
        load_exposure=False,
    )
    N_total = len(parser.camtoworlds)
    print(f"Total trajectory frames: {N_total}")

    print(f"Loading 3DGS checkpoint from {args.ckpt}...")
    ckpt = torch.load(args.ckpt, map_location=device)
    splats = {k: v.to(device) for k, v in ckpt["splats"].items()}
    colors_sh = torch.cat([splats["sh0"], splats["shN"]], dim=1) if "shN" in splats else splats["sh0"]
    sh_deg = 3 if "shN" in splats else 0

    # Chassis mask
    mask_path = EXP_DIR / "static_chassis_mask.png"
    chassis_mask = None
    if mask_path.exists():
        c_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        chassis_mask = (c_mask > 128)

    sample_rgb = cv2.imread(parser.image_paths[0])
    H, W = sample_rgb.shape[:2]
    out_w = W * 2
    out_h = H * 2
    fps = 30

    print(f"Output Video: {out_w}x{out_h} @ {fps} fps -> {out_video_path}")

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}",
        "-pix_fmt", "bgr24",
        "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "veryfast",
        "-crf", "20",
        str(out_video_path),
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    print("Streaming and encoding 4-panel RGB + Depth video...")
    for idx in tqdm.trange(N_total, desc="Rendering frames"):
        rgb_path = parser.image_paths[idx]
        gt_bgr = cv2.imread(rgb_path)

        # Load matched D405 hardware depth map
        depth_name = Path(rgb_path).name
        depth_path = depth_dir / depth_name
        d405_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED) # uint16 mm
        if d405_raw is None:
            d405_raw = np.zeros((H, W), dtype=np.uint16)

        c2w = torch.from_numpy(parser.camtoworlds[idx]).float().to(device).unsqueeze(0)
        K = torch.from_numpy(parser.Ks_dict[parser.camera_ids[idx]]).float().to(device).unsqueeze(0)

        # Rasterize 3DGS RGB + Expected Depth
        with torch.no_grad():
            renders, alphas, _ = rasterization(
                means=splats["means"],
                quats=splats["quats"],
                scales=torch.exp(splats["scales"]),
                opacities=torch.sigmoid(splats["opacities"]),
                colors=colors_sh,
                viewmats=torch.linalg.inv(c2w),
                Ks=K,
                width=W,
                height=H,
                sh_degree=sh_deg,
                render_mode="RGB+ED",
            )
            pred_rgb = np.clip(renders[0, :, :, :3].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            pred_bgr = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)
            pred_depth = renders[0, :, :, 3].cpu().numpy()
            pred_alpha = alphas[0, :, :, 0].cpu().numpy()

        # Colormap D405 Depth (680mm - 820mm nominal standoff)
        d405_valid = (d405_raw > 400) & (d405_raw < 1200)
        d405_norm = np.clip((d405_raw.astype(np.float32) - 680.0) / (820.0 - 680.0), 0.0, 1.0)
        d405_color = cv2.applyColorMap((d405_norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
        d405_color[~d405_valid] = [25, 25, 25] # dark gray for IR dropouts

        # Colormap 3DGS Depth (1.10 - 1.35 normalized scene scale)
        gs_norm = np.clip((pred_depth - 1.10) / (1.35 - 1.10), 0.0, 1.0)
        gs_color = cv2.applyColorMap((gs_norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
        gs_color[pred_alpha < 0.5] = [25, 25, 25]

        # Chassis mask dimming
        if chassis_mask is not None:
            gt_bgr[~chassis_mask] = (gt_bgr[~chassis_mask] * 0.35).astype(np.uint8)
            d405_color[~chassis_mask] = (d405_color[~chassis_mask] * 0.35).astype(np.uint8)
            pred_bgr[~chassis_mask] = (pred_bgr[~chassis_mask] * 0.35).astype(np.uint8)
            gs_color[~chassis_mask] = (gs_color[~chassis_mask] * 0.35).astype(np.uint8)

        # Visual HUD Overlays
        sec = idx / 13.2
        dist_m = (idx / N_total) * 7.348
        # Panel 1: GT RGB
        cv2.putText(gt_bgr, f"1. D405 Color Frame (GT) | F{idx:04d}/{N_total}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
        cv2.putText(gt_bgr, f"T={sec:.1f}s | Trajectory: {dist_m:.2f}m / 7.35m", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)

        # Panel 2: Sensor Depth
        valid_pct = 100.0 * np.sum(d405_valid) / d405_raw.size
        cv2.putText(d405_color, f"2. RealSense D405 Hardware Depth Map", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
        cv2.putText(d405_color, f"Active IR Depth (Valid: {valid_pct:.1f}%) | 680-820mm", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)

        # Panel 3: 3DGS RGB
        cv2.putText(pred_bgr, f"3. 3DGS Digital Twin: Vanilla SH=3", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
        cv2.putText(pred_bgr, f"300k Splats | Pure Radiance Field (No Neural Blur)", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)

        # Panel 4: 3DGS Depth
        cv2.putText(gs_color, f"4. 3DGS Reconstructed Depth Map", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
        cv2.putText(gs_color, f"Expected Depth (ED) | Rasterized from Gaussians", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)

        # Assemble 2x2 grid (1280x960)
        top_row = np.hstack([gt_bgr, d405_color])
        bot_row = np.hstack([pred_bgr, gs_color])
        frame_2x2 = np.vstack([top_row, bot_row])

        proc.stdin.write(frame_2x2.tobytes())

    proc.stdin.close()
    proc.wait()
    print(f"\nDone! Video successfully generated at: {out_video_path}")

if __name__ == "__main__":
    main()
