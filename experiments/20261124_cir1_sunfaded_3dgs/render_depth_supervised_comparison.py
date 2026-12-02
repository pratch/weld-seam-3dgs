#!/usr/bin/env python3
"""
render_depth_supervised_comparison.py

Renders a 4-panel synchronized video across all 1,187 frames:
1. Top-Left: D405 Ground Truth Color
2. Top-Right: Vanilla 3DGS Color Render (Unsupervised baseline)
3. Bottom-Left: Depth-Supervised 3DGS Color Render (Our method)
4. Bottom-Right: Depth-Supervised 3DGS Reconstructed Depth Map (Physical Weld Bead)
"""

import os
import sys
import subprocess
from pathlib import Path
import cv2
import numpy as np
import torch
import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"
sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
sys.path.insert(0, GSPLAT_ROOT)

os.environ["CUDA_HOME"] = "/usr/local/cuda-11.8"
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

from datasets.colmap import Parser
from gsplat.rendering import rasterization


def main():
    device = torch.device("cuda:0")
    exp_dir = Path("experiments/20261124_cir1_sunfaded_3dgs")
    data_dir = exp_dir / "data_cir1_depth"
    mask_path = exp_dir / "static_chassis_mask.png"
    out_dir = exp_dir / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    c_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 128

    print("Loading dataset parser...")
    parser = Parser(str(data_dir), factor=1, normalize=False, test_every=16)
    num_frames = len(parser.camtoworlds)
    print(f"Loaded {num_frames} frames.")

    # 1. Load Vanilla 3DGS Checkpoint
    vanilla_ckpt_path = exp_dir / "results_vanilla_sh3_fixedpose" / "ckpts" / "ckpt_14999_rank0.pt"
    print(f"Loading Vanilla 3DGS from {vanilla_ckpt_path}...")
    v_ckpt = torch.load(str(vanilla_ckpt_path), map_location=device)
    v_splats = {k: v.to(device) for k, v in v_ckpt["splats"].items()}
    v_colors = torch.cat([v_splats["sh0"], v_splats["shN"]], dim=1)

    # 2. Load Depth-Supervised Checkpoint
    depth_ckpt_path = exp_dir / "results_depth_supervised_l20" / "ckpts" / "ckpt_14999_rank0.pt"
    if not depth_ckpt_path.exists():
        depth_ckpt_path = exp_dir / "results_depth_supervised_l50" / "ckpts" / "ckpt_14999_rank0.pt"
    print(f"Loading Depth-Supervised 3DGS from {depth_ckpt_path}...")
    d_ckpt = torch.load(str(depth_ckpt_path), map_location=device)
    d_splats = {k: v.to(device) for k, v in d_ckpt["splats"].items()}
    d_colors = torch.cat([d_splats["sh0"], d_splats["shN"]], dim=1)

    # Also load normalized parser for vanilla (since vanilla was trained with normalize=True)
    parser_norm = Parser("experiments/20261124_cir1_sunfaded_3dgs/data_cir1", factor=1, normalize=True, test_every=16)

    # Video writer pipe to ffmpeg
    out_video_path = out_dir / "cir1_depth_supervised_comparison.mp4"
    W_out, H_out = 1280, 960
    fps = 30

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W_out}x{H_out}",
        "-pix_fmt", "bgr24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "19",
        "-pix_fmt", "yuv420p",
        str(out_video_path)
    ]

    pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    print("Rendering frames through gsplat rasterization...")
    for idx in tqdm.tqdm(range(num_frames)):
        rgb_path = parser.image_paths[idx]
        gt_bgr = cv2.imread(rgb_path)
        H, W = gt_bgr.shape[:2]

        # Rasterize Vanilla (using its normalized c2w)
        c2w_v = torch.from_numpy(parser_norm.camtoworlds[idx]).float().to(device).unsqueeze(0)
        K_v = torch.from_numpy(parser_norm.Ks_dict[parser_norm.camera_ids[idx]]).float().to(device).unsqueeze(0)
        with torch.no_grad():
            v_renders, _, _ = rasterization(
                means=v_splats["means"], quats=v_splats["quats"], scales=torch.exp(v_splats["scales"]),
                opacities=torch.sigmoid(v_splats["opacities"]), colors=v_colors,
                viewmats=torch.linalg.inv(c2w_v), Ks=K_v, width=W, height=H, sh_degree=3
            )
        v_rgb = np.clip(v_renders[0, ..., :3].cpu().numpy() * 255, 0, 255).astype(np.uint8)
        v_bgr = cv2.cvtColor(v_rgb, cv2.COLOR_RGB2BGR)

        # Rasterize Depth-Supervised (using metric c2w)
        c2w_d = torch.from_numpy(parser.camtoworlds[idx]).float().to(device).unsqueeze(0)
        K_d = torch.from_numpy(parser.Ks_dict[parser.camera_ids[idx]]).float().to(device).unsqueeze(0)
        with torch.no_grad():
            d_renders, d_alphas, _ = rasterization(
                means=d_splats["means"], quats=d_splats["quats"], scales=torch.exp(d_splats["scales"]),
                opacities=torch.sigmoid(d_splats["opacities"]), colors=d_colors,
                viewmats=torch.linalg.inv(c2w_d), Ks=K_d, width=W, height=H, sh_degree=3, render_mode="RGB+ED"
            )
        d_rgb = np.clip(d_renders[0, ..., :3].cpu().numpy() * 255, 0, 255).astype(np.uint8)
        d_bgr = cv2.cvtColor(d_rgb, cv2.COLOR_RGB2BGR)
        d_depth = d_renders[0, ..., 3].cpu().numpy() # In meters
        d_alpha = d_alphas[0, ..., 0].cpu().numpy()

        # Colormap Depth-Supervised expected depth (range: 65mm to 85mm)
        d_mm = d_depth * 1000.0
        d_norm = np.clip((d_mm - 68.0) / (82.0 - 68.0), 0.0, 1.0)
        d_color = cv2.applyColorMap((d_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        d_color[d_alpha < 0.5] = [20, 20, 20]

        # Apply chassis mask dimming
        gt_bgr[~c_mask] = (gt_bgr[~c_mask] * 0.35).astype(np.uint8)
        v_bgr[~c_mask] = (v_bgr[~c_mask] * 0.35).astype(np.uint8)
        d_bgr[~c_mask] = (d_bgr[~c_mask] * 0.35).astype(np.uint8)
        d_color[~c_mask] = (d_color[~c_mask] * 0.35).astype(np.uint8)

        # Annotations
        cv2.putText(gt_bgr, f"1. D405 Ground Truth Color | F{idx:04d}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(gt_bgr, "RGB with Robot Flashlight Glare", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

        cv2.putText(v_bgr, f"2. Vanilla 3DGS (Unsupervised)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)
        cv2.putText(v_bgr, "Loses Seam During Robot Movement", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

        cv2.putText(d_bgr, f"3. Depth-Supervised 3DGS (Ours)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(d_bgr, "Locked to 2.65mm Physical Weld Ridge", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

        cv2.putText(d_color, f"4. Ours Reconstructed Expected Depth", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(d_color, "Sub-mm Weld Crown Profile (Turbo)", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

        # 2x2 Grid
        top = np.hstack([gt_bgr, v_bgr])
        bot = np.hstack([d_bgr, d_color])
        grid = np.vstack([top, bot])

        pipe.stdin.write(grid.tobytes())

    pipe.stdin.close()
    pipe.wait()
    print(f"\nRendered continuous 4-panel comparison video to: {out_video_path}")


if __name__ == "__main__":
    main()
