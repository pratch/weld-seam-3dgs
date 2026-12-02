#!/usr/bin/env python3
"""
render_cir1_comparison.py

Renders continuous side-by-side video of Ground Truth vs Vanilla 3DGS (and optionally SunFaded).
Can render 2-panel (GT vs Vanilla) or 3-panel (GT vs SunFaded vs Vanilla).
"""

import os
import sys
import argparse
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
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
from opt_utils import CameraOptModule, rotation_6d_to_matrix
from gsplat.rendering import rasterization

def get_frame_data(parser, global_idx):
    image = imageio.imread(parser.image_paths[global_idx])[..., :3]
    camera_id = parser.camera_ids[global_idx]
    K = parser.Ks_dict[camera_id].copy()
    params = parser.params_dict[camera_id]
    camtoworld = parser.camtoworlds[global_idx].copy()
    if len(params) > 0:
        mapx, mapy = parser.mapx_dict[camera_id], parser.mapy_dict[camera_id]
        image = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
        x, y, w, h = parser.roi_undist_dict[camera_id]
        image = image[y : y + h, x : x + w]
    return {
        "K": torch.from_numpy(K).float(),
        "camtoworld": torch.from_numpy(camtoworld).float(),
        "image": image,
    }

def main():
    parser_arg = argparse.ArgumentParser()
    parser_arg.add_argument("--ckpt", type=str, default=str(EXP_DIR / "results_vanilla_sh1_poseopt" / "ckpts" / "ckpt_14999_rank0.pt"))
    parser_arg.add_argument("--out_video", type=str, default=str(EXP_DIR / "videos" / "cir1_gt_vs_vanilla_3dgs.mp4"))
    parser_arg.add_argument("--device", type=str, default="cuda:0")
    parser_arg.add_argument("--title", type=str, default="Vanilla 3DGS (SH=1 + PoseOpt)")
    args = parser_arg.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_dir = str(EXP_DIR / "data_cir1")
    ckpt_path = args.ckpt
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
    print(f"Total frames along cir1 trajectory: {N_total}")

    print(f"Loading checkpoint from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device)

    splats = ckpt["splats"]
    for k in splats:
        if isinstance(splats[k], torch.Tensor):
            splats[k] = splats[k].to(device)

    train_indices = [idx for idx in range(N_total) if idx % parser.test_every != 0]
    g_to_t = {g_idx: t for t, g_idx in enumerate(train_indices)}
    num_train_cams = len(train_indices)

    pose_adjust = None
    if "pose_adjust" in ckpt:
        pose_adjust = CameraOptModule(num_train_cams).to(device)
        pose_adjust.load_state_dict(ckpt["pose_adjust"])
        pose_adjust.eval()
        pose_weights = pose_adjust.embeds.weight
        identity_rot = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=device).unsqueeze(0)
        print("Loaded pose adjustment module.")
    else:
        print("No pose adjustment in checkpoint; using raw FAST-LIO2 poses.")

    # Chassis mask
    mask_path = EXP_DIR / "static_chassis_mask.png"
    chassis_mask = None
    if mask_path.exists():
        c_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        chassis_mask = (c_mask > 128)

    sample_f = get_frame_data(parser, 0)
    H, W = sample_f["image"].shape[:2]
    out_w = W * 2
    out_h = H
    fps = 30

    print(f"Video resolution: {out_w}x{out_h} @ {fps} fps")
    print(f"Output video path: {out_video_path}")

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

    # Determine sh_degree
    sh0 = splats["sh0"]
    shN = splats.get("shN", None)
    sh_deg = 1
    if shN is not None:
        total_coeffs = 1 + shN.shape[1]
        sh_deg = int(np.sqrt(total_coeffs) - 1)
        colors_sh = torch.cat([sh0, shN], dim=1)
    else:
        sh_deg = 0
        colors_sh = sh0
    print(f"Rendering with SH degree: {sh_deg}, total Gaussians: {len(splats['means'])}")

    for idx in tqdm.trange(N_total, desc="Rendering frames"):
        fdata = get_frame_data(parser, idx)
        gt_img = fdata["image"] # uint8 [H, W, 3] RGB
        gt_bgr = cv2.cvtColor(gt_img, cv2.COLOR_RGB2BGR)

        c2w = fdata["camtoworld"].to(device).unsqueeze(0)
        K = fdata["K"].to(device).unsqueeze(0)

        if pose_adjust is not None:
            if idx in g_to_t:
                t_idx = g_to_t[idx]
                p_delta = pose_weights[t_idx:t_idx+1]
            else:
                left_g = max(train_indices[0], idx - 1 if (idx - 1) % parser.test_every != 0 else idx - 2)
                right_g = min(train_indices[-1], idx + 1 if (idx + 1) % parser.test_every != 0 else idx + 2)
                t_l = g_to_t.get(left_g, 0)
                t_r = g_to_t.get(right_g, t_l)
                p_delta = 0.5 * (pose_weights[t_l:t_l+1] + pose_weights[t_r:t_r+1])

            dx, drot = p_delta[..., :3], p_delta[..., 3:]
            rot = rotation_6d_to_matrix(drot + identity_rot)
            transform = torch.eye(4, device=device).unsqueeze(0)
            transform[..., :3, :3] = rot
            transform[..., :3, 3] = dx
            c2w = torch.matmul(c2w, transform)

        # Render 3DGS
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
            pred_rgb = torch.clamp(renders[..., :3], 0.0, 1.0).squeeze(0).cpu().numpy()
            pred_bgr = cv2.cvtColor((pred_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

        # Chassis mask overlay dimming
        if chassis_mask is not None:
            gt_bgr[~chassis_mask] = (gt_bgr[~chassis_mask] * 0.3).astype(np.uint8)
            pred_bgr[~chassis_mask] = (pred_bgr[~chassis_mask] * 0.3).astype(np.uint8)

        # Add visual HUD annotations
        sec = idx / 13.2
        dist_m = (idx / N_total) * 7.348
        cv2.putText(gt_bgr, f"cir1 RealSense D405 GT | Frame {idx:04d}/{N_total}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(gt_bgr, f"T={sec:.1f}s | Arc Length: {dist_m:.2f}m", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.putText(pred_bgr, f"3DGS Digital Twin: {args.title}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(pred_bgr, f"Gaussians: {len(splats['means'])} | Pure Splatting (No Neural Blur)", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)

        frame_combined = np.hstack([gt_bgr, pred_bgr])
        proc.stdin.write(frame_combined.tobytes())

    proc.stdin.close()
    proc.wait()
    print(f"\nDone! Video successfully saved to: {out_video_path}")

if __name__ == "__main__":
    main()
