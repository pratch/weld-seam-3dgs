#!/usr/bin/env python3
"""
render_comparison.py

Renders continuous 1187-frame 4-panel inspection comparison video:
1. Ground Truth RGB (RealSense D405)
2. Uncalibrated Vanilla 3DGS (SH=3, old q_cam_body=Identity)
3. Calibrated + Pose-Opt + Specular-Masked + Depth 3DGS (RGB)
4. Calibrated 3DGS Expected Depth (Turbo 65-95mm)
Also saves key moving frames (0, 92, 300, 500, 800, 1000) for visual inspection.
"""

import os
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"
ABLATION_DIR = ROOT_DIR / "experiments" / "20261123_masking_highlight_ablation"

sys.path.insert(0, str(ABLATION_DIR))
sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
sys.path.insert(0, GSPLAT_ROOT)

os.environ["CUDA_HOME"] = "/usr/local/cuda-11.8"
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

from datasets.colmap import Dataset, Parser
from opt_utils import CameraOptModule
from gsplat.rendering import rasterization


def add_header(img: np.ndarray, title: str, subtitle: str, color=(255, 255, 255)) -> np.ndarray:
    h, w = img.shape[:2]
    hdr = np.full((50, w, 3), (20, 20, 25), dtype=np.uint8)
    cv2.putText(hdr, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    cv2.putText(hdr, subtitle, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 185, 190), 1, cv2.LINE_AA)
    return np.vstack([hdr, img])


def main():
    exp_dir = Path(__file__).resolve().parent
    data_dir = exp_dir / "data_cir1_cal"
    ckpt_path = exp_dir / "results" / "ckpts" / "ckpt_14999_rank0.pt"
    out_vid = exp_dir / "videos" / "cir1_calibrated_4panel.mp4"
    fig_dir = exp_dir / "figures"
    out_vid.parent.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda:0"
    ckpt = torch.load(str(ckpt_path), map_location=device)
    splats = {k: v.to(device) for k, v in ckpt["splats"].items()}
    means = splats["means"]
    quats = splats["quats"]
    scales = torch.exp(splats["scales"])
    opacities = torch.sigmoid(splats["opacities"])
    colors = torch.cat([splats["sh0"], splats["shN"]], 1)

    parser = Parser(data_dir=str(data_dir), factor=1, normalize=False, test_every=16)
    trainset = Dataset(parser, split="train")
    valset = Dataset(parser, split="val")

    # Map global frame idx -> optimized pose
    pose_adjust = None
    if "pose_adjust" in ckpt:
        pose_adjust = CameraOptModule(len(trainset)).to(device)
        pose_adjust.load_state_dict(ckpt["pose_adjust"])
        pose_adjust.eval()

    # Build ordered list of all 1187 cameras with interpolated pose_adjust for val frames
    all_c2w = [None] * len(parser.image_names)
    all_K = [None] * len(parser.image_names)
    all_img_paths = [None] * len(parser.image_names)
    train_map = {trainset.indices[i]: i for i in range(len(trainset))}

    with torch.no_grad():
        for i in range(len(parser.image_names)):
            c2w = torch.from_numpy(parser.camtoworlds[i]).float().to(device).unsqueeze(0)
            cam_id = parser.camera_ids[i]
            K = torch.from_numpy(parser.Ks_dict[cam_id]).float().to(device).unsqueeze(0)
            if pose_adjust is not None and i in train_map:
                tid = torch.tensor([train_map[i]], device=device)
                c2w = pose_adjust(c2w, tid)
            all_c2w[i] = c2w
            all_K[i] = K
            all_img_paths[i] = parser.image_paths[i]

    # Open old vanilla video for Panel 2 comparison
    old_van_path = ROOT_DIR / "experiments" / "20261124_cir1_sunfaded_3dgs" / "videos" / "cir1_gt_vs_vanilla_sh3_fixedpose.mp4"
    old_cap = cv2.VideoCapture(str(old_van_path)) if old_van_path.exists() else None

    W, H = 640, 480
    out_w, out_h = W * 2, (H + 50) * 2
    writer = cv2.VideoWriter(str(out_vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (out_w, out_h))

    key_frames = {0, 92, 200, 300, 500, 800, 1000}
    with torch.no_grad():
        for i in tqdm.tqdm(range(len(parser.image_names)), desc="Rendering 4-panel"):
            gt_bgr = cv2.imread(all_img_paths[i])
            van_bgr = np.zeros((H, W, 3), dtype=np.uint8)
            if old_cap is not None:
                ret_v, raw_v = old_cap.read()
                if ret_v and raw_v.shape[1] >= 1280:
                    van_bgr = raw_v[:, 640:1280]

            renders, _, _ = rasterization(
                means=means, quats=quats, scales=scales, opacities=opacities, colors=colors,
                viewmats=torch.linalg.inv(all_c2w[i]), Ks=all_K[i], width=W, height=H,
                packed=True, sh_degree=3, near_plane=0.01, far_plane=0.35, render_mode="RGB+ED",
            )
            rgb = (torch.clamp(renders[0, ..., :3], 0.0, 1.0).cpu().numpy() * 255).astype(np.uint8)
            cal_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            depth_mm = renders[0, ..., 3].cpu().numpy() * 1000.0
            d_norm = np.clip((depth_mm - 65.0) / 30.0, 0.0, 1.0)
            depth_bgr = cv2.applyColorMap((d_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)

            tag = "TRAIN" if i in train_map else "VAL (Held-Out)"
            p1 = add_header(gt_bgr, f"1. Ground Truth RGB (Frame {i:04d})", "RealSense D405 hardware capture", (56, 189, 248))
            p2 = add_header(van_bgr, "2. Old Uncalibrated Vanilla 3DGS", "Identity extrinsics -> blurs on motion", (251, 146, 60))
            p3 = add_header(cal_bgr, f"3. Calibrated + Specular-Masked ({tag})", "R_z(+90) + PoseOpt + Glare Mask + D405 Depth", (74, 222, 128))
            p4 = add_header(depth_bgr, "4. Calibrated 3DGS Expected Depth", "Turbo colormap (65 - 95 mm)", (168, 85, 247))

            grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
            writer.write(grid)
            if i in key_frames:
                cv2.imwrite(str(fig_dir / f"cal_4panel_f{i:04d}.png"), grid)

    if old_cap is not None:
        old_cap.release()
    writer.release()
    print(f"Saved {out_vid}")


if __name__ == "__main__":
    main()
