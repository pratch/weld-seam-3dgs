#!/usr/bin/env python3
"""
plot_seam_depth_profile.py

Plots the 1D cross-section depth profile across the physical weld seam at validation frames:
Compares:
1. RealSense D405 Hardware Sensor Depth (GT)
2. Vanilla 3DGS (Unsupervised) Reconstructed Depth
3. Depth-Supervised 3DGS Reconstructed Depth (Ours, lambda=20)
"""

import sys
import os
from pathlib import Path
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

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
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Parsers
    p_metric = Parser(str(exp_dir / "data_cir1_depth"), factor=1, normalize=False, test_every=16)
    p_norm = Parser("experiments/20261124_cir1_sunfaded_3dgs/data_cir1", factor=1, normalize=True, test_every=16)

    # 2. Checkpoints
    v_ckpt = torch.load(str(exp_dir / "results_vanilla_sh3_fixedpose" / "ckpts" / "ckpt_14999_rank0.pt"), map_location=device)
    v_splats = {k: v.to(device) for k, v in v_ckpt["splats"].items()}
    v_colors = torch.cat([v_splats["sh0"], v_splats["shN"]], dim=1)

    d_ckpt = torch.load(str(exp_dir / "results_depth_supervised_l20" / "ckpts" / "ckpt_14999_rank0.pt"), map_location=device)
    d_splats = {k: v.to(device) for k, v in d_ckpt["splats"].items()}
    d_colors = torch.cat([d_splats["sh0"], d_splats["shN"]], dim=1)

    # Test frames across the trajectory
    test_frames = [10, 100, 300]
    fig, axes = plt.subplots(len(test_frames), 3, figsize=(18, 5 * len(test_frames)))

    for row_idx, f_idx in enumerate(test_frames):
        rgb_path = p_metric.image_paths[f_idx]
        gt_bgr = cv2.imread(rgb_path)
        H, W = gt_bgr.shape[:2]

        # Load D405 depth
        depth_name = Path(rgb_path).name
        depth_raw = cv2.imread(f"preprocess/output/depth/cir1/{depth_name}", cv2.IMREAD_UNCHANGED)
        d405_m = depth_raw.astype(np.float32) * 0.0001 # in meters
        d405_mm = d405_m * 1000.0 # in mm

        # Render Vanilla (normalized)
        c2w_v = torch.from_numpy(p_norm.camtoworlds[f_idx]).float().to(device).unsqueeze(0)
        K_v = torch.from_numpy(p_norm.Ks_dict[p_norm.camera_ids[f_idx]]).float().to(device).unsqueeze(0)
        with torch.no_grad():
            v_renders, _, _ = rasterization(
                means=v_splats["means"], quats=v_splats["quats"], scales=torch.exp(v_splats["scales"]),
                opacities=torch.sigmoid(v_splats["opacities"]), colors=v_colors,
                viewmats=torch.linalg.inv(c2w_v), Ks=K_v, width=W, height=H, sh_degree=3, render_mode="RGB+ED"
            )
        v_rgb = np.clip(v_renders[0, ..., :3].cpu().numpy() * 255, 0, 255).astype(np.uint8)

        # Render Depth-Supervised (metric)
        c2w_d = torch.from_numpy(p_metric.camtoworlds[f_idx]).float().to(device).unsqueeze(0)
        K_d = torch.from_numpy(p_metric.Ks_dict[p_metric.camera_ids[f_idx]]).float().to(device).unsqueeze(0)
        with torch.no_grad():
            d_renders, _, _ = rasterization(
                means=d_splats["means"], quats=d_splats["quats"], scales=torch.exp(d_splats["scales"]),
                opacities=torch.sigmoid(d_splats["opacities"]), colors=d_colors,
                viewmats=torch.linalg.inv(c2w_d), Ks=K_d, width=W, height=H, sh_degree=3, render_mode="RGB+ED"
            )
        d_rgb = np.clip(d_renders[0, ..., :3].cpu().numpy() * 255, 0, 255).astype(np.uint8)
        d_depth_mm = d_renders[0, ..., 3].cpu().numpy() * 1000.0 # in mm

        # Visual comparison in panel 0: RGB Crops around seam
        # Central seam crop: y in [180, 300], x in [250, 390]
        axes[row_idx, 0].imshow(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB))
        axes[row_idx, 0].axvline(x=320, color='yellow', linestyle='--', alpha=0.8, label="Profile Cutline")
        axes[row_idx, 0].set_title(f"Frame {f_idx:04d}: Ground Truth RGB", fontsize=11, fontweight="bold")
        axes[row_idx, 0].axis("off")

        # Visual comparison in panel 1: Depth Map (Ours)
        d_norm = np.clip((d_depth_mm - 68.0) / (82.0 - 68.0), 0.0, 1.0)
        axes[row_idx, 1].imshow(d_norm, cmap="turbo")
        axes[row_idx, 1].axvline(x=320, color='white', linestyle='--', alpha=0.8)
        axes[row_idx, 1].set_title(f"Frame {f_idx:04d}: Depth-Supervised Depth (Turbo)", fontsize=11, fontweight="bold")
        axes[row_idx, 1].axis("off")

        # 1D Depth Profile Cutline (x=315..325 average, across y=150..350)
        y_range = np.arange(160, 320)
        prof_d405 = d405_mm[y_range, 315:325].mean(axis=1)
        prof_ours = d_depth_mm[y_range, 315:325].mean(axis=1)

        # Detrend linear/quadratic curvature to show relative weld bead protrusion
        poly_d405 = np.poly1d(np.polyfit(y_range, prof_d405, 2))
        poly_ours = np.poly1d(np.polyfit(y_range, prof_ours, 2))

        bead_d405 = prof_d405 - poly_d405(y_range)
        bead_ours = prof_ours - poly_ours(y_range)

        axes[row_idx, 2].plot(y_range, bead_d405, 'r-', linewidth=2.2, label=f"D405 Hardware Depth (Peak: {np.ptp(bead_d405):.2f} mm)")
        axes[row_idx, 2].plot(y_range, bead_ours, 'g--', linewidth=2.2, label=f"Ours 3DGS Reconstructed (Peak: {np.ptp(bead_ours):.2f} mm)")
        axes[row_idx, 2].axhline(0, color='gray', linestyle=':')
        axes[row_idx, 2].set_title(f"Frame {f_idx:04d}: 1D Weld Bead Ridge Profile (mm)", fontsize=11, fontweight="bold")
        axes[row_idx, 2].set_xlabel("Pixel Y Coordinate (Transverse along weld centerline)")
        axes[row_idx, 2].set_ylabel("Weld Bead Protrusion (mm)")
        axes[row_idx, 2].legend(fontsize=9, loc="upper right")
        axes[row_idx, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    out_fig = fig_dir / "depth_supervised_seam_profiles.png"
    plt.savefig(out_fig, dpi=200)
    plt.close()
    print(f"Saved seam profile plots to: {out_fig}")


if __name__ == "__main__":
    main()
