#!/usr/bin/env python3
"""
render_and_evaluate_2dgs.py

Evaluates trained 2DGS Surface Model on cir1 test views (every 16th frame).
Computes:
1. Masked PSNR (dB) & Masked SSIM
2. Metric depth error (MAE in mm) against D405 hardware depth
3. High-frequency weld seam edge gradient (Grad-95)
4. Horizontal cross-section profiles (row 240) across representative frames
5. Saves RGB renders, colorized metric depth maps, and surface normal maps
"""

import os
import sys
import json
from pathlib import Path
from argparse import ArgumentParser

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import tqdm
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

import gsplat
from gsplat.rendering import rasterization_2dgs

from train_2dgs import Cir1Dataset


def evaluate_2dgs(args):
    device = "cuda"
    out_dir = Path(args.model_dir)
    ckpt_path = out_dir / "ckpts" / f"chkpnt{args.iteration}.pt"
    assert ckpt_path.exists(), f"Checkpoint {ckpt_path} does not exist!"

    eval_dir = out_dir / f"eval_iter_{args.iteration}"
    renders_dir = eval_dir / "renders"
    depth_dir = eval_dir / "renders_depth"
    normal_dir = eval_dir / "renders_normal"
    for d in [renders_dir, depth_dir, normal_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Load Checkpoint
    print(f"[2DGS Eval] Loading checkpoint from {ckpt_path}...")
    ckpt = torch.load(str(ckpt_path), map_location=device)
    splats = {k: v.to(device) for k, v in ckpt["splats"].items()}
    num_surfels = len(splats["means"])
    print(f"[2DGS Eval] Loaded {num_surfels} surfels at step {ckpt['step']}.")

    # 2. Load Evaluation Dataset
    data_dir = Path(args.data_dir)
    mask_path = Path(args.chassis_mask)
    val_dataset = Cir1Dataset(data_dir, mask_path, test_every=args.test_every, split="val")
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False)

    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    psnr_list = []
    ssim_list = []
    depth_err_mm_list = []
    grad95_list = []
    profile_records = []

    print(f"[2DGS Eval] Evaluating {len(val_dataset)} test views...")

    with torch.no_grad():
        colors = torch.cat([splats["sh0"], splats["shN"]], 1)

        for idx, batch in enumerate(tqdm.tqdm(val_loader, desc="Evaluating")):
            pixels = batch["image"].to(device)          # (1, H, W, 3)
            depth_gt = batch["depth"].to(device)        # (1, H, W)
            camtoworlds = batch["camtoworld"].to(device)# (1, 4, 4)
            Ks = batch["K"].to(device)                  # (1, 3, 3)
            mask = batch["mask"].to(device).unsqueeze(-1)# (1, H, W, 1)
            img_name = batch["name"][0]

            H, W = pixels.shape[1:3]
            viewmats = torch.linalg.inv(camtoworlds)

            (
                render_colors,
                render_alphas,
                render_normals,
                normals_from_depth,
                render_distort,
                render_median,
                info,
            ) = rasterization_2dgs(
                means=splats["means"],
                quats=splats["quats"],
                scales=torch.exp(splats["scales"]),
                opacities=torch.sigmoid(splats["opacities"]),
                colors=colors,
                viewmats=viewmats,
                Ks=Ks,
                width=W,
                height=H,
                render_mode="RGB+ED",
                distloss=False,
                near_plane=0.01,
                far_plane=2.0,
                sh_degree=args.sh_degree,
            )

            pred_rgb = render_colors[..., :3].clamp(0.0, 1.0)
            pred_depth = render_colors[..., 3:4]  # (1, H, W, 1)

            # Convert to numpy for saving
            rgb_np = (pred_rgb.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
            depth_np = pred_depth.squeeze().cpu().numpy()
            normal_np = render_normals.squeeze(0).cpu().numpy()
            mask_np = mask.squeeze().cpu().numpy() > 0.5

            # Save RGB
            cv2.imwrite(str(renders_dir / img_name), cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR))

            # Colorize depth map (68 mm to 82 mm standoff Turbo colormap)
            norm_depth = np.clip((depth_np - 0.068) / (0.082 - 0.068), 0.0, 1.0)
            depth_color = cv2.applyColorMap((norm_depth * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            depth_color[~mask_np] = 0
            cv2.imwrite(str(depth_dir / img_name), depth_color)

            # Save surface normals
            normal_vis = (((normal_np + 1.0) * 0.5).clip(0, 1) * 255).astype(np.uint8)
            normal_vis[~mask_np] = 0
            cv2.imwrite(str(normal_dir / img_name), cv2.cvtColor(normal_vis, cv2.COLOR_RGB2BGR))

            # 1. Masked PSNR & SSIM
            mse = ((pred_rgb - pixels) ** 2 * mask).sum() / (mask.sum() * 3.0 + 1e-6)
            cur_psnr = -10.0 * torch.log10(mse.clamp(min=1e-8)).item()
            cur_ssim = ssim_metric(
                pred_rgb.permute(0, 3, 1, 2) * mask.permute(0, 3, 1, 2),
                pixels.permute(0, 3, 1, 2) * mask.permute(0, 3, 1, 2),
            ).item()
            psnr_list.append(cur_psnr)
            ssim_list.append(cur_ssim)

            # 2. Metric Depth Error
            depth_gt_np = depth_gt.squeeze().cpu().numpy()
            valid_depth = (depth_gt_np > 0.04) & (depth_gt_np < 0.18) & mask_np
            if valid_depth.sum() > 100:
                err_mm = np.abs(depth_np[valid_depth] - depth_gt_np[valid_depth]) * 1000.0
                depth_err_mm_list.append(float(err_mm.mean()))

            # 3. High-Frequency Weld Seam Edge Gradient (Grad-95)
            gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
            grad_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
            valid_grad = grad_x[mask_np & (grad_x > 0)]
            if len(valid_grad) > 0:
                grad95_list.append(float(np.percentile(valid_grad, 95)))

            # Save representative profiles
            if idx in [0, len(val_dataset) // 4, len(val_dataset) // 2, 3 * len(val_dataset) // 4]:
                profile_records.append({
                    "idx": idx,
                    "name": img_name,
                    "gt_depth": depth_gt_np,
                    "pred_depth": depth_np,
                })

    mean_psnr = float(np.mean(psnr_list))
    mean_ssim = float(np.mean(ssim_list))
    mean_depth_err = float(np.mean(depth_err_mm_list)) if depth_err_mm_list else 0.0
    mean_grad95 = float(np.mean(grad95_list)) if grad95_list else 0.0

    print("\n=======================================================")
    print(f"2DGS Evaluation Results (Iter {args.iteration}):")
    print(f"  Masked PSNR:       {mean_psnr:.2f} dB")
    print(f"  Masked SSIM:       {mean_ssim:.4f}")
    print(f"  Mean Depth Error:  {mean_depth_err:.2f} mm")
    print(f"  Edge Grad-95:      {mean_grad95:.2f}")
    print(f"  Total Surfels:     {num_surfels}")
    print("=======================================================\n")

    metrics_dict = {
        "iteration": args.iteration,
        "masked_psnr_db": mean_psnr,
        "masked_ssim": mean_ssim,
        "mean_depth_error_mm": mean_depth_err,
        "edge_grad95": mean_grad95,
        "num_eval_views": len(val_dataset),
        "num_surfels": num_surfels,
    }

    with open(eval_dir / "metrics_summary.json", "w") as f:
        json.dump(metrics_dict, f, indent=2)

    # Plot Cross-Section Profiles
    if profile_records:
        plt.style.use("dark_background")
        fig, axes = plt.subplots(len(profile_records), 1, figsize=(10, 3 * len(profile_records)), sharex=True)
        if len(profile_records) == 1:
            axes = [axes]

        row = 240
        for ax, rec in zip(axes, profile_records):
            gt_d = rec["gt_depth"][row, :] * 1000.0
            pred_d = rec["pred_depth"][row, :] * 1000.0

            ax.plot(gt_d, label="D405 Hardware Depth (GT)", color="#38bdf8", linewidth=2.0)
            ax.plot(pred_d, label="2DGS Surfel Depth", color="#22c55e", linewidth=2.0, linestyle="--")

            ax.set_ylabel("Standoff (mm)", fontsize=10)
            ax.set_title(f"Cross-Section Profile: {rec['name']} (y={row})", fontsize=11, fontweight="bold")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=9)
            ax.set_ylim(68, 85)

        axes[-1].set_xlabel("Horizontal Pixel X", fontsize=10)
        plt.tight_layout()
        profile_path = eval_dir / "2dgs_seam_cross_section_profiles.png"
        plt.savefig(str(profile_path), dpi=200)
        plt.close()
        print(f"[2DGS Eval] Saved profile cross-sections to {profile_path}")

    return metrics_dict


def main():
    parser = ArgumentParser(description="Evaluate 2DGS Model")
    parser.add_argument("-m", "--model_dir", type=str, default="experiments/20261125_cir1_2dgs_surface/output/cir1_2dgs_depth_l20")
    parser.add_argument("-s", "--data_dir", type=str, default="experiments/20261124_cir1_sunfaded_3dgs/data_cir1_depth")
    parser.add_argument("--chassis_mask", type=str, default="experiments/20261124_cir1_sunfaded_3dgs/static_chassis_mask.png")
    parser.add_argument("--iteration", type=int, default=15000)
    parser.add_argument("--sh_degree", type=int, default=3)
    parser.add_argument("--test_every", type=int, default=16)

    args = parser.parse_args()
    evaluate_2dgs(args)


if __name__ == "__main__":
    main()
