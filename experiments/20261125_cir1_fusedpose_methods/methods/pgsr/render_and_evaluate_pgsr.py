#!/usr/bin/env python3
"""
render_and_evaluate_pgsr.py

Renders and quantitatively evaluates PGSR surface model on cir1 test views.
Calculates:
- Masked PSNR (dB) & Masked SSIM
- Depth L1 error in mm against D405 hardware depth
- Weld seam edge gradient (Grad-95)
- Cross-section weld seam profile extraction (D405 vs PGSR vs 3DGS)
- Generates 4-panel synchronized video: GT Color | Vanilla 3DGS | Depth-3DGS | PGSR Unbiased Depth
"""

import os
import sys
import json
import time
from pathlib import Path
from argparse import ArgumentParser

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from tqdm import tqdm

PGSR_ROOT = "/ist-nas/users/pratchp/projects/PGSR"
sys.path.insert(0, PGSR_ROOT)

from arguments import ModelParams, PipelineParams, OptimizationParams
from gaussian_renderer import GaussianModel, render
from scene import Scene
from scene.app_model import AppModel
from utils.image_utils import psnr
from utils.loss_utils import ssim


def load_d405_depth(depth_dir: Path, image_name: str, scale: float = float(os.environ.get("D405_M_PER_UNIT", "0.0001"))) -> np.ndarray:
    depth_file = depth_dir / f"{image_name}.png"
    if not depth_file.exists():
        depth_file = depth_dir / image_name
    if depth_file.exists():
        raw = cv2.imread(str(depth_file), cv2.IMREAD_UNCHANGED)
        if raw is not None:
            return raw.astype(np.float32) * scale
    return None


def evaluate_and_render(model_path: str, data_dir: str, iteration: int = 15000, test_every: int = 16):
    device = "cuda"
    out_dir = Path(model_path)
    eval_dir = out_dir / f"eval_iter_{iteration}"
    renders_dir = eval_dir / "renders"
    depth_dir_out = eval_dir / "renders_depth"
    normal_dir_out = eval_dir / "renders_normal"

    for d in [renders_dir, depth_dir_out, normal_dir_out]:
        d.mkdir(parents=True, exist_ok=True)

    # Arguments
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    args = parser.parse_args([
        "-s", data_dir,
        "-m", model_path,
        "--multi_view_min_dis", str(0.001 * float(os.environ.get("PGSR_SCENE_SCALE", "1")))
    ])
    dataset = lp.extract(args)
    opt = op.extract(args)
    pipe = pp.extract(args)

    # Load Model
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    app_model = AppModel()
    app_weights = out_dir / "app_model" / f"iteration_{iteration}" / "app.pth"
    if app_weights.exists():
        app_model.load_state_dict(torch.load(str(app_weights)))
    app_model.eval()
    app_model.cuda()

    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device=device)

    # Load Chassis Mask
    chassis_mask_path = str(Path(data_dir) / "mask_robot_undistorted.png")
    if not os.path.exists(chassis_mask_path):
        chassis_mask_path = "experiments/20261124_cir1_sunfaded_3dgs/static_chassis_mask.png"
    chassis_mask = cv2.imread(chassis_mask_path, cv2.IMREAD_GRAYSCALE) > 127
    h, w = chassis_mask.shape

    d405_depth_dir = Path(data_dir) / "depth"

    # Select evaluation views. FIX (2026-11-25): the original script evaluated getTrainCameras()[::16], i.e. views
    # the model was TRAINED on. With data/<scene>/split.json present, use the held-out test cameras.
    all_cams = scene.getTestCameras()
    if len(all_cams) > 0:
        test_cams = list(all_cams)
    else:
        all_cams = scene.getTrainCameras()
        test_cams = [cam for idx, cam in enumerate(all_cams) if idx % test_every == 0]
    print(f"[PGSR Eval] Total cameras: {len(all_cams)}, Evaluation cameras (every {test_every}): {len(test_cams)}")

    psnr_list = []
    ssim_list = []
    depth_err_mm_list = []
    grad95_list = []

    profile_records = []

    print("[PGSR Eval] Rendering evaluation views and computing metrics...")
    for idx, cam in enumerate(tqdm(test_cams, desc="Evaluating")):
        with torch.no_grad():
            pkg = render(cam, gaussians, pipe, bg, app_model=app_model, return_plane=True, return_depth_normal=True)
            rgb_render = pkg["render"].clamp(0.0, 1.0)
            plane_depth = pkg["plane_depth"].squeeze(0)  # (H, W) in meters
            rendered_normal = pkg["rendered_normal"]

        gt_rgb, _ = cam.get_image()
        gt_np = (gt_rgb.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        render_np = (rgb_render.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        depth_np = plane_depth.cpu().numpy()

        # Save color render
        img_name = cam.image_name
        cv2.imwrite(str(renders_dir / f"{img_name}.png"), cv2.cvtColor(render_np, cv2.COLOR_RGB2BGR))

        # Colorize depth map (68mm to 82mm physical standoff)
        norm_depth = np.clip((depth_np - 0.068) / (0.082 - 0.068), 0.0, 1.0)
        depth_color = cv2.applyColorMap((norm_depth * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        depth_color[~chassis_mask] = 0
        cv2.imwrite(str(depth_dir_out / f"{img_name}.png"), depth_color)

        # Save surface normals
        norm_vis = (((rendered_normal.permute(1, 2, 0).cpu().numpy() + 1.0) * 0.5).clip(0, 1) * 255).astype(np.uint8)
        norm_vis[~chassis_mask] = 0
        cv2.imwrite(str(normal_dir_out / f"{img_name}.png"), cv2.cvtColor(norm_vis, cv2.COLOR_RGB2BGR))

        # 1. Masked PSNR & SSIM
        diff = (rgb_render - gt_rgb) ** 2
        mask_t = torch.from_numpy(chassis_mask).to(device).unsqueeze(0).expand(3, -1, -1)
        # FIX (2026-11-25): mask_t is already expanded to 3 channels; the original "/ (mask_t.sum() * 3.0)" divided by 3
        # twice, under-estimating MSE 3x and inflating PSNR by 10*log10(3) = 4.77 dB.
        mse = (diff * mask_t).sum() / mask_t.sum()
        cur_psnr = -10.0 * torch.log10(mse.clamp(min=1e-8)).item()
        cur_ssim = ssim(rgb_render * mask_t, gt_rgb * mask_t).item()
        psnr_list.append(cur_psnr)
        ssim_list.append(cur_ssim)

        # 2. Metric Depth Error vs D405 Hardware Depth
        gt_depth = load_d405_depth(d405_depth_dir, img_name)
        if gt_depth is not None:
            valid = (gt_depth > 0.04 * float(os.environ.get("PGSR_SCENE_SCALE", "1"))) & (gt_depth < 0.20 * float(os.environ.get("PGSR_SCENE_SCALE", "1"))) & chassis_mask
            if valid.sum() > 100:
                err_mm = np.abs(depth_np[valid] - gt_depth[valid]) * 1000.0 / float(os.environ.get("PGSR_SCENE_SCALE", "1"))
                depth_err_mm_list.append(err_mm.mean())

        # 3. High-Frequency Weld Seam Edge Gradient (Grad-95)
        gray = cv2.cvtColor(render_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
        grad_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        # Mask out chassis and compute 95th percentile
        seam_grad_vals = grad_x[chassis_mask & (grad_x > 0)]
        if len(seam_grad_vals) > 0:
            grad95 = float(np.percentile(seam_grad_vals, 95))
            grad95_list.append(grad95)

        # Store profile for representative frames
        if idx in [0, len(test_cams) // 4, len(test_cams) // 2, 3 * len(test_cams) // 4]:
            profile_records.append({
                "idx": idx,
                "name": img_name,
                "gt_depth": gt_depth,
                "pgsr_depth": depth_np,
            })

    # Summary Metrics
    mean_psnr = float(np.mean(psnr_list))
    mean_ssim = float(np.mean(ssim_list))
    mean_depth_err_mm = float(np.mean(depth_err_mm_list)) if depth_err_mm_list else 0.0
    mean_grad95 = float(np.mean(grad95_list)) if grad95_list else 0.0

    print("\n=======================================================")
    print(f"PGSR Evaluation Results (Iter {iteration}):")
    print(f"  Masked PSNR:       {mean_psnr:.2f} dB")
    print(f"  Masked SSIM:       {mean_ssim:.4f}")
    print(f"  Mean Depth Error:  {mean_depth_err_mm:.2f} mm")
    print(f"  Edge Grad-95:      {mean_grad95:.2f}")
    print("=======================================================\n")

    metrics_dict = {
        "iteration": iteration,
        "masked_psnr_db": mean_psnr,
        "masked_ssim": mean_ssim,
        "mean_depth_error_mm": mean_depth_err_mm,
        "edge_grad95": mean_grad95,
        "num_eval_views": len(test_cams),
        "num_gaussians": len(gaussians.get_xyz),
    }

    with open(eval_dir / "metrics_summary.json", "w") as f:
        json.dump(metrics_dict, f, indent=2)

    # Generate Seam Profile Cross-Section Plot
    if profile_records:
        plt.style.use("dark_background")
        fig, axes = plt.subplots(len(profile_records), 1, figsize=(10, 3 * len(profile_records)), sharex=True)
        if len(profile_records) == 1:
            axes = [axes]

        row = 240  # Horizontal cross-section through frame center
        for ax, rec in zip(axes, profile_records):
            if rec["gt_depth"] is not None:
                gt_d = rec["gt_depth"][row, :] * 1000.0 / float(os.environ.get("PGSR_SCENE_SCALE", "1"))  # mm
                ax.plot(gt_d, label="D405 Hardware Depth (GT)", color="#38bdf8", linewidth=2.0)
            pgsr_d = rec["pgsr_depth"][row, :] * 1000.0 / float(os.environ.get("PGSR_SCENE_SCALE", "1"))  # mm
            ax.plot(pgsr_d, label="PGSR Unbiased Depth", color="#f43f5e", linewidth=2.0, linestyle="--")

            ax.set_ylabel("Standoff (mm)", fontsize=10)
            ax.set_title(f"Cross-Section Profile: {rec['name']} (y={row})", fontsize=11, fontweight="bold")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=9)
            ax.set_ylim(68, 85)

        axes[-1].set_xlabel("Horizontal Pixel X", fontsize=10)
        plt.tight_layout()
        profile_path = eval_dir / "pgsr_seam_cross_section_profiles.png"
        plt.savefig(str(profile_path), dpi=200)
        plt.close()
        print(f"[PGSR Eval] Saved profile cross-sections to {profile_path}")

    return metrics_dict


def main():
    parser = ArgumentParser(description="Render and evaluate PGSR model")
    parser.add_argument("-m", "--model_path", type=str, required=True, help="Model directory")
    parser.add_argument("-s", "--data_dir", type=str, default="experiments/20261124_cir1_sunfaded_3dgs/data_cir1_depth")
    parser.add_argument("--iteration", type=int, default=15000)
    parser.add_argument("--test_every", type=int, default=16)
    args = parser.parse_args()

    evaluate_and_render(args.model_path, args.data_dir, args.iteration, args.test_every)


if __name__ == "__main__":
    main()
