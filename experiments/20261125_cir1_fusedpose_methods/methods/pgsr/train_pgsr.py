#!/usr/bin/env python3
"""
train_pgsr.py

Planar-based Gaussian Surface Reconstruction (PGSR) with D405 Metric Depth Supervision
for HERO 2.1 Circumferential Weld Inspection (cir1).

Key Innovations:
- Exact unbiased ray-plane depth rendering (t_i = (n_i * (mu_i - o)) / (n_i * d)) via diff-plane-rasterization
- Direct RealSense D405 metric depth supervision loss (L_depth = |D_plane - D_D405|) on valid pixels
- Planar scale regularization (min(s_x, s_y, s_z) -> 0) forcing Gaussians into flat 2D surfels
- Normal consistency loss between planar Gaussian orientations and depth map geometry
- Multi-view patch NCC warping and geometric consistency across adjacent crawler frames
- Static robot chassis masking preventing crawler body gradients
"""

import os
import sys
import time
import math
import random
from random import randint
from pathlib import Path
from argparse import ArgumentParser, Namespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# NOTE (2026-11-25): diff-plane-rasterization hard-culls Gaussians with view-space z <= 0.2 (auxiliary.h:154).
# The D405 wall is ~0.074 m away, so in metric units EVERY Gaussian is culled. Run with PGSR_SCENE_SCALE=10 on a
# x10-scaled copy of the scene (prepare.py); metric constants below are scaled, reported mm are converted back.
# Insert PGSR codebase
PGSR_ROOT = "/ist-nas/users/pratchp/projects/PGSR"
sys.path.insert(0, PGSR_ROOT)

from arguments import ModelParams, PipelineParams, OptimizationParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from scene import Scene
from scene.app_model import AppModel
from scene.cameras import Camera
from utils.general_utils import safe_state
from utils.graphics_utils import patch_offsets, patch_warp
from utils.image_utils import erode, psnr
from utils.loss_utils import get_img_grad_weight, l1_loss, lncc, ssim


def load_d405_depth(depth_dir: Path, image_path: str, scale: float = float(os.environ.get("D405_M_PER_UNIT", "0.0001"))) -> torch.Tensor:
    """Load uint16 D405 depth map and scale to metric meters."""
    base_name = os.path.basename(image_path)
    depth_file = depth_dir / base_name
    if not depth_file.exists():
        # Try stripping extension or adding .png
        stem = Path(base_name).stem
        depth_file = depth_dir / f"{stem}.png"

    if depth_file.exists():
        depth_raw = cv2.imread(str(depth_file), cv2.IMREAD_UNCHANGED)
        if depth_raw is not None:
            depth_m = depth_raw.astype(np.float32) * scale
            return torch.from_numpy(depth_m).float().cuda()
    return None


def training(dataset, opt, pipe, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    first_iter = 0
    os.makedirs(dataset.model_path, exist_ok=True)

    # Save configs
    with open(os.path.join(dataset.model_path, "args.txt"), "w") as f:
        f.write(f"dataset: {vars(dataset)}\n")
        f.write(f"opt: {vars(opt)}\n")
        f.write(f"pipe: {vars(pipe)}\n")

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    app_model = AppModel()
    app_model.train()
    app_model.cuda()

    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
        app_model.load_weights(scene.model_path)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # Load static chassis mask
    chassis_mask = None
    if opt.chassis_mask_path and os.path.exists(opt.chassis_mask_path):
        raw_mask = cv2.imread(opt.chassis_mask_path, cv2.IMREAD_GRAYSCALE)
        chassis_mask = torch.from_numpy((raw_mask > 127).astype(np.float32)).unsqueeze(0).cuda()
        print(f"[PGSR] Loaded static chassis mask from {opt.chassis_mask_path}, valid area: {chassis_mask.sum().item():.0f} px")

    depth_dir = Path(dataset.source_path) / "depth"
    print(f"[PGSR] Depth supervision directory: {depth_dir}")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="PGSR Surface Training")
    first_iter += 1

    ema_loss = 0.0
    ema_rgb = 0.0
    ema_depth = 0.0
    ema_norm = 0.0

    # Training log file
    log_file = open(os.path.join(dataset.model_path, "train_metrics.csv"), "w")
    log_file.write("iter,loss,rgb_loss,depth_loss_mm,norm_loss,min_scale_loss,num_gaussians\n")

    for iteration in range(first_iter, opt.iterations + 1):
        iter_start.record()
        gaussians.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Camera selection
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        gt_image, gt_image_gray = viewpoint_cam.get_image()
        if iteration > 1000 and opt.exposure_compensation:
            gaussians.use_app = True

        # Render with planar geometry
        enable_plane = iteration >= opt.depth_from_iter
        enable_depth_normal = iteration >= opt.single_view_weight_from_iter

        bg = torch.rand((3), device="cuda") if opt.random_background else background
        render_pkg = render(
            viewpoint_cam,
            gaussians,
            pipe,
            bg,
            app_model=app_model,
            return_plane=enable_plane,
            return_depth_normal=enable_depth_normal,
        )

        image = render_pkg["render"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]

        # 1. Photometric RGB Loss with Chassis Masking
        if chassis_mask is not None:
            mask_3c = chassis_mask.expand(3, -1, -1)
            valid_px = mask_3c.sum().clamp(min=1.0)
            if "app_image" in render_pkg:
                l1_diff = (render_pkg["app_image"] - gt_image).abs() * mask_3c
            else:
                l1_diff = (image - gt_image).abs() * mask_3c
            Ll1 = l1_diff.sum() / valid_px
            ssim_loss = 1.0 - ssim(image * mask_3c, gt_image * mask_3c)
        else:
            if "app_image" in render_pkg:
                Ll1 = l1_loss(render_pkg["app_image"], gt_image)
            else:
                Ll1 = l1_loss(image, gt_image)
            ssim_loss = 1.0 - ssim(image, gt_image)

        image_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * ssim_loss
        loss = image_loss.clone()

        # 2. Planar Scale Regularization (Flattens Gaussians into 2D surfels)
        min_scale_loss = torch.tensor(0.0, device="cuda")
        if visibility_filter.sum() > 0:
            scale = gaussians.get_scaling[visibility_filter]
            sorted_scale, _ = torch.sort(scale, dim=-1)
            min_scale_loss = sorted_scale[..., 0].mean()
            loss += opt.scale_loss_weight * min_scale_loss

        # 3. D405 Metric Depth Supervision Loss
        depth_loss_mm = 0.0
        if enable_plane and "plane_depth" in render_pkg and opt.depth_weight > 0.0:
            plane_depth = render_pkg["plane_depth"].squeeze(0)  # (H, W) in meters
            gt_depth = load_d405_depth(depth_dir, viewpoint_cam.image_path)

            if gt_depth is not None:
                valid_mask = (gt_depth > 0.04 * float(os.environ.get("PGSR_SCENE_SCALE", "1"))) & (gt_depth < 0.20 * float(os.environ.get("PGSR_SCENE_SCALE", "1")))
                if chassis_mask is not None:
                    valid_mask = valid_mask & (chassis_mask.squeeze(0) > 0.5)

                if valid_mask.sum() > 100:
                    depth_diff = (plane_depth[valid_mask] - gt_depth[valid_mask]).abs()
                    depth_loss_val = depth_diff.mean()
                    depth_loss_mm = depth_loss_val.item() * 1000.0 / float(os.environ.get("PGSR_SCENE_SCALE", "1"))  # in mm (metric)
                    loss += opt.depth_weight * depth_loss_val

        # 4. Single-View Normal Consistency Loss
        normal_loss_val = torch.tensor(0.0, device="cuda")
        if enable_depth_normal and "depth_normal" in render_pkg:
            normal = render_pkg["rendered_normal"]
            depth_normal = render_pkg["depth_normal"]
            normal_diff = (depth_normal - normal).abs().sum(0)  # (H, W)

            if chassis_mask is not None:
                mask_1c = chassis_mask.squeeze(0)
                normal_loss_val = opt.single_view_weight * (normal_diff * mask_1c).sum() / mask_1c.sum().clamp(min=1)
            else:
                normal_loss_val = opt.single_view_weight * normal_diff.mean()
            loss += normal_loss_val

        # 5. Multi-View Geometric Consistency (Patch Warping & Depth Reprojection)
        if iteration > opt.multi_view_weight_from_iter and len(viewpoint_cam.nearest_id) > 0:
            nearest_cam = scene.getTrainCameras()[random.sample(viewpoint_cam.nearest_id, 1)[0]]
            if nearest_cam is not None and enable_plane:
                nearest_render = render(nearest_cam, gaussians, pipe, bg, app_model=app_model, return_plane=True, return_depth_normal=False)

                pts = gaussians.get_points_from_depth(viewpoint_cam, render_pkg["plane_depth"])
                pts_in_nearest = pts @ nearest_cam.world_view_transform[:3, :3] + nearest_cam.world_view_transform[3, :3]
                map_z, d_mask = gaussians.get_points_depth_in_depth_map(nearest_cam, nearest_render["plane_depth"], pts_in_nearest)

                pts_in_nearest = pts_in_nearest / pts_in_nearest[:, 2:3] * map_z.squeeze()[..., None]
                R_n = torch.tensor(nearest_cam.R).float().cuda()
                T_n = torch.tensor(nearest_cam.T).float().cuda()
                pts_world = (pts_in_nearest - T_n) @ R_n.transpose(-1, -2)
                pts_in_view = pts_world @ viewpoint_cam.world_view_transform[:3, :3] + viewpoint_cam.world_view_transform[3, :3]

                pts_proj = torch.stack(
                    [
                        pts_in_view[:, 0] * viewpoint_cam.Fx / pts_in_view[:, 2] + viewpoint_cam.Cx,
                        pts_in_view[:, 1] * viewpoint_cam.Fy / pts_in_view[:, 2] + viewpoint_cam.Cy,
                    ],
                    -1,
                ).float()

                H, W = gt_image.shape[1:3]
                ix, iy = torch.meshgrid(torch.arange(W), torch.arange(H), indexing="xy")
                pixels = torch.stack([ix, iy], dim=-1).float().to(pts_proj.device)
                pixel_noise = torch.norm(pts_proj - pixels.reshape(*pts_proj.shape), dim=-1)

                d_mask = d_mask & (pixel_noise < opt.multi_view_pixel_noise_th)
                if d_mask.sum() > 0:
                    weights = (1.0 / torch.exp(pixel_noise)).detach()
                    weights[~d_mask] = 0
                    geo_loss = opt.multi_view_geo_weight * ((weights * pixel_noise)[d_mask]).mean()
                    loss += geo_loss

        # Backpropagation
        loss.backward()
        iter_end.record()
        torch.cuda.synchronize()

        # Densification and Pruning
        with torch.no_grad():
            if iteration < opt.densify_until_iter:
                mask = (render_pkg["out_observe"] > 0) & visibility_filter
                gaussians.max_radii2D[mask] = torch.max(gaussians.max_radii2D[mask], radii[mask])
                viewspace_abs = render_pkg["viewspace_points_abs"]
                gaussians.add_densification_stats(viewspace_point_tensor, viewspace_abs, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold,
                        opt.densify_abs_grad_threshold,
                        opt.opacity_cull_threshold,
                        scene.cameras_extent,
                        size_threshold,
                    )

            # Prune multi-view unobserved Gaussians
            if opt.use_multi_view_trim and iteration % 1000 == 0 and iteration < opt.densify_until_iter:
                observe_cnt = torch.zeros_like(gaussians.get_opacity)
                for view in scene.getTrainCameras()[::4]:  # Subsample for speed
                    out_obs = render(view, gaussians, pipe, bg, app_model=app_model, return_plane=False, return_depth_normal=False)["out_observe"]
                    observe_cnt[out_obs > 0] += 1
                prune_mask = (observe_cnt < 2).squeeze()
                if prune_mask.sum() > 0:
                    gaussians.prune_points(prune_mask)

            # Reset opacity
            if iteration < opt.densify_until_iter and iteration % opt.opacity_reset_interval == 0:
                gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                app_model.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                app_model.optimizer.zero_grad(set_to_none=True)

            # Checkpoints
            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint ({len(gaussians.get_xyz)} Gaussians)...")
                torch.save((gaussians.capture(), iteration), os.path.join(dataset.model_path, f"chkpnt{iteration}.pth"))
                app_model.save_weights(dataset.model_path, iteration)

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Model...")
                scene.save(iteration)

            # Progress tracking
            ema_loss = 0.9 * ema_loss + 0.1 * loss.item()
            ema_rgb = 0.9 * ema_rgb + 0.1 * image_loss.item()
            ema_depth = 0.9 * ema_depth + 0.1 * depth_loss_mm
            ema_norm = 0.9 * ema_norm + 0.1 * normal_loss_val.item()

            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{ema_loss:.4f}",
                    "RGB": f"{ema_rgb:.4f}",
                    "D(mm)": f"{ema_depth:.2f}",
                    "Norm": f"{ema_norm:.4f}",
                    "GS": len(gaussians.get_xyz),
                })
                progress_bar.update(10)

            if iteration % 100 == 0:
                log_file.write(f"{iteration},{loss.item():.5f},{image_loss.item():.5f},{depth_loss_mm:.4f},{normal_loss_val.item():.5f},{min_scale_loss.item():.6f},{len(gaussians.get_xyz)}\n")
                log_file.flush()

    progress_bar.close()
    log_file.close()

    # Final save
    print(f"\n[PGSR] Training Complete! Final Gaussians: {len(gaussians.get_xyz)}")
    scene.save(opt.iterations)
    torch.save((gaussians.capture(), opt.iterations), os.path.join(dataset.model_path, f"chkpnt{opt.iterations}.pth"))
    app_model.save_weights(dataset.model_path, opt.iterations)


def main():
    parser = ArgumentParser(description="PGSR Surface Reconstruction with D405 Depth Supervision")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    # Custom inspection options
    parser.add_argument("--depth_weight", type=float, default=20.0, help="Weight for metric depth loss")
    parser.add_argument("--depth_from_iter", type=int, default=100, help="Iteration to start depth loss")
    parser.add_argument("--chassis_mask_path", type=str, default="experiments/20261124_cir1_sunfaded_3dgs/static_chassis_mask.png")
    parser.add_argument("--saving_iterations", nargs="+", type=int, default=[5000, 10000, 15000])
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[5000, 10000, 15000])
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--debug_from", type=int, default=-1)

    args = parser.parse_args()

    # Set parameters tuned for HERO 2.1 crawling sequence
    dataset = lp.extract(args)
    opt = op.extract(args)
    pipe = pp.extract(args)

    opt.depth_weight = args.depth_weight
    opt.depth_from_iter = args.depth_from_iter
    opt.chassis_mask_path = args.chassis_mask_path
    dataset.multi_view_min_dis = 0.001 * float(os.environ.get("PGSR_SCENE_SCALE", "1"))  # 1 mm minimum distance for fine crawler steps (scene units)
    dataset.multi_view_max_dis = 1.5 * float(os.environ.get("PGSR_SCENE_SCALE", "1"))  # PGSR default 1.5, kept metric-equivalent under PGSR_SCENE_SCALE

    safe_state(False)
    training(
        dataset,
        opt,
        pipe,
        saving_iterations=args.saving_iterations,
        checkpoint_iterations=args.checkpoint_iterations,
        checkpoint=args.checkpoint,
        debug_from=args.debug_from,
    )


if __name__ == "__main__":
    main()
