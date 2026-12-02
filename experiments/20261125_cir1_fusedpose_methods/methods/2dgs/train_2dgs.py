#!/usr/bin/env python3
"""
train_2dgs.py

High-Performance Depth-Supervised 2D Gaussian Splatting (2DGS, SIGGRAPH 2024)
Trained on HERO 2.1 Circumferential Weld Inspection (cir1).

Key Features:
1. True 2D planar surfels (2 in-plane scales, no 3rd scale to stretch into needle shards).
2. Exact ray-surfel intersection depth bounded by surfel ellipse radius.
3. 2DGS Ray Distortion Loss (L_dist): collapses multi-layer translucent floaters into a single compact surface sheet.
4. Normal Consistency Loss (L_normal): aligns rendered normals with depth map gradient normals.
5. RealSense D405 metric depth supervision (L_depth): anchors surfels to true 75.4 mm standoff.
6. Static robot crawler chassis masking: prevents chassis reflection from corrupting surface reconstruction.
7. Rigid FAST-LIO2 macro-odometry: no camera pose optimization (--no-pose-opt).
"""

import os
import sys
import json
import time
import math
from pathlib import Path
from argparse import ArgumentParser
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

# Make sure gsplat and dependencies are accessible
import gsplat
from gsplat.rendering import rasterization_2dgs
from gsplat.strategy import DefaultStrategy, MCMCStrategy


def rgb_to_sh(rgb: torch.Tensor) -> torch.Tensor:
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def knn(points: torch.Tensor, k: int = 4) -> torch.Tensor:
    dist = torch.cdist(points, points)
    val, _ = torch.topk(dist, k=k, largest=False)
    return val


class Cir1Dataset(torch.utils.data.Dataset):
    """Loads synchronized D405 RGB, metric depth, camera intrinsics, and FAST-LIO2 poses."""

    def __init__(self, data_dir: Path, mask_path: Path, test_every: int = 16, split: str = "train"):
        self.data_dir = data_dir
        self.images_dir = data_dir / "images"
        self.depth_dir = data_dir / "depth"
        self.split = split

        # Load transforms.json
        with open(data_dir / "transforms.json", "r") as f:
            meta = json.load(f)

        self.fx = float(meta.get("fl_x", 386.707))
        self.fy = float(meta.get("fl_y", 386.510))
        self.cx = float(meta.get("cx", 313.587))
        self.cy = float(meta.get("cy", 241.178))
        self.w = int(meta.get("w", 640))
        self.h = int(meta.get("h", 480))

        all_frames = meta["frames"]
        if split == "train":
            self.frames = [f for idx, f in enumerate(all_frames) if idx % test_every != 0]
        else:
            self.frames = [f for idx, f in enumerate(all_frames) if idx % test_every == 0]

        print(f"[{split.upper()} Set] Loaded {len(self.frames)} frames (test_every={test_every})")

        # Load static chassis mask
        raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        self.mask = (raw_mask > 127).astype(np.float32)  # (H, W)

        # Preload camera K matrix
        self.K = np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        frame = self.frames[idx]
        img_name = Path(frame["file_path"]).name
        c2w = np.array(frame["transform_matrix"], dtype=np.float32)

        # Load RGB image
        img_path = self.images_dir / img_name
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Load D405 hardware depth map
        depth_path = self.depth_dir / img_name
        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth_raw is not None:
            depth_m = depth_raw.astype(np.float32) * float(os.environ.get("D405_M_PER_UNIT", "0.0001"))  # raw -> metres (pose-consistent scale)
        else:
            depth_m = np.zeros((self.h, self.w), dtype=np.float32)

        return {
            "image": torch.from_numpy(rgb),            # (H, W, 3)
            "depth": torch.from_numpy(depth_m),        # (H, W)
            "camtoworld": torch.from_numpy(c2w),       # (4, 4)
            "K": torch.from_numpy(self.K),             # (3, 3)
            "name": img_name,
            "mask": torch.from_numpy(self.mask),       # (H, W)
        }


import plyfile

def load_initial_points(ply_path: Path, max_points: int = 150000) -> Tuple[torch.Tensor, torch.Tensor]:
    """Parse PLY file rapidly using plyfile."""
    print(f"[2DGS Init] Loading metric initialization cloud from {ply_path}...")
    ply = plyfile.PlyData.read(str(ply_path))
    v = ply["vertex"]
    pts_np = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    if "red" in v and "green" in v and "blue" in v:
        rgb_np = np.stack([v["red"], v["green"], v["blue"]], axis=-1).astype(np.float32) / 255.0
    else:
        rgb_np = np.full_like(pts_np, 0.5)

    if len(pts_np) > max_points:
        idx = np.random.choice(len(pts_np), max_points, replace=False)
        pts_np = pts_np[idx]
        rgb_np = rgb_np[idx]

    print(f"[2DGS Init] Loaded {len(pts_np)} points. Bounding box min: {pts_np.min(0)}, max: {pts_np.max(0)}")
    return torch.from_numpy(pts_np), torch.from_numpy(rgb_np)


def create_2dgs_splats(
    pts: torch.Tensor,
    rgbs: torch.Tensor,
    sh_degree: int = 3,
    init_scale: float = 1.0,
    device: str = "cuda"
) -> Tuple[torch.nn.ParameterDict, Dict[str, torch.optim.Optimizer]]:
    N = pts.shape[0]

    # Calculate initial surfel radii via KNN distance on GPU (fast)
    sub_n = min(N, 2048)
    sub_idx = torch.randperm(N)[:sub_n]
    pts_sub = pts[sub_idx].to(device)
    dist = torch.cdist(pts_sub, pts_sub)
    val, _ = torch.topk(dist, k=4, largest=False)
    dist_mean = float(torch.sqrt((val[:, 1:] ** 2).mean(dim=-1)).mean().cpu())
    print(f"[2DGS Init] Mean KNN neighbor distance: {dist_mean*1000.0:.2f} mm")

    scales_val = torch.full((N, 3), math.log(max(dist_mean * init_scale, 0.001)), dtype=torch.float32)
    # Third scale dimension represents surfel thickness (kept small)
    scales_val[:, 2] = math.log(1e-4)

    # Initial random rotation quaternion
    quats = torch.rand((N, 4), dtype=torch.float32)
    quats = F.normalize(quats, dim=-1)

    opacities = torch.logit(torch.full((N,), 0.1, dtype=torch.float32))

    # SH colors
    colors = torch.zeros((N, (sh_degree + 1) ** 2, 3), dtype=torch.float32)
    colors[:, 0, :] = rgb_to_sh(rgbs)

    params = [
        ("means", torch.nn.Parameter(pts.to(device)), 1.6e-4),
        ("scales", torch.nn.Parameter(scales_val.to(device)), 5e-3),
        ("quats", torch.nn.Parameter(quats.to(device)), 1e-3),
        ("opacities", torch.nn.Parameter(opacities.to(device)), 5e-2),
        ("sh0", torch.nn.Parameter(colors[:, :1, :].to(device)), 2.5e-3),
        ("shN", torch.nn.Parameter(colors[:, 1:, :].to(device)), 2.5e-3 / 20.0),
    ]

    splats = torch.nn.ParameterDict({n: v for n, v, _ in params})
    optimizers = {
        name: torch.optim.Adam([{"params": splats[name], "lr": lr}], eps=1e-15, betas=(0.9, 0.999))
        for name, _, lr in params
    }

    return splats, optimizers


def train_2dgs(args):
    device = "cuda"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save arguments
    with open(out_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # 1. Dataset & Dataloader
    data_dir = Path(args.data_dir)
    mask_path = Path(args.chassis_mask)
    train_dataset = Cir1Dataset(data_dir, mask_path, test_every=args.test_every, split="train")
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=1, shuffle=True, num_workers=4, pin_memory=True
    )
    train_iter = iter(train_loader)

    # 2. Initialize 2DGS Model
    pts, rgbs = load_initial_points(Path(args.init_ply))
    splats, optimizers = create_2dgs_splats(pts, rgbs, sh_degree=args.sh_degree, device=device)

    # 3. 2DGS Densification Strategy
    if args.strategy == "mcmc":
        # Same budget/strategy as the vanilla 3DGS reference (train_ablation.py: MCMC, cap 300k).
        strategy = MCMCStrategy(cap_max=args.cap_max, refine_start_iter=500, refine_stop_iter=args.max_steps,
                                refine_every=100, min_opacity=0.005, verbose=False)
    else:
      strategy = DefaultStrategy(
        verbose=False,
        prune_opa=0.005,
        grow_grad2d=0.0002,
        refine_start_iter=500,
        refine_stop_iter=args.max_steps,
        reset_every=3000,
        refine_every=100,
        absgrad=False,
        key_for_gradient="gradient_2dgs",  # Required 2DGS gradient key
    )
    strategy.check_sanity(splats, optimizers)
    is_mcmc = isinstance(strategy, MCMCStrategy)
    strategy_state = strategy.initialize_state()

    # Schedulers
    schedulers = [
        torch.optim.lr_scheduler.ExponentialLR(
            optimizers["means"], gamma=(1.6e-6 / 1.6e-4) ** (1.0 / args.max_steps)
        )
    ]

    # Metrics
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    print("\n=======================================================")
    print(" Starting Depth-Supervised 2DGS Surface Training        ")
    print(f" Target: {out_dir}")
    print(f" Total Steps: {args.max_steps}")
    print(f" Depth Lambda: {args.depth_lambda} (starts iter {args.depth_from_iter})")
    print(f" Normal Lambda: {args.normal_lambda}")
    print(f" Dist Lambda: {args.dist_lambda}")
    print(f" Initial Surfel Count: {len(splats['means'])}")
    print("=======================================================\n")

    pbar = tqdm.tqdm(range(1, args.max_steps + 1), desc="2DGS Training")
    start_time = time.time()

    for step in pbar:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        pixels = batch["image"].to(device)       # (1, H, W, 3)
        depth_gt = batch["depth"].to(device)     # (1, H, W)
        camtoworlds = batch["camtoworld"].to(device) # (1, 4, 4)
        Ks = batch["K"].to(device)               # (1, 3, 3)
        mask = batch["mask"].to(device).unsqueeze(-1) # (1, H, W, 1)

        H, W = pixels.shape[1:3]

        # SH schedule
        sh_degree_cur = min(step // 1000, args.sh_degree)
        colors = torch.cat([splats["sh0"], splats["shN"]], 1)

        # Forward 2DGS rasterization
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
            distloss=True,
            near_plane=0.01,
            far_plane=2.0,
            sh_degree=sh_degree_cur,
        )

        pred_rgb = render_colors[..., :3].clamp(0.0, 1.0)
        pred_depth = render_colors[..., 3:4]  # Unbiased exact ray-surfel depth

        # 1. RGB Photometric Loss with Chassis Masking
        l1_diff = (pred_rgb - pixels).abs() * mask
        l1_loss = l1_diff.sum() / (mask.sum() * 3.0 + 1e-6)
        ssim_loss = 1.0 - ssim_metric(
            pred_rgb.permute(0, 3, 1, 2) * mask.permute(0, 3, 1, 2),
            pixels.permute(0, 3, 1, 2) * mask.permute(0, 3, 1, 2),
        )
        rgb_loss = 0.8 * l1_loss + 0.2 * ssim_loss

        total_loss = rgb_loss

        # 2. D405 Metric Depth Loss
        depth_err_mm = 0.0
        if step >= args.depth_from_iter and args.depth_lambda > 0.0:
            depth_valid = (
                (depth_gt > 0.04)
                & (depth_gt < 0.18)
                & (mask.squeeze(-1) > 0.5)
                & (render_alphas.squeeze(-1) > 0.5)
            )
            if depth_valid.sum() > 100:
                depth_diff = (pred_depth.squeeze(-1)[depth_valid] - depth_gt[depth_valid]).abs()
                depth_loss = depth_diff.mean()
                depth_err_mm = depth_loss.item() * 1000.0
                total_loss += args.depth_lambda * depth_loss

        # 3. 2DGS Normal Consistency Loss
        normal_loss_val = 0.0
        if args.normal_lambda > 0.0 and step >= 500:
            normal_error = 1.0 - (render_normals * normals_from_depth).sum(dim=-1, keepdim=True)
            normal_loss = (normal_error * mask).sum() / (mask.sum() + 1e-6)
            normal_loss_val = normal_loss.item()
            total_loss += args.normal_lambda * normal_loss

        # 4. 2DGS Ray Distortion Loss (Eliminates multi-layer floaters)
        dist_loss_val = 0.0
        if args.dist_lambda > 0.0 and step >= 500:
            dist_loss = render_distort.mean()
            dist_loss_val = dist_loss.item()
            total_loss += args.dist_lambda * dist_loss

        # Pre-backward densification hook
        strategy.step_pre_backward(
            params=splats, optimizers=optimizers, state=strategy_state, step=step, info=info
        )

        # Backpropagation
        total_loss.backward()

        # Defensive gradient sanitization against grazing rays
        if splats["means"].grad is not None:
            torch.nan_to_num_(splats["means"].grad, nan=0.0, posinf=0.0, neginf=0.0)

        # Post-backward densification hook
        if is_mcmc:
            strategy.step_post_backward(params=splats, optimizers=optimizers, state=strategy_state, step=step,
                                        info=info, lr=schedulers[0].get_last_lr()[0])
        else:
            strategy.step_post_backward(
                params=splats,
                optimizers=optimizers,
                state=strategy_state,
                step=step,
                info=info,
            )

        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)

        for sched in schedulers:
            sched.step()

        if step % 20 == 0 or step == args.max_steps:
            pbar.set_description(
                f"L={total_loss.item():.3f} | RGB={rgb_loss.item():.3f} | D_err={depth_err_mm:.1f}mm | N_loss={normal_loss_val:.3f} | Surfel={len(splats['means'])}"
            )

        # Save Checkpoints
        if step in args.save_steps:
            save_path = ckpt_dir / f"chkpnt{step}.pt"
            torch.save(
                {
                    "step": step,
                    "splats": {k: v.detach().cpu() for k, v in splats.items()},
                },
                str(save_path),
            )
            print(f"\n[ITER {step}] Saved checkpoint to {save_path} ({len(splats['means'])} surfels)")

    elapsed = time.time() - start_time
    print(f"\n[2DGS] Training completed in {elapsed/60.0:.2f} minutes! Final Surfel Count: {len(splats['means'])}\n")


def main():
    parser = ArgumentParser(description="Train Depth-Supervised 2DGS Surface Model")
    parser.add_argument("--data_dir", type=str, default="experiments/20261124_cir1_sunfaded_3dgs/data_cir1_depth")
    parser.add_argument("--output_dir", type=str, default="experiments/20261125_cir1_2dgs_surface/output/cir1_2dgs_depth_l20")
    parser.add_argument("--chassis_mask", type=str, default="experiments/20261124_cir1_sunfaded_3dgs/static_chassis_mask.png")
    parser.add_argument("--init_ply", type=str, default="experiments/20261124_cir1_sunfaded_3dgs/data_cir1_depth/initial_points_d405.ply")
    parser.add_argument("--max_steps", type=int, default=15000)
    parser.add_argument("--depth_lambda", type=float, default=20.0)
    parser.add_argument("--depth_from_iter", type=int, default=100)
    parser.add_argument("--normal_lambda", type=float, default=0.05)
    parser.add_argument("--dist_lambda", type=float, default=0.0)
    parser.add_argument("--sh_degree", type=int, default=3)
    parser.add_argument("--strategy", choices=["default", "mcmc"], default="default")
    parser.add_argument("--cap_max", type=int, default=300000)
    parser.add_argument("--test_every", type=int, default=16)
    parser.add_argument("--save_steps", nargs="+", type=int, default=[5000, 10000, 15000])

    args = parser.parse_args()
    train_2dgs(args)


if __name__ == "__main__":
    main()
