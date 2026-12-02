#!/usr/bin/env python3
"""
train_depth_supervised.py

Depth-Supervised 3D Gaussian Splatting for HERO 2.1 Inspection (cir1).
Integrates:
- D405 metric depth supervision loss (L_depth) to rigidly anchor Gaussians to the 2.65mm weld bead
- Photometric RGB loss (L1 + SSIM)
- Binary robot chassis masking to prevent spurious gradients from robot body
- Full logging of RGB loss, depth loss (L1 in mm), PSNR, and SSIM
"""

import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import tyro
import yaml

# Add gsplat and ablation paths
ROOT_DIR = Path(__file__).resolve().parents[2]
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"
ABLATION_DIR = ROOT_DIR / "experiments" / "20261123_masking_highlight_ablation"

sys.path.insert(0, str(ABLATION_DIR))
sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
sys.path.insert(0, GSPLAT_ROOT)

os.environ["CUDA_HOME"] = "/usr/local/cuda-11.8"
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

from datasets.colmap import Dataset, Parser
from gsplat import export_splats
from gsplat.optimizers import SelectiveAdam
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from utils import knn, rgb_to_sh, set_random_seed


class DatasetWithDepth(Dataset):
    """Dataset wrapper providing synchronized D405 metric depth maps."""

    def __init__(self, parser: Parser, split: str = "train", depth_scale: float = 0.0001, **kwargs):
        super().__init__(parser, split=split, **kwargs)
        self.depth_scale = depth_scale
        self.depth_dir = Path(parser.data_dir) / "depth"

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        data = super().__getitem__(item)
        image_idx = self.indices[item]
        img_name = self.parser.image_names[image_idx]
        depth_file = self.depth_dir / img_name

        if depth_file.exists():
            depth_raw = cv2.imread(str(depth_file), cv2.IMREAD_UNCHANGED)
            depth_m = depth_raw.astype(np.float32) * self.depth_scale
            valid = (depth_m > 0.04) & (depth_m < 0.20)
        else:
            h, w = data["image"].shape[:2]
            depth_m = np.zeros((h, w), dtype=np.float32)
            valid = np.zeros((h, w), dtype=bool)

        data["depth"] = torch.from_numpy(depth_m).float().unsqueeze(-1)
        data["depth_valid"] = torch.from_numpy(valid).bool().unsqueeze(-1)
        return data


@dataclass
class Config:
    # Data & Paths
    data_dir: str = "experiments/20261124_cir1_sunfaded_3dgs/data_cir1_depth"
    result_dir: str = "experiments/20261124_cir1_sunfaded_3dgs/results_depth_supervised"
    depth_scale: float = 0.0001 # RealSense D405: 0.1 mm = 0.0001 m

    # Chassis masking
    mask_chassis: bool = True
    chassis_mask_path: str = "experiments/20261124_cir1_sunfaded_3dgs/static_chassis_mask.png"

    # Loss Weights
    ssim_lambda: float = 0.2
    depth_lambda: float = 20.0 # Weight for metric depth loss (L1 in meters)
    depth_loss_type: str = "l1" # "l1" or "relative"

    # 3DGS Architecture
    sh_degree: int = 3
    packed: bool = True
    sparse_grad: bool = False
    camera_model: str = "pinhole"
    near_plane: float = 0.01
    far_plane: float = 10.0

    # Training schedule
    batch_size: int = 1
    max_steps: int = 15000
    test_every: int = 16
    eval_steps: List[int] = field(default_factory=lambda: [1000, 5000, 10000, 15000])
    save_steps: List[int] = field(default_factory=lambda: [5000, 10000, 15000])

    # Learning rates
    means_lr: float = 1.6e-4
    scales_lr: float = 5.0e-3
    quats_lr: float = 1.0e-3
    opacities_lr: float = 5.0e-2
    colors_lr: float = 1.0e-2

    # MCMC Strategy
    cap_max: int = 300000
    refine_every: int = 100
    start_refine: int = 500
    end_refine: int = 14000


class Runner:
    def __init__(self, local_rank: int, world_rank: int, world_size: int, cfg: Config):
        set_random_seed(42 + local_rank)
        self.cfg = cfg
        self.world_rank = world_rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = f"cuda:{local_rank}"

        if world_rank == 0:
            os.makedirs(cfg.result_dir, exist_ok=True)
            with open(f"{cfg.result_dir}/cfg.yml", "w") as f:
                yaml.dump(cfg, f)

        # Dataset & Parser: Metric world space (normalize=False)
        self.parser = Parser(
            data_dir=cfg.data_dir,
            factor=1,
            normalize=False, # Native metric scale (meters)
            test_every=cfg.test_every,
        )

        self.trainset = DatasetWithDepth(self.parser, split="train", depth_scale=cfg.depth_scale)
        self.valset = DatasetWithDepth(self.parser, split="val", depth_scale=cfg.depth_scale)
        self.scene_scale = self.parser.scene_scale * 1.1

        # Chassis Mask
        self.chassis_mask = None
        if cfg.mask_chassis and os.path.exists(cfg.chassis_mask_path):
            c_mask = cv2.imread(cfg.chassis_mask_path, cv2.IMREAD_GRAYSCALE)
            self.chassis_mask = torch.from_numpy(c_mask > 128).float().unsqueeze(0).unsqueeze(-1).to(self.device)
            print(f"Loaded chassis mask (valid ratio: {self.chassis_mask.mean().item():.3f})")

        # Initialize Gaussians from D405 clean back-projected point cloud
        init_means = torch.tensor(self.parser.points, dtype=torch.float32, device=self.device)
        init_rgbs = torch.tensor(self.parser.points_rgb, dtype=torch.float32, device=self.device) / 255.0
        N = len(init_means)

        dists = knn(init_means, 4)
        init_scales = torch.clamp_min(dists.mean(dim=-1, keepdim=True), 1e-7).repeat(1, 3)
        init_quats = torch.zeros((N, 4), device=self.device)
        init_quats[:, 0] = 1.0
        init_opacities = torch.logit(torch.full((N,), 0.1, device=self.device))

        sh0 = rgb_to_sh(init_rgbs).unsqueeze(1)
        params = [
            ("means", torch.nn.Parameter(init_means), cfg.means_lr * self.scene_scale),
            ("scales", torch.nn.Parameter(torch.log(init_scales)), cfg.scales_lr),
            ("quats", torch.nn.Parameter(init_quats), cfg.quats_lr),
            ("opacities", torch.nn.Parameter(init_opacities), cfg.opacities_lr),
            ("sh0", torch.nn.Parameter(sh0), cfg.colors_lr),
        ]
        if cfg.sh_degree > 0:
            shN = torch.zeros((N, (cfg.sh_degree + 1) ** 2 - 1, 3), device=self.device)
            params.append(("shN", torch.nn.Parameter(shN), cfg.colors_lr / 20.0))

        self.splats = torch.nn.ParameterDict({k: v for k, v, _ in params})

        # Optimizers
        self.optimizers = {
            k: torch.optim.Adam([{"params": v, "lr": lr}], eps=1e-15)
            for k, v, lr in params
        }

        # MCMC Strategy with zero opacity regularization
        self.strategy = MCMCStrategy(
            cap_max=cfg.cap_max,
            refine_every=cfg.refine_every,
            refine_start_iter=cfg.start_refine,
            refine_stop_iter=cfg.end_refine,
            verbose=False,
        )
        self.strategy_state = self.strategy.initialize_state()

        # Metrics
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)

        self.render_dir = f"{cfg.result_dir}/renders"
        self.ckpt_dir = f"{cfg.result_dir}/ckpts"
        os.makedirs(self.render_dir, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)

    def rasterize_splats(self, camtoworlds, Ks, width, height, sh_degree=0):
        means = self.splats["means"]
        quats = self.splats["quats"]
        scales = torch.exp(self.splats["scales"])
        opacities = torch.sigmoid(self.splats["opacities"])

        if self.cfg.sh_degree > 0:
            colors = torch.cat([self.splats["sh0"], self.splats["shN"]], dim=1)
        else:
            colors = self.splats["sh0"]

        renders, alphas, info = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=torch.linalg.inv(camtoworlds),
            Ks=Ks,
            width=width,
            height=height,
            packed=self.cfg.packed,
            absgrad=False,
            sparse_grad=self.cfg.sparse_grad,
            rasterize_mode="classic",
            distributed=self.world_size > 1,
            camera_model=self.cfg.camera_model,
            near_plane=self.cfg.near_plane,
            far_plane=self.cfg.far_plane,
            render_mode="RGB+ED",
            sh_degree=sh_degree,
        )
        return renders, alphas, info

    def train(self):
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank

        trainloader = torch.utils.data.DataLoader(
            self.trainset, batch_size=cfg.batch_size, shuffle=True, num_workers=4, persistent_workers=True, pin_memory=True
        )
        trainloader_iter = iter(trainloader)

        schedulers = [
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["means"],
                gamma=(1.6e-6 / (cfg.means_lr * self.scene_scale)) ** (1.0 / cfg.max_steps),
            )
        ]

        pbar = tqdm.tqdm(range(cfg.max_steps), disable=world_rank != 0)

        for step in pbar:
            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
                data = next(trainloader_iter)

            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            depth_gt = data["depth"].to(device) # In meters
            depth_valid = data["depth_valid"].to(device) # Bool mask
            height, width = pixels.shape[1:3]

            # Chassis loss mask
            loss_mask = torch.ones((pixels.shape[0], height, width, 1), device=device, dtype=torch.float32)
            if self.chassis_mask is not None:
                loss_mask = loss_mask * self.chassis_mask

            self.strategy.step_pre_backward(
                params=self.splats, optimizers=self.optimizers, state=self.strategy_state, step=step
            )

            renders, alphas, info = self.rasterize_splats(
                camtoworlds=camtoworlds, Ks=Ks, width=width, height=height, sh_degree=cfg.sh_degree
            )
            pred_rgb = torch.clamp(renders[..., :3], 0.0, 1.0)
            pred_depth = renders[..., 3:4] # Rasterized expected depth (meters)

            # 1. RGB Photometric Loss
            mask_p = loss_mask.permute(0, 3, 1, 2)
            l1_diff = torch.abs(pred_rgb - pixels) * loss_mask
            l1_loss = l1_diff.sum() / (loss_mask.sum() * 3.0 + 1e-6)
            ssim_loss = 1.0 - self.ssim(pred_rgb.permute(0, 3, 1, 2) * mask_p, pixels.permute(0, 3, 1, 2) * mask_p)
            rgb_loss = (1.0 - cfg.ssim_lambda) * l1_loss + cfg.ssim_lambda * ssim_loss

            # 2. Metric Depth Supervision Loss
            # Supervise depth where D405 depth is valid and alpha accumulated > 0.5
            depth_mask = loss_mask * depth_valid.float() * (alphas > 0.5).float()
            if cfg.depth_loss_type == "relative":
                depth_diff = torch.abs(pred_depth - depth_gt) / (depth_gt + 1e-4) * depth_mask
            else:
                depth_diff = torch.abs(pred_depth - depth_gt) * depth_mask

            num_d_pixels = depth_mask.sum()
            if num_d_pixels > 0:
                depth_loss = depth_diff.sum() / (num_d_pixels + 1e-6)
                # Compute mean depth error in millimeters for monitoring
                depth_err_mm = (torch.abs(pred_depth - depth_gt) * depth_mask).sum() / (num_d_pixels + 1e-6) * 1000.0
            else:
                depth_loss = torch.tensor(0.0, device=device)
                depth_err_mm = torch.tensor(0.0, device=device)

            # Combined Loss
            total_loss = rgb_loss + cfg.depth_lambda * depth_loss
            total_loss.backward()

            pbar.set_description(
                f"L={total_loss.item():.3f}| RGB={rgb_loss.item():.3f}| D_err={depth_err_mm.item():.1f}mm| GS={len(self.splats['means'])}"
            )

            self.strategy.step_post_backward(
                params=self.splats, optimizers=self.optimizers, state=self.strategy_state,
                step=step, info=info, lr=schedulers[0].get_last_lr()[0]
            )

            for optimizer in self.optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

            if step in [i - 1 for i in cfg.eval_steps]:
                self.eval(step)

            if world_rank == 0 and (step in [i - 1 for i in cfg.save_steps] or step == cfg.max_steps - 1):
                save_data = {
                    "step": step,
                    "splats": {k: v.data for k, v in self.splats.items()},
                }
                torch.save(save_data, f"{self.ckpt_dir}/ckpt_{step}_rank0.pt")

    @torch.no_grad()
    def eval(self, step: int):
        cfg = self.cfg
        device = self.device
        psnrs, ssims, depth_errs = [], [], []

        for data in self.valset:
            camtoworlds = data["camtoworld"].to(device).unsqueeze(0)
            Ks = data["K"].to(device).unsqueeze(0)
            pixels = data["image"].to(device).unsqueeze(0) / 255.0
            depth_gt = data["depth"].to(device).unsqueeze(0)
            depth_valid = data["depth_valid"].to(device).unsqueeze(0)
            height, width = pixels.shape[1:3]

            loss_mask = torch.ones((1, height, width, 1), device=device, dtype=torch.float32)
            if self.chassis_mask is not None:
                loss_mask = loss_mask * self.chassis_mask

            renders, alphas, _ = self.rasterize_splats(
                camtoworlds=camtoworlds, Ks=Ks, width=width, height=height, sh_degree=cfg.sh_degree
            )
            pred_rgb = torch.clamp(renders[..., :3], 0.0, 1.0)
            pred_depth = renders[..., 3:4]

            mask_p = loss_mask.permute(0, 3, 1, 2)
            p_val = self.psnr(pred_rgb.permute(0, 3, 1, 2) * mask_p, pixels.permute(0, 3, 1, 2) * mask_p)
            s_val = self.ssim(pred_rgb.permute(0, 3, 1, 2) * mask_p, pixels.permute(0, 3, 1, 2) * mask_p)
            psnrs.append(p_val.item())
            ssims.append(s_val.item())

            d_mask = loss_mask * depth_valid.float() * (alphas > 0.5).float()
            if d_mask.sum() > 0:
                d_err = (torch.abs(pred_depth - depth_gt) * d_mask).sum() / (d_mask.sum() + 1e-6) * 1000.0
                depth_errs.append(d_err.item())

        mean_p = np.mean(psnrs)
        mean_s = np.mean(ssims)
        mean_d = np.mean(depth_errs) if depth_errs else 0.0
        print(f"\n[Eval Step {step + 1}] Masked PSNR: {mean_p:.2f} dB | Masked SSIM: {mean_s:.4f} | Depth Error: {mean_d:.2f} mm | GS count: {len(self.splats['means'])}")


def main():
    cfg = tyro.cli(Config)
    runner = Runner(local_rank=0, world_rank=0, world_size=1, cfg=cfg)
    runner.train()


if __name__ == "__main__":
    main()
