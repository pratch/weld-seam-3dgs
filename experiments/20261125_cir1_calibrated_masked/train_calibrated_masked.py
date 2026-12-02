#!/usr/bin/env python3
"""
train_calibrated_masked.py

Hand-Eye Calibrated + Pose-Optimized + Specular-Masked + Depth-Supervised 3DGS
for HERO 2.1 cir1 weld inspection:
1. Seeded with R_z(-90) hand-eye calibrated FAST-LIO2 poses.
2. Per-frame CameraOptModule (--pose-opt) refines residual ~7px odometry jitter.
3. Dynamic dilated specular highlight masking excludes saturated LED glare (> 225/255)
   from RGB loss so every weld point is reconstructed from non-glare views.
4. Static robot chassis masking excludes crawler bumper/wheels.
5. D405 metric depth supervision locks Gaussians to the physical 2.65mm weld crown.
"""

import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import tyro
import yaml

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
from gsplat.strategy import MCMCStrategy
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from utils import knn, rgb_to_sh, set_random_seed


class DatasetWithDepth(Dataset):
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
    data_dir: str = "experiments/20261125_cir1_calibrated_masked/data_cir1_cal"
    result_dir: str = "experiments/20261125_cir1_calibrated_masked/results"
    depth_scale: float = 0.0001

    # Masking
    mask_chassis: bool = True
    chassis_mask_path: str = "experiments/20261124_cir1_sunfaded_3dgs/static_chassis_mask.png"
    mask_specular: bool = True
    specular_thresh: float = 200.0 / 255.0
    specular_dilate: int = 9

    # Pose Optimization (bounded & regularized so it snaps ~6px jitter without exploding)
    pose_opt: bool = True
    pose_opt_lr: float = 5e-5
    pose_reg: float = 0.05

    # Loss Weights
    ssim_lambda: float = 0.2
    depth_lambda: float = 15.0

    # 3DGS Architecture
    sh_degree: int = 3
    packed: bool = True
    near_plane: float = 0.01
    far_plane: float = 0.35

    # Schedule
    batch_size: int = 1
    max_steps: int = 15000
    test_every: int = 16
    eval_steps: List[int] = field(default_factory=lambda: [3000, 7500, 15000])
    save_steps: List[int] = field(default_factory=lambda: [7500, 15000])

    # LRs
    means_lr: float = 1.6e-4
    scales_lr: float = 5.0e-3
    quats_lr: float = 1.0e-3
    opacities_lr: float = 5.0e-2
    colors_lr: float = 1.0e-2

    # MCMC
    cap_max: int = 300000
    refine_every: int = 100
    start_refine: int = 500
    end_refine: int = 14000


class Runner:
    def __init__(self, cfg: Config):
        set_random_seed(42)
        self.cfg = cfg
        self.device = "cuda:0"
        os.makedirs(cfg.result_dir, exist_ok=True)
        self.ckpt_dir = f"{cfg.result_dir}/ckpts"
        os.makedirs(self.ckpt_dir, exist_ok=True)
        with open(f"{cfg.result_dir}/cfg.yml", "w") as f:
            yaml.dump(cfg, f)

        self.parser = Parser(
            data_dir=cfg.data_dir,
            factor=1,
            normalize=False,
            test_every=cfg.test_every,
        )
        self.trainset = DatasetWithDepth(self.parser, split="train", depth_scale=cfg.depth_scale)
        self.valset = DatasetWithDepth(self.parser, split="val", depth_scale=cfg.depth_scale)
        self.scene_scale = self.parser.scene_scale * 1.1

        # Static chassis mask
        self.chassis_mask = None
        if cfg.mask_chassis and os.path.exists(cfg.chassis_mask_path):
            m = cv2.imread(cfg.chassis_mask_path, cv2.IMREAD_GRAYSCALE)
            self.chassis_mask = torch.from_numpy((m > 127).astype(np.float32)).to(self.device).unsqueeze(0).unsqueeze(-1)
            print(f"[Mask] Loaded chassis mask ({self.chassis_mask.mean().item():.1%} valid)")

        # Initialize Splats
        points = torch.from_numpy(self.parser.points).float()
        rgbs = torch.from_numpy(self.parser.points_rgb / 255.0).float()
        dist2_avg = (knn(points, 4)[:, 1:] ** 2).mean(dim=-1)
        scales = torch.log(torch.sqrt(dist2_avg).clamp_min(1e-6))[..., None].repeat(1, 3)
        quats = torch.rand((len(points), 4))
        opacities = torch.logit(torch.full((len(points),), 0.1))
        colors = torch.zeros((len(points), (cfg.sh_degree + 1) ** 2, 3))
        colors[:, 0, :] = rgb_to_sh(rgbs)

        params = [
            ("means", torch.nn.Parameter(points), cfg.means_lr * self.scene_scale),
            ("scales", torch.nn.Parameter(scales), cfg.scales_lr),
            ("quats", torch.nn.Parameter(quats), cfg.quats_lr),
            ("opacities", torch.nn.Parameter(opacities), cfg.opacities_lr),
            ("sh0", torch.nn.Parameter(colors[:, :1, :]), cfg.colors_lr),
            ("shN", torch.nn.Parameter(colors[:, 1:, :]), cfg.colors_lr / 20.0),
        ]
        self.splats = torch.nn.ParameterDict({n: v for n, v, _ in params}).to(self.device)
        self.optimizers = {n: torch.optim.Adam([{"params": self.splats[n], "lr": lr}], eps=1e-15) for n, _, lr in params}

        self.pose_adjust = None
        self.pose_opt = None
        if cfg.pose_opt:
            self.pose_adjust = CameraOptModule(len(self.trainset)).to(self.device)
            self.pose_adjust.zero_init()
            self.pose_opt = torch.optim.Adam(self.pose_adjust.parameters(), lr=cfg.pose_opt_lr, eps=1e-15)
            print(f"[PoseOpt] Initialized CameraOptModule (zero_init) for {len(self.trainset)} train views (lr={cfg.pose_opt_lr})")

        self.strategy = MCMCStrategy(
            cap_max=cfg.cap_max,
            refine_start_iter=cfg.start_refine,
            refine_stop_iter=cfg.end_refine,
            refine_every=cfg.refine_every,
        )
        self.strategy_state = self.strategy.initialize_state()
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)

    def rasterize(self, camtoworlds, Ks, width, height, sh_degree):
        means = self.splats["means"]
        quats = self.splats["quats"]
        scales = torch.exp(self.splats["scales"])
        opacities = torch.sigmoid(self.splats["opacities"])
        colors = torch.cat([self.splats["sh0"], self.splats["shN"]], 1)
        renders, alphas, info = rasterization(
            means=means, quats=quats, scales=scales, opacities=opacities, colors=colors,
            viewmats=torch.linalg.inv(camtoworlds), Ks=Ks, width=width, height=height,
            packed=self.cfg.packed, sh_degree=sh_degree,
            near_plane=self.cfg.near_plane, far_plane=self.cfg.far_plane,
            render_mode="RGB+ED",
        )
        return renders, alphas, info

    def train(self):
        cfg = self.cfg
        trainloader = torch.utils.data.DataLoader(self.trainset, batch_size=cfg.batch_size, shuffle=True, num_workers=4, pin_memory=True)
        train_iter = iter(trainloader)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizers["means"],
            gamma=(1.6e-6 / (cfg.means_lr * self.scene_scale)) ** (1.0 / cfg.max_steps),
        )

        pbar = tqdm.tqdm(range(cfg.max_steps))
        for step in pbar:
            try:
                data = next(train_iter)
            except StopIteration:
                train_iter = iter(trainloader)
                data = next(train_iter)

            camtoworlds = data["camtoworld"].to(self.device)
            Ks = data["K"].to(self.device)
            pixels = data["image"].to(self.device) / 255.0
            image_ids = data["image_id"].to(self.device)
            depth_gt = data["depth"].to(self.device)
            depth_valid = data["depth_valid"].to(self.device)
            height, width = pixels.shape[1:3]

            # Static chassis mask
            chassis_m = self.chassis_mask if self.chassis_mask is not None else torch.ones((1, height, width, 1), device=self.device)

            # Dynamic dilated specular glare mask
            rgb_mask = chassis_m.clone()
            if cfg.mask_specular:
                glare = (pixels.max(dim=-1, keepdim=True).values > cfg.specular_thresh).float()  # (B, H, W, 1)
                if cfg.specular_dilate > 1:
                    pad = cfg.specular_dilate // 2
                    glare = F.max_pool2d(glare.permute(0, 3, 1, 2), kernel_size=cfg.specular_dilate, stride=1, padding=pad).permute(0, 2, 3, 1)
                rgb_mask = rgb_mask * (1.0 - glare)

            if self.pose_adjust is not None:
                camtoworlds = self.pose_adjust(camtoworlds, image_ids)

            self.strategy.step_pre_backward(params=self.splats, optimizers=self.optimizers, state=self.strategy_state, step=step)

            renders, alphas, info = self.rasterize(camtoworlds, Ks, width, height, cfg.sh_degree)
            pred_rgb = torch.clamp(renders[..., :3], 0.0, 1.0)
            pred_depth = renders[..., 3:4]

            # Masked RGB loss (excludes chassis + specular glare)
            mask_p = rgb_mask.permute(0, 3, 1, 2)
            l1_loss = (torch.abs(pred_rgb - pixels) * rgb_mask).sum() / (rgb_mask.sum() * 3.0 + 1e-6)
            ssim_loss = 1.0 - self.ssim(pred_rgb.permute(0, 3, 1, 2) * mask_p, pixels.permute(0, 3, 1, 2) * mask_p)
            rgb_loss = (1.0 - cfg.ssim_lambda) * l1_loss + cfg.ssim_lambda * ssim_loss

            # Metric D405 depth loss (excludes chassis, requires valid depth)
            d_mask = chassis_m * depth_valid.float() * (alphas > 0.5).float()
            if d_mask.sum() > 0:
                depth_loss = (torch.abs(pred_depth - depth_gt) * d_mask).sum() / (d_mask.sum() + 1e-6)
                d_err_mm = depth_loss.item() * 1000.0
            else:
                depth_loss = torch.tensor(0.0, device=self.device)
                d_err_mm = 0.0

            total_loss = rgb_loss + cfg.depth_lambda * depth_loss
            if self.pose_adjust is not None:
                # L2 prior keeps pose adjustments small (~mm / ~deg)
                pose_delta = self.pose_adjust.embeds.weight[image_ids]
                total_loss = total_loss + cfg.pose_reg * (pose_delta ** 2).mean()
            total_loss.backward()

            pbar.set_description(f"L={total_loss.item():.3f}|RGB={rgb_loss.item():.3f}|D={d_err_mm:.1f}mm|GS={len(self.splats['means'])}")

            self.strategy.step_post_backward(
                params=self.splats, optimizers=self.optimizers, state=self.strategy_state,
                step=step, info=info, lr=scheduler.get_last_lr()[0]
            )
            for opt in self.optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)
            if self.pose_opt is not None:
                self.pose_opt.step()
                self.pose_opt.zero_grad(set_to_none=True)
            scheduler.step()

            if step in [i - 1 for i in cfg.eval_steps]:
                self.eval(step)
            if step in [i - 1 for i in cfg.save_steps] or step == cfg.max_steps - 1:
                save_data = {
                    "step": step,
                    "splats": {k: v.data for k, v in self.splats.items()},
                }
                if self.pose_adjust is not None:
                    save_data["pose_adjust"] = self.pose_adjust.state_dict()
                torch.save(save_data, f"{self.ckpt_dir}/ckpt_{step}_rank0.pt")

    @torch.no_grad()
    def eval(self, step: int):
        cfg = self.cfg
        psnrs, ssims, d_errs = [], [], []
        for data in self.valset:
            camtoworlds = data["camtoworld"].to(self.device).unsqueeze(0)
            Ks = data["K"].to(self.device).unsqueeze(0)
            pixels = data["image"].to(self.device).unsqueeze(0) / 255.0
            depth_gt = data["depth"].to(self.device).unsqueeze(0)
            depth_valid = data["depth_valid"].to(self.device).unsqueeze(0)
            h, w = pixels.shape[1:3]
            chassis_m = self.chassis_mask if self.chassis_mask is not None else torch.ones((1, h, w, 1), device=self.device)
            not_glare = (pixels.max(dim=-1, keepdim=True).values <= cfg.specular_thresh).float()
            eval_mask = chassis_m * not_glare

            renders, alphas, _ = self.rasterize(camtoworlds, Ks, w, h, cfg.sh_degree)
            pred_rgb = torch.clamp(renders[..., :3], 0.0, 1.0)
            pred_depth = renders[..., 3:4]

            mask_p = eval_mask.permute(0, 3, 1, 2)
            psnrs.append(self.psnr(pred_rgb.permute(0, 3, 1, 2) * mask_p, pixels.permute(0, 3, 1, 2) * mask_p).item())
            ssims.append(self.ssim(pred_rgb.permute(0, 3, 1, 2) * mask_p, pixels.permute(0, 3, 1, 2) * mask_p).item())
            dm = chassis_m * depth_valid.float() * (alphas > 0.5).float()
            if dm.sum() > 0:
                d_errs.append(((torch.abs(pred_depth - depth_gt) * dm).sum() / (dm.sum() + 1e-6) * 1000.0).item())
        print(f"\n[Eval Step {step + 1}] Non-Glare Masked PSNR: {np.mean(psnrs):.2f} dB | SSIM: {np.mean(ssims):.4f} | Depth Err: {np.mean(d_errs):.2f} mm | GS: {len(self.splats['means'])}")


if __name__ == "__main__":
    cfg = tyro.cli(Config)
    Runner(cfg).train()
