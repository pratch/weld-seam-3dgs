import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# Ensure local experiment folder and gsplat are in sys.path
CURRENT_DIR = str(Path(__file__).parent.resolve())
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if f"{GSPLAT_ROOT}/examples" not in sys.path:
    sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
if GSPLAT_ROOT not in sys.path:
    sys.path.insert(0, GSPLAT_ROOT)

os.environ["CUDA_HOME"] = "/usr/local/cuda-11.8"
CONDA_BIN = "/ist-nas/users/pratchp/conda_envs/gsplat/bin"
CUDA_BIN = "/usr/local/cuda-11.8/bin"
current_path = os.environ.get("PATH", "")
os.environ["PATH"] = f"{CUDA_BIN}:{CONDA_BIN}:{current_path}"

import cv2
import imageio
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import tyro
import yaml
from gsplat.color_correct import color_correct_affine, color_correct_quadratic
from datasets.colmap import Dataset, Parser

from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from typing_extensions import Literal

from opt_utils import CameraOptModule, rotation_6d_to_matrix
from sunfaded_model import SunFadedShadingModule, SunFadedLoss
from utils import knn, rgb_to_sh, set_random_seed

from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy


@dataclass
class Config:
    # Disable viewer
    disable_viewer: bool = False
    # Path to the .pt files to skip training and run evaluation only
    ckpt: Optional[List[str]] = None
    # Render trajectory path
    render_traj_path: str = "interp"

    # Path to the dataset
    data_dir: str = "experiments/20261122_sunfaded_activelight/data_forward"
    # Downsample factor for the dataset
    data_factor: int = 1
    # Directory to save results
    result_dir: str = "experiments/20261123_masking_highlight_ablation/results_sunfaded_chassis"
    # Every N images there is a test image
    test_every: int = 8
    # Random crop size for training
    patch_size: Optional[int] = None
    # A global scaler that applies to the scene size related parameters
    global_scale: float = 1.0
    # Normalize the world space
    normalize_world_space: bool = True
    # Camera model
    camera_model: Literal["pinhole", "ortho", "fisheye"] = "pinhole"
    # Load EXIF exposure metadata from images (if available)
    load_exposure: bool = True

    # Static chassis occlusion mask
    mask_chassis: bool = True
    chassis_mask_path: str = "experiments/20261123_masking_highlight_ablation/static_chassis_mask.png"

    # Port for the viewer server
    port: int = 8080

    # Batch size for training
    batch_size: int = 1
    # A global factor to scale the number of training steps
    steps_scaler: float = 1.0
    # Number of training steps
    max_steps: int = 15000
    # Steps to evaluate the model
    eval_steps: List[int] = field(default_factory=lambda: [5000, 15000])
    # Steps to save the model
    save_steps: List[int] = field(default_factory=lambda: [5000, 15000])
    # Whether to save ply file
    save_ply: bool = False
    # Steps to save the model as ply
    ply_steps: List[int] = field(default_factory=lambda: [15000])
    # Whether to disable video generation during training and evaluation
    disable_video: bool = True

    # Initialization strategy
    init_type: str = "sfm"
    init_num_pts: int = 100_000
    init_extent: float = 3.0
    # Degree of spherical harmonics (1 for metallic sheen + diffuse albedo)
    sh_degree: int = 1
    sh_degree_interval: int = 1000
    # Initial opacity of GS
    init_opa: float = 0.1
    # Initial scale of GS
    init_scale: float = 1.0
    # Weight for SSIM loss
    ssim_lambda: float = 0.2

    # Near plane clipping distance
    near_plane: float = 0.01
    # Far plane clipping distance
    far_plane: float = 10.0

    # Strategy configuration
    strategy: Union[DefaultStrategy, MCMCStrategy] = field(
        default_factory=lambda: MCMCStrategy(
            cap_max=300000,
            noise_lr=500000.0,
            refine_start_iter=500,
            refine_stop_iter=15000,
            refine_every=100,
            min_opacity=0.005,
        )
    )

    packed: bool = False
    sparse_grad: bool = False
    antialiased: bool = False

    # Learning rates for Gaussians
    means_lr: float = 1.6e-4
    scales_lr: float = 5e-3
    opacities_lr: float = 5e-2
    quats_lr: float = 1e-3
    sh0_lr: float = 2.5e-3
    shN_lr: float = 2.5e-3 / 20.0

    # Regularization
    opacity_reg: float = 0.02
    scale_reg: float = 0.02

    # Camera pose optimization
    pose_opt: bool = True
    pose_opt_lr: float = 2e-4
    pose_opt_reg: float = 1e-6
    pose_noise: float = 0.0

    # ── SunFaded Specific Configurations ──
    sunfaded_opt: bool = True
    sunfaded_embed_dim: int = 16
    sunfaded_tile_size: int = 16
    sunfaded_hidden_dim: int = 64
    sunfaded_lr: float = 2e-3
    sunfaded_reg: float = 1e-6
    sunfaded_tv_weight: float = 0.01
    sunfaded_weight_gamma: float = 0.5
    sunfaded_standoff_ref: float = 0.10

    # Evaluation
    use_color_correction_metric: bool = True
    color_correct_method: Literal["affine", "quadratic"] = "affine"
    tb_every: int = 100
    tb_save_image: bool = False
    lpips_net: Literal["vgg", "alex"] = "alex"


class Runner:
    """Runner for training SunFaded Gaussian Splatting with Chassis Masking."""

    def __init__(self, local_rank: int, world_rank: int, world_size: int, cfg: Config) -> None:
        set_random_seed(42 + world_rank)
        self.cfg = cfg
        self.world_rank = world_rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = f"cuda:{local_rank}"

        if world_rank == 0:
            os.makedirs(cfg.result_dir, exist_ok=True)
            with open(f"{cfg.result_dir}/cfg.yml", "w") as f:
                yaml.dump(cfg, f)

        self.parser = Parser(
            data_dir=cfg.data_dir,
            factor=cfg.data_factor,
            normalize=cfg.normalize_world_space,
            test_every=cfg.test_every,
            load_exposure=cfg.load_exposure,
        )

        self.trainset = Dataset(
            self.parser,
            split="train",
            patch_size=cfg.patch_size,
            load_depths=False,
        )
        self.valset = Dataset(self.parser, split="val")
        self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
        print(f"Scene scale: {self.scene_scale}")

        # Load chassis mask if enabled
        self.chassis_mask = None
        if cfg.mask_chassis and os.path.exists(cfg.chassis_mask_path):
            c_mask = cv2.imread(cfg.chassis_mask_path, cv2.IMREAD_GRAYSCALE)
            self.chassis_mask = torch.from_numpy(c_mask > 128).float().unsqueeze(0).unsqueeze(-1).to(self.device)
            print(f"Loaded chassis mask from {cfg.chassis_mask_path} (valid ratio: {self.chassis_mask.mean().item():.3f})")

        # Model initialization
        points = self.parser.points
        if self.parser.points_rgb is not None:
            rgbs = torch.from_numpy(self.parser.points_rgb).float() / 255.0
        else:
            rgbs = torch.rand(len(points), 3)

        # Splats parameters
        N = len(points)
        init_means = torch.from_numpy(points).float()
        dists = knn(init_means, 4)
        init_scales = dists[:, 1:4].mean(dim=-1, keepdim=True).repeat(1, 3) * cfg.init_scale
        init_scales = torch.clamp(init_scales, min=1e-5, max=1.0)
        init_quats = torch.rand(N, 4)
        init_quats = init_quats / torch.norm(init_quats, dim=-1, keepdim=True)
        init_opacities = torch.logit(torch.full((N,), cfg.init_opa))

        # Albedo / color representation
        dim_sh = (cfg.sh_degree + 1) ** 2
        init_sh = torch.zeros(N, dim_sh, 3)
        init_sh[:, 0, :] = rgb_to_sh(rgbs)

        self.splats = torch.nn.ParameterDict({
            "means": torch.nn.Parameter(init_means.to(self.device)),
            "scales": torch.nn.Parameter(torch.log(init_scales).to(self.device)),
            "quats": torch.nn.Parameter(init_quats.to(self.device)),
            "opacities": torch.nn.Parameter(init_opacities.to(self.device)),
            "sh0": torch.nn.Parameter(init_sh[:, 0:1, :].to(self.device)),
        })
        if cfg.sh_degree > 0:
            self.splats["shN"] = torch.nn.Parameter(init_sh[:, 1:, :].to(self.device))

        print(f"Model initialized. Number of GS: {len(self.splats['means'])}")

        # Optimizers
        self.optimizers = {
            "means": torch.optim.Adam(
                [{"params": self.splats["means"], "lr": cfg.means_lr * self.scene_scale}],
                eps=1e-15,
            ),
            "scales": torch.optim.Adam([{"params": self.splats["scales"], "lr": cfg.scales_lr}], eps=1e-15),
            "quats": torch.optim.Adam([{"params": self.splats["quats"], "lr": cfg.quats_lr}], eps=1e-15),
            "opacities": torch.optim.Adam([{"params": self.splats["opacities"], "lr": cfg.opacities_lr}], eps=1e-15),
            "sh0": torch.optim.Adam([{"params": self.splats["sh0"], "lr": cfg.sh0_lr}], eps=1e-15),
        }
        if cfg.sh_degree > 0:
            self.optimizers["shN"] = torch.optim.Adam([{"params": self.splats["shN"], "lr": cfg.shN_lr}], eps=1e-15)

        # Densification strategy
        self.strategy = cfg.strategy
        self.strategy.check_sanity(self.splats, self.optimizers)
        if isinstance(self.strategy, DefaultStrategy):
            self.strategy_state = self.strategy.initialize_state(scene_scale=self.scene_scale)
        elif isinstance(self.strategy, MCMCStrategy):
            self.strategy_state = self.strategy.initialize_state()

        # Camera pose optimization
        self.pose_adjust = None
        self.pose_optimizers = []
        if cfg.pose_opt:
            self.pose_adjust = CameraOptModule(len(self.trainset)).to(self.device)
            self.pose_adjust.zero_init()
            self.pose_optimizers = [
                torch.optim.Adam(
                    self.pose_adjust.parameters(),
                    lr=cfg.pose_opt_lr * math.sqrt(cfg.batch_size),
                    weight_decay=cfg.pose_opt_reg,
                )
            ]
            if world_size > 1:
                self.pose_adjust = DDP(self.pose_adjust)

        # SunFaded Active Lighting Module
        self.sunfaded_module = None
        self.sunfaded_optimizers = []
        if cfg.sunfaded_opt:
            self.sunfaded_module = SunFadedShadingModule(
                num_frames=len(self.trainset),
                embed_dim=cfg.sunfaded_embed_dim,
                tile_size=cfg.sunfaded_tile_size,
                hidden_dim=cfg.sunfaded_hidden_dim,
                standoff_ref=cfg.sunfaded_standoff_ref,
            ).to(self.device)
            self.sunfaded_optimizers = [
                torch.optim.Adam(
                    self.sunfaded_module.embeds.parameters(),
                    lr=cfg.sunfaded_lr * math.sqrt(cfg.batch_size) * 5.0,
                    weight_decay=cfg.sunfaded_reg,
                ),
                torch.optim.Adam(
                    self.sunfaded_module.net.parameters(),
                    lr=cfg.sunfaded_lr * math.sqrt(cfg.batch_size),
                    weight_decay=cfg.sunfaded_reg,
                ),
            ]
            if world_size > 1:
                self.sunfaded_module = DDP(self.sunfaded_module)

        # SunFaded Loss & Metrics
        self.loss_fn = SunFadedLoss(
            ssim_lambda=cfg.ssim_lambda,
            tv_weight=cfg.sunfaded_tv_weight,
            weight_gamma=cfg.sunfaded_weight_gamma,
        ).to(self.device)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(
            net_type=cfg.lpips_net, normalize=True
        ).to(self.device)

        if world_rank == 0:
            self.writer = SummaryWriter(log_dir=f"{cfg.result_dir}/tb")
            self.render_dir = f"{cfg.result_dir}/renders"
            os.makedirs(self.render_dir, exist_ok=True)
            self.ckpt_dir = f"{cfg.result_dir}/ckpts"
            os.makedirs(self.ckpt_dir, exist_ok=True)
            self.stats_dir = f"{cfg.result_dir}/stats"
            os.makedirs(self.stats_dir, exist_ok=True)

    def rasterize_splats(
        self,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        sh_degree: int = 0,
        near_plane: float = 0.01,
        far_plane: float = 10.0,
        render_mode: str = "RGB+ED",
        **kwargs,
    ):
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
            absgrad=(
                self.cfg.strategy.absgrad
                if isinstance(self.cfg.strategy, DefaultStrategy)
                else False
            ),
            sparse_grad=self.cfg.sparse_grad,
            rasterize_mode="classic",
            distributed=self.world_size > 1,
            camera_model=self.cfg.camera_model,
            near_plane=near_plane,
            far_plane=far_plane,
            render_mode=render_mode,
            sh_degree=sh_degree,
            **kwargs,
        )
        return renders, alphas, info

    def train(self):
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank
        world_size = self.world_size

        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)

        # Schedulers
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
            pixels = data["image"].to(device) / 255.0  # [B, H, W, 3]
            height, width = pixels.shape[1:3]
            image_ids = data["image_id"].to(device)

            # Camera pose adjustment
            if cfg.pose_opt:
                camtoworlds = self.pose_adjust(camtoworlds, image_ids)

            # Pre-backward strategy hook
            self.strategy.step_pre_backward(
                params=self.splats,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
            )

            # Rasterize intrinsic albedo + expected depth
            renders, alphas, info = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB+ED",
            )
            albedo = torch.clamp(renders[..., :3], 0.0, 1.0)
            depth = renders[..., 3:4]

            # SunFaded Active Lighting Shading
            if cfg.sunfaded_opt:
                sunfaded_mod = self.sunfaded_module.module if world_size > 1 else self.sunfaded_module
                colors, shading_map, specular_map = sunfaded_mod(
                    albedo=albedo,
                    depth=depth,
                    Ks=Ks,
                    embed_ids=image_ids,
                )
                loss, ldict = self.loss_fn(colors, pixels, shading_map, self.ssim, mask=self.chassis_mask)
            else:
                colors = albedo
                if self.chassis_mask is not None:
                    mask_p = self.chassis_mask.permute(0, 3, 1, 2)
                    l1_diff = torch.abs(colors - pixels) * self.chassis_mask
                    l1_loss = l1_diff.sum() / (self.chassis_mask.sum() * 3.0 + 1e-6)
                    ssim_loss = 1.0 - self.ssim(colors.permute(0, 3, 1, 2) * mask_p, pixels.permute(0, 3, 1, 2) * mask_p)
                else:
                    l1_loss = F.l1_loss(colors, pixels)
                    ssim_loss = 1.0 - self.ssim(colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2))
                loss = (1.0 - cfg.ssim_lambda) * l1_loss + cfg.ssim_lambda * ssim_loss
                ldict = {"total_loss": loss, "weighted_l1": l1_loss, "ssim_loss": ssim_loss, "tv_loss": torch.tensor(0.0)}

            # Regularizations
            if cfg.opacity_reg > 0.0:
                loss += cfg.opacity_reg * torch.sigmoid(self.splats["opacities"]).mean()
            if cfg.scale_reg > 0.0:
                loss += cfg.scale_reg * torch.exp(self.splats["scales"]).mean()

            loss.backward()

            pbar.set_description(
                f"loss={loss.item():.3f}| l1={ldict['weighted_l1'].item():.3f}| ssim={ldict['ssim_loss'].item():.3f}| tv={ldict['tv_loss'].item():.4f}| GS={len(self.splats['means'])}"
            )

            # Post-backward strategy hook
            if isinstance(self.strategy, DefaultStrategy):
                self.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    packed=cfg.packed,
                )
            elif isinstance(self.strategy, MCMCStrategy):
                self.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    lr=schedulers[0].get_last_lr()[0],
                )

            # Optimizer steps
            for optimizer in self.optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.pose_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.sunfaded_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

            # Periodic evaluation
            if step in [i - 1 for i in cfg.eval_steps]:
                self.eval(step)

            # Periodic checkpoint save
            if world_rank == 0 and (step in [i - 1 for i in cfg.save_steps] or step == cfg.max_steps - 1):
                save_data = {
                    "step": step,
                    "splats": {k: v.data for k, v in self.splats.items()},
                }
                if cfg.pose_opt:
                    pose_mod = self.pose_adjust.module if world_size > 1 else self.pose_adjust
                    save_data["pose_adjust"] = pose_mod.state_dict()
                if cfg.sunfaded_opt:
                    sf_mod = self.sunfaded_module.module if world_size > 1 else self.sunfaded_module
                    save_data["sunfaded_module"] = sf_mod.state_dict()
                torch.save(save_data, f"{self.ckpt_dir}/ckpt_{step}_rank0.pt")

    @torch.no_grad()
    def eval(self, step: int, stage: str = "val"):
        """Evaluation on held-out novel validation views with continuous trajectory interpolation."""
        print(f"Running evaluation at step {step}...")
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank
        world_size = self.world_size

        valloader = torch.utils.data.DataLoader(
            self.valset, batch_size=1, shuffle=False, num_workers=1
        )
        metrics = defaultdict(list)

        # Build trajectory mapping for validation frame interpolation
        train_indices = [idx for idx in range(len(self.parser.image_names)) if idx % self.parser.test_every != 0]
        g_to_t = {g_idx: t for t, g_idx in enumerate(train_indices)}

        for i, data in enumerate(valloader):
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            height, width = pixels.shape[1:3]

            interp_embed = None
            if len(train_indices) > 0:
                g = i * self.parser.test_every
                left_g = max(train_indices[0], g - 1 if (g - 1) % self.parser.test_every != 0 else g - 2)
                right_g = min(train_indices[-1], g + 1 if (g + 1) % self.parser.test_every != 0 else g + 2)
                t_l = g_to_t.get(left_g, 0)
                t_r = g_to_t.get(right_g, t_l)

                if cfg.pose_opt:
                    pose_adjust_module = self.pose_adjust.module if world_size > 1 else self.pose_adjust
                    weights = pose_adjust_module.embeds.weight
                    pose_delta = 0.5 * (weights[t_l:t_l+1] + weights[t_r:t_r+1])
                    dx, drot = pose_delta[..., :3], pose_delta[..., 3:]
                    identity = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=device).unsqueeze(0)
                    rot = rotation_6d_to_matrix(drot + identity)
                    transform = torch.eye(4, device=device).unsqueeze(0)
                    transform[..., :3, :3] = rot
                    transform[..., :3, 3] = dx
                    camtoworlds = torch.matmul(camtoworlds, transform)

                if cfg.sunfaded_opt:
                    sf_mod = self.sunfaded_module.module if world_size > 1 else self.sunfaded_module
                    weights = sf_mod.embeds.weight
                    interp_embed = 0.5 * (weights[t_l:t_l+1] + weights[t_r:t_r+1])

            # Rasterize
            renders, alphas, _ = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB+ED",
            )
            albedo = torch.clamp(renders[..., :3], 0.0, 1.0)
            depth = renders[..., 3:4]

            if cfg.sunfaded_opt:
                sf_mod = self.sunfaded_module.module if world_size > 1 else self.sunfaded_module
                colors, shading_map, specular_map = sf_mod(
                    albedo=albedo,
                    depth=depth,
                    Ks=Ks,
                    embed_ids=interp_embed,
                )
            else:
                colors = albedo
                shading_map = torch.ones_like(albedo)
                specular_map = torch.zeros_like(albedo)

            colors = torch.clamp(colors, 0.0, 1.0)

            if world_rank == 0:
                # Save side-by-side decomposition: [GT | Illuminated | Intrinsic Albedo | Shading S]
                shading_vis = torch.clamp(shading_map / (shading_map.max() + 1e-6), 0.0, 1.0)

                canvas = torch.cat([pixels.squeeze(0), colors.squeeze(0), albedo.squeeze(0), shading_vis.squeeze(0)], dim=1).cpu().numpy()
                canvas = (canvas * 255).astype(np.uint8)
                imageio.imwrite(
                    f"{self.render_dir}/{stage}_step{step}_{i:04d}.png",
                    canvas,
                )

                pixels_p = pixels.permute(0, 3, 1, 2)
                colors_p = colors.permute(0, 3, 1, 2)
                metrics["psnr"].append(self.psnr(colors_p, pixels_p))
                metrics["ssim"].append(self.ssim(colors_p, pixels_p))
                metrics["lpips"].append(self.lpips(colors_p, pixels_p))

                # Masked metrics (excluding robot chassis occluder)
                if self.chassis_mask is not None:
                    c_mask_p = self.chassis_mask.permute(0, 3, 1, 2)
                    m_pixels = pixels_p * c_mask_p
                    m_colors = colors_p * c_mask_p
                    metrics["masked_psnr"].append(self.psnr(m_colors, m_pixels))
                    metrics["masked_ssim"].append(self.ssim(m_colors, m_pixels))

                if cfg.use_color_correction_metric:
                    cc_colors = color_correct_affine(colors, pixels)
                    cc_colors_p = cc_colors.permute(0, 3, 1, 2)
                    metrics["cc_psnr"].append(self.psnr(cc_colors_p, pixels_p))
                    metrics["cc_ssim"].append(self.ssim(cc_colors_p, pixels_p))
                    metrics["cc_lpips"].append(self.lpips(cc_colors_p, pixels_p))

        if world_rank == 0:
            res = {k: float(torch.stack(v).mean().item()) for k, v in metrics.items()}
            res["num_GS"] = len(self.splats["means"])
            print(
                f"[Step {step}] PSNR: {res['psnr']:.3f}, SSIM: {res['ssim']:.4f}, LPIPS: {res['lpips']:.3f} | "
                f"Masked PSNR: {res.get('masked_psnr', 0.0):.3f}, Masked SSIM: {res.get('masked_ssim', 0.0):.4f} | "
                f"CC_PSNR: {res['cc_psnr']:.3f}, CC_SSIM: {res['cc_ssim']:.4f} | Primitives: {res['num_GS']}"
            )
            with open(f"{self.stats_dir}/val_step{step}.json", "w") as f:
                json.dump(res, f)


def main():
    cfg = tyro.cli(Config)
    runner = Runner(local_rank=0, world_rank=0, world_size=1, cfg=cfg)
    runner.train()


if __name__ == "__main__":
    main()
