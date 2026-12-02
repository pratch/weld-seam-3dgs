import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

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
from datasets.traj import generate_interpolated_path

from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from typing_extensions import Literal, assert_never

from opt_utils import CameraOptModule, rotation_6d_to_matrix
from sunfaded_model import SunFadedShadingModule, SunFadedLoss
from utils import knn, rgb_to_sh, set_random_seed

from gsplat import export_splats
from gsplat.optimizers import SelectiveAdam
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy
from nerfview import apply_float_colormap


@dataclass
class Config:
    disable_viewer: bool = False
    ckpt: Optional[List[str]] = None
    data_dir: str = "experiments/20261123_masking_highlight_ablation/data_forward"
    factor: int = 1
    data_factor: int = 1
    normalize_world_space: bool = True
    test_every: int = 8
    patch_size: Optional[int] = None
    camera_model: Literal["pinhole", "ortho", "fisheye"] = "pinhole"
    load_exposure: bool = False

    result_dir: str = "experiments/20261123_masking_highlight_ablation/results"
    batch_size: int = 1
    max_steps: int = 15000
    eval_steps: List[int] = field(default_factory=lambda: [5000, 15000])
    save_steps: List[int] = field(default_factory=lambda: [5000, 15000])

    # Masking settings
    mask_chassis: bool = True
    chassis_mask_path: str = "experiments/20261123_masking_highlight_ablation/static_chassis_mask.png"
    mask_specular: bool = False
    specular_thresh: float = 220.0 / 255.0 # pixels > 220/255 in center glare area

    # Model variant
    sunfaded_opt: bool = True
    tile_size: int = 8
    shading_embed_dim: int = 32
    shading_hidden_dim: int = 64
    shading_tv_weight: float = 0.002
    shading_weight_gamma: float = 0.5

    # Simple appearance embedding (used if sunfaded_opt is False)
    app_opt: bool = False
    app_dim: int = 32

    # Continuous trajectory optimization
    pose_opt: bool = True
    pose_opt_lr: float = 1e-4
    pose_opt_trans_prior: Tuple[float, float, float] = (0.003, -0.002, 0.0061)

    # Primitive representation
    sh_degree: int = 1
    near_plane: float = 0.01
    far_plane: float = 10.0
    packed: bool = False
    sparse_grad: bool = False

    # Learning rates
    means_lr: float = 1.6e-4
    scales_lr: float = 5.0e-3
    quats_lr: float = 1.0e-3
    opacities_lr: float = 5.0e-2
    colors_lr: float = 1.0e-2

    # Densification strategy: MCMC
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

    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    ssim_lambda: float = 0.2
    use_color_correction_metric: bool = True


class AppearanceModule(torch.nn.Module):
    """Simple 2-layer MLP appearance conditioner for baseline."""
    def __init__(self, num_frames: int, embed_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.embeds = torch.nn.Embedding(num_frames, embed_dim)
        torch.nn.init.normal_(self.embeds.weight, std=0.01)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(3 + embed_dim, hidden_dim),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(hidden_dim, 3),
            torch.nn.Sigmoid()
        )

    def forward(self, rgb: torch.Tensor, embed_ids: torch.Tensor) -> torch.Tensor:
        B, H, W, C = rgb.shape
        if embed_ids.dtype in (torch.int32, torch.int64):
            latent = self.embeds(embed_ids).unsqueeze(1).unsqueeze(1).expand(-1, H, W, -1)
        else:
            latent = embed_ids.unsqueeze(1).unsqueeze(1).expand(-1, H, W, -1)
        x = torch.cat([rgb, latent], dim=-1)
        return self.mlp(x)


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

        self.parser = Parser(
            data_dir=cfg.data_dir,
            factor=cfg.data_factor,
            normalize=cfg.normalize_world_space,
            test_every=cfg.test_every,
            load_exposure=cfg.load_exposure,
        )

        self.trainset = Dataset(self.parser, split="train")
        self.valset = Dataset(self.parser, split="val")
        self.scene_scale = self.parser.scene_scale * 1.1

        # Load chassis mask if enabled
        self.chassis_mask = None
        if cfg.mask_chassis and os.path.exists(cfg.chassis_mask_path):
            c_mask = cv2.imread(cfg.chassis_mask_path, cv2.IMREAD_GRAYSCALE)
            self.chassis_mask = torch.from_numpy(c_mask > 128).float().unsqueeze(0).unsqueeze(-1).to(self.device)
            print(f"Loaded chassis mask from {cfg.chassis_mask_path} (valid ratio: {self.chassis_mask.mean().item():.3f})")

        # Initialize Gaussians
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

        # Pose Optimization Module with Standoff Prior
        self.pose_adjust = None
        if cfg.pose_opt:
            num_train_cams = len(self.trainset)
            self.pose_adjust = CameraOptModule(num_train_cams).to(self.device)
            # BUGFIX 2026-11-25: nn.Embedding defaults to N(0,1) -> random 6D rotation offsets on every camera.
            # Without zero_init() pose-opt runs started from scrambled poses (see 20261125_cir1_fused_pose_3dgs).
            self.pose_adjust.zero_init()
            with torch.no_grad():
                self.pose_adjust.embeds.weight[:, :3] = torch.tensor(
                    cfg.pose_opt_trans_prior, device=self.device, dtype=torch.float32
                )
            print(f"Initialized CameraOptModule ({num_train_cams} frames) with standoff prior {cfg.pose_opt_trans_prior}")

        # Illumination / Shading Modules
        self.sunfaded_module = None
        self.app_module = None
        if cfg.sunfaded_opt:
            self.sunfaded_module = SunFadedShadingModule(
                num_frames=len(self.trainset),
                embed_dim=cfg.shading_embed_dim,
                tile_size=cfg.tile_size,
                hidden_dim=cfg.shading_hidden_dim,
            ).to(self.device)
            self.loss_fn = SunFadedLoss(
                ssim_lambda=cfg.ssim_lambda,
                tv_weight=cfg.shading_tv_weight,
                weight_gamma=cfg.shading_weight_gamma,
            )
            print(f"Initialized SunFaded Module (tile={cfg.tile_size}, dim={cfg.shading_embed_dim}, tv={cfg.shading_tv_weight})")
        elif cfg.app_opt:
            self.app_module = AppearanceModule(len(self.trainset), embed_dim=cfg.app_dim).to(self.device)
            print(f"Initialized Baseline Appearance Module (dim={cfg.app_dim})")

        # Optimizers
        self.optimizers = {
            k: torch.optim.Adam([{"params": v, "lr": lr}], eps=1e-15)
            for k, v, lr in params
        }
        self.extra_optimizers = []
        if cfg.pose_opt:
            self.extra_optimizers.append(
                torch.optim.Adam(self.pose_adjust.parameters(), lr=cfg.pose_opt_lr, eps=1e-15)
            )
        if cfg.sunfaded_opt:
            self.extra_optimizers.append(
                torch.optim.Adam(self.sunfaded_module.parameters(), lr=1e-3, eps=1e-15)
            )
        elif cfg.app_opt:
            self.extra_optimizers.append(
                torch.optim.Adam(self.app_module.parameters(), lr=1e-3, eps=1e-15)
            )

        self.strategy = cfg.strategy
        if isinstance(self.strategy, DefaultStrategy):
            self.strategy_state = self.strategy.initialize_state(scene_scale=self.scene_scale)
        elif isinstance(self.strategy, MCMCStrategy):
            self.strategy_state = self.strategy.initialize_state()

        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(normalize=True).to(self.device)

        self.render_dir = f"{cfg.result_dir}/renders"
        self.stats_dir = f"{cfg.result_dir}/stats"
        self.ckpt_dir = f"{cfg.result_dir}/ckpts"
        os.makedirs(self.render_dir, exist_ok=True)
        os.makedirs(self.stats_dir, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)

    def rasterize_splats(self, camtoworlds, Ks, width, height, sh_degree=0, near_plane=0.01, far_plane=10.0, render_mode="RGB+ED", **kwargs):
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
            image_ids = data["image_id"].to(device)
            height, width = pixels.shape[1:3]

            # Construct dynamic/static loss mask
            loss_mask = torch.ones((pixels.shape[0], height, width, 1), device=device, dtype=torch.float32)
            if self.chassis_mask is not None:
                loss_mask = loss_mask * self.chassis_mask
            if cfg.mask_specular:
                # Mask out pixels where max RGB > threshold (blown-out glare)
                is_glare = (pixels.max(dim=-1, keepdim=True).values > cfg.specular_thresh)
                loss_mask = loss_mask * (~is_glare).float()

            if cfg.pose_opt:
                camtoworlds = self.pose_adjust(camtoworlds, image_ids)

            self.strategy.step_pre_backward(
                params=self.splats, optimizers=self.optimizers, state=self.strategy_state, step=step
            )

            renders, alphas, info = self.rasterize_splats(
                camtoworlds=camtoworlds, Ks=Ks, width=width, height=height, sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane, far_plane=cfg.far_plane, render_mode="RGB+ED"
            )
            albedo = torch.clamp(renders[..., :3], 0.0, 1.0)
            depth = renders[..., 3:4]

            if cfg.sunfaded_opt:
                colors, shading_map, specular_map = self.sunfaded_module(
                    albedo=albedo, depth=depth, Ks=Ks, embed_ids=image_ids
                )
                loss, ldict = self.loss_fn(colors, pixels, shading_map, self.ssim, mask=loss_mask)
            elif cfg.app_opt:
                colors = self.app_module(albedo, image_ids)
                mask_p = loss_mask.permute(0, 3, 1, 2)
                l1_diff = torch.abs(colors - pixels) * loss_mask
                l1_loss = l1_diff.sum() / (loss_mask.sum() * 3.0 + 1e-6)
                ssim_loss = 1.0 - self.ssim(colors.permute(0, 3, 1, 2) * mask_p, pixels.permute(0, 3, 1, 2) * mask_p)
                loss = (1.0 - cfg.ssim_lambda) * l1_loss + cfg.ssim_lambda * ssim_loss
                ldict = {"total_loss": loss, "weighted_l1": l1_loss, "ssim_loss": ssim_loss, "tv_loss": torch.tensor(0.0)}
            else:
                colors = albedo
                mask_p = loss_mask.permute(0, 3, 1, 2)
                l1_diff = torch.abs(colors - pixels) * loss_mask
                l1_loss = l1_diff.sum() / (loss_mask.sum() * 3.0 + 1e-6)
                ssim_loss = 1.0 - self.ssim(colors.permute(0, 3, 1, 2) * mask_p, pixels.permute(0, 3, 1, 2) * mask_p)
                loss = (1.0 - cfg.ssim_lambda) * l1_loss + cfg.ssim_lambda * ssim_loss
                ldict = {"total_loss": loss, "weighted_l1": l1_loss, "ssim_loss": ssim_loss, "tv_loss": torch.tensor(0.0)}

            if cfg.opacity_reg > 0.0:
                loss += cfg.opacity_reg * torch.sigmoid(self.splats["opacities"]).mean()
            if cfg.scale_reg > 0.0:
                loss += cfg.scale_reg * torch.exp(self.splats["scales"]).mean()

            loss.backward()

            pbar.set_description(
                f"loss={loss.item():.3f}| l1={ldict['weighted_l1'].item():.3f}| ssim={ldict['ssim_loss'].item():.3f}| GS={len(self.splats['means'])}"
            )

            self.strategy.step_post_backward(
                params=self.splats, optimizers=self.optimizers, state=self.strategy_state,
                step=step, info=info, lr=schedulers[0].get_last_lr()[0]
            )

            for optimizer in self.optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.extra_optimizers:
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
                if cfg.pose_opt:
                    save_data["pose_adjust"] = self.pose_adjust.state_dict()
                if cfg.sunfaded_opt:
                    save_data["sunfaded_module"] = self.sunfaded_module.state_dict()
                elif cfg.app_opt:
                    save_data["app_module"] = self.app_module.state_dict()
                torch.save(save_data, f"{self.ckpt_dir}/ckpt_{step}_rank0.pt")

    @torch.no_grad()
    def eval(self, step: int, stage: str = "val"):
        print(f"Running evaluation at step {step}...")
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank

        valloader = torch.utils.data.DataLoader(self.valset, batch_size=1, shuffle=False, num_workers=1)
        metrics = defaultdict(list)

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
                    weights = self.pose_adjust.embeds.weight
                    pose_delta = 0.5 * (weights[t_l:t_l+1] + weights[t_r:t_r+1])
                    dx, drot = pose_delta[..., :3], pose_delta[..., 3:]
                    identity = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=device).unsqueeze(0)
                    rot = rotation_6d_to_matrix(drot + identity)
                    transform = torch.eye(4, device=device).unsqueeze(0)
                    transform[..., :3, :3] = rot
                    transform[..., :3, 3] = dx
                    camtoworlds = torch.matmul(camtoworlds, transform)

                if cfg.sunfaded_opt:
                    weights = self.sunfaded_module.embeds.weight
                    interp_embed = 0.5 * (weights[t_l:t_l+1] + weights[t_r:t_r+1])
                elif cfg.app_opt:
                    weights = self.app_module.embeds.weight
                    interp_embed = 0.5 * (weights[t_l:t_l+1] + weights[t_r:t_r+1])

            renders, alphas, _ = self.rasterize_splats(
                camtoworlds=camtoworlds, Ks=Ks, width=width, height=height, sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane, far_plane=cfg.far_plane, render_mode="RGB+ED"
            )
            albedo = torch.clamp(renders[..., :3], 0.0, 1.0)
            depth = renders[..., 3:4]

            if cfg.sunfaded_opt:
                colors, shading_map, specular_map = self.sunfaded_module(
                    albedo=albedo, depth=depth, Ks=Ks, embed_ids=interp_embed
                )
            elif cfg.app_opt:
                colors = self.app_module(albedo, interp_embed)
                shading_map = torch.ones_like(albedo)
            else:
                colors = albedo
                shading_map = torch.ones_like(albedo)

            colors = torch.clamp(colors, 0.0, 1.0)

            if world_rank == 0:
                shading_vis = torch.clamp(shading_map / (shading_map.max() + 1e-6), 0.0, 1.0)
                canvas = torch.cat([pixels.squeeze(0), colors.squeeze(0), albedo.squeeze(0), shading_vis.squeeze(0)], dim=1).cpu().numpy()
                canvas = (canvas * 255).astype(np.uint8)
                imageio.imwrite(f"{self.render_dir}/{stage}_step{step}_{i:04d}.png", canvas)

                pixels_p = pixels.permute(0, 3, 1, 2)
                colors_p = colors.permute(0, 3, 1, 2)
                metrics["psnr"].append(self.psnr(colors_p, pixels_p))
                metrics["ssim"].append(self.ssim(colors_p, pixels_p))
                metrics["lpips"].append(self.lpips(colors_p, pixels_p))

                # Masked metrics (excluding chassis occluder)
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
                f"CC_PSNR: {res['cc_psnr']:.3f}, CC_SSIM: {res['cc_ssim']:.4f} | Primitives: {res['num_GS']}"
            )
            with open(f"{self.stats_dir}/val_step{step}.json", "w") as f:
                json.dump(res, f, indent=2)


def main():
    cfg = tyro.cli(Config)
    runner = Runner(local_rank=0, world_rank=0, world_size=1, cfg=cfg)
    runner.train()


if __name__ == "__main__":
    main()
