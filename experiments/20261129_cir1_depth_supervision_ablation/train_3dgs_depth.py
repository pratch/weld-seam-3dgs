#!/usr/bin/env python3
"""
train_3dgs_depth.py

Controlled D405 depth-supervision extension of the cir1 vanilla 3DGS reference
(`experiments/20261123_masking_highlight_ablation/train_ablation.py`, condition D2:
MCMC cap 300k, SH degree 3, 15,000 steps, fixed fused poses, undistorted images,
full robot mask `mask_robot_undistorted.png`).

Everything is identical to `D2_fused_und_robotmask` except optional dense D405
metric depth supervision (`--d405-depth-lambda > 0`) on rendered expected depth
(`renders[..., 3:4]`) in normalized Parser units.
"""

import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parents[1]
METHODS_EXP = ROOT_DIR / "experiments/20261125_cir1_fusedpose_methods"
ABLATION_DIR = str(ROOT_DIR / "experiments/20261123_masking_highlight_ablation")
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"

for p in (ABLATION_DIR, f"{GSPLAT_ROOT}/examples", GSPLAT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import tqdm
import tyro
from datasets.colmap import Dataset, Parser
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from utils import knn, rgb_to_sh, set_random_seed

from gsplat.rendering import rasterization
from gsplat.strategy import MCMCStrategy
from gsplat.utils import depth_to_normal
import torch.nn.functional as F


@dataclass
class Config:
    data_dir: str = str(METHODS_EXP / "data/cir1_fused")
    result_dir: str = str(HERE / "results/3dgs_depth_l2")
    chassis_mask_path: str = str(METHODS_EXP / "data/cir1_fused/mask_robot_undistorted.png")
    depth_scale_file: str = str(METHODS_EXP / "depth_scale.txt")

    data_factor: int = 1
    normalize_world_space: bool = True
    test_every: int = 16
    batch_size: int = 1
    max_steps: int = 15_000
    eval_steps: List[int] = field(default_factory=lambda: [5_000, 15_000])
    save_steps: List[int] = field(default_factory=lambda: [5_000, 15_000])

    # Identical primitive & optimizer settings as D2_fused_und_robotmask
    sh_degree: int = 3
    near_plane: float = 0.01
    far_plane: float = 10.0
    means_lr: float = 1.6e-4
    scales_lr: float = 5.0e-3
    quats_lr: float = 1.0e-3
    opacities_lr: float = 5.0e-2
    colors_lr: float = 1.0e-2
    ssim_lambda: float = 0.2
    cap_max: int = 300_000

    # Dense D405 or sparse LiDAR metric depth supervision
    d405_depth_lambda: float = 2.0
    d405_depth_start_iter: int = 500
    depth_unit_scale: float = -1.0  # If > 0, overrides depth_scale_file (use 1.0 for 0.1mm LiDAR PNGs)

    # Optional textbook 1-line cosine monocular normal prior: 1 - (n_depth · n_mono)
    mono_normal_dir: str = ""
    mono_normal_lambda: float = 0.0
    mono_normal_start_iter: int = 1500


class Runner:
    def __init__(self, cfg: Config):
        set_random_seed(42)
        self.cfg = cfg
        self.device = "cuda:0"

        os.makedirs(cfg.result_dir, exist_ok=True)
        self.render_dir = f"{cfg.result_dir}/renders"
        self.stats_dir = f"{cfg.result_dir}/stats"
        self.ckpt_dir = f"{cfg.result_dir}/ckpts"
        for d in (self.render_dir, self.stats_dir, self.ckpt_dir):
            os.makedirs(d, exist_ok=True)
        with open(f"{cfg.result_dir}/cfg.json", "w") as f:
            json.dump(vars(cfg), f, indent=2)

        self.parser = Parser(
            data_dir=cfg.data_dir,
            factor=cfg.data_factor,
            normalize=cfg.normalize_world_space,
            test_every=cfg.test_every,
            load_exposure=False,
        )
        Tinv = np.linalg.inv(self.parser.transform)
        self.metric_m_per_unit = float(np.cbrt(np.linalg.det(Tinv[:3, :3])))
        self.depth_scale_d405 = (
            cfg.depth_unit_scale if cfg.depth_unit_scale > 0.0 else float(Path(cfg.depth_scale_file).read_text().strip())
        )
        self.raw_to_norm_depth = (1e-4 * self.depth_scale_d405) / self.metric_m_per_unit

        self.trainset = Dataset(self.parser, split="train")
        self.valset = Dataset(self.parser, split="val")
        self.scene_scale = self.parser.scene_scale * 1.1

        c_mask = cv2.imread(cfg.chassis_mask_path, cv2.IMREAD_GRAYSCALE)
        self.chassis_mask_bool = c_mask > 128
        self.chassis_mask = torch.from_numpy(self.chassis_mask_bool).float().unsqueeze(0).unsqueeze(-1).to(self.device)
        print(
            f"[3DGS+Depth] Loaded mask ({self.chassis_mask.mean().item():.3f} valid) | "
            f"m_per_unit={self.metric_m_per_unit:.5f} | depth_lambda={cfg.d405_depth_lambda}"
        )

        # Preload uint16 D405/LiDAR depth maps into RAM
        self.train_depths_raw = []
        if cfg.d405_depth_lambda > 0.0:
            depth_dir = Path(cfg.data_dir) / "depth"
            for idx in self.trainset.indices:
                d_u16 = cv2.imread(str(depth_dir / self.parser.image_names[idx]), cv2.IMREAD_UNCHANGED)
                self.train_depths_raw.append(d_u16 if d_u16 is not None else np.zeros((480, 640), dtype=np.uint16))

        # Preload uint8 RGB monocular normal maps into RAM (~877 MB) if enabled
        self.train_normals_u8 = []
        if cfg.mono_normal_dir and cfg.mono_normal_lambda > 0.0:
            mn_dir = Path(cfg.mono_normal_dir)
            print(f"[3DGS+MonoNormal] Preloading {len(self.trainset)} normal maps from {mn_dir}...")
            for idx in self.trainset.indices:
                stem = Path(self.parser.image_names[idx]).stem
                bgr = cv2.imread(str(mn_dir / f"{stem}.png"), cv2.IMREAD_COLOR)
                self.train_normals_u8.append(bgr[..., ::-1].copy() if bgr is not None else None)

        # Identical Gaussian initialization to train_ablation.py
        init_means = torch.tensor(self.parser.points, dtype=torch.float32, device=self.device)
        init_rgbs = torch.tensor(self.parser.points_rgb, dtype=torch.float32, device=self.device) / 255.0
        N = len(init_means)

        dists = knn(init_means, 4)
        init_scales = torch.clamp_min(dists.mean(dim=-1, keepdim=True), 1e-7).repeat(1, 3)
        init_quats = torch.zeros((N, 4), device=self.device)
        init_quats[:, 0] = 1.0
        init_opacities = torch.logit(torch.full((N,), 0.1, device=self.device))
        sh0 = rgb_to_sh(init_rgbs).unsqueeze(1)
        shN = torch.zeros((N, (cfg.sh_degree + 1) ** 2 - 1, 3), device=self.device)

        params = [
            ("means", torch.nn.Parameter(init_means), cfg.means_lr * self.scene_scale),
            ("scales", torch.nn.Parameter(torch.log(init_scales)), cfg.scales_lr),
            ("quats", torch.nn.Parameter(init_quats), cfg.quats_lr),
            ("opacities", torch.nn.Parameter(init_opacities), cfg.opacities_lr),
            ("sh0", torch.nn.Parameter(sh0), cfg.colors_lr),
            ("shN", torch.nn.Parameter(shN), cfg.colors_lr / 20.0),
        ]
        self.splats = torch.nn.ParameterDict({k: v for k, v, _ in params})
        self.optimizers = {
            k: torch.optim.Adam([{"params": v, "lr": lr}], eps=1e-15)
            for k, v, lr in params
        }

        self.strategy = MCMCStrategy(
            cap_max=cfg.cap_max,
            noise_lr=500000.0,
            refine_start_iter=500,
            refine_stop_iter=cfg.max_steps,
            refine_every=100,
            min_opacity=0.005,
        )
        self.strategy.check_sanity(self.splats, self.optimizers)
        self.strategy_state = self.strategy.initialize_state()

        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(self.device)

    def rasterize_splats(self, camtoworlds, Ks, width, height):
        colors = torch.cat([self.splats["sh0"], self.splats["shN"]], dim=1)
        return rasterization(
            means=self.splats["means"],
            quats=self.splats["quats"],
            scales=torch.exp(self.splats["scales"]),
            opacities=torch.sigmoid(self.splats["opacities"]),
            colors=colors,
            viewmats=torch.linalg.inv(camtoworlds),
            Ks=Ks,
            width=width,
            height=height,
            packed=False,
            absgrad=False,
            sparse_grad=False,
            rasterize_mode="classic",
            near_plane=self.cfg.near_plane,
            far_plane=self.cfg.far_plane,
            render_mode="RGB+ED",
            sh_degree=self.cfg.sh_degree,
        )

    def train(self):
        cfg = self.cfg
        device = self.device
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

        min_d_norm = 0.04 / self.metric_m_per_unit
        max_d_norm = 0.18 / self.metric_m_per_unit
        mask_p = self.chassis_mask.permute(0, 3, 1, 2)
        mask_2d = self.chassis_mask[0, ..., 0] > 0.5

        t0 = time.time()
        pbar = tqdm.tqdm(range(cfg.max_steps), desc=f"3DGS(d={cfg.d405_depth_lambda})")
        for step in pbar:
            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
                data = next(trainloader_iter)

            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            height, width = pixels.shape[1:3]

            self.strategy.step_pre_backward(
                params=self.splats, optimizers=self.optimizers, state=self.strategy_state, step=step
            )

            renders, alphas, info = self.rasterize_splats(camtoworlds, Ks, width, height)
            colors = torch.clamp(renders[..., :3], 0.0, 1.0)
            depths = renders[..., 3:4]

            l1_diff = torch.abs(colors - pixels) * self.chassis_mask
            l1_loss = l1_diff.sum() / (self.chassis_mask.sum() * 3.0 + 1e-6)
            ssim_loss = 1.0 - self.ssim(colors.permute(0, 3, 1, 2) * mask_p, pixels.permute(0, 3, 1, 2) * mask_p)
            loss = (1.0 - cfg.ssim_lambda) * l1_loss + cfg.ssim_lambda * ssim_loss

            d_err_mm = 0.0
            t_idx = int(data["image_id"][0].item())
            if cfg.d405_depth_lambda > 0.0 and step >= cfg.d405_depth_start_iter:
                d_gt = (
                    torch.from_numpy(self.train_depths_raw[t_idx].astype(np.float32)).to(device)
                    * self.raw_to_norm_depth
                )  # (H, W)
                d_valid = (d_gt > min_d_norm) & (d_gt < max_d_norm) & mask_2d & (alphas[0, ..., 0] > 0.5)
                if d_valid.sum() > 30:
                    d_diff = (depths[0, ..., 0][d_valid] - d_gt[d_valid]).abs().mean()
                    d_err_mm = d_diff.item() * self.metric_m_per_unit * 1000.0
                    loss = loss + cfg.d405_depth_lambda * d_diff

            # Plain textbook 1-line cosine monocular normal prior on expected-depth surface normal
            if self.train_normals_u8 and cfg.mono_normal_lambda > 0.0 and step >= cfg.mono_normal_start_iter:
                rgb_u8 = self.train_normals_u8[t_idx]
                if rgb_u8 is not None:
                    rgb_mn = torch.from_numpy(rgb_u8).to(device, dtype=torch.float32) / 255.0 * 2.0 - 1.0
                    n_mono = F.normalize(rgb_mn, dim=-1, eps=1e-6)
                    n_ed_w = depth_to_normal(depths, camtoworlds, Ks)[0]  # (H, W, 3) world space
                    R_w2c = torch.linalg.inv(camtoworlds)[0, :3, :3]
                    n_ed_cam = F.normalize(torch.einsum("ij,hwj->hwi", R_w2c, n_ed_w), dim=-1, eps=1e-6)
                    mn_valid = mask_2d & (alphas[0, ..., 0] > 0.5)
                    mn_valid[:2, :] = False
                    mn_valid[-2:, :] = False
                    mn_valid[:, :2] = False
                    mn_valid[:, -2:] = False
                    if mn_valid.sum() > 200:
                        cos_err = 1.0 - (n_ed_cam * n_mono).sum(dim=-1)
                        loss = loss + cfg.mono_normal_lambda * cos_err[mn_valid].mean()

            loss.backward()

            if step % 50 == 0:
                pbar.set_description(
                    f"L={loss.item():.3f}| l1={l1_loss.item():.3f}| D={d_err_mm:.2f}mm| GS={len(self.splats['means'])}"
                )

            self.strategy.step_post_backward(
                params=self.splats,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
                info=info,
                lr=schedulers[0].get_last_lr()[0],
            )

            for optimizer in self.optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

            if step in [i - 1 for i in cfg.save_steps] or step == cfg.max_steps - 1:
                torch.save(
                    {
                        "step": step,
                        "splats": {k: v.data for k, v in self.splats.items()},
                        "metric_m_per_unit": self.metric_m_per_unit,
                    },
                    f"{self.ckpt_dir}/ckpt_{step}_rank0.pt",
                )

            if step in [i - 1 for i in cfg.eval_steps] or step == cfg.max_steps - 1:
                self.eval(step)

        print(f"\n[3DGS+Depth] Completed {cfg.max_steps} steps in {(time.time() - t0) / 60.0:.2f} min.")

    @torch.no_grad()
    def eval(self, step: int):
        cfg = self.cfg
        device = self.device
        iter_num = step + 1
        eval_out = Path(cfg.result_dir) / f"eval_iter_{iter_num}"
        named_dir = eval_out / "renders"
        named_dir.mkdir(parents=True, exist_ok=True)

        valloader = torch.utils.data.DataLoader(self.valset, batch_size=1, shuffle=False, num_workers=1)
        depth_dir = Path(cfg.data_dir) / "depth"
        scale_m = 1e-4 * self.depth_scale_d405

        psnr_m, ssim_m, lpips_m, depth_mm = [], [], [], []
        mask_p = self.chassis_mask.permute(0, 3, 1, 2)

        for i, data in enumerate(valloader):
            val_global_idx = int(self.valset.indices[i])
            img_name = self.parser.image_names[val_global_idx]

            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            height, width = pixels.shape[1:3]

            renders, alphas, _ = self.rasterize_splats(camtoworlds, Ks, width, height)
            colors = torch.clamp(renders[..., :3], 0.0, 1.0)
            pred_d_m = renders[0, ..., 3].cpu().numpy() * self.metric_m_per_unit

            # Save both gsplat canvas and named PNG render
            canvas = (torch.cat([pixels[0], colors[0]], dim=1).cpu().numpy() * 255).astype(np.uint8)
            imageio.imwrite(f"{self.render_dir}/val_step{step}_{i:04d}.png", canvas)
            rgb_u8 = (colors[0].cpu().numpy() * 255.0).astype(np.uint8)
            cv2.imwrite(str(named_dir / img_name), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))

            mse = ((colors - pixels) ** 2 * self.chassis_mask).sum() / (self.chassis_mask.sum() * 3.0 + 1e-8)
            psnr_m.append(float(-10.0 * torch.log10(mse.clamp_min(1e-10)).item()))
            ssim_m.append(float(self.ssim(colors.permute(0, 3, 1, 2) * mask_p, pixels.permute(0, 3, 1, 2) * mask_p).item()))
            pred_lp = torch.where(self.chassis_mask > 0.5, colors, pixels)
            lpips_m.append(float(self.lpips(pred_lp.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2)).item()))

            raw_d = cv2.imread(str(depth_dir / img_name), cv2.IMREAD_UNCHANGED)
            if raw_d is not None:
                gt_m = raw_d.astype(np.float64) * scale_m
                ok = self.chassis_mask_bool & (gt_m > 0.04) & (gt_m < 0.18)
                if ok.sum() > 100:
                    depth_mm.append(float(np.abs(pred_d_m[ok] - gt_m[ok]).mean() * 1000.0))

        summary = {
            "iteration": iter_num,
            "masked_psnr_db": float(np.mean(psnr_m)),
            "masked_ssim": float(np.mean(ssim_m)),
            "masked_lpips": float(np.mean(lpips_m)),
            "mean_depth_error_mm": float(np.mean(depth_mm)) if depth_mm else float("nan"),
            "num_eval_views": len(self.valset),
            "num_gaussians": int(len(self.splats["means"])),
        }
        (eval_out / "metrics_summary.json").write_text(json.dumps(summary, indent=2))
        with open(f"{self.stats_dir}/val_step{step}.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(
            f"\n[3DGS Eval {iter_num}] PSNR={summary['masked_psnr_db']:.2f} dB | "
            f"SSIM={summary['masked_ssim']:.4f} | LPIPS={summary['masked_lpips']:.3f} | "
            f"Depth MAE={summary['mean_depth_error_mm']:.2f} mm | GS={summary['num_gaussians']}\n"
        )


def main():
    cfg = tyro.cli(Config)
    Runner(cfg).train()


if __name__ == "__main__":
    main()

