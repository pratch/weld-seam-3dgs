#!/usr/bin/env python3
"""
train_simple_2dgs.py

Direct adaptation of gsplat's official `examples/simple_trainer_2dgs.py` for
HERO 2.1 close-standoff weld inspection (`cir1_fused`, ~74 mm D405 standoff).

Preserves upstream `simple_trainer_2dgs.py` (`Parser`, `Dataset`, `DefaultStrategy`
with `key_for_gradient="gradient_2dgs"`, `prune_opa=0.05`, 30k schedule with
`refine_stop_iter=15000`, `dist_loss` from iter 3000, `normal_loss` from iter 7000,
per-point KDTree 3-NN scale initialization) with close-standoff fixes:
  1. `near_plane=0.01`, `far_plane=10.0` (upstream `0.2` clips the `0.078`-unit wall).
  2. `global_scale=0.1` (`scene_scale ~ 0.155` norm units ~ 147 mm, matching the 74 mm
     camera standoff / 122 mm FoV width instead of the 1.47 m pipe-arc radius) so
     `DefaultStrategy` splits surfels down to sub-millimeter weld detail (< 0.9 mm).
  3. Planar `scales[:, 2] = log(1e-6)` + local-PCA surface normal quaternion init so
     `DefaultStrategy` `split()` perturbs strictly in the 2D tangent plane `(u, v)`.
  4. Static robot crawler mask (`mask_robot_undistorted.png`) injected into `Parser.mask_dict`.
  5. Optional dense RealSense D405 metric depth supervision (`d405_depth_loss`).
"""

import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parents[1]
EXP_DIR = ROOT_DIR / "experiments/20261125_cir1_fusedpose_methods"
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"

if f"{GSPLAT_ROOT}/examples" not in sys.path:
    sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
if GSPLAT_ROOT not in sys.path:
    sys.path.insert(0, GSPLAT_ROOT)

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import tyro
from datasets.colmap import Dataset, Parser
from sklearn.neighbors import NearestNeighbors
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from utils import (
    AppearanceOptModule,
    CameraOptModule,
    apply_float_colormap,
    rgb_to_sh,
    set_random_seed,
)

from gsplat.rendering import rasterization_2dgs
from gsplat.strategy import DefaultStrategy


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert batch of (N, 3, 3) proper rotation matrices to (N, 4) wxyz quaternions."""
    N = R.shape[0]
    q = np.zeros((N, 4), dtype=np.float32)
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]

    m0 = tr > 0.0
    if np.any(m0):
        s = np.sqrt(tr[m0] + 1.0) * 2.0
        q[m0, 0] = 0.25 * s
        q[m0, 1] = (R[m0, 2, 1] - R[m0, 1, 2]) / s
        q[m0, 2] = (R[m0, 0, 2] - R[m0, 2, 0]) / s
        q[m0, 3] = (R[m0, 1, 0] - R[m0, 0, 1]) / s

    m1 = (~m0) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    if np.any(m1):
        s = np.sqrt(1.0 + R[m1, 0, 0] - R[m1, 1, 1] - R[m1, 2, 2]) * 2.0
        q[m1, 0] = (R[m1, 2, 1] - R[m1, 1, 2]) / s
        q[m1, 1] = 0.25 * s
        q[m1, 2] = (R[m1, 0, 1] + R[m1, 1, 0]) / s
        q[m1, 3] = (R[m1, 0, 2] + R[m1, 2, 0]) / s

    m2 = (~m0) & (~m1) & (R[:, 1, 1] > R[:, 2, 2])
    if np.any(m2):
        s = np.sqrt(1.0 + R[m2, 1, 1] - R[m2, 0, 0] - R[m2, 2, 2]) * 2.0
        q[m2, 0] = (R[m2, 0, 2] - R[m2, 2, 0]) / s
        q[m2, 1] = (R[m2, 0, 1] + R[m2, 1, 0]) / s
        q[m2, 2] = 0.25 * s
        q[m2, 3] = (R[m2, 1, 2] + R[m2, 2, 1]) / s

    m3 = (~m0) & (~m1) & (~m2)
    if np.any(m3):
        s = np.sqrt(1.0 + R[m3, 2, 2] - R[m3, 0, 0] - R[m3, 1, 1]) * 2.0
        q[m3, 0] = (R[m3, 1, 0] - R[m3, 0, 1]) / s
        q[m3, 1] = (R[m3, 0, 2] + R[m3, 2, 0]) / s
        q[m3, 2] = (R[m3, 1, 2] + R[m3, 2, 1]) / s
        q[m3, 3] = 0.25 * s

    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.clip(norms, 1e-8, None)


def compute_knn_and_pca_quats(points: np.ndarray, cam_centers: np.ndarray, use_pca: bool = True) -> Tuple[Tensor, Tensor]:
    """Exact KDTree 3-NN distance (upstream gsplat) + optional 16-NN local PCA tangent frame."""
    k_fit = 16 if use_pca else 4
    nn = NearestNeighbors(n_neighbors=k_fit, metric="euclidean", n_jobs=-1).fit(points)
    distances, indices = nn.kneighbors(points)
    dist2_avg = (distances[:, 1:4] ** 2).mean(axis=-1)
    dist_avg = torch.from_numpy(np.sqrt(dist2_avg).astype(np.float32))

    if not use_pca:
        quats = F.normalize(torch.rand((len(points), 4), dtype=torch.float32), dim=-1)
        return dist_avg, quats

    neigh = points[indices]  # (N, 16, 3)
    centered = neigh - neigh.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered)
    _, evecs = np.linalg.eigh(cov)  # ascending eigenvalues: evecs[:, :, 0] is surface normal
    normals = evecs[:, :, 0]        # (N, 3)
    t_u = evecs[:, :, 2]            # principal tangent 1

    # Orient normal toward nearest camera center
    cam_nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(cam_centers)
    _, cam_idx = cam_nn.kneighbors(points)
    to_cam = cam_centers[cam_idx[:, 0]] - points
    flip = (np.sum(normals * to_cam, axis=-1) < 0.0)[:, None]
    normals = np.where(flip, -normals, normals)

    # Orthonormal right-handed frame [t_u, t_v, normal] where R[:, 2] == normal
    t_u = t_u - np.sum(t_u * normals, axis=-1, keepdims=True) * normals
    t_u = t_u / np.clip(np.linalg.norm(t_u, axis=-1, keepdims=True), 1e-8, None)
    t_v = np.cross(normals, t_u)
    R = np.stack([t_u, t_v, normals], axis=-1).astype(np.float32)  # columns are basis axes
    quats = torch.from_numpy(rotmat_to_quat_wxyz(R))
    return dist_avg, quats


@dataclass
class Config:
    disable_viewer: bool = True
    ckpt: Optional[str] = None

    data_dir: str = str(EXP_DIR / "data/cir1_fused")
    data_factor: int = 1
    result_dir: str = str(HERE / "results")
    test_every: int = 16
    patch_size: Optional[int] = None
    # Scales camera-extent parameters from 1.47 m pipe arc down to ~15 cm local D405 frustum
    global_scale: float = 0.1
    normalize_world_space: bool = True

    batch_size: int = 1
    steps_scaler: float = 1.0

    max_steps: int = 30_000
    eval_steps: List[int] = field(default_factory=lambda: [15_000, 30_000])
    save_steps: List[int] = field(default_factory=lambda: [15_000, 30_000])

    init_type: str = "sfm"
    init_num_pts: int = 100_000
    init_extent: float = 3.0
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    init_opa: float = 0.1
    init_scale: float = 1.0
    pca_normal_init: bool = True
    ssim_lambda: float = 0.2

    # Close-standoff clipping (wall is ~0.078 normalized units = 74 mm away)
    near_plane: float = 0.01
    far_plane: float = 10.0

    # Official simple_trainer_2dgs DefaultStrategy parameters
    prune_opa: float = 0.05
    grow_grad2d: float = 0.0002
    grow_scale3d: float = 0.006   # * scene_scale (~0.155) => ~0.88 mm split threshold
    prune_scale3d: float = 0.1    # * scene_scale (~0.155) => ~14.7 mm max floater prune
    refine_start_iter: int = 500
    refine_stop_iter: int = 15_000
    reset_every: int = 3000
    refine_every: int = 100

    packed: bool = False
    sparse_grad: bool = False
    absgrad: bool = False
    revised_opacity: bool = False
    random_bkgd: bool = False

    # Robot crawler mask
    chassis_mask_path: Optional[str] = str(EXP_DIR / "data/cir1_fused/mask_robot_undistorted.png")

    # Optional AppearanceOptModule (upstream simple_trainer_2dgs)
    app_opt: bool = False
    app_embed_dim: int = 16
    app_opt_lr: float = 1e-3
    app_opt_reg: float = 1e-6

    # Dense D405 or sparse LiDAR metric depth supervision (in normalized Parser units)
    d405_depth_loss: bool = True
    d405_depth_lambda: float = 2.0
    d405_depth_start_iter: int = 500
    depth_scale_file: str = str(EXP_DIR / "depth_scale.txt")
    depth_unit_scale: float = -1.0  # If > 0, overrides depth_scale_file (use 1.0 for 0.1mm LiDAR PNGs)

    # Optional textbook 1-line cosine monocular normal prior: 1 - (n_render_cam · n_mono)
    mono_normal_dir: str = ""
    mono_normal_lambda: float = 0.0
    mono_normal_start_iter: int = 3000

    # Official 2DGS geometric regularizers (upstream simple_trainer_2dgs defaults)
    normal_loss: bool = True
    normal_lambda: float = 5e-2
    normal_start_iter: int = 7_000

    dist_loss: bool = True
    dist_lambda: float = 1e-2
    dist_start_iter: int = 3_000

    tb_every: int = 100
    tb_save_image: bool = False

    def adjust_steps(self, factor: float):
        self.eval_steps = [int(i * factor) for i in self.eval_steps]
        self.save_steps = [int(i * factor) for i in self.save_steps]
        self.max_steps = int(self.max_steps * factor)
        self.sh_degree_interval = int(self.sh_degree_interval * factor)
        self.refine_start_iter = int(self.refine_start_iter * factor)
        self.refine_stop_iter = int(self.refine_stop_iter * factor)
        self.reset_every = int(self.reset_every * factor)
        self.refine_every = int(self.refine_every * factor)
        self.normal_start_iter = int(self.normal_start_iter * factor)
        self.dist_start_iter = int(self.dist_start_iter * factor)
        self.d405_depth_start_iter = int(self.d405_depth_start_iter * factor)


def create_splats_with_optimizers(
    parser: Parser,
    init_opacity: float = 0.1,
    init_scale: float = 1.0,
    scene_scale: float = 1.0,
    sh_degree: int = 3,
    pca_normal_init: bool = True,
    sparse_grad: bool = False,
    batch_size: int = 1,
    feature_dim: Optional[int] = None,
    device: str = "cuda",
) -> Tuple[torch.nn.ParameterDict, Dict[str, torch.optim.Optimizer]]:
    points_np = parser.points.astype(np.float32)
    points = torch.from_numpy(points_np).float()
    rgbs = torch.from_numpy(parser.points_rgb / 255.0).float()

    N = points.shape[0]
    t0 = time.time()
    dist_avg, quats = compute_knn_and_pca_quats(
        points_np, parser.camtoworlds[:, :3, 3].astype(np.float32), use_pca=pca_normal_init
    )
    print(
        f"[2DGS Init] {N} points | 3-NN median={dist_avg.median().item()*1000:.2f} norm-mm "
        f"| PCA normal init={pca_normal_init} ({time.time() - t0:.2f}s)"
    )

    scales = torch.log(torch.clamp_min(dist_avg * init_scale, 1e-6)).unsqueeze(-1).repeat(1, 3)
    # 2DGS surfels have only 2 in-plane axes (0, 1); keeping axis 2 tiny ensures
    # DefaultStrategy split() perturbs strictly in the 2D tangent plane (u, v).
    scales[:, 2] = math.log(1e-6)
    opacities = torch.logit(torch.full((N,), init_opacity))

    params = [
        ("means", torch.nn.Parameter(points), 1.6e-4 * scene_scale),
        ("scales", torch.nn.Parameter(scales), 5e-3),
        ("quats", torch.nn.Parameter(quats), 1e-3),
        ("opacities", torch.nn.Parameter(opacities), 5e-2),
    ]

    if feature_dim is None:
        colors = torch.zeros((N, (sh_degree + 1) ** 2, 3))
        colors[:, 0, :] = rgb_to_sh(rgbs)
        params.append(("sh0", torch.nn.Parameter(colors[:, :1, :]), 2.5e-3))
        params.append(("shN", torch.nn.Parameter(colors[:, 1:, :]), 2.5e-3 / 20))
    else:
        features = torch.rand(N, feature_dim)
        params.append(("features", torch.nn.Parameter(features), 2.5e-3))
        colors = torch.logit(torch.clamp(rgbs, 1e-4, 1.0 - 1e-4))
        params.append(("colors", torch.nn.Parameter(colors), 2.5e-3))

    splats = torch.nn.ParameterDict({n: v for n, v, _ in params}).to(device)
    optimizers = {
        name: (torch.optim.SparseAdam if sparse_grad else torch.optim.Adam)(
            [{"params": splats[name], "lr": lr * math.sqrt(batch_size)}],
            eps=1e-15 / math.sqrt(batch_size),
            betas=(1 - batch_size * (1 - 0.9), 1 - batch_size * (1 - 0.999)),
        )
        for name, _, lr in params
    }
    return splats, optimizers


class Runner:
    """Engine adapted from gsplat/examples/simple_trainer_2dgs.py."""

    def __init__(self, cfg: Config) -> None:
        set_random_seed(42)
        self.cfg = cfg
        self.device = "cuda"

        os.makedirs(cfg.result_dir, exist_ok=True)
        self.ckpt_dir = f"{cfg.result_dir}/ckpts"
        self.stats_dir = f"{cfg.result_dir}/stats"
        self.render_dir = f"{cfg.result_dir}/renders"
        for d in (self.ckpt_dir, self.stats_dir, self.render_dir):
            os.makedirs(d, exist_ok=True)

        self.writer = SummaryWriter(log_dir=f"{cfg.result_dir}/tb")

        self.parser = Parser(
            data_dir=cfg.data_dir,
            factor=cfg.data_factor,
            normalize=cfg.normalize_world_space,
            test_every=cfg.test_every,
        )
        Tinv = np.linalg.inv(self.parser.transform)
        self.metric_m_per_unit = float(np.cbrt(np.linalg.det(Tinv[:3, :3])))

        # Inject static robot crawler mask into gsplat Parser.mask_dict
        if cfg.chassis_mask_path and os.path.exists(cfg.chassis_mask_path):
            raw_m = cv2.imread(cfg.chassis_mask_path, cv2.IMREAD_GRAYSCALE)
            mask_bool = raw_m > 127
            for cid in self.parser.mask_dict:
                self.parser.mask_dict[cid] = mask_bool
            print(f"[Mask] Injected {cfg.chassis_mask_path} (valid={mask_bool.mean()*100:.1f}%)")

        self.trainset = Dataset(self.parser, split="train", patch_size=cfg.patch_size, load_depths=False)
        self.valset = Dataset(self.parser, split="val", load_depths=False)
        self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
        print(
            f"Parser scene_scale={self.parser.scene_scale:.4f} | effective scene_scale={self.scene_scale:.4f} "
            f"({self.scene_scale * self.metric_m_per_unit * 1000:.1f} mm) | m_per_unit={self.metric_m_per_unit:.5f}"
        )

        # Preload uint16 depth maps into RAM (~585 MB) to avoid NAS I/O bottlenecks
        self.depth_scale_d405 = (
            cfg.depth_unit_scale if cfg.depth_unit_scale > 0.0 else float(Path(cfg.depth_scale_file).read_text().strip())
        )
        self.raw_to_norm_depth = (1e-4 * self.depth_scale_d405) / self.metric_m_per_unit
        self.train_depths_raw: Optional[List[np.ndarray]] = None
        if cfg.d405_depth_loss and cfg.d405_depth_lambda > 0:
            depth_dir = Path(cfg.data_dir) / "depth"
            print(f"[D405/LiDAR Depth] Preloading {len(self.trainset)} depth maps from {depth_dir}...")
            self.train_depths_raw = []
            for idx in self.trainset.indices:
                d_path = depth_dir / self.parser.image_names[idx]
                d_u16 = cv2.imread(str(d_path), cv2.IMREAD_UNCHANGED)
                self.train_depths_raw.append(d_u16 if d_u16 is not None else np.zeros((480, 640), dtype=np.uint16))

        self.train_normals_u8 = []
        if cfg.mono_normal_dir and cfg.mono_normal_lambda > 0.0:
            mn_dir = Path(cfg.mono_normal_dir)
            print(f"[2DGS+MonoNormal] Preloading {len(self.trainset)} normal maps from {mn_dir}...")
            for idx in self.trainset.indices:
                stem = Path(self.parser.image_names[idx]).stem
                bgr = cv2.imread(str(mn_dir / f"{stem}.png"), cv2.IMREAD_COLOR)
                self.train_normals_u8.append(bgr[..., ::-1].copy() if bgr is not None else None)

        feature_dim = 32 if cfg.app_opt else None
        self.splats, self.optimizers = create_splats_with_optimizers(
            self.parser,
            init_opacity=cfg.init_opa,
            init_scale=cfg.init_scale,
            scene_scale=self.scene_scale,
            sh_degree=cfg.sh_degree,
            pca_normal_init=cfg.pca_normal_init,
            sparse_grad=cfg.sparse_grad,
            batch_size=cfg.batch_size,
            feature_dim=feature_dim,
            device=self.device,
        )

        self.strategy = DefaultStrategy(
            verbose=True,
            prune_opa=cfg.prune_opa,
            grow_grad2d=cfg.grow_grad2d,
            grow_scale3d=cfg.grow_scale3d,
            prune_scale3d=cfg.prune_scale3d,
            refine_start_iter=cfg.refine_start_iter,
            refine_stop_iter=cfg.refine_stop_iter,
            reset_every=cfg.reset_every,
            refine_every=cfg.refine_every,
            absgrad=cfg.absgrad,
            revised_opacity=cfg.revised_opacity,
            key_for_gradient="gradient_2dgs",
        )
        self.strategy.check_sanity(self.splats, self.optimizers)
        self.strategy_state = self.strategy.initialize_state(scene_scale=self.scene_scale)

        self.app_optimizers = []
        if cfg.app_opt:
            self.app_module = AppearanceOptModule(
                len(self.trainset), feature_dim, cfg.app_embed_dim, cfg.sh_degree
            ).to(self.device)
            torch.nn.init.zeros_(self.app_module.color_head[-1].weight)
            torch.nn.init.zeros_(self.app_module.color_head[-1].bias)
            self.app_optimizers = [
                torch.optim.Adam(
                    self.app_module.embeds.parameters(),
                    lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size) * 10.0,
                    weight_decay=cfg.app_opt_reg,
                ),
                torch.optim.Adam(
                    self.app_module.color_head.parameters(),
                    lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size),
                ),
            ]

        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(self.device)

    def rasterize_splats(
        self,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        **kwargs,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Dict]:
        means = self.splats["means"]
        quats = self.splats["quats"]
        scales = torch.exp(self.splats["scales"])
        opacities = torch.sigmoid(self.splats["opacities"])

        image_ids = kwargs.pop("image_ids", None)
        if self.cfg.app_opt:
            colors = self.app_module(
                features=self.splats["features"],
                embed_ids=image_ids,
                dirs=means[None, :, :] - camtoworlds[:, None, :3, 3],
                sh_degree=kwargs.pop("sh_degree", self.cfg.sh_degree),
            )
            colors = torch.sigmoid(colors + self.splats["colors"])
        else:
            colors = torch.cat([self.splats["sh0"], self.splats["shN"]], 1)

        return rasterization_2dgs(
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
            absgrad=self.cfg.absgrad,
            sparse_grad=self.cfg.sparse_grad,
            **kwargs,
        )

    def train(self):
        cfg = self.cfg
        device = self.device

        with open(f"{cfg.result_dir}/cfg.json", "w") as f:
            json.dump(vars(cfg), f, indent=2)

        max_steps = cfg.max_steps
        schedulers = [
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps)
            ),
        ]

        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)

        min_d_norm = 0.04 / self.metric_m_per_unit
        max_d_norm = 0.18 / self.metric_m_per_unit

        global_tic = time.time()
        pbar = tqdm.tqdm(range(0, max_steps), desc="gsplat 2DGS")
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

            sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)

            (
                renders,
                alphas,
                normals,
                normals_from_depth,
                render_distort,
                render_median,
                info,
            ) = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree_to_use,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                image_ids=image_ids,
                render_mode="RGB+ED",
                distloss=cfg.dist_loss,
            )
            colors, depths = renders[..., 0:3], renders[..., 3:4]

            if cfg.random_bkgd:
                bkgd = torch.rand(1, 3, device=device)
                colors = colors + bkgd * (1.0 - alphas)

            self.strategy.step_pre_backward(
                params=self.splats,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
                info=info,
            )

            masks = data["mask"].to(device) if "mask" in data else None
            if masks is not None:
                m_f = masks.float()[..., None]  # (B, H, W, 1)
                valid_px = m_f.sum().clamp_min(1.0)
                l1loss = ((colors - pixels).abs() * m_f).sum() / (valid_px * 3.0)
                ssimloss = 1.0 - self.ssim(
                    (pixels * m_f).permute(0, 3, 1, 2),
                    (colors * m_f).permute(0, 3, 1, 2),
                )
            else:
                m_f = None
                valid_px = float(height * width)
                l1loss = F.l1_loss(colors, pixels)
                ssimloss = 1.0 - self.ssim(
                    pixels.permute(0, 3, 1, 2), colors.permute(0, 3, 1, 2)
                )
            loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda

            # Dense D405 or sparse LiDAR metric depth supervision
            d_err_mm = 0.0
            t_idx = int(data["image_id"][0].item())
            if (
                cfg.d405_depth_loss
                and cfg.d405_depth_lambda > 0.0
                and step >= cfg.d405_depth_start_iter
                and self.train_depths_raw is not None
            ):
                d_gt = (
                    torch.from_numpy(self.train_depths_raw[t_idx].astype(np.float32))
                    .to(device)
                    .unsqueeze(0)
                    * self.raw_to_norm_depth
                )  # (1, H, W)
                d_valid = (d_gt > min_d_norm) & (d_gt < max_d_norm) & (alphas.squeeze(-1) > 0.5)
                if masks is not None:
                    d_valid = d_valid & masks
                if d_valid.sum() > 20:
                    d_diff = (depths.squeeze(-1)[d_valid] - d_gt[d_valid]).abs().mean()
                    d_err_mm = d_diff.item() * self.metric_m_per_unit * 1000.0
                    loss = loss + cfg.d405_depth_lambda * d_diff

            # Plain textbook 1-line cosine monocular normal prior on 2DGS surfel normal
            if self.train_normals_u8 and cfg.mono_normal_lambda > 0.0 and step >= cfg.mono_normal_start_iter:
                rgb_u8 = self.train_normals_u8[t_idx]
                if rgb_u8 is not None:
                    rgb_mn = torch.from_numpy(rgb_u8).to(device, dtype=torch.float32) / 255.0 * 2.0 - 1.0
                    n_mono = F.normalize(rgb_mn, dim=-1, eps=1e-6)
                    R_w2c = torch.linalg.inv(camtoworlds)[0, :3, :3]
                    n_rend_cam = F.normalize(torch.einsum("ij,hwj->hwi", R_w2c, normals[0]), dim=-1, eps=1e-6)
                    mn_valid = (alphas[0, ..., 0] > 0.5)
                    if masks is not None:
                        mn_valid = mn_valid & masks[0]
                    if mn_valid.sum() > 200:
                        cos_err = 1.0 - (n_rend_cam * n_mono).sum(dim=-1)
                        loss = loss + cfg.mono_normal_lambda * cos_err[mn_valid].mean()

            # Official 2DGS normal consistency loss
            normalloss_val = 0.0
            if cfg.normal_loss and step > cfg.normal_start_iter:
                n_rend = normals.squeeze(0).permute((2, 0, 1))
                n_surf = normals_from_depth * alphas.squeeze(0).detach()
                if len(n_surf.shape) == 4:
                    n_surf = n_surf.squeeze(0)
                n_surf = n_surf.permute((2, 0, 1))
                normal_error = 1.0 - (n_rend * n_surf).sum(dim=0)  # (H, W)
                if masks is not None:
                    normalloss = cfg.normal_lambda * (normal_error * masks[0].float()).sum() / valid_px
                else:
                    normalloss = cfg.normal_lambda * normal_error.mean()
                normalloss_val = normalloss.item()
                loss = loss + normalloss

            # Official 2DGS ray distortion loss
            distloss_val = 0.0
            if cfg.dist_loss and step > cfg.dist_start_iter:
                if m_f is not None:
                    distloss = cfg.dist_lambda * (render_distort * m_f).sum() / valid_px
                else:
                    distloss = cfg.dist_lambda * render_distort.mean()
                distloss_val = distloss.item()
                loss = loss + distloss

            loss.backward()

            if self.splats["means"].grad is not None:
                torch.nan_to_num_(self.splats["means"].grad, nan=0.0, posinf=0.0, neginf=0.0)

            if step % 50 == 0:
                pbar.set_description(
                    f"L={loss.item():.3f}| l1={l1loss.item():.3f}| D={d_err_mm:.2f}mm| "
                    f"N={normalloss_val:.4f}| dist={distloss_val:.5f}| GS={len(self.splats['means'])}"
                )

            if cfg.tb_every > 0 and step % cfg.tb_every == 0:
                self.writer.add_scalar("train/loss", loss.item(), step)
                self.writer.add_scalar("train/l1loss", l1loss.item(), step)
                self.writer.add_scalar("train/num_GS", len(self.splats["means"]), step)
                self.writer.add_scalar("train/depth_err_mm", d_err_mm, step)

            self.strategy.step_post_backward(
                params=self.splats,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
                info=info,
                packed=cfg.packed,
            )

            # Keep planar 3rd scale locked tiny in case split() touched it
            with torch.no_grad():
                self.splats["scales"].data[:, 2].clamp_(max=math.log(1e-6))

            for optimizer in self.optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.app_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

            if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:
                ckpt_data = {
                    "step": step,
                    "splats": self.splats.state_dict(),
                    "metric_m_per_unit": self.metric_m_per_unit,
                }
                if cfg.app_opt:
                    ckpt_data["app_module"] = self.app_module.state_dict()
                torch.save(ckpt_data, f"{self.ckpt_dir}/ckpt_{step}.pt")
                print(f"\n[Step {step + 1}] Saved {self.ckpt_dir}/ckpt_{step}.pt ({len(self.splats['means'])} surfels)")

            if step in [i - 1 for i in cfg.eval_steps] or step == max_steps - 1:
                self.eval(step)

        print(f"\nTraining finished in {(time.time() - global_tic) / 60.0:.2f} min.")

    @torch.no_grad()
    def eval(self, step: int):
        cfg = self.cfg
        device = self.device
        iter_num = step + 1

        eval_out = Path(cfg.result_dir) / f"eval_iter_{iter_num}"
        named_renders_dir = eval_out / "renders"
        named_renders_dir.mkdir(parents=True, exist_ok=True)

        valloader = torch.utils.data.DataLoader(self.valset, batch_size=1, shuffle=False, num_workers=1)
        depth_dir = Path(cfg.data_dir) / "depth"
        scale_m = 1e-4 * self.depth_scale_d405

        psnr_masked, ssim_masked, lpips_masked = [], [], []
        depth_ed_mm, depth_med_mm = [], []

        for i, data in enumerate(valloader):
            val_global_idx = int(self.valset.indices[i])
            img_name = self.parser.image_names[val_global_idx]

            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            masks = data["mask"].to(device) if "mask" in data else torch.ones(pixels.shape[:3], dtype=torch.bool, device=device)
            height, width = pixels.shape[1:3]

            # If app_opt is enabled, interpolate adjacent training frame embeddings for held-out view
            embed_override = None
            if cfg.app_opt:
                train_idx_arr = self.trainset.indices
                pos = int(np.searchsorted(train_idx_arr, val_global_idx))
                l_pos = max(0, pos - 1)
                r_pos = min(len(train_idx_arr) - 1, pos)
                w = self.app_module.embeds.weight
                embed_override = 0.5 * (w[l_pos : l_pos + 1] + w[r_pos : r_pos + 1])

            means = self.splats["means"]
            quats = self.splats["quats"]
            scales = torch.exp(self.splats["scales"])
            opacities = torch.sigmoid(self.splats["opacities"])
            if cfg.app_opt:
                from gsplat.cuda._torch_impl import _eval_sh_bases_fast
                dirs = F.normalize(means[None, :, :] - camtoworlds[:, None, :3, 3], dim=-1)
                K_sh = (cfg.sh_degree + 1) ** 2
                sh_bases = _eval_sh_bases_fast(K_sh, dirs)
                h = torch.cat([
                    embed_override[:, None, :].expand(1, len(means), -1),
                    self.splats["features"][None, :, :],
                    sh_bases,
                ], dim=-1)
                c_in = torch.sigmoid(self.app_module.color_head(h) + self.splats["colors"])
                sh_arg = None
            else:
                c_in = torch.cat([self.splats["sh0"], self.splats["shN"]], 1)
                sh_arg = cfg.sh_degree

            (
                renders,
                alphas,
                normals,
                _,
                _,
                render_median,
                _,
            ) = rasterization_2dgs(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=c_in,
                viewmats=torch.linalg.inv(camtoworlds),
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_arg,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB+ED",
            )
            pred_rgb = torch.clamp(renders[..., :3], 0.0, 1.0)
            pred_ed_m = renders[0, ..., 3].cpu().numpy() * self.metric_m_per_unit
            pred_med_m = render_median[0, ..., 0].cpu().numpy() * self.metric_m_per_unit

            # Save named PNG render for evaluate_all.py
            rgb_u8 = (pred_rgb[0].cpu().numpy() * 255.0).astype(np.uint8)
            cv2.imwrite(str(named_renders_dir / img_name), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))

            # Masked metrics
            m_f = masks.float()[..., None]
            mse = ((pred_rgb - pixels) ** 2 * m_f).sum() / (m_f.sum() * 3.0 + 1e-8)
            psnr_masked.append(float(-10.0 * torch.log10(mse.clamp_min(1e-10)).item()))
            ssim_masked.append(
                float(self.ssim((pred_rgb * m_f).permute(0, 3, 1, 2), (pixels * m_f).permute(0, 3, 1, 2)).item())
            )
            pred_lp = torch.where(masks[..., None], pred_rgb, pixels)
            lpips_masked.append(float(self.lpips(pred_lp.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2)).item()))

            # D405 depth MAE (both expected and median ray-surfel depth)
            raw_d = cv2.imread(str(depth_dir / img_name), cv2.IMREAD_UNCHANGED)
            if raw_d is not None:
                gt_m = raw_d.astype(np.float64) * scale_m
                m_np = masks[0].cpu().numpy()
                ok = m_np & (gt_m > 0.04) & (gt_m < 0.18)
                if ok.sum() > 100:
                    depth_ed_mm.append(float(np.abs(pred_ed_m[ok] - gt_m[ok]).mean() * 1000.0))
                    depth_med_mm.append(float(np.abs(pred_med_m[ok] - gt_m[ok]).mean() * 1000.0))

        summary = {
            "iteration": iter_num,
            "masked_psnr_db": float(np.mean(psnr_masked)),
            "masked_ssim": float(np.mean(ssim_masked)),
            "masked_lpips": float(np.mean(lpips_masked)),
            "mean_depth_error_mm": float(np.mean(depth_med_mm)) if depth_med_mm else float("nan"),
            "expected_depth_error_mm": float(np.mean(depth_ed_mm)) if depth_ed_mm else float("nan"),
            "median_depth_error_mm": float(np.mean(depth_med_mm)) if depth_med_mm else float("nan"),
            "num_eval_views": len(self.valset),
            "num_surfels": int(len(self.splats["means"])),
        }
        (eval_out / "metrics_summary.json").write_text(json.dumps(summary, indent=2))
        with open(f"{self.stats_dir}/val_step{step:04d}.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(
            f"\n[Eval Iter {iter_num}] PSNR={summary['masked_psnr_db']:.2f} dB | "
            f"SSIM={summary['masked_ssim']:.4f} | LPIPS={summary['masked_lpips']:.3f} | "
            f"Depth MAE (median/expected)={summary['median_depth_error_mm']:.2f} / {summary['expected_depth_error_mm']:.2f} mm | "
            f"Surfels={summary['num_surfels']}\n"
        )


def main(cfg: Config):
    runner = Runner(cfg)
    if cfg.ckpt is not None:
        ckpt = torch.load(cfg.ckpt, map_location=runner.device)
        for k in runner.splats.keys():
            runner.splats[k].data = ckpt["splats"][k]
        if cfg.app_opt and "app_module" in ckpt:
            runner.app_module.load_state_dict(ckpt["app_module"])
        runner.eval(step=ckpt["step"])
    else:
        runner.train()


if __name__ == "__main__":
    cfg = tyro.cli(Config)
    cfg.adjust_steps(cfg.steps_scaler)
    main(cfg)
