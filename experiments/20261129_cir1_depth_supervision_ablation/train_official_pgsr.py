#!/usr/bin/env python3
"""
train_official_pgsr.py

Faithful wrapper around Official zju3dv/PGSR (`/ist-nas/users/pratchp/projects/PGSR/train.py`),
fixing all 5 bugs present in the earlier custom `train_pgsr.py` and supporting three modular
RGB-D-free surface-refinement extensions on top of sparse LiDAR supervision:

  - Idea 1 (`--glare_mask_lncc`):
      Excludes camera-locked LED specular glare (`I_gray > tau_glare`) in both reference and
      neighbor views from `patch_warp + lncc` and `geo_loss`, and downweights RGB L1 on glare
      so zero-disparity reflections never pull `plane_depth` off the wall.
  - Idea 2 (`--mono_normal_dir` + `--mono_normal_weight`):
      Frequency-split monocular shape-from-shading normal prior (`YOSO-Normal v0.3`): aligns
      low-frequency global normal tilt to PGSR's LiDAR-anchored `rendered_normal` (`stopgrad`
      Gaussian blur) while supervising high-frequency weld-toe curvature on non-glare pixels.
  - Idea 3 (`--nearfield_ps_weight`):
      In-loop Near-Field Co-Moving LED Photometric Stereo: exploits the rigid camera-mounted
      LED ring across wider-baseline neighbor views (`||c_1 - c_2|| > 12 mm`), enforcing the
      albedo-free cross-view log-irradiance ratio `|log(I_2/I_1) - log(E_2(n,X)/E_1(n,X))|`
      on matte steel pixels (`0.08 < I_1, I_2 < 0.70`).
"""

import os
import random
from random import randint
import sys
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

PGSR_ROOT = "/ist-nas/users/pratchp/projects/PGSR"
sys.path.insert(0, PGSR_ROOT)

from arguments import ModelParams, OptimizationParams, PipelineParams  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402
from scene.app_model import AppModel  # noqa: E402
from utils.general_utils import safe_state  # noqa: E402
from utils.graphics_utils import patch_offsets, patch_warp  # noqa: E402
from utils.loss_utils import get_img_grad_weight, l1_loss, lncc, ssim  # noqa: E402


def setup_seed(seed: int = 22):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def load_depth_png(depth_dir: Path, image_path: str, scale_scene_per_u16: float):
    fn = os.path.basename(image_path)
    p = depth_dir / fn
    if not p.exists():
        p = depth_dir / f"{Path(fn).stem}.png"
    if not p.exists():
        return None
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    return torch.from_numpy(raw.astype(np.float32) * scale_scene_per_u16).cuda()


def load_mono_normal_png(normal_dir: Path, image_path: str):
    stem = Path(os.path.basename(image_path)).stem
    p = normal_dir / f"{stem}.png"
    if not p.exists():
        return None
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = bgr[..., ::-1].astype(np.float32) / 255.0 * 2.0 - 1.0
    n = torch.from_numpy(rgb).permute(2, 0, 1).cuda()  # (3, H, W)
    return F.normalize(n, dim=0, eps=1e-6)


def gaussian_blur_3c(x: torch.Tensor, ksize: int = 51, sigma: float = 15.0) -> torch.Tensor:
    """Separable 2D Gaussian blur on (3, H, W) tensor for low/high-frequency normal split."""
    coords = torch.arange(ksize, dtype=x.dtype, device=x.device) - (ksize - 1) * 0.5
    g1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1 = g1 / g1.sum()
    pad = ksize // 2
    z = F.pad(x.unsqueeze(0), (pad, pad, pad, pad), mode="reflect")
    z = F.conv2d(z, g1.view(1, 1, 1, ksize).expand(3, 1, 1, ksize), groups=3)
    z = F.conv2d(z, g1.view(1, 1, ksize, 1).expand(3, 1, ksize, 1), groups=3)
    return z.squeeze(0)


def compute_nonglare_mask(gray_1hw: torch.Tensor, chassis_mask_1hw: torch.Tensor | None, max_thr: float = 0.78) -> torch.Tensor:
    """Adaptive non-glare boolean mask (H, W), eroded by 5x5 so 7x7 LNCC patches avoid glare edges."""
    g = gray_1hw.squeeze(0)
    if chassis_mask_1hw is not None:
        valid_vals = g[chassis_mask_1hw.squeeze(0) > 0.5]
        q85 = float(torch.quantile(valid_vals, 0.85).item()) if valid_vals.numel() > 100 else max_thr
    else:
        q85 = float(torch.quantile(g.reshape(-1)[::8], 0.85).item())
    thr = min(max_thr, max(0.58, q85))
    glare = (g > thr).float()[None, None]
    glare_dilated = F.max_pool2d(glare, kernel_size=5, stride=1, padding=2).squeeze() > 0.5
    nonglare = ~glare_dilated
    if chassis_mask_1hw is not None:
        nonglare = nonglare & (chassis_mask_1hw.squeeze(0) > 0.5)
    return nonglare


def training(dataset, opt, pipe, saving_iterations, checkpoint_iterations, args_extra):
    setup_seed(22)
    os.makedirs(dataset.model_path, exist_ok=True)
    with open(os.path.join(dataset.model_path, "args.txt"), "w") as f:
        f.write(f"dataset: {vars(dataset)}\nopt: {vars(opt)}\nextra: {vars(args_extra)}\n")

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    if args_extra.spatial_lr_scale > 0.0:
        print(f"[Official-PGSR] Overriding scene.cameras_extent {scene.cameras_extent:.3f} -> {args_extra.spatial_lr_scale:.3f}")
        scene.cameras_extent = args_extra.spatial_lr_scale
        gaussians.cameras_extent = args_extra.spatial_lr_scale
    gaussians.training_setup(opt)

    app_model = AppModel()
    app_model.train().cuda()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    chassis_mask = None
    chassis_mask_flat = None
    if args_extra.chassis_mask_path and os.path.exists(args_extra.chassis_mask_path):
        raw_m = cv2.imread(args_extra.chassis_mask_path, cv2.IMREAD_GRAYSCALE)
        eroded_m = cv2.erode((raw_m > 127).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        chassis_mask = torch.from_numpy((raw_m > 127).astype(np.float32)).unsqueeze(0).cuda()
        chassis_mask_flat = torch.from_numpy(eroded_m.reshape(-1)).cuda()
        print(f"[Official-PGSR] Loaded robot mask ({chassis_mask.mean().item():.3f} valid)")

    depth_dir = Path(dataset.source_path) / "depth"
    mono_normal_dir = Path(args_extra.mono_normal_dir) if args_extra.mono_normal_dir else None
    scene_scale = args_extra.scene_scale

    train_cams = scene.getTrainCameras()
    # Precompute wider-baseline neighbor lists (12 mm .. 65 mm metric baseline) for Near-Field Photometric Stereo
    wide_neighbors = {}
    if args_extra.nearfield_ps_weight > 0.0:
        centers = torch.stack([c.camera_center.cpu() for c in train_cams], dim=0)  # (N, 3) in x10 scene units
        dmat = torch.cdist(centers, centers) / scene_scale  # in metric meters
        for idx_c in range(len(train_cams)):
            cand = torch.nonzero((dmat[idx_c] >= 0.012) & (dmat[idx_c] <= 0.060)).squeeze(-1).tolist()
            wide_neighbors[idx_c] = cand if cand else list(train_cams[idx_c].nearest_id)
        print(f"[NearField-PS] Built 12-60mm illumination-baseline neighbor pool for {len(train_cams)} train views")

    viewpoint_stack = None
    ema_rgb, ema_single, ema_geo, ema_pho, ema_dep, ema_extra = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    progress_bar = tqdm(range(0, opt.iterations), desc="Official-PGSR")

    log_f = open(os.path.join(dataset.model_path, "train_metrics.csv"), "w")
    log_f.write("iter,rgb_loss,single_loss,geo_loss,ncc_loss,depth_loss_mm,extra_loss,num_gaussians\n")

    for iteration in range(1, opt.iterations + 1):
        gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = list(range(len(train_cams)))
        cam_idx = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
        viewpoint_cam = train_cams[cam_idx]

        gt_image, gt_image_gray = viewpoint_cam.get_image()
        if iteration > 1000 and opt.exposure_compensation:
            gaussians.use_app = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background
        need_plane = (
            (iteration > opt.single_view_weight_from_iter)
            or (args_extra.depth_weight > 0.0 and iteration >= args_extra.depth_from_iter)
            or (args_extra.mono_normal_weight > 0.0 and iteration >= args_extra.mono_normal_from_iter)
        )
        need_depth_normal = iteration > opt.single_view_weight_from_iter

        render_pkg = render(
            viewpoint_cam,
            gaussians,
            pipe,
            bg,
            app_model=app_model,
            return_plane=need_plane,
            return_depth_normal=need_depth_normal,
        )
        image = render_pkg["render"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]

        # 1. Photometric RGB Loss (with optional Idea 1 specular glare downweighting)
        if chassis_mask is not None:
            if args_extra.glare_mask_lncc:
                glare_w = 1.0 - 0.70 * ((gt_image_gray - 0.72) / 0.22).clamp(0.0, 1.0)
                w3 = (chassis_mask * glare_w).expand(3, -1, -1)
            else:
                w3 = chassis_mask.expand(3, -1, -1)
            m3 = chassis_mask.expand(3, -1, -1)
            denom = w3.sum().clamp(min=1.0)
            ssim_loss = 1.0 - ssim(image * m3, gt_image * m3)
            if "app_image" in render_pkg and ssim_loss < 0.5:
                Ll1 = ((render_pkg["app_image"] - gt_image).abs() * w3).sum() / denom
            else:
                Ll1 = ((image - gt_image).abs() * w3).sum() / denom
        else:
            ssim_loss = 1.0 - ssim(image, gt_image)
            Ll1 = l1_loss(render_pkg["app_image"] if ("app_image" in render_pkg and ssim_loss < 0.5) else image, gt_image)
        image_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * ssim_loss
        loss = image_loss.clone()

        # 2. Planar Scale Loss
        if visibility_filter.sum() > 0:
            scale = gaussians.get_scaling[visibility_filter]
            sorted_scale, _ = torch.sort(scale, dim=-1)
            loss += opt.scale_loss_weight * sorted_scale[..., 0].mean()

        # 3. Sparse LiDAR (or D405) Metric Depth Anchor
        depth_loss_mm = 0.0
        if args_extra.depth_weight > 0.0 and iteration >= args_extra.depth_from_iter and "plane_depth" in render_pkg:
            gt_d = load_depth_png(depth_dir, viewpoint_cam.image_path, args_extra.depth_scale_scene_per_u16)
            if gt_d is not None:
                plane_d = render_pkg["plane_depth"].squeeze(0)
                valid_d = (gt_d > 0.035 * scene_scale) & (gt_d < 0.20 * scene_scale) & (plane_d > 0.01 * scene_scale)
                if chassis_mask is not None:
                    valid_d = valid_d & (chassis_mask.squeeze(0) > 0.5)
                if valid_d.sum() > 20:
                    diff_d = (plane_d[valid_d] - gt_d[valid_d]).abs()
                    if args_extra.depth_deadzone_mm > 0.0:
                        dz_scene = (args_extra.depth_deadzone_mm / 1000.0) * scene_scale
                        diff_d = F.relu(diff_d - dz_scene)
                    depth_loss_mm = float((plane_d[valid_d] - gt_d[valid_d]).abs().mean().item() * 1000.0 / scene_scale)
                    loss += args_extra.depth_weight * diff_d.mean()

        # 4. Single-View Depth-Normal Consistency Loss
        normal_loss = None
        if iteration > opt.single_view_weight_from_iter:
            normal = render_pkg["rendered_normal"]
            depth_normal = render_pkg["depth_normal"]
            image_weight = (1.0 - get_img_grad_weight(gt_image)).clamp(0, 1).detach() ** 2
            n_err = (depth_normal - normal).abs().sum(0)
            if not opt.wo_image_weight:
                n_err = image_weight * n_err
            if chassis_mask is not None:
                m1 = chassis_mask.squeeze(0)
                normal_loss = opt.single_view_weight * (n_err * m1).sum() / m1.sum().clamp(min=1.0)
            else:
                normal_loss = opt.single_view_weight * n_err.mean()
            loss += normal_loss

        extra_loss_val = 0.0
        nonglare_ref = compute_nonglare_mask(gt_image_gray, chassis_mask) if (
            args_extra.glare_mask_lncc
            or (args_extra.mono_normal_weight > 0.0 and args_extra.mono_normal_mode != "raw")
            or args_extra.nearfield_ps_weight > 0.0
        ) else None

        # Idea 2: Monocular Normal Foundation Prior (`raw` textbook cosine loss vs `freq_split` variant)
        if (
            mono_normal_dir is not None
            and args_extra.mono_normal_weight > 0.0
            and iteration >= args_extra.mono_normal_from_iter
            and "rendered_normal" in render_pkg
        ):
            n_mono = load_mono_normal_png(mono_normal_dir, viewpoint_cam.image_path)
            if n_mono is not None:
                rend_n = F.normalize(render_pkg["rendered_normal"], dim=0, eps=1e-6)
                if args_extra.mono_normal_mode == "raw":
                    # Standard MonoSDF / DN-Splatter cosine normal loss: 1 - (n_render · n_mono)
                    # PGSR's built-in single-view consistency already couples depth_normal <-> rendered_normal.
                    cos_err = 1.0 - (rend_n * n_mono).sum(0)
                    valid_mn = (chassis_mask.squeeze(0) > 0.5) if chassis_mask is not None else torch.ones_like(cos_err, dtype=torch.bool)
                else:
                    # Replace YOSO's low-frequency global tilt with stopgrad(blur(rend_n)) so LiDAR owns macro wall orientation
                    # while YOSO-Normal injects glare-free high-frequency weld-toe normal detail!
                    low_rend = gaussian_blur_3c(rend_n.detach(), ksize=51, sigma=15.0)
                    low_mono = gaussian_blur_3c(n_mono, ksize=51, sigma=15.0)
                    target_n = F.normalize(low_rend + (n_mono - low_mono), dim=0, eps=1e-6)

                    # Supervise BOTH rendered_normal AND depth_normal (so plane_depth itself bends along the weld crown!)
                    cos_err = 1.0 - (rend_n * target_n).sum(0)
                    if "depth_normal" in render_pkg:
                        dep_n = F.normalize(render_pkg["depth_normal"], dim=0, eps=1e-6)
                        cos_err = 0.5 * cos_err + 0.5 * (1.0 - (dep_n * target_n).sum(0))
                    valid_mn = nonglare_ref if nonglare_ref is not None else torch.ones_like(cos_err, dtype=torch.bool)

                if valid_mn.sum() > 200:
                    mn_loss = args_extra.mono_normal_weight * cos_err[valid_mn].mean()
                    loss += mn_loss
                    extra_loss_val += float(mn_loss.item())

        # 5. Multi-View Geometric + LNCC Patch-Warping (+ Idea 1 Glare Mask & Idea 3 Near-Field Photometric Stereo)
        geo_loss, ncc_loss = None, None
        if iteration > opt.multi_view_weight_from_iter and len(viewpoint_cam.nearest_id) > 0:
            if args_extra.nearfield_ps_weight > 0.0 and len(wide_neighbors.get(cam_idx, [])) > 0 and random.random() < 0.5:
                near_idx = random.sample(wide_neighbors[cam_idx], 1)[0]
            else:
                near_idx = random.sample(viewpoint_cam.nearest_id, 1)[0]
            nearest_cam = train_cams[near_idx]

            if nearest_cam is not None:
                patch_size = opt.multi_view_patch_size
                sample_num = opt.multi_view_sample_num
                pixel_noise_th = opt.multi_view_pixel_noise_th
                total_patch_size = (patch_size * 2 + 1) ** 2
                ncc_weight = opt.multi_view_ncc_weight
                geo_weight = opt.multi_view_geo_weight

                H, W = render_pkg["plane_depth"].squeeze().shape
                ix, iy = torch.meshgrid(torch.arange(W), torch.arange(H), indexing="xy")
                pixels = torch.stack([ix, iy], dim=-1).float().to(render_pkg["plane_depth"].device)

                nearest_render_pkg = render(
                    nearest_cam, gaussians, pipe, bg, app_model=app_model, return_plane=True, return_depth_normal=False
                )
                pts = gaussians.get_points_from_depth(viewpoint_cam, render_pkg["plane_depth"])
                pts_in_nearest_cam = pts @ nearest_cam.world_view_transform[:3, :3] + nearest_cam.world_view_transform[3, :3]
                map_z, d_mask = gaussians.get_points_depth_in_depth_map(
                    nearest_cam, nearest_render_pkg["plane_depth"], pts_in_nearest_cam
                )

                pts_in_nearest_cam = pts_in_nearest_cam / (pts_in_nearest_cam[:, 2:3])
                pts_in_nearest_cam = pts_in_nearest_cam * map_z.squeeze()[..., None]
                R_n = torch.tensor(nearest_cam.R).float().cuda()
                T_n = torch.tensor(nearest_cam.T).float().cuda()
                pts_ = (pts_in_nearest_cam - T_n) @ R_n.transpose(-1, -2)
                pts_in_view_cam = pts_ @ viewpoint_cam.world_view_transform[:3, :3] + viewpoint_cam.world_view_transform[3, :3]
                pts_projections = torch.stack(
                    [
                        pts_in_view_cam[:, 0] * viewpoint_cam.Fx / pts_in_view_cam[:, 2] + viewpoint_cam.Cx,
                        pts_in_view_cam[:, 1] * viewpoint_cam.Fy / pts_in_view_cam[:, 2] + viewpoint_cam.Cy,
                    ],
                    -1,
                ).float()
                pixel_noise = torch.norm(pts_projections - pixels.reshape(*pts_projections.shape), dim=-1)

                if not opt.wo_use_geo_occ_aware:
                    d_mask = d_mask & (pixel_noise < pixel_noise_th)
                    weights = (1.0 / torch.exp(pixel_noise)).detach()
                    weights[~d_mask] = 0
                else:
                    weights = torch.ones_like(pixel_noise)
                    weights[~d_mask] = 0

                if chassis_mask_flat is not None:
                    d_mask = d_mask & chassis_mask_flat
                    weights[~d_mask] = 0

                # Idea 1: Exclude reference-frame LED specular glare from multi-view homography & geo consistency!
                if args_extra.glare_mask_lncc and nonglare_ref is not None:
                    d_mask = d_mask & nonglare_ref.reshape(-1)
                    weights[~d_mask] = 0

                if d_mask.sum() > 0:
                    geo_loss = geo_weight * ((weights * pixel_noise)[d_mask]).mean()
                    loss += geo_loss

                    _, nearest_image_gray = nearest_cam.get_image()

                    with torch.no_grad():
                        d_mask_1d = d_mask.reshape(-1)
                        valid_indices = torch.arange(d_mask_1d.shape[0], device=d_mask_1d.device)[d_mask_1d]
                        if d_mask_1d.sum() > sample_num:
                            index = np.random.choice(int(d_mask_1d.sum().cpu().numpy()), sample_num, replace=False)
                            valid_indices = valid_indices[index]

                        w_sub = weights.reshape(-1)[valid_indices]
                        px_sub = pixels.reshape(-1, 2)[valid_indices]
                        offsets = patch_offsets(patch_size, px_sub.device)
                        ori_pixels_patch = px_sub.reshape(-1, 1, 2) / viewpoint_cam.ncc_scale + offsets.float()

                        Hg, Wg = gt_image_gray.squeeze().shape
                        pixels_patch = ori_pixels_patch.clone()
                        pixels_patch[:, :, 0] = 2 * pixels_patch[:, :, 0] / (Wg - 1) - 1.0
                        pixels_patch[:, :, 1] = 2 * pixels_patch[:, :, 1] / (Hg - 1) - 1.0
                        ref_gray_val = F.grid_sample(
                            gt_image_gray.unsqueeze(1), pixels_patch.view(1, -1, 1, 2), align_corners=True
                        ).reshape(-1, total_patch_size)

                        ref_to_nearest_r = (
                            nearest_cam.world_view_transform[:3, :3].transpose(-1, -2)
                            @ viewpoint_cam.world_view_transform[:3, :3]
                        )
                        ref_to_nearest_t = (
                            -ref_to_nearest_r @ viewpoint_cam.world_view_transform[3, :3]
                            + nearest_cam.world_view_transform[3, :3]
                        )

                    ref_local_n = render_pkg["rendered_normal"].permute(1, 2, 0).reshape(-1, 3)[valid_indices]
                    ref_local_d = render_pkg["rendered_distance"].squeeze().reshape(-1)[valid_indices].clamp(min=1e-4)

                    H_ref_to_nearest = ref_to_nearest_r[None] - torch.matmul(
                        ref_to_nearest_t[None, :, None].expand(ref_local_d.shape[0], 3, 1),
                        ref_local_n[:, :, None].expand(ref_local_d.shape[0], 3, 1).permute(0, 2, 1),
                    ) / ref_local_d[..., None, None]
                    H_ref_to_nearest = torch.matmul(
                        nearest_cam.get_k(nearest_cam.ncc_scale)[None].expand(ref_local_d.shape[0], 3, 3),
                        H_ref_to_nearest,
                    )
                    H_ref_to_nearest = H_ref_to_nearest @ viewpoint_cam.get_inv_k(viewpoint_cam.ncc_scale)

                    grid = patch_warp(H_ref_to_nearest.reshape(-1, 3, 3), ori_pixels_patch)
                    grid[:, :, 0] = 2 * grid[:, :, 0] / (Wg - 1) - 1.0
                    grid[:, :, 1] = 2 * grid[:, :, 1] / (Hg - 1) - 1.0
                    sampled_gray_val = F.grid_sample(
                        nearest_image_gray[None], grid.reshape(1, -1, 1, 2), align_corners=True
                    ).reshape(-1, total_patch_size)

                    ncc, ncc_mask = lncc(ref_gray_val, sampled_gray_val)
                    mask_ncc = ncc_mask.reshape(-1)
                    # Idea 1: Also reject patches that land on saturated LED glare in `nearest_cam`!
                    if args_extra.glare_mask_lncc:
                        near_no_glare = sampled_gray_val.max(dim=-1).values < 0.80
                        mask_ncc = mask_ncc & near_no_glare

                    ncc_valid = (ncc.reshape(-1) * w_sub)[mask_ncc].squeeze()
                    if mask_ncc.sum() > 0:
                        ncc_loss = ncc_weight * ncc_valid.mean()
                        loss += ncc_loss

                    # Idea 3: In-Loop Near-Field Co-Moving LED Photometric Stereo (Albedo-Canceling Log-Ratio!)
                    if args_extra.nearfield_ps_weight > 0.0:
                        baseline_m = float(torch.norm(viewpoint_cam.camera_center - nearest_cam.camera_center).item()) / scene_scale
                        if baseline_m >= 0.010:
                            center_patch_idx = total_patch_size // 2
                            I1 = ref_gray_val[:, center_patch_idx].detach()
                            I2 = sampled_gray_val[:, center_patch_idx].detach()
                            matte_ok = (I1 > 0.08) & (I1 < 0.68) & (I2 > 0.08) & (I2 < 0.68) & mask_ncc
                            if matte_ok.sum() > 100:
                                # Compute differentiable 3D world point X and world surface normal n_w!
                                R_ref_w2c = viewpoint_cam.world_view_transform[:3, :3]  # world -> cam
                                c1 = viewpoint_cam.camera_center  # (3,)
                                c2 = nearest_cam.camera_center    # (3,)

                                pts_cam_sub = pts.reshape(-1, 3)[valid_indices][matte_ok]
                                # pts in PGSR `get_points_from_depth` is ALREADY in world coordinates! Let's verify:
                                # Look at lines 220-221: `pts_in_nearest = pts @ nearest_cam.world_view_transform[:3,:3] + nearest_cam.world_view_transform[3,:3]`
                                # YES! `pts` returned by `gaussians.get_points_from_depth` is in WORLD coordinates!
                                X_w = pts_cam_sub  # (M, 3) differentiable w.r.t. plane_depth!
                                n_local_sub = F.normalize(ref_local_n[matte_ok], dim=-1, eps=1e-6)
                                # Also blend with depth_normal so gradients flow into plane_depth slopes directly!
                                if "depth_normal" in render_pkg:
                                    dn_sub = F.normalize(
                                        render_pkg["depth_normal"].permute(1, 2, 0).reshape(-1, 3)[valid_indices][matte_ok],
                                        dim=-1,
                                        eps=1e-6,
                                    )
                                    n_cam_comb = F.normalize(0.5 * n_local_sub + 0.5 * dn_sub, dim=-1, eps=1e-6)
                                else:
                                    n_cam_comb = n_local_sub
                                # Map local camera normal back to world: local = global @ W[:3,:3] => global = local @ W[:3,:3]^T
                                n_w = n_cam_comb @ R_ref_w2c.transpose(0, 1)  # points toward camera (n_w · (c - X) > 0)

                                v1 = c1[None, :] - X_w
                                v2 = c2[None, :] - X_w
                                d1_sq = (v1 * v1).sum(dim=-1).clamp(min=1e-4)
                                d2_sq = (v2 * v2).sum(dim=-1).clamp(min=1e-4)
                                l1_dir = v1 * torch.rsqrt(d1_sq)[..., None]
                                l2_dir = v2 * torch.rsqrt(d2_sq)[..., None]

                                cos1 = (n_w * l1_dir).sum(dim=-1).clamp(min=0.10)
                                cos2 = (n_w * l2_dir).sum(dim=-1).clamp(min=0.10)
                                log_E_ratio = torch.log(cos2 / d2_sq) - torch.log(cos1 / d1_sq)
                                log_I_ratio = torch.log(I2[matte_ok] + 1e-4) - torch.log(I1[matte_ok] + 1e-4)
                                # Subtract median frame-pair exposure offset so auto-exposure drift cancels out!
                                exp_bias = torch.median((log_I_ratio - log_E_ratio).detach())
                                ps_res = F.smooth_l1_loss(log_E_ratio + exp_bias, log_I_ratio, beta=0.08)
                                nfps_loss = args_extra.nearfield_ps_weight * ps_res
                                loss += nfps_loss
                                extra_loss_val += float(nfps_loss.item())

        loss.backward()

        with torch.no_grad():
            ema_rgb = 0.4 * image_loss.item() + 0.6 * ema_rgb
            ema_single = (0.4 * normal_loss.item() if normal_loss is not None else 0.0) + 0.6 * ema_single
            ema_geo = (0.4 * geo_loss.item() if geo_loss is not None else 0.0) + 0.6 * ema_geo
            ema_pho = (0.4 * ncc_loss.item() if ncc_loss is not None else 0.0) + 0.6 * ema_pho
            ema_dep = 0.4 * depth_loss_mm + 0.6 * ema_dep
            ema_extra = 0.4 * extra_loss_val + 0.6 * ema_extra

            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "RGB": f"{ema_rgb:.4f}",
                    "Pho": f"{ema_pho:.4f}",
                    "D(mm)": f"{ema_dep:.2f}",
                    "Ext": f"{ema_extra:.4f}",
                    "Pts": len(gaussians.get_xyz),
                })
                progress_bar.update(10)

            if iteration % 100 == 0:
                log_f.write(
                    f"{iteration},{image_loss.item():.5f},"
                    f"{normal_loss.item() if normal_loss is not None else 0.0:.5f},"
                    f"{geo_loss.item() if geo_loss is not None else 0.0:.5f},"
                    f"{ncc_loss.item() if ncc_loss is not None else 0.0:.5f},"
                    f"{depth_loss_mm:.4f},{extra_loss_val:.5f},{len(gaussians.get_xyz)}\n"
                )
                log_f.flush()

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians ({len(gaussians.get_xyz)})")
                scene.save(iteration)

            if iteration < opt.densify_until_iter:
                mask_obs = (render_pkg["out_observe"] > 0) & visibility_filter
                gaussians.max_radii2D[mask_obs] = torch.max(gaussians.max_radii2D[mask_obs], radii[mask_obs])
                viewspace_point_tensor_abs = render_pkg["viewspace_points_abs"]
                gaussians.add_densification_stats(viewspace_point_tensor, viewspace_point_tensor_abs, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold,
                        opt.densify_abs_grad_threshold,
                        opt.opacity_cull_threshold,
                        scene.cameras_extent,
                        size_threshold,
                    )

            if opt.use_multi_view_trim and iteration % 1000 == 0 and iteration < opt.densify_until_iter:
                observe_cnt = torch.zeros_like(gaussians.get_opacity)
                for view in scene.getTrainCameras():
                    render_pkg_tmp = render(view, gaussians, pipe, bg, app_model=app_model, return_plane=False, return_depth_normal=False)
                    observe_cnt[render_pkg_tmp["out_observe"] > 0] += 1
                prune_mask = (observe_cnt < 2).squeeze()
                if prune_mask.sum() > 0:
                    print(f"\n[ITER {iteration}] Multi-view trim pruned {int(prune_mask.sum())} / {len(prune_mask)} unobserved Gaussians")
                    gaussians.prune_points(prune_mask)

            if iteration < opt.densify_until_iter:
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            if iteration < opt.iterations:
                gaussians.optimizer.step()
                app_model.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                app_model.optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save((gaussians.capture(), iteration), os.path.join(scene.model_path, f"chkpnt{iteration}.pth"))
                app_model.save_weights(scene.model_path, iteration)

    progress_bar.close()
    log_f.close()
    scene.save(opt.iterations)
    torch.save((gaussians.capture(), opt.iterations), os.path.join(scene.model_path, f"chkpnt{opt.iterations}.pth"))
    app_model.save_weights(scene.model_path, opt.iterations)
    torch.cuda.empty_cache()
    print(f"\n[Official-PGSR] Done! Final Gaussians: {len(gaussians.get_xyz)}")


def main():
    parser = ArgumentParser(description="Official PGSR Trainer + RGB-D-Free Refinement Extensions")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    parser.add_argument("--chassis_mask_path", type=str, default="")
    parser.add_argument("--depth_weight", type=float, default=0.0)
    parser.add_argument("--depth_from_iter", type=int, default=500)
    parser.add_argument("--depth_scale_scene_per_u16", type=float, default=0.001)
    parser.add_argument("--depth_deadzone_mm", type=float, default=0.0)
    parser.add_argument("--scene_scale", type=float, default=10.0)
    parser.add_argument("--spatial_lr_scale", type=float, default=1.5)
    parser.add_argument("--saving_iterations", nargs="+", type=int, default=[7000, 15000])
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[15000])

    # Three RGB-D-free refinement extensions
    parser.add_argument("--glare_mask_lncc", action="store_true", default=False, help="Idea 1: Glare-masked LNCC & specular L1 downweight")
    parser.add_argument("--mono_normal_dir", type=str, default="", help="Idea 2: Directory of monocular normal PNGs in PGSR cam space")
    parser.add_argument("--mono_normal_weight", type=float, default=0.0, help="Idea 2: Weight for monocular normal prior")
    parser.add_argument("--mono_normal_from_iter", type=int, default=3500)
    parser.add_argument("--mono_normal_mode", type=str, choices=["freq_split", "raw"], default="freq_split",
                        help="'raw': plain textbook 1-(n_render·n_mono) cosine loss; 'freq_split': high-pass normal + LiDAR low-pass stopgrad")
    parser.add_argument("--nearfield_ps_weight", type=float, default=0.0, help="Idea 3: Weight for Near-Field Co-Moving LED Photometric Stereo")

    args = parser.parse_args()
    dataset = lp.extract(args)
    opt = op.extract(args)
    pipe = pp.extract(args)

    dataset.multi_view_min_dis = 0.001 * args.scene_scale
    dataset.multi_view_max_dis = 1.5 * args.scene_scale

    safe_state(False)
    training(dataset, opt, pipe, args.saving_iterations, args.checkpoint_iterations, args)


if __name__ == "__main__":
    main()
