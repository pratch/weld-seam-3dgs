#!/usr/bin/env python3
"""
render_darkgs.py

Renders and evaluates DarkGS model trained on cir1:
1. Reconstructed RGB (with learned moving torch shader)
2. Decoupled Intrinsic Surface Albedo (torch illumination removed)
3. Surface Normal Map
4. Inverted Depth
5. Computes PSNR, SSIM, and weld seam sharpness metrics
"""

import os
import sys
import math
import json
from pathlib import Path
from argparse import ArgumentParser

import torch
import torch.nn.functional as F
import torchvision
import numpy as np
import cv2
from tqdm import tqdm

ROOT = Path("/ist-nas/users/pratchp/projects/robotics")
sys.path.append(str(ROOT / "third_party" / "darkgs"))

from scene import Scene, GaussianModel
from scene.shading import ShadingModel
from scene.cameras import Camera
from gaussian_renderer import GaussianRasterizationSettings, GaussianRasterizer
from arguments import ModelParams, PipelineParams, OptimizationParams
from utils.image_utils import psnr
from utils.loss_utils import ssim


def render_darkgs_view(view: Camera, pc: GaussianModel, shader: ShadingModel, pipe: PipelineParams, bg_color: torch.Tensor):
    """Renders reconstructed image, diffuse albedo, and surface normal from viewpoint."""
    tanfovx = math.tan(view.FoVx * 0.5)
    tanfovy = math.tan(view.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(view.image_height),
        image_width=int(view.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=view.world_view_transform,
        projmatrix=view.full_proj_transform,
        sh_degree=0,
        campos=view.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=getattr(pipe, 'antialiasing', False)
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    screenspace_points = torch.zeros_like(means3D, dtype=means3D.dtype, requires_grad=False, device="cuda")
    opacity = pc.get_opacity
    scales = pc.get_scaling
    rotations = pc.get_rotation

    # 1. Reconstructed RGB with DarkGS Neural Torch Shader
    colors_shaded = shader(means3D, view, pc.get_albedo, pc.get_normal)
    raster_out_rgb = rasterizer(
        means3D=means3D,
        means2D=screenspace_points,
        shs=None,
        colors_precomp=colors_shaded,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None
    )
    rendered_rgb = torch.clamp(raster_out_rgb[0], 0.0, 1.0)
    invdepth = raster_out_rgb[2] if len(raster_out_rgb) > 2 else None

    # 2. Decoupled Intrinsic Surface Albedo (torchlight completely decoupled!)
    # DarkGS uses F.softplus(albedos) as intrinsic reflectance
    albedo_colors = F.softplus(pc.get_albedo)
    raster_out_albedo = rasterizer(
        means3D=means3D,
        means2D=screenspace_points,
        shs=None,
        colors_precomp=albedo_colors,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None
    )
    # Scale diffuse albedo to [0, 1] range (average reflectance scaling ~0.35)
    rendered_albedo = torch.clamp(raster_out_albedo[0] * 0.35, 0.0, 1.0)

    # 3. Surface Normal Map (normalized on unit sphere)
    unit_normals = F.normalize(pc.get_normal, dim=-1)
    normals_mapped = torch.clamp((unit_normals + 1.0) * 0.5, 0.0, 1.0)
    raster_out_normal = rasterizer(
        means3D=means3D,
        means2D=screenspace_points,
        shs=None,
        colors_precomp=normals_mapped,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None
    )
    rendered_normal = torch.clamp(raster_out_normal[0], 0.0, 1.0)

    return {
        "rgb": rendered_rgb,
        "albedo": rendered_albedo,
        "normal": rendered_normal,
        "invdepth": invdepth
    }


def compute_seam_sharpness(img_gray: np.ndarray, roi=(500, 780, 300, 600)):
    """Computes edge gradient magnitude across the weld seam ROI."""
    x1, x2, y1, y2 = roi
    sub = img_gray[y1:y2, x1:x2].astype(np.float32)
    grad_x = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3)
    laplacian = cv2.Laplacian(sub, cv2.CV_32F)
    return {
        "mean_grad_x": float(np.mean(np.abs(grad_x))),
        "laplacian_var": float(laplacian.var())
    }


def main():
    parser = ArgumentParser(description="Render DarkGS on cir1")
    model_params = ModelParams(parser, sentinel=False)
    pipe_params = PipelineParams(parser)
    parser.add_argument("--iteration", type=int, default=15000)
    parser.add_argument("--output_dir", type=str, default="")
    args = parser.parse_args()

    dataset = model_params.extract(args)
    pipe = pipe_params.extract(args)

    model_path = Path(dataset.model_path)
    iteration = args.iteration
    out_dir = Path(args.output_dir) if args.output_dir else model_path / f"eval_{iteration}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb_dir = out_dir / "renders_rgb"
    albedo_dir = out_dir / "renders_albedo"
    normal_dir = out_dir / "renders_normal"
    gt_dir = out_dir / "gt"

    for d in [rgb_dir, albedo_dir, normal_dir, gt_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"[DarkGS Render] Loading scene from {dataset.source_path}...")
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    print(f"[DarkGS Render] Loading shader checkpoint from {model_path}/shader{iteration}.pth...")
    shader = ShadingModel(light="1DMLP").to("cuda:0")
    shader_path = model_path / f"shader{iteration}.pth"
    if shader_path.exists():
        shader_dict = torch.load(str(shader_path))
        shader.load_state_dict(shader_dict['model_state_dict'])
        r_vec = shader_dict['so3'].squeeze().tolist()
        shader.light.set_r_vec(tuple(r_vec))
        print(f"[DarkGS Render] Shader loaded successfully (r_vec={r_vec})")
    else:
        print(f"[DarkGS Render] WARNING: Shader checkpoint not found at {shader_path}!")

    bg_color = [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # Load static chassis mask to evaluate masked metrics
    mask_path = ROOT / "experiments" / "20261124_cir1_sunfaded_3dgs" / "static_chassis_mask.png"
    chassis_mask_t = None
    if mask_path.exists():
        mask_np = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        chassis_mask_t = torch.from_numpy(mask_np > 127).to("cuda").unsqueeze(0)  # (1, H, W)
        print(f"[DarkGS Render] Loaded chassis mask ({chassis_mask_t.float().mean().item():.1%} valid)")

    views = scene.getTestCameras()
    if len(views) == 0:
        views = scene.getTrainCameras()
    print(f"[DarkGS Render] Rendering {len(views)} views...")

    psnrs = []
    ssims = []
    seam_grads_rgb = []
    seam_grads_albedo = []

    with torch.no_grad():
        for idx, view in enumerate(tqdm(views, desc="Rendering views")):
            res = render_darkgs_view(view, gaussians, shader, pipe, background)
            rgb = res["rgb"]
            albedo = res["albedo"]
            normal = res["normal"]
            gt = view.original_image[0:3, :, :].cuda()

            # Save PNGs
            frame_name = f"{view.image_name}.png"
            torchvision.utils.save_image(rgb, str(rgb_dir / frame_name))
            torchvision.utils.save_image(albedo, str(albedo_dir / frame_name))
            torchvision.utils.save_image(normal, str(normal_dir / frame_name))
            torchvision.utils.save_image(gt, str(gt_dir / frame_name))

            # Metric evaluation (masked if available)
            if chassis_mask_t is not None:
                mask_3c = chassis_mask_t.expand_as(gt)
                valid_rgb = rgb[mask_3c]
                valid_gt = gt[mask_3c]
                mse = F.mse_loss(valid_rgb, valid_gt).item()
                cur_psnr = -10.0 * math.log10(max(mse, 1e-10))
                cur_ssim = ssim(rgb.unsqueeze(0), gt.unsqueeze(0)).item()
            else:
                cur_psnr = psnr(rgb, gt).item()
                cur_ssim = ssim(rgb.unsqueeze(0), gt.unsqueeze(0)).item()

            psnrs.append(cur_psnr)
            ssims.append(cur_ssim)

            # Seam sharpness evaluation
            rgb_np = (rgb.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            albedo_np = (albedo.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            gray_rgb = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
            gray_albedo = cv2.cvtColor(albedo_np, cv2.COLOR_RGB2GRAY)

            seam_grads_rgb.append(compute_seam_sharpness(gray_rgb))
            seam_grads_albedo.append(compute_seam_sharpness(gray_albedo))

    mean_psnr = float(np.mean(psnrs))
    mean_ssim = float(np.mean(ssims))
    mean_grad_rgb = float(np.mean([x["mean_grad_x"] for x in seam_grads_rgb]))
    mean_lap_rgb = float(np.mean([x["laplacian_var"] for x in seam_grads_rgb]))
    mean_grad_alb = float(np.mean([x["mean_grad_x"] for x in seam_grads_albedo]))
    mean_lap_alb = float(np.mean([x["laplacian_var"] for x in seam_grads_albedo]))

    metrics = {
        "psnr": mean_psnr,
        "ssim": mean_ssim,
        "seam_rgb_grad_x": mean_grad_rgb,
        "seam_rgb_laplacian_var": mean_lap_rgb,
        "seam_albedo_grad_x": mean_grad_alb,
        "seam_albedo_laplacian_var": mean_lap_alb,
        "num_views": len(views),
        "iteration": iteration
    }

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 50)
    print(f"DarkGS Evaluation Summary (Iter {iteration}):")
    print(f"  PSNR:                  {mean_psnr:.2f} dB")
    print(f"  SSIM:                  {mean_ssim:.4f}")
    print(f"  Seam RGB Grad X:       {mean_grad_rgb:.2f}")
    print(f"  Seam RGB Laplacian:    {mean_lap_rgb:.2f}")
    print(f"  Seam Albedo Grad X:    {mean_grad_alb:.2f}")
    print(f"  Seam Albedo Laplacian: {mean_lap_alb:.2f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
