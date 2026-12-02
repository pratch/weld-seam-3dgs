#!/usr/bin/env python3
"""
export_depths_to_viewer.py

Exports colorized metric depth maps (Turbo colormap, fixed 55–95 mm range) for
all 1,016 frames of cir1_fused into experiments/20261125_cir1_fused_pose_3dgs/viewer_export/
(symlinked as visualizer/cir1):
  - gt_depth/         (D405 undistorted GT depth * depth_scale)
  - depth_fused/      (3DGS fused poses, expected depth)
  - depth_2dgs_mcmc/  (2DGS-MCMC 300k, expected depth)
  - depth_pgsr/       (PGSR unscaled ÷10, expected depth)
  - depth_sunfaded/   (SunFaded, expected depth)
  - depth_orig/       (3DGS original poses, expected depth)
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import tqdm
from plyfile import PlyData

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF3DGS = ROOT / "experiments/20261125_cir1_fused_pose_3dgs"
OUT = REF3DGS / "viewer_export"
DATA = HERE / "data/cir1_fused"

GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"
sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
sys.path.insert(0, GSPLAT_ROOT)
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

from datasets.colmap import Parser  # noqa: E402
from gsplat.rendering import rasterization, rasterization_2dgs  # noqa: E402

D_MIN_MM = 55.0
D_MAX_MM = 95.0
INVALID_BGR = np.array([24, 16, 12], dtype=np.uint8)


def colorize_depth_mm(d_mm: np.ndarray) -> np.ndarray:
    valid = np.isfinite(d_mm) & (d_mm > 5.0)
    norm = np.clip((np.nan_to_num(d_mm, nan=0.0) - D_MIN_MM) / (D_MAX_MM - D_MIN_MM), 0.0, 1.0)
    bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    bgr[~valid] = INVALID_BGR
    return bgr


def export_gt_depth(frames):
    print("\n=== 1. Exporting GT D405 Depth ===")
    scale_mm = 1e-4 * float((HERE / "depth_scale.txt").read_text()) * 1000.0
    outdir = OUT / "gt_depth"
    outdir.mkdir(parents=True, exist_ok=True)
    dep_dir = DATA / "depth"
    for f in tqdm.tqdm(frames, desc="gt_depth"):
        raw = cv2.imread(str(dep_dir / f["file_name"]), cv2.IMREAD_UNCHANGED)
        d_mm = raw.astype(np.float32) * scale_mm
        cv2.imwrite(str(outdir / f["render_name"]), colorize_depth_mm(d_mm), [cv2.IMWRITE_JPEG_QUALITY, 90])


@torch.no_grad()
def export_gsplat_depth(name: str, data_dir: Path, ckpt_path: Path, out_name: str, frames, device: str):
    print(f"\n=== Exporting {name} Depth -> {out_name} ===")
    p = Parser(data_dir=str(data_dir), factor=1, normalize=True, test_every=16)
    metric_mm = float(np.cbrt(np.linalg.det(np.linalg.inv(p.transform)[:3, :3]))) * 1000.0
    s = torch.load(ckpt_path, map_location=device)["splats"]
    colors = torch.cat([s["sh0"], s["shN"]], 1) if "shN" in s else s["sh0"]
    sh = int(np.sqrt(colors.shape[1]) - 1)
    means, quats, scales, opac = s["means"], s["quats"], torch.exp(s["scales"]), torch.sigmoid(s["opacities"])

    outdir = OUT / out_name
    outdir.mkdir(parents=True, exist_ok=True)
    idx_map = {n: i for i, n in enumerate(p.image_names)}
    for f in tqdm.tqdm(frames, desc=out_name):
        i = idx_map[f["file_name"]]
        c2w = torch.from_numpy(p.camtoworlds[i]).float().to(device)[None]
        K = torch.from_numpy(p.Ks_dict[p.camera_ids[i]]).float().to(device)[None]
        r, _, _ = rasterization(
            means, quats, scales, opac, colors,
            torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh,
            render_mode="ED", near_plane=0.01, far_plane=10.0,
        )
        d_mm = r[0, ..., 0].cpu().numpy() * metric_mm
        cv2.imwrite(str(outdir / f["render_name"]), colorize_depth_mm(d_mm), [cv2.IMWRITE_JPEG_QUALITY, 90])


@torch.no_grad()
def export_2dgs_depth(frames, K_metric, device: str):
    print("\n=== Exporting 2DGS-MCMC Median Depth -> depth_2dgs_mcmc_median ===")
    s = torch.load(HERE / "methods/2dgs_mcmc/results/ckpts/chkpnt15000.pt", map_location=device)["splats"]
    colors = torch.cat([s["sh0"], s["shN"]], 1)
    sh = int(np.sqrt(colors.shape[1]) - 1)
    means, quats, scales, opac = s["means"], s["quats"], torch.exp(s["scales"]), torch.sigmoid(s["opacities"])
    K = torch.from_numpy(K_metric).float().to(device)[None]

    outdir = OUT / "depth_2dgs_mcmc_median"
    outdir.mkdir(parents=True, exist_ok=True)
    for f in tqdm.tqdm(frames, desc="depth_2dgs_mcmc_median"):
        c2w = torch.tensor(f["c2w"], dtype=torch.float32, device=device)[None]
        res = rasterization_2dgs(
            means, quats, scales, opac, colors,
            torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh,
            render_mode="RGB+ED", near_plane=0.01, far_plane=10.0,
        )
        # res[5] is render_median: (1, H, W, 1) median ray-surfel intersection depth (meters)
        render_median = res[5]
        d_mm = render_median[0, ..., 0].cpu().numpy() * 1000.0
        cv2.imwrite(str(outdir / f["render_name"]), colorize_depth_mm(d_mm), [cv2.IMWRITE_JPEG_QUALITY, 90])


@torch.no_grad()
def export_2dgs_gsplat_depth(frames, device: str, ckpt_rel: str = "methods/2dgs_gsplat/results/ckpts/ckpt_29999.pt"):
    print(f"\n=== Exporting 2DGS (gsplat official) Mean + Median Depth from {ckpt_rel} ===")
    p = Parser(data_dir=str(DATA), factor=1, normalize=True, test_every=16)
    metric_mm = float(np.cbrt(np.linalg.det(np.linalg.inv(p.transform)[:3, :3]))) * 1000.0
    s = torch.load(HERE / ckpt_rel, map_location=device)["splats"]
    colors = torch.cat([s["sh0"], s["shN"]], 1)
    sh = int(np.sqrt(colors.shape[1]) - 1)
    means, quats, scales, opac = s["means"], s["quats"], torch.exp(s["scales"]), torch.sigmoid(s["opacities"])
    idx_map = {n: i for i, n in enumerate(p.image_names)}

    out_mean = OUT / "depth_2dgs_gsplat"
    out_med = OUT / "depth_2dgs_gsplat_median"
    out_mean.mkdir(parents=True, exist_ok=True)
    out_med.mkdir(parents=True, exist_ok=True)

    for f in tqdm.tqdm(frames, desc="depth_2dgs_gsplat"):
        i = idx_map[f["file_name"]]
        c2w = torch.from_numpy(p.camtoworlds[i]).float().to(device)[None]
        K = torch.from_numpy(p.Ks_dict[p.camera_ids[i]]).float().to(device)[None]
        res = rasterization_2dgs(
            means, quats, scales, opac, colors,
            torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh,
            render_mode="RGB+ED", near_plane=0.01, far_plane=10.0,
        )
        d_mean_mm = res[0][0, ..., 3].cpu().numpy() * metric_mm
        d_med_mm = res[5][0, ..., 0].cpu().numpy() * metric_mm
        cv2.imwrite(str(out_mean / f["render_name"]), colorize_depth_mm(d_mean_mm), [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(out_med / f["render_name"]), colorize_depth_mm(d_med_mm), [cv2.IMWRITE_JPEG_QUALITY, 90])


@torch.no_grad()
def export_pgsr_depth(frames, K_metric, device: str):
    print("\n=== Exporting PGSR Depth -> depth_pgsr ===")
    ply = PlyData.read(str(HERE / "methods/pgsr/results/point_cloud/iteration_15000/point_cloud.ply"))["vertex"]
    PGSR_SCALE = 10.0
    mu = np.stack([ply["x"], ply["y"], ply["z"]], axis=-1).astype(np.float32) / PGSR_SCALE
    scales = np.exp(np.stack([ply["scale_0"], ply["scale_1"], ply["scale_2"]], axis=-1).astype(np.float32)) / PGSR_SCALE
    q = np.stack([ply["rot_0"], ply["rot_1"], ply["rot_2"], ply["rot_3"]], axis=-1).astype(np.float32)
    alpha = (1.0 / (1.0 + np.exp(-np.asarray(ply["opacity"], dtype=np.float32)))).astype(np.float32)
    sh0 = np.stack([ply["f_dc_0"], ply["f_dc_1"], ply["f_dc_2"]], axis=-1).astype(np.float32)[:, None, :]

    means_t = torch.from_numpy(mu).to(device)
    scales_t = torch.from_numpy(scales).to(device)
    quats_t = torch.from_numpy(q).to(device)
    opac_t = torch.from_numpy(alpha).to(device)
    colors_t = torch.from_numpy(sh0).to(device)
    K = torch.from_numpy(K_metric).float().to(device)[None]

    outdir = OUT / "depth_pgsr"
    outdir.mkdir(parents=True, exist_ok=True)
    for f in tqdm.tqdm(frames, desc="depth_pgsr"):
        c2w = torch.tensor(f["c2w"], dtype=torch.float32, device=device)[None]
        r, _, _ = rasterization(
            means_t, quats_t, scales_t, opac_t, colors_t,
            torch.linalg.inv(c2w), K, 640, 480, sh_degree=0,
            render_mode="ED", near_plane=0.02, far_plane=10.0,
        )
        d_mm = r[0, ..., 0].cpu().numpy() * 1000.0
        cv2.imwrite(str(outdir / f["render_name"]), colorize_depth_mm(d_mm), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+",
                    choices=["gt", "fused", "2dgs_mcmc", "2dgs_gsplat", "pgsr", "sunfaded", "orig"],
                    default=["gt", "fused", "2dgs_mcmc", "2dgs_gsplat", "pgsr", "sunfaded", "orig"])
    ap.add_argument("--gsplat-2dgs-ckpt", default="methods/2dgs_gsplat/results/ckpts/ckpt_29999.pt")
    args = ap.parse_args()

    device = "cuda:0"
    scene = json.loads((OUT / "scene_data.json").read_text())
    intr = scene["intrinsics"]
    K_metric = np.array([[intr["fx"], 0.0, intr["cx"]],
                         [0.0, intr["fy"], intr["cy"]],
                         [0.0, 0.0, 1.0]], dtype=np.float32)
    frames = scene["frames"]
    print(f"Loaded {len(frames)} frames from {OUT / 'scene_data.json'}")

    if "gt" in args.only:
        export_gt_depth(frames)
    if "fused" in args.only:
        export_gsplat_depth(
            "3DGS (fused)",
            REF3DGS / "data/D2_fused_und_robotmask",
            REF3DGS / "results/D2_fused_und_robotmask/ckpts/ckpt_14999_rank0.pt",
            "depth_fused", frames, device,
        )
    if "2dgs_mcmc" in args.only:
        export_2dgs_depth(frames, K_metric, device)
    if "2dgs_gsplat" in args.only:
        export_2dgs_gsplat_depth(frames, device, ckpt_rel=args.gsplat_2dgs_ckpt)
    if "pgsr" in args.only:
        export_pgsr_depth(frames, K_metric, device)
    if "sunfaded" in args.only:
        export_gsplat_depth(
            "SunFaded",
            DATA,
            HERE / "methods/sunfaded/results/ckpts/ckpt_14999_rank0.pt",
            "depth_sunfaded", frames, device,
        )
    if "orig" in args.only:
        export_gsplat_depth(
            "3DGS (orig)",
            REF3DGS / "data/A_orig",
            REF3DGS / "results/A_orig/ckpts/ckpt_14999_rank0.pt",
            "depth_orig", frames, device,
        )
    print("\nAll depth maps exported successfully!")


if __name__ == "__main__":
    main()
