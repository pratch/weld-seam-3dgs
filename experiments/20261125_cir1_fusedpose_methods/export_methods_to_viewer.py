#!/usr/bin/env python3
"""
export_methods_to_viewer.py

Exports SunFaded, 2DGS-MCMC, and PGSR (trained on cir1 fused poses) into
experiments/20261125_cir1_fused_pose_3dgs/viewer_export/ (symlinked as visualizer/cir1):
  - sunfaded.splat   + renders_sunfaded/
  - 2dgs_mcmc.splat  + renders_2dgs_mcmc/
  - pgsr.splat       + renders_pgsr/
All .splat files are in metric FAST-LIO2 world coordinates (antimatter15 layout).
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
OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
DATA = HERE / "data/cir1_fused"

GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"
SUNFADED_DIR = str(ROOT / "experiments/20261123_masking_highlight_ablation")
sys.path.insert(0, SUNFADED_DIR)
sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
sys.path.insert(0, GSPLAT_ROOT)
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

from datasets.colmap import Parser  # noqa: E402
from gsplat.rendering import rasterization, rasterization_2dgs  # noqa: E402
from sunfaded_model import SunFadedShadingModule  # noqa: E402

SH_C0 = 0.28209479177387814


def rotmat2quat_wxyz(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def write_splat_file(mu, scales, q_wxyz, rgb, alpha, path: Path, max_splats: int = 0):
    # Sort by visual importance: area (product of 2 largest scales) * opacity
    s_sorted = np.sort(scales, axis=1)
    importance = s_sorted[:, 1] * s_sorted[:, 2] * alpha
    order = np.argsort(-importance)
    if max_splats > 0 and len(order) > max_splats:
        order = order[:max_splats]

    q_norm = q_wxyz / np.clip(np.linalg.norm(q_wxyz, axis=1, keepdims=True), 1e-8, None)
    out = np.zeros(len(order), dtype=[("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    out["pos"] = mu[order].astype(np.float32)
    out["scale"] = scales[order].astype(np.float32)
    out["rgba"] = np.clip(np.concatenate([rgb, alpha[:, None]], 1)[order] * 255.0, 0, 255).astype(np.uint8)
    out["rot"] = np.clip(q_norm[order] * 128.0 + 128.0, 0, 255).astype(np.uint8)
    out.tofile(path)
    print(f"Wrote {path.name}: {len(out)} splats ({path.stat().st_size / 1e6:.2f} MB)")


@torch.no_grad()
def export_sunfaded(scene_frames, K_metric, device):
    print("\n=== 1. Exporting SunFaded ===")
    p = Parser(data_dir=str(DATA), factor=1, normalize=True, test_every=16)
    ckpt = torch.load(HERE / "methods/sunfaded/results/ckpts/ckpt_14999_rank0.pt", map_location=device)
    s = ckpt["splats"]

    Tinv = np.linalg.inv(p.transform)
    sc = np.cbrt(np.linalg.det(Tinv[:3, :3]))
    Rn = Tinv[:3, :3] / sc
    mu = s["means"].cpu().numpy() @ Tinv[:3, :3].T + Tinv[:3, 3]
    scales = np.exp(s["scales"].cpu().numpy()) * sc
    q = s["quats"].cpu().numpy()
    q = quat_mul(rotmat2quat_wxyz(Rn)[None], q / np.linalg.norm(q, axis=1, keepdims=True))
    rgb = 0.5 + SH_C0 * s["sh0"].cpu().numpy()[:, 0]
    alpha = torch.sigmoid(s["opacities"]).cpu().numpy()
    write_splat_file(mu, scales, q, rgb, alpha, OUT / "sunfaded.splat")

    # Reconstruct SunFaded neural shading module (16x16 tiles)
    train_indices = [idx for idx in range(len(p.image_names)) if idx % 16 != 0]
    g_to_t = {g_idx: t for t, g_idx in enumerate(train_indices)}
    sf_mod = SunFadedShadingModule(
        num_frames=len(train_indices),
        embed_dim=16,
        tile_size=16,
        hidden_dim=64,
        standoff_ref=0.10,
    ).to(device)
    sf_mod.load_state_dict(ckpt["sunfaded_module"])
    sf_mod.eval()
    sf_weights = sf_mod.embeds.weight

    outdir = OUT / "renders_sunfaded"
    outdir.mkdir(parents=True, exist_ok=True)
    colors = torch.cat([s["sh0"], s["shN"]], 1)
    sh = int(np.sqrt(colors.shape[1]) - 1)
    idx_map = {n: i for i, n in enumerate(p.image_names)}
    for f in tqdm.tqdm(scene_frames, desc="renders_sunfaded"):
        i = idx_map[f["file_name"]]
        c2w = torch.from_numpy(p.camtoworlds[i]).float().to(device)[None]
        K = torch.from_numpy(p.Ks_dict[p.camera_ids[i]]).float().to(device)[None]
        r, _, _ = rasterization(
            s["means"], s["quats"], torch.exp(s["scales"]), torch.sigmoid(s["opacities"]),
            colors, torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh,
            render_mode="RGB+ED", near_plane=0.01, far_plane=10.0,
        )
        albedo = torch.clamp(r[..., :3], 0.0, 1.0)
        depth = r[..., 3:4]
        if i in g_to_t:
            t_idx = g_to_t[i]
            embed = sf_weights[t_idx:t_idx + 1]
        else:
            left_g = max(train_indices[0], i - 1 if (i - 1) % 16 != 0 else i - 2)
            right_g = min(train_indices[-1], i + 1 if (i + 1) % 16 != 0 else i + 2)
            t_l = g_to_t.get(left_g, 0)
            t_r = g_to_t.get(right_g, t_l)
            embed = 0.5 * (sf_weights[t_l:t_l + 1] + sf_weights[t_r:t_r + 1])
        shaded, _, _ = sf_mod(albedo=albedo, depth=depth, Ks=K, embed_ids=embed)
        img = (shaded[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        cv2.imwrite(str(outdir / f["render_name"]), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


@torch.no_grad()
def export_2dgs_mcmc(scene_frames, K_metric, device):
    print("\n=== 2. Exporting 2DGS-MCMC (300k) ===")
    s = torch.load(HERE / "methods/2dgs_mcmc/results/ckpts/chkpnt15000.pt", map_location=device)["splats"]

    mu = s["means"].cpu().numpy()
    scales = np.exp(s["scales"].cpu().numpy())
    # Flatten 3rd axis for 3D splat viewer (2DGS surfels are planar disks)
    scales_vis = scales.copy()
    scales_vis[:, 2] = np.minimum(scales_vis[:, 2], 1e-4)
    q = s["quats"].cpu().numpy()
    rgb = 0.5 + SH_C0 * s["sh0"].cpu().numpy()[:, 0]
    alpha = torch.sigmoid(s["opacities"]).cpu().numpy()
    write_splat_file(mu, scales_vis, q, rgb, alpha, OUT / "2dgs_mcmc.splat")

    outdir = OUT / "renders_2dgs_mcmc"
    outdir.mkdir(parents=True, exist_ok=True)
    colors = torch.cat([s["sh0"], s["shN"]], 1)
    sh = int(np.sqrt(colors.shape[1]) - 1)
    K = torch.from_numpy(K_metric).float().to(device)[None]
    means_t = s["means"]
    quats_t = s["quats"]
    scales_t = torch.exp(s["scales"])
    opac_t = torch.sigmoid(s["opacities"])

    for f in tqdm.tqdm(scene_frames, desc="renders_2dgs_mcmc"):
        c2w = torch.tensor(f["c2w"], dtype=torch.float32, device=device)[None]
        r, _, _, _, _, _, _ = rasterization_2dgs(
            means_t, quats_t, scales_t, opac_t, colors,
            torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh, near_plane=0.01, far_plane=10.0,
        )
        img = (r[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        cv2.imwrite(str(outdir / f["render_name"]), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


@torch.no_grad()
def export_2dgs_gsplat(scene_frames, K_metric, device, ckpt_rel: str = "methods/2dgs_gsplat/results_compact/ckpts/ckpt_29999.pt"):
    print(f"\n=== 2b. Exporting 2DGS (gsplat official) from {ckpt_rel} ===")
    p = Parser(data_dir=str(DATA), factor=1, normalize=True, test_every=16)
    s = torch.load(HERE / ckpt_rel, map_location=device)["splats"]

    Tinv = np.linalg.inv(p.transform)
    sc = float(np.cbrt(np.linalg.det(Tinv[:3, :3])))
    Rn = Tinv[:3, :3] / sc
    mu = s["means"].cpu().numpy() @ Tinv[:3, :3].T + Tinv[:3, 3]
    scales = np.exp(s["scales"].cpu().numpy()) * sc
    scales_vis = scales.copy()
    scales_vis[:, 2] = np.clip(scales_vis[:, 2], 1e-5, 5e-5)
    q = s["quats"].cpu().numpy()
    q = quat_mul(rotmat2quat_wxyz(Rn)[None], q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-8, None))
    rgb = 0.5 + SH_C0 * s["sh0"].cpu().numpy()[:, 0]
    alpha = torch.sigmoid(s["opacities"]).cpu().numpy()
    # Filter pruned/transparent splats and peripheral >15 mm border splats for clean WebGL 3D orbit
    keep = (alpha > 0.05) & (np.maximum(scales_vis[:, 0], scales_vis[:, 1]) <= 0.015)
    write_splat_file(mu[keep], scales_vis[keep], q[keep], rgb[keep], alpha[keep], OUT / "2dgs_gsplat.splat", max_splats=450000)

    outdir = OUT / "renders_2dgs_gsplat"
    outdir.mkdir(parents=True, exist_ok=True)
    colors = torch.cat([s["sh0"], s["shN"]], 1)
    sh = int(np.sqrt(colors.shape[1]) - 1)
    means_t = s["means"]
    quats_t = s["quats"]
    scales_t = torch.exp(s["scales"])
    opac_t = torch.sigmoid(s["opacities"])
    idx_map = {n: i for i, n in enumerate(p.image_names)}

    for f in tqdm.tqdm(scene_frames, desc="renders_2dgs_gsplat"):
        i = idx_map[f["file_name"]]
        c2w = torch.from_numpy(p.camtoworlds[i]).float().to(device)[None]
        K = torch.from_numpy(p.Ks_dict[p.camera_ids[i]]).float().to(device)[None]
        r, _, _, _, _, _, _ = rasterization_2dgs(
            means_t, quats_t, scales_t, opac_t, colors,
            torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh, near_plane=0.01, far_plane=10.0,
        )
        img = (r[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        cv2.imwrite(str(outdir / f["render_name"]), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


@torch.no_grad()
def export_pgsr(scene_frames, K_metric, device):
    print("\n=== 3. Exporting PGSR (unscaled ÷10 to metric) ===")
    ply = PlyData.read(str(HERE / "methods/pgsr/results/point_cloud/iteration_15000/point_cloud.ply"))["vertex"]
    PGSR_SCALE = 10.0

    mu = np.stack([ply["x"], ply["y"], ply["z"]], axis=-1).astype(np.float32) / PGSR_SCALE
    scales = np.exp(np.stack([ply["scale_0"], ply["scale_1"], ply["scale_2"]], axis=-1).astype(np.float32)) / PGSR_SCALE
    q = np.stack([ply["rot_0"], ply["rot_1"], ply["rot_2"], ply["rot_3"]], axis=-1).astype(np.float32)
    opac_raw = np.asarray(ply["opacity"], dtype=np.float32)
    alpha = 1.0 / (1.0 + np.exp(-opac_raw))
    sh0 = np.stack([ply["f_dc_0"], ply["f_dc_1"], ply["f_dc_2"]], axis=-1).astype(np.float32)
    rgb = 0.5 + SH_C0 * sh0

    # Export top 350k splats (~11.2 MB) for smooth WebGL rendering
    write_splat_file(mu, scales, q, rgb, alpha, OUT / "pgsr.splat", max_splats=350000)

    # Render all 1,016 frames in metric coordinates using full PGSR cloud (or top 1.5M if huge)
    # Using full 4.7M in gsplat on RTX 4090 fits easily in VRAM (~1.2 GB)
    rest_names = sorted([p.name for p in ply.properties if p.name.startswith("f_rest_")],
                        key=lambda x: int(x.split("_")[-1]))
    n_rest = len(rest_names) // 3
    sh_rest = np.zeros((len(mu), n_rest, 3), dtype=np.float32)
    for c in range(3):
        for j in range(n_rest):
            sh_rest[:, j, c] = ply[f"f_rest_{c * n_rest + j}"]
    colors_np = np.concatenate([sh0[:, None, :], sh_rest], axis=1)
    sh_deg = int(np.sqrt(colors_np.shape[1]) - 1)

    means_t = torch.from_numpy(mu).to(device)
    scales_t = torch.from_numpy(scales).to(device)
    quats_t = torch.from_numpy(q).to(device)
    opac_t = torch.from_numpy(alpha).to(device)
    colors_t = torch.from_numpy(colors_np).to(device)
    K = torch.from_numpy(K_metric).float().to(device)[None]

    outdir = OUT / "renders_pgsr"
    outdir.mkdir(parents=True, exist_ok=True)
    for f in tqdm.tqdm(scene_frames, desc="renders_pgsr"):
        c2w = torch.tensor(f["c2w"], dtype=torch.float32, device=device)[None]
        r, _, _ = rasterization(
            means_t, quats_t, scales_t, opac_t, colors_t,
            torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh_deg, near_plane=0.02, far_plane=10.0,
        )
        img = (r[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        cv2.imwrite(str(outdir / f["render_name"]), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=["sunfaded", "2dgs_mcmc", "2dgs_gsplat", "pgsr"],
                    default=["sunfaded", "2dgs_mcmc", "2dgs_gsplat", "pgsr"])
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

    if "sunfaded" in args.only:
        export_sunfaded(frames, K_metric, device)
    if "2dgs_mcmc" in args.only:
        export_2dgs_mcmc(frames, K_metric, device)
    if "2dgs_gsplat" in args.only:
        export_2dgs_gsplat(frames, K_metric, device, ckpt_rel=args.gsplat_2dgs_ckpt)
    if "pgsr" in args.only:
        export_pgsr(frames, K_metric, device)
    print("\nAll requested method splats and renders exported successfully!")


if __name__ == "__main__":
    main()
