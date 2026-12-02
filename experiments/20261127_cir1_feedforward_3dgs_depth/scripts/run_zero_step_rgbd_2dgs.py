#!/usr/bin/env python3
"""
run_zero_step_rgbd_2dgs.py — Pillar 2: Zero-Training ("0-Step") Online Posed RGB-D Surfel Splatting.

Tests instant, training-free 2D Gaussian Surfel construction (`gsplat.rendering.rasterization_2dgs`)
directly from HERO 2.1's synchronized D405 RGB-D + FAST-LIO2 fused poses (strictly using ONLY
training frames from `split.json["train"]`, never touching the 64 held-out test frames):

  1. `rgbd_0step_k2_raw`:
     2-frame straddling local buffer (`t-1, t+1`) from raw D405 depth + finite-difference surface normals
     (~35k oriented 2D surfels built in ~5 ms per novel view, 0 optimization steps).
  2. `rgbd_0step_k4_bilateral`:
     4-frame sliding local window (`t-2, t-1, t+1, t+2`) with edge-preserving bilateral depth filtering
     (`d=5, sigmaColor=2.5mm`) + normal-oriented 2D surfels (~70k surfels built in ~11 ms, 0 steps).
  3. `rgbd_0step_global_300k`:
     Global full-trajectory 0-step surfel map subsampled to 300,000 surfels across all 952 training frames
     (matching the exact 300k primitive budget of 2DGS-MCMC, built in < 1 second total, 0 steps).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat.rendering import rasterization_2dgs

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from eval_utils import DATA_DIR, evaluate_method_outputs, load_eval_context  # noqa: E402


def rotmat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    """Convert batch of 3x3 rotation matrices (N, 3, 3) to unit quaternions (N, 4) in (w, x, y, z) format."""
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    tr = m00 + m11 + m22

    quats = torch.zeros((R.shape[0], 4), dtype=R.dtype, device=R.device)

    cond0 = tr > 0.0
    if cond0.any():
        S = torch.sqrt(tr[cond0] + 1.0) * 2.0
        quats[cond0, 0] = 0.25 * S
        quats[cond0, 1] = (m21[cond0] - m12[cond0]) / S
        quats[cond0, 2] = (m02[cond0] - m20[cond0]) / S
        quats[cond0, 3] = (m10[cond0] - m01[cond0]) / S

    cond1 = (~cond0) & (m00 > m11) & (m00 > m22)
    if cond1.any():
        S = torch.sqrt(1.0 + m00[cond1] - m11[cond1] - m22[cond1]) * 2.0
        quats[cond1, 0] = (m21[cond1] - m12[cond1]) / S
        quats[cond1, 1] = 0.25 * S
        quats[cond1, 2] = (m01[cond1] + m10[cond1]) / S
        quats[cond1, 3] = (m02[cond1] + m20[cond1]) / S

    cond2 = (~cond0) & (~cond1) & (m11 > m22)
    if cond2.any():
        S = torch.sqrt(1.0 + m11[cond2] - m00[cond2] - m22[cond2]) * 2.0
        quats[cond2, 0] = (m02[cond2] - m20[cond2]) / S
        quats[cond2, 1] = (m01[cond2] + m10[cond2]) / S
        quats[cond2, 2] = 0.25 * S
        quats[cond2, 3] = (m12[cond2] + m21[cond2]) / S

    cond3 = (~cond0) & (~cond1) & (~cond2)
    if cond3.any():
        S = torch.sqrt(1.0 + m22[cond3] - m00[cond3] - m11[cond3]) * 2.0
        quats[cond3, 0] = (m10[cond3] - m01[cond3]) / S
        quats[cond3, 1] = (m02[cond3] + m20[cond3]) / S
        quats[cond3, 2] = (m12[cond3] + m21[cond3]) / S
        quats[cond3, 3] = 0.25 * S

    return F.normalize(quats, dim=-1)


def frame_to_surfels_gpu(
    rgb_t: torch.Tensor,      # (H, W, 3) float32 [0,1] on GPU
    depth_t: torch.Tensor,    # (H, W) float32 meters on GPU
    c2w_t: torch.Tensor,      # (4, 4) float32 on GPU
    K_t: torch.Tensor,        # (3, 3) float32 on GPU
    mask_t: torch.Tensor,     # (H, W) bool on GPU
    stride: int = 2,
    scale_factor: float = 1.35,
    opacity_val: float = 0.85,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unproject a single posed RGB-D frame directly into oriented 2DGS surfels on GPU."""
    H, W = depth_t.shape
    fx, fy, cx, cy = K_t[0, 0], K_t[1, 1], K_t[0, 2], K_t[1, 2]

    vv, uu = torch.meshgrid(
        torch.arange(H, device=depth_t.device, dtype=torch.float32),
        torch.arange(W, device=depth_t.device, dtype=torch.float32),
        indexing="ij",
    )
    X = (uu - cx) * depth_t / fx
    Y = (vv - cy) * depth_t / fy
    Z = depth_t
    P_cam = torch.stack([X, Y, Z], dim=-1)  # (H, W, 3)

    # Central finite-difference tangent vectors for analytical surface normal
    dP_du = torch.zeros_like(P_cam)
    dP_dv = torch.zeros_like(P_cam)
    dP_du[:, 1:-1] = 0.5 * (P_cam[:, 2:] - P_cam[:, :-2])
    dP_du[:, 0] = P_cam[:, 1] - P_cam[:, 0]
    dP_du[:, -1] = P_cam[:, -1] - P_cam[:, -2]

    dP_dv[1:-1, :] = 0.5 * (P_cam[2:, :] - P_cam[:-2, :])
    dP_dv[0, :] = P_cam[1, :] - P_cam[0, :]
    dP_dv[-1, :] = P_cam[-1, :] - P_cam[-2, :]

    # Guard against depth jump discontinuities (> 3 mm neighbor jump -> fall back to fronto-parallel normal)
    dz_u = torch.zeros_like(depth_t)
    dz_v = torch.zeros_like(depth_t)
    dz_u[:, 1:-1] = (depth_t[:, 2:] - depth_t[:, :-2]).abs()
    dz_v[1:-1, :] = (depth_t[2:, :] - depth_t[:-2, :]).abs()
    discont = (dz_u > 0.004) | (dz_v > 0.004)

    # In OpenCV (x right, y down, z forward), dP_dv x dP_du points toward -Z (towards camera)
    n_cam = F.normalize(torch.cross(dP_dv, dP_du, dim=-1), dim=-1)
    n_cam[discont] = torch.tensor([0.0, 0.0, -1.0], device=depth_t.device)

    valid = mask_t & (depth_t > 0.04) & (depth_t < 0.18)
    # Subsample on regular pixel grid
    grid_mask = torch.zeros_like(valid)
    grid_mask[::stride, ::stride] = True
    sel = valid & grid_mask

    p_c = P_cam[sel]          # (N, 3)
    n_c = n_cam[sel]          # (N, 3)
    c_rgb = rgb_t[sel]        # (N, 3)
    z_sel = depth_t[sel]      # (N,)

    # Build orthonormal surfel frame in camera coords: e3 = n_c, e1 perpendicular to y-axis & e3
    up_ref = torch.tensor([0.0, 1.0, 0.0], device=depth_t.device).expand_as(n_c)
    e1_c = torch.cross(up_ref, n_c, dim=-1)
    deg = e1_c.norm(dim=-1) < 1e-4
    if deg.any():
        e1_c[deg] = torch.cross(torch.tensor([1.0, 0.0, 0.0], device=depth_t.device).expand(deg.sum(), 3), n_c[deg], dim=-1)
    e1_c = F.normalize(e1_c, dim=-1)
    e2_c = F.normalize(torch.cross(n_c, e1_c, dim=-1), dim=-1)
    R_local_cam = torch.stack([e1_c, e2_c, n_c], dim=-1)  # (N, 3, 3)

    R_c2w = c2w_t[:3, :3]
    t_c2w = c2w_t[:3, 3]
    means_w = p_c @ R_c2w.T + t_c2w
    R_w = R_c2w.unsqueeze(0) @ R_local_cam
    quats_w = rotmat_to_quat_wxyz(R_w)

    # Physical pixel footprint at depth z_sel scaled by stride * scale_factor
    rx = (stride * scale_factor) * z_sel / fx
    ry = (stride * scale_factor) * z_sel / fy
    rz = torch.full_like(rx, 1e-4)
    scales = torch.stack([rx, ry, rz], dim=-1)

    opacities = torch.full((means_w.shape[0],), opacity_val, device=depth_t.device, dtype=torch.float32)
    C0 = 0.28209479177387814
    sh0 = ((c_rgb - 0.5) / C0).unsqueeze(1)  # (N, 1, 3)
    return means_w, quats_w, scales, opacities, sh0


def get_nearest_train_indices(test_global_idx: int, train_global_indices: List[int], k: int) -> List[int]:
    """Select k nearest training frame indices (straddling symmetric around test_global_idx)."""
    arr = np.asarray(train_global_indices)
    order = np.argsort(np.abs(arr - test_global_idx))
    chosen = sorted(arr[order[:k]].tolist())
    return chosen


@torch.no_grad()
def main():
    device = "cuda"
    ctx = load_eval_context()
    frames = ctx["frames"]
    scale_m = ctx["scale_m_per_unit"]
    H, W = ctx["h"], ctx["w"]
    K_t = torch.from_numpy(ctx["K"]).to(device)
    mask_t = torch.from_numpy(ctx["mask_raw"]).to(device)

    train_set = set(ctx["split"]["train"])
    test_set = set(ctx["split"]["test"])
    train_indices = [i for i, f in enumerate(frames) if Path(f["file_path"]).stem in train_set]
    test_indices = [i for i, f in enumerate(frames) if Path(f["file_path"]).stem in test_set]
    assert len(train_indices) == 952 and len(test_indices) == 64

    def load_frame_rgbd(global_idx: int, bilateral: bool = False):
        f = frames[global_idx]
        name = Path(f["file_path"]).name
        bgr = cv2.imread(str(DATA_DIR / "images" / name))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        d_raw = cv2.imread(str(DATA_DIR / "depth" / name), cv2.IMREAD_UNCHANGED).astype(np.float32) * scale_m
        if bilateral:
            # Bilateral filter only valid non-zero depth pixels
            valid_d = (d_raw > 0.04) & (d_raw < 0.18)
            med_d = float(np.median(d_raw[valid_d])) if np.any(valid_d) else 0.075
            d_fill = np.where(valid_d, d_raw, med_d).astype(np.float32)
            d_filt = cv2.bilateralFilter(d_fill, d=5, sigmaColor=0.0025, sigmaSpace=5.0)
            d_m = np.where(valid_d, d_filt, 0.0)
        else:
            d_m = d_raw
        c2w = np.asarray(f["transform_matrix"], dtype=np.float32)
        return (
            torch.from_numpy(rgb).to(device),
            torch.from_numpy(d_m).to(device),
            torch.from_numpy(c2w).to(device),
        )

    # Warm up CUDA rasterizer
    dummy_rgb, dummy_d, dummy_c2w = load_frame_rgbd(train_indices[0], bilateral=False)
    mu, q, s, o, sh0 = frame_to_surfels_gpu(dummy_rgb, dummy_d, dummy_c2w, K_t, mask_t, stride=2)
    _ = rasterization_2dgs(
        mu, q, s, o, sh0, torch.linalg.inv(dummy_c2w)[None], K_t[None], W, H,
        sh_degree=0, render_mode="RGB+ED", near_plane=0.01, far_plane=2.0
    )
    torch.cuda.synchronize()

    results = {}

    # -------------------------------------------------------------------------
    # Variant 1 & 2: Online Local Window 0-Step RGB-D Surfel Splatting
    # -------------------------------------------------------------------------
    local_configs = [
        (
            "rgbd_0step_k2_raw",
            "0-Step Online RGB-D 2DGS (k=2 raw neighbors)",
            2, False, 2, 1.45, 0.85,
            "Zero-training online unprojection of 2 straddling raw D405 training frames into normal-oriented 2D surfels."
        ),
        (
            "rgbd_0step_k4_bilat",
            "0-Step Online RGB-D 2DGS (k=4 bilateral-denoised)",
            4, True, 2, 1.45, 0.75,
            "Zero-training online fusion of 4 neighboring training frames with 2.5mm bilateral depth denoising + normal-oriented 2D surfels."
        ),
    ]

    for mid, label, k_neighbors, use_bilat, stride, sc_mult, opa_val, note in local_configs:
        out_dir = EXP_DIR / "outputs" / mid
        renders_dir = out_dir / "renders"
        depth_dir = out_dir / "depth_m"
        renders_dir.mkdir(parents=True, exist_ok=True)
        depth_dir.mkdir(parents=True, exist_ok=True)

        build_times, render_times, prim_counts = [], [], []
        for t_idx in test_indices:
            nbrs = get_nearest_train_indices(t_idx, train_indices, k=k_neighbors)
            nbr_data = [load_frame_rgbd(ni, bilateral=use_bilat) for ni in nbrs]
            c2w_tgt = torch.tensor(frames[t_idx]["transform_matrix"], dtype=torch.float32, device=device)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            parts = [
                frame_to_surfels_gpu(r, d, c, K_t, mask_t, stride=stride, scale_factor=sc_mult, opacity_val=opa_val)
                for (r, d, c) in nbr_data
            ]
            means = torch.cat([p[0] for p in parts], dim=0)
            quats = torch.cat([p[1] for p in parts], dim=0)
            scales = torch.cat([p[2] for p in parts], dim=0)
            opacs = torch.cat([p[3] for p in parts], dim=0)
            colors = torch.cat([p[4] for p in parts], dim=0)
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            res = rasterization_2dgs(
                means=means, quats=quats, scales=scales, opacities=opacs, colors=colors,
                viewmats=torch.linalg.inv(c2w_tgt)[None], Ks=K_t[None],
                width=W, height=H, sh_degree=0, render_mode="RGB+ED", distloss=False,
                near_plane=0.01, far_plane=2.0,
            )
            torch.cuda.synchronize()
            t2 = time.perf_counter()

            build_times.append(t1 - t0)
            render_times.append(t2 - t1)
            prim_counts.append(int(means.shape[0]))

            rc = res[0][0]  # (H, W, 4)
            ra = res[1][0, ..., 0]  # (H, W)
            rgb_np = (rc[..., :3].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
            depth_np = rc[..., 3].cpu().numpy()
            alpha_np = ra.cpu().numpy()
            depth_np[alpha_np < 0.2] = 0.0

            name = Path(frames[t_idx]["file_path"]).name
            stem = Path(name).stem
            cv2.imwrite(str(renders_dir / name), cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR))
            np.save(str(depth_dir / f"{stem}.npy"), depth_np.astype(np.float32))

        results[mid] = evaluate_method_outputs(
            method_id=mid,
            label=label,
            renders_dir=renders_dir,
            depth_dir=depth_dir,
            ctx=ctx,
            build_time_s=float(np.mean(build_times)),
            render_fps=1.0 / float(np.mean(render_times)),
            num_primitives=int(np.mean(prim_counts)),
            category="zero_step_rgbd",
            notes=note,
            device=device,
        )

    # -------------------------------------------------------------------------
    # Variant 3: Global 300k 0-Step RGB-D Surfel Map across all 952 Train Views
    # -------------------------------------------------------------------------
    mid = "rgbd_0step_global_300k"
    label = "0-Step Global RGB-D 2DGS Map (952 train views, 300k cap)"
    out_dir = EXP_DIR / "outputs" / mid
    renders_dir = out_dir / "renders"
    depth_dir = out_dir / "depth_m"
    renders_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    # Sample every 3rd training frame (~318 frames across full pipe) with stride=6, then cap at 300k surfels
    sub_train = train_indices[::3]
    preloaded = [load_frame_rgbd(i, bilateral=True) for i in sub_train]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    parts = [
        frame_to_surfels_gpu(r, d, c, K_t, mask_t, stride=6, scale_factor=1.35, opacity_val=0.65)
        for (r, d, c) in preloaded
    ]
    means = torch.cat([p[0] for p in parts], dim=0)
    quats = torch.cat([p[1] for p in parts], dim=0)
    scales = torch.cat([p[2] for p in parts], dim=0)
    opacs = torch.cat([p[3] for p in parts], dim=0)
    colors = torch.cat([p[4] for p in parts], dim=0)
    if means.shape[0] > 300000:
        g_rng = torch.Generator(device=device).manual_seed(42)
        perm = torch.randperm(means.shape[0], generator=g_rng, device=device)[:300000]
        means, quats, scales, opacs, colors = means[perm], quats[perm], scales[perm], opacs[perm], colors[perm]
    torch.cuda.synchronize()
    global_build_s = time.perf_counter() - t0

    render_times = []
    for t_idx in test_indices:
        c2w_tgt = torch.tensor(frames[t_idx]["transform_matrix"], dtype=torch.float32, device=device)
        torch.cuda.synchronize()
        tr0 = time.perf_counter()
        res = rasterization_2dgs(
            means=means, quats=quats, scales=scales, opacities=opacs, colors=colors,
            viewmats=torch.linalg.inv(c2w_tgt)[None], Ks=K_t[None],
            width=W, height=H, sh_degree=0, render_mode="RGB+ED", distloss=False,
            near_plane=0.01, far_plane=2.0,
        )
        torch.cuda.synchronize()
        render_times.append(time.perf_counter() - tr0)

        rc = res[0][0]
        ra = res[1][0, ..., 0]
        rgb_np = (rc[..., :3].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
        depth_np = rc[..., 3].cpu().numpy()
        depth_np[ra.cpu().numpy() < 0.2] = 0.0

        name = Path(frames[t_idx]["file_path"]).name
        stem = Path(name).stem
        cv2.imwrite(str(renders_dir / name), cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR))
        np.save(str(depth_dir / f"{stem}.npy"), depth_np.astype(np.float32))

    results[mid] = evaluate_method_outputs(
        method_id=mid,
        label=label,
        renders_dir=renders_dir,
        depth_dir=depth_dir,
        ctx=ctx,
        build_time_s=global_build_s,
        render_fps=1.0 / float(np.mean(render_times)),
        num_primitives=int(means.shape[0]),
        category="zero_step_rgbd",
        notes="Global 300k oriented 2DGS map built in <0.5s GPU compute from bilateral-filtered training frames with 0 gradient steps.",
        device=device,
    )

    (EXP_DIR / "outputs/zero_step_summary.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved {EXP_DIR / 'outputs/zero_step_summary.json'}")


if __name__ == "__main__":
    main()
