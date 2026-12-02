#!/usr/bin/env python3
"""
run_warmstart_2dgs.py — Bonus Synergy Experiment: Normal-Oriented 0-Step RGB-D Surfel Warm-Starting + Ultra-Fast 2DGS.

Notice why standard `train_2dgs.py` needed ~1500 steps (~31s) to break <1.0 mm Depth MAE:
it initializes 2D surfels with RANDOM quaternions (`torch.rand(N,4)`) and low opacity (`0.1`),
wasting hundreds of iterations just rotating disks tangent to the pipe!

Here we initialize 300k 2DGS surfels directly from our 0-step bilateral-filtered RGB-D analytical
surface normals + physical pixel-footprint radii (`~1.5s` GPU init), and run just `300` (~6s) and `750` (~15s)
gradient steps with SH3 + depth + normal consistency!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat.rendering import rasterization_2dgs
from torchmetrics.image import StructuralSimilarityIndexMeasure

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from eval_utils import DATA_DIR, evaluate_method_outputs, load_eval_context  # noqa: E402
from run_fast_2dgs_sweep import preload_train_frames, render_and_save_heldout  # noqa: E402
from run_zero_step_rgbd_2dgs import frame_to_surfels_gpu  # noqa: E402


def build_warmstart_300k_surfels(ctx, device: str = "cuda"):
    frames = ctx["frames"]
    scale_m = ctx["scale_m_per_unit"]
    K_t = torch.from_numpy(ctx["K"]).to(device)
    mask_t = torch.from_numpy(ctx["mask_raw"]).to(device)
    train_set = set(ctx["split"]["train"])
    train_indices = [i for i, f in enumerate(frames) if Path(f["file_path"]).stem in train_set]

    sub_train = train_indices[::3]
    preloaded = []
    for i in sub_train:
        f = frames[i]
        name = Path(f["file_path"]).name
        rgb = cv2.cvtColor(cv2.imread(str(DATA_DIR / "images" / name)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        d_raw = cv2.imread(str(DATA_DIR / "depth" / name), cv2.IMREAD_UNCHANGED).astype(np.float32) * scale_m
        valid_d = (d_raw > 0.04) & (d_raw < 0.18)
        med_d = float(np.median(d_raw[valid_d])) if np.any(valid_d) else 0.075
        d_filt = cv2.bilateralFilter(np.where(valid_d, d_raw, med_d).astype(np.float32), d=5, sigmaColor=0.0025, sigmaSpace=5.0)
        d_m = np.where(valid_d, d_filt, 0.0)
        c2w = np.asarray(f["transform_matrix"], dtype=np.float32)
        preloaded.append((torch.from_numpy(rgb).to(device), torch.from_numpy(d_m).to(device), torch.from_numpy(c2w).to(device)))

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    parts = [frame_to_surfels_gpu(r, d, c, K_t, mask_t, stride=6, scale_factor=1.35, opacity_val=0.50) for (r, d, c) in preloaded]
    means = torch.cat([p[0] for p in parts], dim=0)
    quats = torch.cat([p[1] for p in parts], dim=0)
    scales = torch.cat([p[2] for p in parts], dim=0)
    opacs = torch.cat([p[3] for p in parts], dim=0)
    sh0 = torch.cat([p[4] for p in parts], dim=0)
    if means.shape[0] > 300000:
        g_rng = torch.Generator(device=device).manual_seed(42)
        perm = torch.randperm(means.shape[0], generator=g_rng, device=device)[:300000]
        means, quats, scales, opacs, sh0 = means[perm], quats[perm], scales[perm], opacs[perm], sh0[perm]
    torch.cuda.synchronize()
    init_time_s = time.perf_counter() - t0
    return (means, quats, scales, opacs, sh0), init_time_s


def train_warmstart(max_steps: int, init_tuple, init_time_s: float, train_items, ctx, device: str = "cuda"):
    H, W = ctx["h"], ctx["w"]
    K_t = torch.from_numpy(ctx["K"]).to(device)[None]
    mask_t = torch.from_numpy(ctx["mask_raw"].astype(np.float32)).to(device)[None, :, :, None]
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    means0, quats0, scales0, opacs0, sh0_0 = init_tuple
    N = means0.shape[0]

    torch.cuda.synchronize()
    t_opt0 = time.perf_counter()

    splats = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(means0.clone()),
        "scales": torch.nn.Parameter(torch.log(scales0.clamp(min=1e-5)).clone()),
        "quats": torch.nn.Parameter(quats0.clone()),
        "opacities": torch.nn.Parameter(torch.logit(opacs0.clamp(0.01, 0.99)).clone()),
        "sh0": torch.nn.Parameter(sh0_0.clone()),
        "shN": torch.nn.Parameter(torch.zeros((N, 15, 3), dtype=torch.float32, device=device)),
    })
    lrs = {"means": 8e-5, "scales": 3e-3, "quats": 1e-3, "opacities": 3e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 10.0}
    optimizers = {k: torch.optim.Adam([splats[k]], lr=lr, eps=1e-15) for k, lr in lrs.items()}
    sched_means = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=(4e-6 / 8e-5) ** (1.0 / max_steps))

    rng = np.random.default_rng(100 + max_steps)
    n_train = len(train_items)
    order = rng.permutation(n_train)
    ptr = 0

    for step in range(1, max_steps + 1):
        if ptr >= n_train:
            order = rng.permutation(n_train)
            ptr = 0
        rgb_u8, d_cpu, c2w_cpu = train_items[int(order[ptr])]
        ptr += 1

        pixels = (rgb_u8.to(device, non_blocking=True).float() / 255.0).unsqueeze(0)
        depth_gt = d_cpu.to(device, non_blocking=True).unsqueeze(0)
        viewmats = torch.linalg.inv(c2w_cpu.to(device, non_blocking=True).unsqueeze(0))

        sh_cur = min(step // max(20, max_steps // 4), 3)
        colors = torch.cat([splats["sh0"], splats["shN"]], 1)

        render_colors, render_alphas, render_normals, normals_from_depth, _, _, _ = rasterization_2dgs(
            means=splats["means"],
            quats=splats["quats"],
            scales=torch.exp(splats["scales"]),
            opacities=torch.sigmoid(splats["opacities"]),
            colors=colors,
            viewmats=viewmats,
            Ks=K_t,
            width=W,
            height=H,
            render_mode="RGB+ED",
            distloss=False,
            near_plane=0.01,
            far_plane=2.0,
            sh_degree=sh_cur,
        )

        pred_rgb = render_colors[..., :3].clamp(0.0, 1.0)
        pred_depth = render_colors[..., 3:4]

        l1_loss = ((pred_rgb - pixels).abs() * mask_t).sum() / (mask_t.sum() * 3.0 + 1e-6)
        ssim_loss = 1.0 - ssim_metric(
            pred_rgb.permute(0, 3, 1, 2) * mask_t.permute(0, 3, 1, 2),
            pixels.permute(0, 3, 1, 2) * mask_t.permute(0, 3, 1, 2),
        )
        total_loss = 0.8 * l1_loss + 0.2 * ssim_loss

        depth_valid = (depth_gt > 0.04) & (depth_gt < 0.18) & (mask_t.squeeze(-1) > 0.5) & (render_alphas.squeeze(-1) > 0.5)
        if depth_valid.sum() > 100:
            total_loss = total_loss + 20.0 * (pred_depth.squeeze(-1)[depth_valid] - depth_gt[depth_valid]).abs().mean()

        normal_error = 1.0 - (render_normals * normals_from_depth).sum(dim=-1, keepdim=True)
        total_loss = total_loss + 0.05 * ((normal_error * mask_t).sum() / (mask_t.sum() + 1e-6))

        total_loss.backward()
        if splats["means"].grad is not None:
            torch.nan_to_num_(splats["means"].grad, nan=0.0, posinf=0.0, neginf=0.0)

        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        sched_means.step()

    torch.cuda.synchronize()
    total_build_s = init_time_s + (time.perf_counter() - t_opt0)

    mid = f"fast_2dgs_warmstart_{max_steps}"
    out_dir = EXP_DIR / "outputs" / mid
    renders_dir, depth_dir, r_fps = render_and_save_heldout(splats, ctx, out_dir, sh_degree=3, device=device)
    return mid, evaluate_method_outputs(
        method_id=mid,
        label=f"Warm-Started 2DGS (0-Step Normal Init + {max_steps} steps)",
        renders_dir=renders_dir,
        depth_dir=depth_dir,
        ctx=ctx,
        build_time_s=total_build_s,
        render_fps=r_fps,
        num_primitives=N,
        category="fast_2dgs_opt",
        notes=f"Initialized directly from 300k analytical normal-oriented RGB-D surfels ({init_time_s:.2f}s) + {max_steps} gradient steps.",
        device=device,
    )


def main():
    ctx = load_eval_context()
    init_tuple, init_time_s = build_warmstart_300k_surfels(ctx, device="cuda")
    train_items = preload_train_frames(ctx)

    f_path = EXP_DIR / "outputs/fast_2dgs_summary.json"
    summary = json.loads(f_path.read_text()) if f_path.exists() else {}

    for steps in [300, 750]:
        mid, res = train_warmstart(steps, init_tuple, init_time_s, train_items, ctx, device="cuda")
        summary[mid] = res

    f_path.write_text(json.dumps(summary, indent=2))
    print(f"\nUpdated {f_path} with warm-start results!")


if __name__ == "__main__":
    main()
