#!/usr/bin/env python3
"""
run_fast_2dgs_sweep.py — Pillar 3: Ultra-Fast Optimization / Online Incremental 2DGS-MCMC Speed Sweep.

Evaluates Depth-Supervised 2DGS-MCMC (`cap_max=300000`, initialized from `data/cir1_fused/init_points.ply`)
across ultra-short step budgets:
    100, 300, 750, 1500, 3000 steps  (vs the 15,000-step reference checkpoint)
to determine the exact speed-vs-geometry Pareto curve on `cir1`:
  - How fast can optimization-based 2DGS reach sub-millimeter Depth MAE (< 1.0 mm) and >96% 1D seam detection?
  - Preloads training images/depths into RAM so measured wall-clock build time reflects true GPU optimization speed
    (without NAS PNG read jitter), matching an online streaming robotic buffer.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import plyfile
import torch
import torch.nn.functional as F
import tqdm
from gsplat.rendering import rasterization_2dgs
from gsplat.strategy import MCMCStrategy
from torchmetrics.image import StructuralSimilarityIndexMeasure

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from eval_utils import DATA_DIR, FUSED_EXP, evaluate_method_outputs, load_eval_context  # noqa: E402


def rgb_to_sh(rgb: torch.Tensor) -> torch.Tensor:
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def load_initial_points(ply_path: Path, max_points: int = 150000, seed: int = 42):
    ply = plyfile.PlyData.read(str(ply_path))
    v = ply["vertex"]
    pts_np = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    if "red" in v and "green" in v and "blue" in v:
        rgb_np = np.stack([v["red"], v["green"], v["blue"]], axis=-1).astype(np.float32) / 255.0
    else:
        rgb_np = np.full_like(pts_np, 0.5)
    if len(pts_np) > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pts_np), max_points, replace=False)
        pts_np = pts_np[idx]
        rgb_np = rgb_np[idx]
    return torch.from_numpy(pts_np), torch.from_numpy(rgb_np)


def create_2dgs_splats(pts: torch.Tensor, rgbs: torch.Tensor, sh_degree: int = 3, device: str = "cuda"):
    N = pts.shape[0]
    g_rng = torch.Generator().manual_seed(42)
    sub_n = min(N, 2048)
    sub_idx = torch.randperm(N, generator=g_rng)[:sub_n]
    pts_sub = pts[sub_idx].to(device)
    dist = torch.cdist(pts_sub, pts_sub)
    val, _ = torch.topk(dist, k=4, largest=False)
    dist_mean = float(torch.sqrt((val[:, 1:] ** 2).mean(dim=-1)).mean().cpu())

    scales_val = torch.full((N, 3), math.log(max(dist_mean, 0.001)), dtype=torch.float32)
    scales_val[:, 2] = math.log(1e-4)

    quats = torch.rand((N, 4), generator=g_rng, dtype=torch.float32)
    quats = F.normalize(quats, dim=-1)
    opacities = torch.logit(torch.full((N,), 0.1, dtype=torch.float32))

    colors = torch.zeros((N, (sh_degree + 1) ** 2, 3), dtype=torch.float32)
    colors[:, 0, :] = rgb_to_sh(rgbs)

    params = [
        ("means", torch.nn.Parameter(pts.clone().to(device)), 1.6e-4),
        ("scales", torch.nn.Parameter(scales_val.to(device)), 5e-3),
        ("quats", torch.nn.Parameter(quats.to(device)), 1e-3),
        ("opacities", torch.nn.Parameter(opacities.to(device)), 5e-2),
        ("sh0", torch.nn.Parameter(colors[:, :1, :].to(device)), 2.5e-3),
        ("shN", torch.nn.Parameter(colors[:, 1:, :].to(device)), 2.5e-3 / 20.0),
    ]
    splats = torch.nn.ParameterDict({n: v for n, v, _ in params})
    optimizers = {
        name: torch.optim.Adam([{"params": splats[name], "lr": lr}], eps=1e-15, betas=(0.9, 0.999))
        for name, _, lr in params
    }
    return splats, optimizers


@torch.no_grad()
def render_and_save_heldout(splats, ctx, out_dir: Path, sh_degree: int = 3, device: str = "cuda"):
    renders_dir = out_dir / "renders"
    depth_dir = out_dir / "depth_m"
    renders_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    frames = ctx["frames"]
    test_set = set(ctx["split"]["test"])
    test_frames = [f for f in frames if Path(f["file_path"]).stem in test_set]
    assert len(test_frames) == 64

    H, W = ctx["h"], ctx["w"]
    K_t = torch.from_numpy(ctx["K"]).to(device)[None]
    colors = torch.cat([splats["sh0"], splats["shN"]], 1)
    means = splats["means"]
    quats = splats["quats"]
    scales = torch.exp(splats["scales"])
    opacs = torch.sigmoid(splats["opacities"])

    render_times = []
    for f in test_frames:
        c2w = torch.tensor(f["transform_matrix"], dtype=torch.float32, device=device)[None]
        viewmats = torch.linalg.inv(c2w)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = rasterization_2dgs(
            means=means, quats=quats, scales=scales, opacities=opacs, colors=colors,
            viewmats=viewmats, Ks=K_t, width=W, height=H,
            render_mode="RGB+ED", distloss=False, near_plane=0.01, far_plane=2.0,
            sh_degree=sh_degree,
        )
        torch.cuda.synchronize()
        render_times.append(time.perf_counter() - t0)

        rc = res[0][0]
        rgb_np = (rc[..., :3].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
        depth_np = rc[..., 3].cpu().numpy()

        name = Path(f["file_path"]).name
        stem = Path(name).stem
        cv2.imwrite(str(renders_dir / name), cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR))
        np.save(str(depth_dir / f"{stem}.npy"), depth_np.astype(np.float32))

    return renders_dir, depth_dir, 1.0 / float(np.mean(render_times))


def preload_train_frames(ctx):
    """Preload all 952 training frames into CPU RAM so optimization timing reflects pure GPU compute."""
    frames = ctx["frames"]
    scale_m = ctx["scale_m_per_unit"]
    train_set = set(ctx["split"]["train"])
    train_frames = [f for f in frames if Path(f["file_path"]).stem in train_set]
    assert len(train_frames) == 952

    print(f"[Fast2DGS] Preloading {len(train_frames)} training frames into RAM...")
    items = []
    for f in tqdm.tqdm(train_frames, desc="Preload"):
        name = Path(f["file_path"]).name
        bgr = cv2.imread(str(DATA_DIR / "images" / name))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # keep uint8 in RAM, convert on GPU!
        d_raw = cv2.imread(str(DATA_DIR / "depth" / name), cv2.IMREAD_UNCHANGED).astype(np.float32) * scale_m
        c2w = np.asarray(f["transform_matrix"], dtype=np.float32)
        items.append((torch.from_numpy(rgb), torch.from_numpy(d_raw), torch.from_numpy(c2w)))
    return items


def run_single_budget(max_steps: int, train_items, pts_init, rgbs_init, ctx, device: str = "cuda"):
    H, W = ctx["h"], ctx["w"]
    K_t = torch.from_numpy(ctx["K"]).to(device)[None]
    mask_t = torch.from_numpy(ctx["mask_raw"].astype(np.float32)).to(device)[None, :, :, None]
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    splats, optimizers = create_2dgs_splats(pts_init, rgbs_init, sh_degree=3, device=device)

    refine_start = min(100, max(25, max_steps // 4))
    refine_every = 50 if max_steps <= 300 else 100
    normal_start = min(100, max(25, max_steps // 4))
    sh_step = max(25, min(1000, max_steps // 4))

    strategy = MCMCStrategy(
        cap_max=300000,
        refine_start_iter=refine_start,
        refine_stop_iter=max_steps,
        refine_every=refine_every,
        min_opacity=0.005,
        verbose=False,
    )
    strategy.check_sanity(splats, optimizers)
    strategy_state = strategy.initialize_state()

    sched_means = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"], gamma=(1.6e-6 / 1.6e-4) ** (1.0 / max_steps)
    )

    rng = np.random.default_rng(42 + max_steps)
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

        sh_cur = min(step // sh_step, 3)
        colors = torch.cat([splats["sh0"], splats["shN"]], 1)

        (
            render_colors,
            render_alphas,
            render_normals,
            normals_from_depth,
            render_distort,
            render_median,
            info,
        ) = rasterization_2dgs(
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

        l1_diff = (pred_rgb - pixels).abs() * mask_t
        l1_loss = l1_diff.sum() / (mask_t.sum() * 3.0 + 1e-6)
        ssim_loss = 1.0 - ssim_metric(
            pred_rgb.permute(0, 3, 1, 2) * mask_t.permute(0, 3, 1, 2),
            pixels.permute(0, 3, 1, 2) * mask_t.permute(0, 3, 1, 2),
        )
        total_loss = 0.8 * l1_loss + 0.2 * ssim_loss

        depth_valid = (
            (depth_gt > 0.04)
            & (depth_gt < 0.18)
            & (mask_t.squeeze(-1) > 0.5)
            & (render_alphas.squeeze(-1) > 0.5)
        )
        if depth_valid.sum() > 100:
            depth_loss = (pred_depth.squeeze(-1)[depth_valid] - depth_gt[depth_valid]).abs().mean()
            total_loss = total_loss + 20.0 * depth_loss

        if step >= normal_start:
            normal_error = 1.0 - (render_normals * normals_from_depth).sum(dim=-1, keepdim=True)
            normal_loss = (normal_error * mask_t).sum() / (mask_t.sum() + 1e-6)
            total_loss = total_loss + 0.05 * normal_loss

        strategy.step_pre_backward(params=splats, optimizers=optimizers, state=strategy_state, step=step, info=info)
        total_loss.backward()
        if splats["means"].grad is not None:
            torch.nan_to_num_(splats["means"].grad, nan=0.0, posinf=0.0, neginf=0.0)

        strategy.step_post_backward(
            params=splats, optimizers=optimizers, state=strategy_state, step=step,
            info=info, lr=sched_means.get_last_lr()[0]
        )
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        sched_means.step()

    torch.cuda.synchronize()
    build_time_s = time.perf_counter() - t_start
    num_surfels = int(splats["means"].shape[0])

    mid = f"fast_2dgs_mcmc_{max_steps}"
    out_dir = EXP_DIR / "outputs" / mid
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"step": max_steps, "splats": {k: v.detach().cpu() for k, v in splats.items()}}, out_dir / f"chkpnt{max_steps}.pt")

    renders_dir, depth_dir, render_fps = render_and_save_heldout(splats, ctx, out_dir, sh_degree=min(max_steps // sh_step, 3), device=device)
    res = evaluate_method_outputs(
        method_id=mid,
        label=f"Fast 2DGS-MCMC ({max_steps} steps)",
        renders_dir=renders_dir,
        depth_dir=depth_dir,
        ctx=ctx,
        build_time_s=build_time_s,
        render_fps=render_fps,
        num_primitives=num_surfels,
        category="fast_2dgs_opt",
        notes=f"Depth-supervised 2DGS-MCMC (cap 300k, depth_lambda=20, normal_lambda=0.05) trained for {max_steps} steps ({build_time_s:.2f}s).",
        device=device,
    )
    return mid, res, build_time_s / max_steps


def main():
    device = "cuda"
    ctx = load_eval_context()
    pts_init, rgbs_init = load_initial_points(DATA_DIR / "init_points.ply", max_points=150000)
    train_items = preload_train_frames(ctx)

    # Warm-up 5 steps so JIT/cuDNN autotuning doesn't inflate the 100-step timer
    print("[Fast2DGS] Warming up CUDA kernels...")
    _, _, _ = run_single_budget(10, train_items, pts_init, rgbs_init, ctx, device=device)

    budgets = [100, 300, 750, 1500, 3000]
    results = {}
    sec_per_step_list = []

    for steps in budgets:
        mid, res, sps = run_single_budget(steps, train_items, pts_init, rgbs_init, ctx, device=device)
        results[mid] = res
        if steps >= 750:
            sec_per_step_list.append(sps)

    # Also evaluate the reference 15,000-step 2DGS-MCMC checkpoint under the exact same pipeline!
    ref_ckpt_path = FUSED_EXP / "methods/2dgs_mcmc/results/ckpts/chkpnt15000.pt"
    if ref_ckpt_path.exists():
        ckpt15k = torch.load(str(ref_ckpt_path), map_location=device)
        splats15k = {k: v.to(device) for k, v in ckpt15k["splats"].items()}
        out15k = EXP_DIR / "outputs/ref_2dgs_mcmc_15000"
        r_dir, d_dir, r_fps = render_and_save_heldout(splats15k, ctx, out15k, sh_degree=3, device=device)
        est_15k_time = 15000.0 * float(np.mean(sec_per_step_list))
        results["ref_2dgs_mcmc_15000"] = evaluate_method_outputs(
            method_id="ref_2dgs_mcmc_15000",
            label="2DGS-MCMC Reference (15,000 steps)",
            renders_dir=r_dir,
            depth_dir=d_dir,
            ctx=ctx,
            build_time_s=est_15k_time,
            render_fps=r_fps,
            num_primitives=int(splats15k["means"].shape[0]),
            category="reference_opt",
            notes="Full 15,000-step 2DGS-MCMC baseline from 20261125_cir1_fusedpose_methods.",
            device=device,
        )

    (EXP_DIR / "outputs/fast_2dgs_summary.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved {EXP_DIR / 'outputs/fast_2dgs_summary.json'}")


if __name__ == "__main__":
    main()
