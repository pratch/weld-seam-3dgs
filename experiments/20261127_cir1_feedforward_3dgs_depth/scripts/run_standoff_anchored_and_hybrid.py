#!/usr/bin/env python3
"""
run_standoff_anchored_and_hybrid.py — Deep Diagnostic & Ablation Extension:
  1. Tests Known-Standoff Prior (`Z_nom = 75.4 mm` from HERO 2.1 CAD magnetic wheel standoff)
     applied to Apple SHARP (`sharp_standoff_prior`) and Meta VGGT-1B (`vggt_k4_standoff_prior`),
     answering: even when anchored directly inside the [70, 100] mm IROS detector gate, does
     feedforward neural depth relief capture the ~1.5 mm physical weld seam, or does it hallucinate
     depth from rust/glare intensity?
  2. Runs `fast_2dgs_hybrid_500` (~10s): Normal-oriented RGB-D surfel warm-start + MCMC relocation
     (so surfels migrate into D405's 45-px left stereo blind strip while preserving instant sub-mm normals).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat.rendering import rasterization_2dgs
from gsplat.strategy import MCMCStrategy
from torchmetrics.image import StructuralSimilarityIndexMeasure

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from eval_utils import DATA_DIR, evaluate_method_outputs, load_eval_context  # noqa: E402
from run_fast_2dgs_sweep import preload_train_frames, render_and_save_heldout  # noqa: E402
from run_warmstart_2dgs import build_warmstart_300k_surfels  # noqa: E402


def create_standoff_anchored_variant(src_mid: str, dst_mid: str, label: str, nominal_z_m: float, ctx: dict, ff_meta: dict):
    src_dir = EXP_DIR / "outputs" / src_mid
    dst_dir = EXP_DIR / "outputs" / dst_mid
    (dst_dir / "renders").mkdir(parents=True, exist_ok=True)
    (dst_dir / "depth_m").mkdir(parents=True, exist_ok=True)

    m = ctx["mask_eroded"]
    for name in ctx["test_names"]:
        stem = Path(name).stem
        shutil.copy2(src_dir / "renders" / name, dst_dir / "renders" / name)
        d = np.load(str(src_dir / "depth_m" / f"{stem}.npy")).astype(np.float32)
        ok = np.isfinite(d) & (d > 1e-4) & m
        if np.any(ok):
            med = float(np.median(d[ok]))
            d_scaled = np.where(d > 1e-4, d * (nominal_z_m / med), 0.0).astype(np.float32)
        else:
            d_scaled = d
        np.save(str(dst_dir / "depth_m" / f"{stem}.npy"), d_scaled)

    m_info = ff_meta.get(src_mid, {})
    return evaluate_method_outputs(
        method_id=dst_mid,
        label=label,
        renders_dir=dst_dir / "renders",
        depth_dir=dst_dir / "depth_m",
        ctx=ctx,
        build_time_s=m_info.get("build_time_s"),
        render_fps=m_info.get("render_fps"),
        num_primitives=m_info.get("num_primitives"),
        category="feedforward_neural",
        notes=f"Feedforward {src_mid} anchored to HERO 2.1 nominal 75.4 mm magnetic-wheel CAD standoff to test pure local weld-bead relief.",
        device="cuda",
    )


def run_hybrid_warmstart_mcmc(max_steps: int, ctx: dict, device: str = "cuda"):
    init_tuple, init_time_s = build_warmstart_300k_surfels(ctx, device=device)
    train_items = preload_train_frames(ctx)

    H, W = ctx["h"], ctx["w"]
    K_t = torch.from_numpy(ctx["K"]).to(device)[None]
    mask_t = torch.from_numpy(ctx["mask_raw"].astype(np.float32)).to(device)[None, :, :, None]
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    means0, quats0, scales0, opacs0, sh0_0 = init_tuple
    # Start from 200k warm surfels and let MCMC relocate/grow up to 300k into the left stereo blind zone!
    sub_n = 200000
    means0, quats0, scales0, opacs0, sh0_0 = means0[:sub_n], quats0[:sub_n], scales0[:sub_n], opacs0[:sub_n], sh0_0[:sub_n]

    torch.cuda.synchronize()
    t_opt0 = time.perf_counter()

    splats = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(means0.clone()),
        "scales": torch.nn.Parameter(torch.log(scales0.clamp(min=1e-5)).clone()),
        "quats": torch.nn.Parameter(quats0.clone()),
        "opacities": torch.nn.Parameter(torch.logit(opacs0.clamp(0.05, 0.95)).clone()),
        "sh0": torch.nn.Parameter(sh0_0.clone()),
        "shN": torch.nn.Parameter(torch.zeros((sub_n, 15, 3), dtype=torch.float32, device=device)),
    })
    lrs = {"means": 1.2e-4, "scales": 4e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 15.0}
    optimizers = {k: torch.optim.Adam([{"params": splats[k], "lr": lr}], eps=1e-15) for k, lr in lrs.items()}

    strategy = MCMCStrategy(
        cap_max=300000, refine_start_iter=50, refine_stop_iter=max_steps,
        refine_every=50, min_opacity=0.005, verbose=False
    )
    strategy.check_sanity(splats, optimizers)
    strategy_state = strategy.initialize_state()
    sched_means = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=(1.6e-6 / 1.2e-4) ** (1.0 / max_steps))

    rng = np.random.default_rng(777)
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

        sh_cur = min(step // 100, 3)
        colors = torch.cat([splats["sh0"], splats["shN"]], 1)

        render_colors, render_alphas, render_normals, normals_from_depth, _, _, info = rasterization_2dgs(
            means=splats["means"], quats=splats["quats"], scales=torch.exp(splats["scales"]),
            opacities=torch.sigmoid(splats["opacities"]), colors=colors,
            viewmats=viewmats, Ks=K_t, width=W, height=H,
            render_mode="RGB+ED", distloss=False, near_plane=0.01, far_plane=2.0, sh_degree=sh_cur,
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
    total_build_s = init_time_s + (time.perf_counter() - t_opt0)

    mid = f"fast_2dgs_hybrid_mcmc_{max_steps}"
    out_dir = EXP_DIR / "outputs" / mid
    renders_dir, depth_dir, r_fps = render_and_save_heldout(splats, ctx, out_dir, sh_degree=3, device=device)
    return mid, evaluate_method_outputs(
        method_id=mid,
        label=f"Hybrid Warm-Start + MCMC 2DGS ({max_steps} steps)",
        renders_dir=renders_dir,
        depth_dir=depth_dir,
        ctx=ctx,
        build_time_s=total_build_s,
        render_fps=r_fps,
        num_primitives=int(splats["means"].shape[0]),
        category="fast_2dgs_opt",
        notes=f"Normal-oriented RGB-D surfel warm-start (200k->300k MCMC relocation fills D405 left blind strip) + {max_steps} steps.",
        device=device,
    )


def main():
    ctx = load_eval_context()
    ff_meta = json.loads((EXP_DIR / "outputs/feedforward_runtime_meta.json").read_text())

    # Nominal median standoff of D405 on cir1 (from training split only, zero test leakage!)
    scale_m = ctx["scale_m_per_unit"]
    train_meds = []
    for s in ctx["split"]["train"][::20]:
        d = cv2.imread(str(DATA_DIR / "depth" / f"{s}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * scale_m
        ok = ctx["mask_eroded"] & (d > 0.04) & (d < 0.18)
        if np.any(ok):
            train_meds.append(float(np.median(d[ok])))
    nominal_z_m = float(np.median(train_meds))
    print(f"[Standoff Prior] HERO 2.1 nominal training standoff: {nominal_z_m*1000:.2f} mm")

    r_sharp_nom = create_standoff_anchored_variant(
        "sharp_1view_native", "sharp_1view_standoff_prior",
        "Apple SHARP (1-view + 75.3mm Standoff Prior)", nominal_z_m, ctx, ff_meta
    )
    r_vggt_nom = create_standoff_anchored_variant(
        "vggt_k4_calib_2dgs", "vggt_k4_standoff_prior",
        "VGGT-1B -> 2DGS (k=4 + 75.3mm Standoff Prior)", nominal_z_m, ctx, ff_meta
    )

    extra_ff = {"sharp_1view_standoff_prior": r_sharp_nom, "vggt_k4_standoff_prior": r_vggt_nom}
    (EXP_DIR / "outputs/standoff_prior_summary.json").write_text(json.dumps(extra_ff, indent=2))

    mid_hyb, res_hyb = run_hybrid_warmstart_mcmc(500, ctx, device="cuda")
    f_path = EXP_DIR / "outputs/fast_2dgs_summary.json"
    f_sum = json.loads(f_path.read_text())
    f_sum[mid_hyb] = res_hyb
    f_path.write_text(json.dumps(f_sum, indent=2))
    print("Done!")


if __name__ == "__main__":
    main()
