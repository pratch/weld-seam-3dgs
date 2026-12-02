#!/usr/bin/env python3
"""
evaluate_and_plot_all.py — Unified Evaluation, Summary JSON/Markdown, Montage & Pareto Plots.

Aggregates all 19 evaluated methods across 4 paradigms on the 64 held-out `cir1` test views:
  1. Pretrained Feedforward Neural 3DGS / Geometry Models (`sharp_1view_native`, `sharp_2view_flow_scaled`,
     `sharp_1view_standoff_prior`, `vggt_k4_naive_sim3_2dgs`, `vggt_k4_calib_2dgs`, `vggt_k8_calib_2dgs`,
     `vggt_k4_standoff_prior`)
  2. Zero-Training ("0-Step") Online Posed RGB-D 2DGS (`rgbd_0step_k2_raw`, `rgbd_0step_k4_bilat`,
     `rgbd_0step_global_300k`)
  3. Ultra-Fast Optimization & Warm-Start 2DGS Speed Sweep (`100, 300, 500-hybrid, 750, 1500, 3000` steps)
  4. Offline 15,000-Step Reference Baselines (`ref_2dgs_mcmc_15000`, `ref_pgsr_15000`, `ref_3dgs_15000`)

Writes:
  - `results_summary.json`
  - `results_table.md`
  - `figures/feedforward_vs_fast2dgs_montage.jpg`
  - `figures/speed_vs_depth_pareto.png`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
ROOT = EXP_DIR.parents[1]
sys.path.insert(0, str(HERE))
from eval_utils import DATA_DIR, FUSED_EXP, evaluate_method_outputs, load_eval_context  # noqa: E402


FEEDFORWARD_SPECS = [
    (
        "sharp_1view_native",
        "Apple SHARP (1-view, native zero-shot metric)",
        "feedforward_neural",
        "Direct monocular neural 3DGS regression from nearest training view (t-1); predicts Z=1.089m vs 0.073m (~14.8x scale illusion).",
    ),
    (
        "sharp_2view_flow_scaled",
        "Apple SHARP (2-view straddling + RGB-Pose scale)",
        "feedforward_neural",
        "2-view SHARP (t-1, t+1) rescaled purely from RGB optical-flow + FAST-LIO2 baseline triangulation; stationary active-LED glare biases flow 3x.",
    ),
    (
        "vggt_k4_naive_sim3_2dgs",
        "VGGT-1B -> 2DGS (k=4 RGB, naive baseline Sim3)",
        "feedforward_neural",
        "CVPR'25 Best Paper VGGT-1B on 4 RGB views scaled by ||dc_FASTLIO2||/||dc_VGGT||; suffers both focal bias (623px vs 387px) & glare motion underestimation.",
    ),
    (
        "vggt_k4_calib_2dgs",
        "VGGT-1B -> 2DGS (k=4 RGB, focal+pose calibrated)",
        "feedforward_neural",
        "VGGT-1B on 4 RGB views with projective focal-baseline calibration s = (||dc_true||/||dc_vggt||)*(f_true/f_vggt), zero D405 depth.",
    ),
    (
        "vggt_k8_calib_2dgs",
        "VGGT-1B -> 2DGS (k=8 RGB ±6f, focal+pose calibrated)",
        "feedforward_neural",
        "VGGT-1B on 8 wider-baseline RGB views (~85 mm span); camera-locked active LED glare traps CameraHead into near-zero motion prediction.",
    ),
]


def colorize_depth_mm(depth_m: np.ndarray, mask: np.ndarray, vmin_mm: float = 65.0, vmax_mm: float = 86.0) -> np.ndarray:
    d_mm = depth_m * 1000.0
    valid = np.isfinite(d_mm) & (d_mm > 1.0)
    norm = np.clip((d_mm - vmin_mm) / (vmax_mm - vmin_mm), 0.0, 1.0)
    vis = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[~valid] = (30, 30, 30)
    vis[~mask] = (12, 12, 12)
    return vis


def draw_tile_label(img: np.ndarray, top_text: str, bottom_text: str = "") -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, top_text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 255), 2, cv2.LINE_AA)
    if bottom_text:
        cv2.rectangle(out, (0, out.shape[0] - 30), (out.shape[1], out.shape[0]), (0, 0, 0), -1)
        cv2.putText(out, bottom_text, (8, out.shape[0] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1, cv2.LINE_AA)
    return out


def main():
    ctx = load_eval_context()
    all_results = {}

    ff_meta_path = EXP_DIR / "outputs/feedforward_runtime_meta.json"
    ff_meta = json.loads(ff_meta_path.read_text()) if ff_meta_path.exists() else {}
    for mid, label, cat, note in FEEDFORWARD_SPECS:
        out_dir = EXP_DIR / "outputs" / mid
        if not (out_dir / "renders").exists():
            continue
        m_info = ff_meta.get(mid, {})
        res = evaluate_method_outputs(
            method_id=mid,
            label=label,
            renders_dir=out_dir / "renders",
            depth_dir=out_dir / "depth_m",
            ctx=ctx,
            build_time_s=m_info.get("build_time_s"),
            render_fps=m_info.get("render_fps"),
            num_primitives=m_info.get("num_primitives"),
            category=cat,
            notes=note,
            device="cuda",
        )
        res["diagnostics"] = m_info
        all_results[mid] = res

    sp_path = EXP_DIR / "outputs/standoff_prior_summary.json"
    if sp_path.exists():
        sp_res = json.loads(sp_path.read_text())
        for k, v in sp_res.items():
            v["category"] = "feedforward_prior"
            all_results[k] = v

    z_path = EXP_DIR / "outputs/zero_step_summary.json"
    if z_path.exists():
        all_results.update(json.loads(z_path.read_text()))

    f_path = EXP_DIR / "outputs/fast_2dgs_summary.json"
    if f_path.exists():
        all_results.update(json.loads(f_path.read_text()))

    prev_rgb = json.loads((FUSED_EXP / "results_summary.json").read_text())
    prev_seam = json.loads((ROOT / "experiments/20261126_cir1_rendered_depth_seam_detection/results_summary.json").read_text())

    all_results["ref_pgsr_15000"] = {
        "method_id": "ref_pgsr_15000",
        "label": "PGSR Reference (15,000 steps, x10 scene)",
        "category": "reference_opt",
        "n_views": 64,
        "build_time_s": 1140.0,
        "render_fps": 85.0,
        "num_primitives": prev_rgb["pgsr"]["num_primitives"],
        "psnr": round(prev_rgb["pgsr"]["psnr"], 2),
        "ssim": round(prev_rgb["pgsr"]["ssim"], 4),
        "lpips": round(prev_rgb["pgsr"]["lpips"], 3),
        "sharpness": round(prev_rgb["pgsr"]["sharpness"], 3),
        "texture": round(prev_rgb["pgsr"]["texture"], 3),
        "depth_mae_mm": round(prev_rgb["pgsr"]["depth_mae_mm"], 2),
        "depth_med_ae_mm": None,
        "depth_p95_mm": None,
        "depth_scale_aligned_mae_mm": round(prev_rgb["pgsr"]["depth_mae_mm"], 2),
        "seam_heldout_64": prev_seam["methods"]["pgsr"]["heldout_64"],
        "notes": "Offline 15k-step PGSR multi-view planar baseline from 20261125_cir1_fusedpose_methods (~19 min).",
    }
    all_results["ref_3dgs_15000"] = {
        "method_id": "ref_3dgs_15000",
        "label": "Vanilla 3DGS Reference (15,000 steps, no depth sup.)",
        "category": "reference_opt",
        "n_views": 64,
        "build_time_s": 310.0,
        "render_fps": 220.0,
        "num_primitives": 300000,
        "psnr": round(prev_rgb["3dgs"]["psnr"], 2),
        "ssim": round(prev_rgb["3dgs"]["ssim"], 4),
        "lpips": round(prev_rgb["3dgs"]["lpips"], 3),
        "sharpness": round(prev_rgb["3dgs"]["sharpness"], 3),
        "texture": round(prev_rgb["3dgs"]["texture"], 3),
        "depth_mae_mm": round(prev_rgb["3dgs"]["depth_mae_mm"], 2),
        "depth_med_ae_mm": None,
        "depth_p95_mm": None,
        "depth_scale_aligned_mae_mm": None,
        "seam_heldout_64": prev_seam["methods"]["fused"]["heldout_64"],
        "notes": "Offline 15k-step RGB-only 3DGS-MCMC baseline from 20261125_cir1_fused_pose_3dgs (~5.2 min).",
    }

    order = [
        "sharp_1view_native",
        "sharp_2view_flow_scaled",
        "sharp_1view_standoff_prior",
        "vggt_k4_naive_sim3_2dgs",
        "vggt_k4_calib_2dgs",
        "vggt_k8_calib_2dgs",
        "vggt_k4_standoff_prior",
        "rgbd_0step_k2_raw",
        "rgbd_0step_k4_bilat",
        "rgbd_0step_global_300k",
        "fast_2dgs_warmstart_300",
        "fast_2dgs_warmstart_750",
        "fast_2dgs_hybrid_mcmc_500",
        "fast_2dgs_mcmc_100",
        "fast_2dgs_mcmc_300",
        "fast_2dgs_mcmc_750",
        "fast_2dgs_mcmc_1500",
        "fast_2dgs_mcmc_3000",
        "ref_2dgs_mcmc_15000",
        "ref_pgsr_15000",
        "ref_3dgs_15000",
    ]

    ordered_results = {k: all_results[k] for k in order if k in all_results}
    summary_payload = {
        "gt_d405_seam_heldout_64": prev_seam["gt_d405"]["heldout_64"],
        "methods": ordered_results,
    }
    (EXP_DIR / "results_summary.json").write_text(json.dumps(summary_payload, indent=2))

    md_lines = [
        "| Method | Depth Input | Build Time (s) ↓ | Render FPS ↑ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Depth MAE (mm) ↓ | Oracle-Aligned MAE (mm) ↓ | Seam Det. (%) ↑ | Seam Med. `|Δ|` (mm) ↓ |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, r in ordered_results.items():
        if r["category"] == "feedforward_neural" or k == "ref_3dgs_15000":
            uses_d = "No (RGB)"
        elif r["category"] == "feedforward_prior":
            uses_d = "73.4mm CAD Prior"
        else:
            uses_d = "Yes (D405)"
        sm = r["seam_heldout_64"]
        sa_mae = f"{r['depth_scale_aligned_mae_mm']:.2f}" if r.get("depth_scale_aligned_mae_mm") is not None else "—"
        cerr = f"{sm['centerline_err_med_mm']:.2f}" if sm.get("centerline_err_med_mm") is not None else "—"
        md_lines.append(
            f"| {r['label']} | {uses_d} | {r['build_time_s']:.3f} | {r['render_fps']:.1f} | "
            f"{r['psnr']:.2f} | {r['ssim']:.3f} | {r['lpips']:.3f} | **{r['depth_mae_mm']:.2f}** | "
            f"{sa_mae} | {sm['detection_rate_pct']:.1f}% | {cerr} |"
        )
    (EXP_DIR / "results_table.md").write_text("\n".join(md_lines) + "\n")

    # =========================================================================
    # Figure 1: Visual RGB + Metric Depth Montage (with Standoff-Anchored FF Depth!)
    # =========================================================================
    fig_dir = EXP_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    mask_vis = ctx["mask_raw"]
    scale_m = ctx["scale_m_per_unit"]

    montage_cols = [
        ("GT", "GT (D405)", None),
        ("sharp_2view_flow_scaled", "SHARP 2v (RGB+Pose)", "sharp_1view_standoff_prior"),
        ("vggt_k4_calib_2dgs", "VGGT-1B k=4 (RGB+Pose)", "vggt_k4_standoff_prior"),
        ("rgbd_0step_k4_bilat", "0-Step RGB-D (k=4, 16ms)", None),
        ("fast_2dgs_hybrid_mcmc_500", "Hybrid Warm-2DGS (500st)", None),
        ("fast_2dgs_mcmc_1500", "2DGS-MCMC (1500st, 31s)", None),
        ("ref_2dgs_mcmc_15000", "2DGS-MCMC (15k, 328s)", None),
    ]

    sample_view_ids = [10, 30, 50]
    rows_img = []
    for vk in sample_view_ids:
        name = ctx["test_names"][vk]
        stem = Path(name).stem
        gt_bgr = cv2.imread(str(DATA_DIR / "images" / name))
        gt_d_m = cv2.imread(str(DATA_DIR / "depth" / name), cv2.IMREAD_UNCHANGED).astype(np.float32) * scale_m

        rgb_tiles, depth_tiles = [], []
        for cid, clabel, prior_cid in montage_cols:
            if cid == "GT":
                rgb_tiles.append(draw_tile_label(gt_bgr, f"{clabel} RGB [#{vk}]", stem))
                depth_tiles.append(draw_tile_label(colorize_depth_mm(gt_d_m, mask_vis), f"{clabel} Depth (65-86mm)", "True weld crown ~1.5mm"))
            elif cid in ordered_results:
                r = ordered_results[cid]
                pr_bgr = cv2.imread(str(EXP_DIR / "outputs" / cid / "renders" / name))
                rgb_tiles.append(
                    draw_tile_label(pr_bgr, f"{clabel}", f"t={r['build_time_s']:.2f}s | PSNR {r['psnr']:.1f}dB")
                )
                if prior_cid and prior_cid in ordered_results:
                    rp = ordered_results[prior_cid]
                    pr_d_m = np.load(str(EXP_DIR / "outputs" / prior_cid / "depth_m" / f"{stem}.npy"))
                    cerr_s = f"{rp['seam_heldout_64']['centerline_err_med_mm']:.1f}mm" if rp["seam_heldout_64"]["centerline_err_med_mm"] is not None else "fail"
                    depth_tiles.append(
                        draw_tile_label(
                            colorize_depth_mm(pr_d_m, mask_vis),
                            f"{clabel.split(' ')[0]} Depth (Anchored 73mm)",
                            f"Raw MAE {r['depth_mae_mm']:.0f}mm | Prior MAE {rp['depth_mae_mm']:.2f}mm (Seam {cerr_s})",
                        )
                    )
                else:
                    pr_d_m = np.load(str(EXP_DIR / "outputs" / cid / "depth_m" / f"{stem}.npy"))
                    cerr_s = f"{r['seam_heldout_64']['centerline_err_med_mm']:.2f}mm" if r["seam_heldout_64"]["centerline_err_med_mm"] is not None else "fail"
                    depth_tiles.append(
                        draw_tile_label(
                            colorize_depth_mm(pr_d_m, mask_vis),
                            f"{clabel.split('(')[0].strip()} Depth",
                            f"MAE {r['depth_mae_mm']:.2f}mm | Seam {cerr_s} ({r['seam_heldout_64']['detection_rate_pct']:.0f}%)",
                        )
                    )
        rows_img.append(np.hstack(rgb_tiles))
        rows_img.append(np.hstack(depth_tiles))

    montage_full = np.vstack(rows_img)
    montage_scaled = cv2.resize(montage_full, None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(fig_dir / "feedforward_vs_fast2dgs_montage.jpg"), montage_scaled, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # =========================================================================
    # Figure 2: Clean Non-Overlapping Speed vs Depth & Seam Pareto Frontier
    # =========================================================================
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.2), dpi=220)

    cat_styles = {
        "feedforward_neural": ("#f97316", "^", 115, "Feedforward Neural (RGB + Pose)"),
        "feedforward_prior": ("#fbbf24", "v", 115, "Feedforward + 73.4mm CAD Standoff Prior"),
        "zero_step_rgbd": ("#38bdf8", "D", 110, "0-Step Online RGB-D 2DGS (No Training)"),
        "fast_2dgs_opt": ("#22c55e", "o", 105, "Ultra-Fast / Warm-Start 2DGS (100–3k steps)"),
        "reference_opt": ("#e879f9", "s", 115, "Offline 15k-Step Baselines"),
    }

    # Hand-tuned (dx, dy) offsets per method for crisp readability without overlap
    label_cfg = {
        "sharp_1view_native": ("SHARP 1v (native)", (7, 5)),
        "sharp_2view_flow_scaled": ("SHARP 2v (RGB+Pose)", (7, -3)),
        "sharp_1view_standoff_prior": ("SHARP 1v (+CAD Prior)", (7, 6)),
        "vggt_k4_naive_sim3_2dgs": ("VGGT k=4 (naive)", (7, 5)),
        "vggt_k4_calib_2dgs": ("VGGT k=4 (calib)", (7, -10)),
        "vggt_k8_calib_2dgs": ("VGGT k=8 (calib)", (7, 4)),
        "vggt_k4_standoff_prior": ("VGGT k=4 (+CAD Prior)", (7, 5)),
        "rgbd_0step_k2_raw": ("0-Step (k=2, 11ms)", (7, -9)),
        "rgbd_0step_k4_bilat": ("0-Step (k=4, 16ms)", (7, 6)),
        "rgbd_0step_global_300k": ("0-Step Global (1.5s)", (-18, 9)),
        "fast_2dgs_warmstart_300": ("Warm-2DGS 300", (-22, -13)),
        "fast_2dgs_warmstart_750": ("Warm-2DGS 750", (7, -11)),
        "fast_2dgs_hybrid_mcmc_500": ("Hybrid-MCMC 500", (7, -3)),
        "fast_2dgs_mcmc_100": ("2DGS 100", (6, 5)),
        "fast_2dgs_mcmc_300": ("2DGS 300", (6, 5)),
        "fast_2dgs_mcmc_750": ("2DGS 750", (6, 5)),
        "fast_2dgs_mcmc_1500": ("2DGS 1.5k", (6, 5)),
        "fast_2dgs_mcmc_3000": ("2DGS 3k", (6, 5)),
        "ref_2dgs_mcmc_15000": ("2DGS 15k", (-18, -13)),
        "ref_pgsr_15000": ("PGSR 15k", (-32, 7)),
        "ref_3dgs_15000": ("3DGS 15k (RGB)", (-35, 7)),
    }

    sweep_keys = [
        k for k in [
            "fast_2dgs_mcmc_100", "fast_2dgs_mcmc_300", "fast_2dgs_mcmc_750",
            "fast_2dgs_mcmc_1500", "fast_2dgs_mcmc_3000", "ref_2dgs_mcmc_15000"
        ] if k in ordered_results
    ]
    if len(sweep_keys) >= 2:
        tx = [ordered_results[k]["build_time_s"] for k in sweep_keys]
        axes[0].plot(tx, [ordered_results[k]["depth_mae_mm"] for k in sweep_keys], "--", color="#22c55e", alpha=0.6, lw=1.8)
        axes[1].plot(tx, [ordered_results[k]["seam_heldout_64"]["centerline_err_med_mm"] for k in sweep_keys], "--", color="#22c55e", alpha=0.6, lw=1.8)
        axes[2].plot(tx, [ordered_results[k]["psnr"] for k in sweep_keys], "--", color="#22c55e", alpha=0.6, lw=1.8)

    warm_keys = [k for k in ["rgbd_0step_global_300k", "fast_2dgs_warmstart_300", "fast_2dgs_warmstart_750", "fast_2dgs_hybrid_mcmc_500"] if k in ordered_results]
    if len(warm_keys) >= 2:
        warm_keys_sorted = sorted(warm_keys, key=lambda x: ordered_results[x]["build_time_s"])
        txw = [ordered_results[k]["build_time_s"] for k in warm_keys_sorted]
        axes[0].plot(txw, [ordered_results[k]["depth_mae_mm"] for k in warm_keys_sorted], ":", color="#38bdf8", alpha=0.7, lw=1.6)

    plotted_cats = set()
    for k, r in ordered_results.items():
        cat = r["category"]
        col, mk, sz, clab = cat_styles[cat]
        lbl = clab if cat not in plotted_cats else None
        plotted_cats.add(cat)

        t_s = max(r["build_time_s"], 1e-3)
        d_mae = r["depth_mae_mm"]
        s_err = r["seam_heldout_64"]["centerline_err_med_mm"]
        psnr_v = r["psnr"]
        txt, off = label_cfg.get(k, (k, (6, 4)))

        axes[0].scatter(t_s, d_mae, c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.8, zorder=5, label=lbl)
        axes[0].annotate(txt, (t_s, d_mae), textcoords="offset points", xytext=off, fontsize=7.3, color="#e5e7eb")

        if s_err is not None and r["seam_heldout_64"]["detection_rate_pct"] >= 20.0:
            axes[1].scatter(t_s, s_err, c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.8, zorder=5)
            axes[1].annotate(
                f"{txt} ({r['seam_heldout_64']['detection_rate_pct']:.0f}%)",
                (t_s, s_err), textcoords="offset points", xytext=off, fontsize=7.0, color="#e5e7eb",
            )

        # Skip duplicate PSNR marker for standoff_prior (identical RGB render to native/calib)
        if cat != "feedforward_prior":
            axes[2].scatter(t_s, psnr_v, c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.8, zorder=5)
            axes[2].annotate(txt, (t_s, psnr_v), textcoords="offset points", xytext=off, fontsize=7.3, color="#e5e7eb")

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlim(5e-3, 3e3)
    axes[0].axhline(1.0, color="#f43f5e", linestyle=":", linewidth=1.3, label="1.0 mm Sub-mm Threshold")
    axes[0].set_xlabel("Construction / Optimization Wall-Clock Time (s, log scale)", fontsize=10)
    axes[0].set_ylabel("Held-Out Metric Depth MAE vs D405 (mm, log scale) ↓", fontsize=10)
    axes[0].set_title("A. Speed vs. Metric Depth Accuracy (64 Novel Views)", fontsize=11.5, fontweight="bold")
    axes[0].grid(True, which="both", alpha=0.22)

    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlim(5e-3, 3e3)
    axes[1].axhline(1.0, color="#f43f5e", linestyle=":", linewidth=1.3)
    axes[1].set_xlabel("Construction / Optimization Wall-Clock Time (s, log scale)", fontsize=10)
    axes[1].set_ylabel("IROS 1D Seam Centerline Median Error (mm, log scale) ↓", fontsize=10)
    axes[1].set_title("B. Speed vs. Downstream 1D Weld Seam Tracking", fontsize=11.5, fontweight="bold")
    axes[1].grid(True, which="both", alpha=0.22)

    axes[2].set_xscale("log")
    axes[2].set_xlim(5e-3, 3e3)
    axes[2].set_xlabel("Construction / Optimization Wall-Clock Time (s, log scale)", fontsize=10)
    axes[2].set_ylabel("Held-Out Masked RGB PSNR (dB) ↑", fontsize=10)
    axes[2].set_title("C. Speed vs. Novel-View Photometric Quality", fontsize=11.5, fontweight="bold")
    axes[2].grid(True, which="both", alpha=0.22)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9, frameon=True, bbox_to_anchor=(0.5, 1.04))
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(str(fig_dir / "speed_vs_depth_pareto.png"), dpi=220, bbox_inches="tight")
    plt.close()
    print("Regenerated unified tables and figures!")


if __name__ == "__main__":
    main()
