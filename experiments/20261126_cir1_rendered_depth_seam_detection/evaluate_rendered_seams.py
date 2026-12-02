#!/usr/bin/env python3
"""
evaluate_rendered_seams.py

Quantitative evaluation of running the unmodified IROS 2026 paper 1D weld seam detector
(doc/papers/seam_tracking_system/seam_signal_processor.py) on rendered metric depth maps
from 3DGS / 2DGS / PGSR / SunFaded vs. raw Intel RealSense D405 depth on cir1 (1,016 frames).

Computes (both across all 1,016 frames and on the 64 held-out test views):
  - Detection rate (%)
  - Median detected seam width (mm) & width MAE vs D405 (mm)
  - Median RANSAC inlier count
  - Centerline lateral error agreement vs D405: Median, MAE, P95 (mm)
  - Recovery rate on the frames where raw D405 failed to detect a seam
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VIEWER_CIR1 = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"

METHODS = [
    ("pgsr", "PGSR (Unbiased Ray-Plane)"),
    ("2dgs_mcmc", "2DGS-MCMC (Mean / ED)"),
    ("2dgs_mcmc_median", "2DGS-MCMC (Median)"),
    ("pgsr_mean", "PGSR (Mean, Gaussian-Center)"),
    ("fused", "3DGS · Fused (No Depth Sup.)"),
    ("orig", "3DGS · Original (Bad Poses)"),
    ("sunfaded", "SunFaded (Neural Active-Light)"),
]


def compute_stats(indices, gt_list, method_list):
    n_total = len(indices)
    gt_ok_flags = [("error_center_mm" in gt_list[i]) for i in indices]
    gt_failed_idx = [i for i, ok in zip(indices, gt_ok_flags) if not ok]

    ok_items = [method_list[i] for i in indices if method_list[i] is not None]
    n_det = len(ok_items)
    widths = [x["w_mm"] for x in ok_items if x["w_mm"] > 0]
    inliers = [x["n"] for x in ok_items]

    err_diffs, width_diffs = [], []
    for i in indices:
        g, m = gt_list[i], method_list[i]
        if "error_center_mm" in g and m is not None:
            err_diffs.append(abs(m["err_mm"] - g["error_center_mm"]))
            if g.get("seam_width_mm", 0) > 0 and m.get("w_mm", 0) > 0:
                width_diffs.append(abs(m["w_mm"] - g["seam_width_mm"]))

    recovered = sum(1 for i in gt_failed_idx if method_list[i] is not None)
    return {
        "n_total": n_total,
        "n_detected": n_det,
        "detection_rate_pct": round(100.0 * n_det / n_total, 1),
        "median_width_mm": round(float(np.median(widths)), 2) if widths else None,
        "median_inliers": int(np.median(inliers)) if inliers else 0,
        "centerline_err_med_mm": round(float(np.median(err_diffs)), 2) if err_diffs else None,
        "centerline_err_mae_mm": round(float(np.mean(err_diffs)), 2) if err_diffs else None,
        "centerline_err_p95_mm": round(float(np.percentile(err_diffs, 95)), 2) if err_diffs else None,
        "width_mae_mm": round(float(np.mean(width_diffs)), 2) if width_diffs else None,
        "d405_failed_total": len(gt_failed_idx),
        "d405_failed_recovered": recovered,
        "d405_recovery_pct": round(100.0 * recovered / len(gt_failed_idx), 1) if gt_failed_idx else None,
    }


def main():
    scene = json.loads((VIEWER_CIR1 / "scene_data.json").read_text())
    gt = json.loads((VIEWER_CIR1 / "paper_seam_detections.json").read_text())
    ms = json.loads((VIEWER_CIR1 / "method_seams.json").read_text())

    all_idx = list(range(len(scene["frames"])))
    val_idx = [i for i, f in enumerate(scene["frames"]) if f.get("is_val")]

    gt_all_ok = [gt[i] for i in all_idx if "error_center_mm" in gt[i]]
    gt_val_ok = [gt[i] for i in val_idx if "error_center_mm" in gt[i]]

    summary = {
        "gt_d405": {
            "all_1016": {
                "n_total": len(all_idx),
                "n_detected": len(gt_all_ok),
                "detection_rate_pct": round(100.0 * len(gt_all_ok) / len(all_idx), 1),
                "median_width_mm": round(float(np.median([x["seam_width_mm"] for x in gt_all_ok])), 2),
                "median_inliers": int(np.median([x["n_inliers"] for x in gt_all_ok])),
            },
            "heldout_64": {
                "n_total": len(val_idx),
                "n_detected": len(gt_val_ok),
                "detection_rate_pct": round(100.0 * len(gt_val_ok) / len(val_idx), 1),
                "median_width_mm": round(float(np.median([x["seam_width_mm"] for x in gt_val_ok])), 2),
                "median_inliers": int(np.median([x["n_inliers"] for x in gt_val_ok])),
            },
        },
        "methods": {},
    }

    print("=== ALL 1,016 FRAMES ===")
    g0 = summary["gt_d405"]["all_1016"]
    print(f"GT D405 (raw)               : {g0['n_detected']:4d}/1016 ({g0['detection_rate_pct']:4.1f}%) | w={g0['median_width_mm']:5.2f} mm | inl={g0['median_inliers']:3d}")
    for key, label in METHODS:
        s_all = compute_stats(all_idx, gt, ms[key])
        s_val = compute_stats(val_idx, gt, ms[key])
        summary["methods"][key] = {"label": label, "all_1016": s_all, "heldout_64": s_val}
        print(
            f"{label:28s}: {s_all['n_detected']:4d}/1016 ({s_all['detection_rate_pct']:4.1f}%) | "
            f"w={str(s_all['median_width_mm']):>5s} mm | inl={s_all['median_inliers']:3d} | "
            f"medΔ={str(s_all['centerline_err_med_mm']):>5s} | P95Δ={str(s_all['centerline_err_p95_mm']):>5s} | "
            f"recov={s_all['d405_failed_recovered']:2d}/{s_all['d405_failed_total']}"
        )

    print("\n=== HELD-OUT 64 VIEWS (every 16th frame, never trained on) ===")
    gv = summary["gt_d405"]["heldout_64"]
    print(f"GT D405 (raw)               : {gv['n_detected']:4d}/  64 ({gv['detection_rate_pct']:4.1f}%) | w={gv['median_width_mm']:5.2f} mm | inl={gv['median_inliers']:3d}")
    for key, label in METHODS:
        sv = summary["methods"][key]["heldout_64"]
        print(
            f"{label:28s}: {sv['n_detected']:4d}/  64 ({sv['detection_rate_pct']:4.1f}%) | "
            f"w={str(sv['median_width_mm']):>5s} mm | inl={sv['median_inliers']:3d} | "
            f"medΔ={str(sv['centerline_err_med_mm']):>5s} | P95Δ={str(sv['centerline_err_p95_mm']):>5s}"
        )

    (HERE / "results_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {HERE / 'results_summary.json'}")


if __name__ == "__main__":
    main()
