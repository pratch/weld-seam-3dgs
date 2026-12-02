#!/usr/bin/env python3
"""
eval_utils.py — Unified evaluation protocol for Experiment 2 (20261127_cir1_feedforward_3dgs_depth).

Strictly matches:
  1. Photometric & Depth protocol of `experiments/20261125_cir1_fusedpose_methods/evaluate_all.py`:
     - 64 held-out views from `data/cir1_fused/split.json["test"]` (every 16th frame, never trained/fed as input).
     - Full robot chassis mask (`mask_robot_undistorted.png`, eroded 9x9).
     - PSNR, SSIM (11x11 Gaussian blur sigma=1.5), LPIPS (AlexNet, normalize=True, GT outside mask),
       Sharpness (median p95 Sobel ratio), Texture (median high-pass std ratio).
     - Metric Depth MAE (mm), MedAE (mm), P95 (mm), and Median-Scale-Aligned Depth MAE (mm)
       vs `D405 * 0.972456 * 1e-4` on `mask & (gt_m > 0.04) & (gt_m < 0.18)`.
  2. Downstream IROS 2026 1D Weld Seam Detection protocol (`FastPaperSeamDetector` from `export_method_seams.py`
     and stats from `evaluate_rendered_seams.py`):
     - Unmodified paper detector (`z_min=0.7, z_max=1.0` in 10x-m units, no chassis mask, deg-2 Vandermonde
       detrend, adaptive Gaussian matched filter, 2D RANSAC + TLS) evaluated per held-out view (`update_plane_every=1`
       since held-out views are 16 frames / ~11 cm apart along the curved vessel) and compared against
       `viewer_export/paper_seam_detections.json`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
ROOT = EXP_DIR.parents[1]

FUSED_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
DATA_DIR = FUSED_EXP / "data/cir1_fused"
VIEWER_CIR1 = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"

sys.path.insert(0, str(FUSED_EXP))
from export_method_seams import FastPaperSeamDetector  # noqa: E402


def load_eval_context():
    split = json.loads((DATA_DIR / "split.json").read_text())
    meta = json.loads((DATA_DIR / "transforms.json").read_text())
    depth_scale = float((FUSED_EXP / "depth_scale.txt").read_text().strip())
    scale_m_per_unit = 1e-4 * depth_scale
    z_from_m = 10.0 / depth_scale

    raw_mask = cv2.imread(str(DATA_DIR / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE)
    mask_eroded = cv2.erode((raw_mask > 128).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    mask_raw = raw_mask > 128

    scene_data = json.loads((VIEWER_CIR1 / "scene_data.json").read_text())
    gt_seams_all = json.loads((VIEWER_CIR1 / "paper_seam_detections.json").read_text())
    val_indices = [i for i, f in enumerate(scene_data["frames"]) if f.get("is_val")]
    assert len(val_indices) == len(split["test"]) == 64

    K = np.array([
        [float(meta["fl_x"]), 0.0, float(meta["cx"])],
        [0.0, float(meta["fl_y"]), float(meta["cy"])],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)

    return {
        "split": split,
        "meta": meta,
        "frames": meta["frames"],
        "test_stems": split["test"],
        "test_names": [f"{s}.png" for s in split["test"]],
        "depth_scale": depth_scale,
        "scale_m_per_unit": scale_m_per_unit,
        "z_from_m": z_from_m,
        "mask_eroded": mask_eroded,
        "mask_raw": mask_raw,
        "K": K,
        "w": int(meta["w"]),
        "h": int(meta["h"]),
        "intr": scene_data["intrinsics"],
        "gt_seams_all": gt_seams_all,
        "val_indices": val_indices,
    }


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    f = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    m1, m2 = f(a), f(b)
    s1, s2, s12 = f(a * a) - m1 ** 2, f(b * b) - m2 ** 2, f(a * b) - m1 * m2
    return ((2 * m1 * m2 + C1) * (2 * s12 + C2)) / ((m1 ** 2 + m2 ** 2 + C1) * (s1 + s2 + C2))


def grad95(g: np.ndarray, m: np.ndarray) -> float:
    return float(np.percentile(np.hypot(cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1))[m], 95))


def hp_std(g: np.ndarray, m: np.ndarray) -> float:
    return float((g - cv2.GaussianBlur(g, (0, 0), 3))[m].std())


_LPIPS_MODEL = None


def get_lpips(device: str = "cuda"):
    global _LPIPS_MODEL
    if _LPIPS_MODEL is None:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        _LPIPS_MODEL = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device).eval()
    return _LPIPS_MODEL


@torch.no_grad()
def evaluate_method_outputs(
    method_id: str,
    label: str,
    renders_dir: Path,
    depth_dir: Path,
    ctx: dict,
    build_time_s: Optional[float] = None,
    render_fps: Optional[float] = None,
    num_primitives: Optional[int] = None,
    category: str = "feedforward",
    notes: str = "",
    device: str = "cuda",
) -> dict:
    """Evaluate saved BGR PNG renders and float32 meter `.npy` depths on the 64 held-out views."""
    m = ctx["mask_eroded"]
    scale_m = ctx["scale_m_per_unit"]
    z_from_m = ctx["z_from_m"]
    intr = ctx["intr"]
    lp = get_lpips(device)

    P, S, L, G, T = [], [], [], [], []
    depth_mae_list, depth_med_list, depth_p95_list, depth_aligned_mae_list = [], [], [], []
    scale_ratios = []
    valid_cov_list = []

    det = FastPaperSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"])
    # Held-out views are 16 frames (~11.2 cm) apart on a curved vessel, so estimate the local plane every view:
    det.update_plane_every = 1
    seam_preds = []

    for name in ctx["test_names"]:
        stem = Path(name).stem
        gt_bgr = cv2.imread(str(DATA_DIR / "images" / name)).astype(np.float64) / 255.0
        pr_bgr = cv2.imread(str(renders_dir / name)).astype(np.float64) / 255.0

        mse = float(np.mean((gt_bgr - pr_bgr)[m] ** 2))
        P.append(10.0 * np.log10(1.0 / max(mse, 1e-10)))
        S.append(float(np.mean([ssim_map(gt_bgr[..., c], pr_bgr[..., c])[m].mean() for c in range(3)])))

        pr_l = np.where(m[..., None], pr_bgr, gt_bgr)
        to_t = lambda x: torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)[None].float().to(device)
        L.append(float(lp(to_t(pr_l), to_t(gt_bgr)).item()))

        gg, gp = gt_bgr.mean(-1), pr_bgr.mean(-1)
        G.append(grad95(gp, m) / max(grad95(gg, m), 1e-8))
        T.append(hp_std(gp, m) / max(hp_std(gg, m), 1e-8))

        # Depth metrics
        d_pred = np.load(str(depth_dir / f"{stem}.npy")).astype(np.float64)
        d_gt = cv2.imread(str(DATA_DIR / "depth" / name), cv2.IMREAD_UNCHANGED).astype(np.float64) * scale_m
        ok_gt = m & (d_gt > 0.04) & (d_gt < 0.18)
        ok_pred = np.isfinite(d_pred) & (d_pred > 1e-4)
        valid_cov_list.append(float((ok_gt & ok_pred).sum() / max(ok_gt.sum(), 1)))

        # Where renderer left zero-alpha holes inside mask, fill with median valid predicted depth for fair MAE
        d_eval = d_pred.copy()
        if np.any(ok_pred & m):
            fill_val = float(np.median(d_eval[ok_pred & m]))
        elif np.any(ok_pred):
            fill_val = float(np.median(d_eval[ok_pred]))
        else:
            fill_val = 0.0
        d_eval[~ok_pred] = fill_val

        abs_err_mm = np.abs(d_eval[ok_gt] - d_gt[ok_gt]) * 1000.0
        depth_mae_list.append(float(abs_err_mm.mean()))
        depth_med_list.append(float(np.median(abs_err_mm)))
        depth_p95_list.append(float(np.percentile(abs_err_mm, 95)))

        med_pred = float(np.median(d_eval[ok_gt]))
        med_gt = float(np.median(d_gt[ok_gt]))
        if med_pred > 1e-6:
            s_align = med_gt / med_pred
            scale_ratios.append(s_align)
            depth_aligned_mae_list.append(float(np.abs(d_eval[ok_gt] * s_align - d_gt[ok_gt]).mean() * 1000.0))
        else:
            depth_aligned_mae_list.append(float("nan"))

        # Paper 1D Seam Detector on metric depth converted to paper 10x-m units
        d_for_seam = np.where(ok_pred, d_pred, np.nan)
        seam_preds.append(det.detect_from_paper_z(d_for_seam * z_from_m))

    # Seam statistics against GT D405 paper detections on the 64 held-out views
    gt_val = [ctx["gt_seams_all"][i] for i in ctx["val_indices"]]
    gt_ok_flags = [("error_center_mm" in g) for g in gt_val]
    gt_failed_local = [k for k, ok in enumerate(gt_ok_flags) if not ok]

    ok_items = [x for x in seam_preds if x is not None]
    n_det = len(ok_items)
    widths = [x["w_mm"] for x in ok_items if x["w_mm"] > 0]
    inliers = [x["n"] for x in ok_items]

    err_diffs, width_diffs = [], []
    for g, p in zip(gt_val, seam_preds):
        if "error_center_mm" in g and p is not None:
            err_diffs.append(abs(p["err_mm"] - g["error_center_mm"]))
            if g.get("seam_width_mm", 0) > 0 and p.get("w_mm", 0) > 0:
                width_diffs.append(abs(p["w_mm"] - g["seam_width_mm"]))
    recovered = sum(1 for k in gt_failed_local if seam_preds[k] is not None)

    seam_stats = {
        "n_total": 64,
        "n_detected": n_det,
        "detection_rate_pct": round(100.0 * n_det / 64.0, 1),
        "median_width_mm": round(float(np.median(widths)), 2) if widths else None,
        "median_inliers": int(np.median(inliers)) if inliers else 0,
        "centerline_err_med_mm": round(float(np.median(err_diffs)), 2) if err_diffs else None,
        "centerline_err_mae_mm": round(float(np.mean(err_diffs)), 2) if err_diffs else None,
        "centerline_err_p95_mm": round(float(np.percentile(err_diffs, 95)), 2) if err_diffs else None,
        "width_mae_mm": round(float(np.mean(width_diffs)), 2) if width_diffs else None,
        "d405_failed_total": len(gt_failed_local),
        "d405_failed_recovered": recovered,
    }

    res = {
        "method_id": method_id,
        "label": label,
        "category": category,
        "n_views": 64,
        "build_time_s": round(float(build_time_s), 3) if build_time_s is not None else None,
        "render_fps": round(float(render_fps), 1) if render_fps is not None else None,
        "num_primitives": int(num_primitives) if num_primitives is not None else None,
        "psnr": round(float(np.mean(P)), 2),
        "ssim": round(float(np.mean(S)), 4),
        "lpips": round(float(np.mean(L)), 3),
        "sharpness": round(float(np.median(G)), 3),
        "texture": round(float(np.median(T)), 3),
        "depth_mae_mm": round(float(np.mean(depth_mae_list)), 2),
        "depth_med_ae_mm": round(float(np.mean(depth_med_list)), 2),
        "depth_p95_mm": round(float(np.mean(depth_p95_list)), 2),
        "depth_scale_aligned_mae_mm": round(float(np.nanmean(depth_aligned_mae_list)), 2),
        "median_scale_ratio_gt_over_pred": round(float(np.median(scale_ratios)), 4) if scale_ratios else None,
        "depth_valid_coverage_pct": round(100.0 * float(np.mean(valid_cov_list)), 1),
        "seam_heldout_64": seam_stats,
        "notes": notes,
    }
    print(
        f"[{method_id:24s}] t={str(res['build_time_s']):>7s}s | PSNR={res['psnr']:5.2f} | SSIM={res['ssim']:.3f} | "
        f"DepthMAE={res['depth_mae_mm']:6.2f}mm (aligned={res['depth_scale_aligned_mae_mm']:5.2f}mm) | "
        f"SeamDet={seam_stats['detection_rate_pct']:5.1f}% | SeamMedErr={str(seam_stats['centerline_err_med_mm']):>5s}mm"
    )
    return res
