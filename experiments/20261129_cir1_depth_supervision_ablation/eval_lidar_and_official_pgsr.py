#!/usr/bin/env python3
"""
eval_lidar_and_official_pgsr.py

Evaluates the 3 newly trained runs using the EXACT same held-out 64-view photometric,
metric surface accuracy (vs D405 x 0.9725), and 1,014-frame / 64-val-frame V0 & V4
3D Weld-Plane Oracle seam metrics as `evaluate_ablation_matrix.py`:
  1. `pgsr_official_no_depth` — Bug-fixed Official PGSR without depth supervision (λ=0)
  2. `3dgs_lidar_l5`          — Vanilla 3DGS + LiDAR init & LiDAR depth supervision (ZERO D405)
  3. `pgsr_official_lidar_l5` — Bug-fixed Official PGSR + LiDAR init & LiDAR depth supervision (ZERO D405)

Also generates `figures/lidar_and_official_pgsr_comparison.jpg` comparing RGB + Turbo Depth
across Buggy PGSR (λ=0), Official PGSR (λ=0), 3DGS + LiDAR, Official PGSR + LiDAR, and D405-supervised models.
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
TAXONOMY_EXP = ROOT / "experiments/20261127_cir1_seam_failure_taxonomy"
VIEWER_OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
DATA_D405 = METHODS_EXP / "data/cir1_fused"
DATA_LIDAR = HERE / "data/cir1_lidar"
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"

for p in (str(HERE), str(TAXONOMY_EXP), f"{GSPLAT_ROOT}/examples", GSPLAT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

from datasets.colmap import Parser  # noqa: E402
from evaluate_ablation_matrix import (  # noqa: E402
    colorize_depth_mm,
    grad95,
    hp_std,
    run_seams_on_gsplat,
    score_seams_vs_oracle,
    ssim_map,
)
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity  # noqa: E402


def eval_rgb_dir(rdir: Path, val_names: list, eval_mask: np.ndarray, lp_metric):
    P, S, L, G, T = [], [], [], [], []
    rgb_samples = {}
    for k, n in enumerate(val_names):
        gt = cv2.imread(str(DATA_D405 / "images" / n)).astype(np.float64) / 255.0
        pr = cv2.imread(str(rdir / n)).astype(np.float64) / 255.0
        if k in (10, 30, 50):
            rgb_samples[k] = (pr * 255.0).astype(np.uint8)

        P.append(10.0 * np.log10(1.0 / np.mean((gt - pr)[eval_mask] ** 2)))
        S.append(np.mean([ssim_map(gt[..., c_i], pr[..., c_i])[eval_mask].mean() for c_i in range(3)]))
        pr_l = np.where(eval_mask[..., None], pr, gt)
        to_t = lambda x: torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)[None].float()
        L.append(lp_metric(to_t(pr_l), to_t(gt)).item())
        gg, gp = gt.mean(-1), pr.mean(-1)
        G.append(grad95(gp, eval_mask) / grad95(gg, eval_mask))
        T.append(hp_std(gp, eval_mask) / hp_std(gg, eval_mask))

    return {
        "psnr": round(float(np.mean(P)), 2),
        "ssim": round(float(np.mean(S)), 4),
        "lpips": round(float(np.mean(L)), 3),
        "sharpness": round(float(np.median(G)), 2),
        "texture": round(float(np.median(T)), 2),
    }, rgb_samples


def main():
    depth_scale = float((METHODS_EXP / "depth_scale.txt").read_text().strip())
    scale_m_per_u16 = 1e-4 * depth_scale
    z_from_m = 10.0 / depth_scale

    scene_json = json.loads((VIEWER_OUT / "scene_data.json").read_text())
    intr, frames = scene_json["intrinsics"], scene_json["frames"]
    audit = json.loads((TAXONOMY_EXP / "per_frame_audit.json").read_text())

    raw_mask = cv2.imread(str(DATA_D405 / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
    eval_mask = cv2.erode(raw_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

    split = json.loads((DATA_D405 / "split.json").read_text())
    val_names = [f"{s}.png" for s in split["test"]]
    lp_metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)

    pgsr_new = json.loads((HERE / "results/pgsr_official_and_lidar_eval.json").read_text())
    out_summary = {}
    rgb_tiles, dep_tiles = {}, {}

    # 1. gsplat (3DGS & 2DGS) + LiDAR Depth Supervision (+/- Simple Raw Cosine Normal Prior)
    parser_lid = Parser(data_dir=str(DATA_LIDAR), factor=1, normalize=True, test_every=16)
    metric_m_lid = float(np.cbrt(np.linalg.det(np.linalg.inv(parser_lid.transform)[:3, :3])))
    gsplat_lidar_jobs = [
        ("3dgs_lidar_l5", "3dgs", "3DGS", "LiDAR (λ=5)", "3DGS · +LiDAR Depth (λ=5, no RGB-D)",
         HERE / "results/3dgs_lidar_l5/ckpts/ckpt_14999_rank0.pt", HERE / "results/3dgs_lidar_l5/eval_iter_15000/renders"),
        ("3dgs_lidar_simple_yoso", "3dgs", "3DGS", "LiDAR + RawNormal (YOSO)", "3DGS · +LiDAR + Simple Normal (YOSO)",
         HERE / "results/3dgs_lidar_simple_yoso/ckpts/ckpt_14999_rank0.pt", HERE / "results/3dgs_lidar_simple_yoso/eval_iter_15000/renders"),
        ("2dgs_lidar_l5", "2dgs", "2DGS", "LiDAR (λ=5)", "2DGS · +LiDAR Depth (λ=5, no RGB-D)",
         HERE / "results/2dgs_lidar_l5/ckpts/ckpt_29999.pt", HERE / "results/2dgs_lidar_l5/eval_iter_30000/renders"),
        ("2dgs_lidar_simple_yoso", "2dgs", "2DGS", "LiDAR + RawNormal (YOSO)", "2DGS · +LiDAR + Simple Normal (YOSO)",
         HERE / "results/2dgs_lidar_simple_yoso/ckpts/ckpt_29999.pt", HERE / "results/2dgs_lidar_simple_yoso/eval_iter_30000/renders"),
    ]
    prev_summary_path = HERE / "results/lidar_and_official_pgsr_summary.json"
    prev_summary = json.loads(prev_summary_path.read_text()) if prev_summary_path.exists() else {}

    for cid, kind, fam, dsup, label, ckpt_p, rdir_p in gsplat_lidar_jobs:
        if not ckpt_p.exists() or not rdir_p.exists():
            continue
        if cid in prev_summary:
            out_summary[cid] = prev_summary[cid]
            continue
        phot, rgb_s = eval_rgb_dir(rdir_p, val_names, eval_mask, lp_metric)
        v0, v4, val_d_mm, n_prim = run_seams_on_gsplat(
            kind, ckpt_p, parser_lid, metric_m_lid, frames, intr, z_from_m, raw_mask
        )
        d_errs = []
        dep_tiles[cid] = {}
        for k, n in enumerate(val_names):
            gt_m = cv2.imread(str(DATA_D405 / "depth" / n), cv2.IMREAD_UNCHANGED).astype(np.float64) * scale_m_per_u16
            ok = eval_mask & (gt_m > 0.04) & (gt_m < 0.18)
            d_pred_mm = val_d_mm[n]
            d_errs.append(float(np.abs(d_pred_mm[ok] - gt_m[ok] * 1000.0).mean()))
            if k in (10, 30, 50):
                dep_tiles[cid][k] = colorize_depth_mm(d_pred_mm)
        rgb_tiles[cid] = rgb_s
        out_summary[cid] = {
            "label": label,
            "family": fam,
            "depth_sup": dsup,
            **phot,
            "depth_mae_mm": round(float(np.mean(d_errs)), 2),
            "num_primitives": n_prim,
            "seam_v0": score_seams_vs_oracle(v0, audit),
            "seam_v4": score_seams_vs_oracle(v4, audit),
        }

    # 2. Bug-Fixed Official PGSR (λ=0) and Official PGSR + LiDAR Depth (λ=5)
    pgsr_meta = [
        ("pgsr_official_no_depth", "PGSR (Official) · RGB-only (λ=0)", "No (λ=0)"),
        ("pgsr_official_lidar_l5", "PGSR (Official) · +LiDAR Depth (λ=5, Baseline)", "LiDAR (λ=5)"),
        ("pgsr_lidar_i1_glare", "PGSR + LiDAR + Idea 1 (Glare-Masked LNCC)", "LiDAR + GlareMask"),
        ("pgsr_lidar_i2_mono", "PGSR + LiDAR + Idea 2 (YOSO-Normal Prior)", "LiDAR + MonoNormal"),
        ("pgsr_lidar_i3_nfps", "PGSR + LiDAR + Idea 3 (Near-Field LED PS)", "LiDAR + NearField-PS"),
        ("pgsr_lidar_i123_all", "PGSR + LiDAR + Ideas 1+2+3 Combined", "LiDAR + All 3"),
        ("pgsr_lidar_simple_yoso", "PGSR + LiDAR + Simple Raw Cosine Normal (YOSO)", "LiDAR + RawNormal (YOSO)"),
        ("pgsr_lidar_simple_stablenormal", "PGSR + LiDAR + Simple Raw Cosine Normal (StableNormal)", "LiDAR + RawNormal (StableNormal)"),
        ("pgsr_official_d405_l20", "PGSR (Official) · +D405 Depth (λ=20)", "D405 Stereo (λ=20)"),
    ]
    for cid, label, dsup in pgsr_meta:
        if cid not in pgsr_new:
            continue
        mdir = HERE / "results" / cid / "eval_iter_15000"
        phot, rgb_s = eval_rgb_dir(mdir / "renders", val_names, eval_mask, lp_metric)
        d_errs = []
        dep_tiles[cid] = {}
        for k, n in enumerate(val_names):
            stem = Path(n).stem
            d_pred_mm = np.load(str(mdir / "val_depths_mm" / f"{stem}.npy"))
            gt_m = cv2.imread(str(DATA_D405 / "depth" / n), cv2.IMREAD_UNCHANGED).astype(np.float64) * scale_m_per_u16
            ok = eval_mask & (gt_m > 0.04) & (gt_m < 0.18) & (d_pred_mm > 5.0)
            if np.any(ok):
                d_errs.append(float(np.abs(d_pred_mm[ok] - gt_m[ok] * 1000.0).mean()))
            if k in (10, 30, 50):
                dep_tiles[cid][k] = colorize_depth_mm(d_pred_mm)
        rgb_tiles[cid] = rgb_s
        out_summary[cid] = {
            "label": label,
            "family": "PGSR",
            "depth_sup": dsup,
            **phot,
            "depth_mae_mm": round(float(np.mean(d_errs)), 2) if d_errs else None,
            "num_primitives": pgsr_new[cid]["num_primitives"],
            "seam_v0": score_seams_vs_oracle(pgsr_new[cid]["v0"], audit),
            "seam_v4": score_seams_vs_oracle(pgsr_new[cid]["v4"], audit),
        }

    for cid, e in out_summary.items():
        v0, v4 = e["seam_v0"], e["seam_v4"]
        print(
            f"{cid:24s} | PSNR={e['psnr']:5.2f} | SSIM={e['ssim']:.3f} | LPIPS={e['lpips']:.3f} | "
            f"Tex={e['texture']:.2f} | DepthMAE={e['depth_mae_mm']:6.2f}mm | "
            f"V0={v0['recall_fov_pct']:5.1f}% (val {v0['recall_val64_pct']:4.1f}%, med {v0['med_err_roi_mm']}mm) | "
            f"V4={v4['recall_fov_pct']:5.1f}% (med {v4['med_err_fov_mm']}mm)"
        )

    (HERE / "results/lidar_and_official_pgsr_summary.json").write_text(json.dumps(out_summary, indent=2))

    # Build comparison montage for held-out view k=10 & k=50
    cols = [
        c for c in [
            "pgsr_official_lidar_l5",
            "pgsr_lidar_i1_glare",
            "pgsr_lidar_i2_mono",
            "pgsr_lidar_i3_nfps",
            "pgsr_lidar_i123_all",
        ] if c in rgb_tiles
    ]
    rows_img = []
    for k in (10, 50):
        gt_bgr = cv2.imread(str(DATA_D405 / "images" / val_names[k]))
        gt_d_mm = cv2.imread(str(DATA_D405 / "depth" / val_names[k]), cv2.IMREAD_UNCHANGED).astype(np.float32) * scale_m_per_u16 * 1000.0
        gt_dep_bgr = colorize_depth_mm(np.where(gt_d_mm > 5.0, gt_d_mm, np.nan))

        # Also visualize projected sparse LiDAR depth (dilated 5x5 for visibility!)
        lid_d_mm = cv2.imread(str(DATA_LIDAR / "depth" / val_names[k]), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.1
        lid_vis = cv2.dilate(lid_d_mm, np.ones((7, 7), np.uint8))
        lid_dep_bgr = colorize_depth_mm(np.where(lid_vis > 5.0, lid_vis, np.nan))

        r_row = [
            cv2.putText(gt_bgr.copy(), f"GT RGB (#{k})", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2),
            cv2.putText(lid_dep_bgr.copy(), f"Sparse LiDAR Input (#{k})", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2),
        ]
        d_row = [
            cv2.putText(gt_dep_bgr.copy(), f"GT D405 Depth (#{k})", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2),
            cv2.putText(lid_dep_bgr.copy(), "LiDAR Depth (55-95mm)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2),
        ]
        for c in cols:
            r_row.append(cv2.putText(rgb_tiles[c][k].copy(), f"{c} RGB", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2))
            d_row.append(cv2.putText(dep_tiles[c][k].copy(), f"{c} Depth", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2))
        rows_img.append(np.hstack(r_row))
        rows_img.append(np.hstack(d_row))

    if rows_img:
        canvas = np.vstack(rows_img)
        cv2.imwrite(
            str(HERE / "figures/rgbd_free_push_comparison.jpg"),
            cv2.resize(canvas, None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA),
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )
    print("Saved results/lidar_and_official_pgsr_summary.json and figures/rgbd_free_push_comparison.jpg")


if __name__ == "__main__":
    main()
