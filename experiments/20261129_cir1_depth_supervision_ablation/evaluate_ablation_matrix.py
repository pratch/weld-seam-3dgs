#!/usr/bin/env python3
"""
evaluate_ablation_matrix.py

Unified evaluation for the complete `(3DGS, 2DGS, PGSR) x (RGB-only vs +D405 Depth)`
ablation on `cir1_fused`:
  1. Held-out 64 novel views appearance & sharpness:
     PSNR, SSIM (11x11 Gaussian, inside eroded robot mask), LPIPS (AlexNet),
     Sharpness (p95 Sobel ratio vs GT), Texture (high-pass std ratio vs GT).
  2. Held-out 64 novel views metric surface accuracy:
     Depth MAE (mm) vs D405 x 0.9725 on valid masked pixels.
  3. Downstream 1D weld seam tracking accuracy vs the 3D Weld-Plane Oracle
     (`20261127_cir1_seam_failure_taxonomy/per_frame_audit.json`) on exact float32
     rendered depths across ALL 1,016 frames (1,014 in-FOV, 916 in-ROI) AND the
     64 held-out novel views, under both:
       - `V0`: Unmodified IROS 2026 paper detector (`z_min=0.70`, no mask, `min_inliers=2`)
       - `V4`: Fixed detector (`z_min=0.60`, robot mask, `edge=20`, `min_inliers=20` + jump gate)
  4. Saves `results_summary.json`, `results_table.md`, and `figures/ablation_rgb_depth_montage.jpg`.
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF3DGS = ROOT / "experiments/20261125_cir1_fused_pose_3dgs"
METHODS_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
TAXONOMY_EXP = ROOT / "experiments/20261127_cir1_seam_failure_taxonomy"
VIEWER_OUT = REF3DGS / "viewer_export"
DATA = METHODS_EXP / "data/cir1_fused"
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"

for p in (str(TAXONOMY_EXP), f"{GSPLAT_ROOT}/examples", GSPLAT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

from analyze_failures import ConfigurableSeamDetector  # noqa: E402
from datasets.colmap import Parser  # noqa: E402
from gsplat.rendering import rasterization, rasterization_2dgs  # noqa: E402
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity  # noqa: E402

D_MIN_MM, D_MAX_MM = 55.0, 95.0
INVALID_BGR = np.array([24, 16, 12], dtype=np.uint8)


def colorize_depth_mm(d_mm: np.ndarray) -> np.ndarray:
    valid = np.isfinite(d_mm) & (d_mm > 5.0)
    norm = np.clip((np.nan_to_num(d_mm, nan=0.0) - D_MIN_MM) / (D_MAX_MM - D_MIN_MM), 0.0, 1.0)
    bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    bgr[~valid] = INVALID_BGR
    return bgr


def ssim_map(a, b):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    f = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    m1, m2 = f(a), f(b)
    s1, s2, s12 = f(a * a) - m1 ** 2, f(b * b) - m2 ** 2, f(a * b) - m1 * m2
    return ((2 * m1 * m2 + C1) * (2 * s12 + C2)) / ((m1 ** 2 + m2 ** 2 + C1) * (s1 + s2 + C2))


def grad95(g, m):
    return np.percentile(np.hypot(cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1))[m], 95)


def hp_std(g, m):
    return (g - cv2.GaussianBlur(g, (0, 0), 3))[m].std()


def apply_v4_temporal_gate(outs, timestamps):
    filtered = []
    for idx_f, item in enumerate(outs):
        if item is None:
            filtered.append(None)
            continue
        nbrs = [
            outs[j]["err_mm"]
            for j in range(max(0, idx_f - 3), min(len(outs), idx_f + 4))
            if j != idx_f and outs[j] is not None and abs(timestamps[j] - timestamps[idx_f]) < 0.65
        ]
        if len(nbrs) >= 2 and abs(item["err_mm"] - float(np.median(nbrs))) > 12.0 and item["n"] < 65:
            filtered.append(None)
        else:
            filtered.append(item)
    return filtered


def score_seams_vs_oracle(dets, audit):
    in_fov = [i for i, a in enumerate(audit) if a["oracle"]["in_fov"]]
    in_roi = [i for i, a in enumerate(audit) if a["oracle"]["in_roi46"]]
    val_fov = [i for i in in_fov if a_is_val(audit, i)]

    ok_fov = [i for i in in_fov if dets[i] is not None and abs(dets[i]["err_mm"] - audit[i]["oracle"]["err_mm"]) <= 5.0]
    ok_roi = [i for i in in_roi if dets[i] is not None and abs(dets[i]["err_mm"] - audit[i]["oracle"]["err_mm"]) <= 5.0]
    ok_val = [i for i in val_fov if dets[i] is not None and abs(dets[i]["err_mm"] - audit[i]["oracle"]["err_mm"]) <= 5.0]

    errs_fov = [abs(dets[i]["err_mm"] - audit[i]["oracle"]["err_mm"]) for i in in_fov if dets[i] is not None]
    errs_roi = [abs(dets[i]["err_mm"] - audit[i]["oracle"]["err_mm"]) for i in in_roi if dets[i] is not None]
    errs_val = [abs(dets[i]["err_mm"] - audit[i]["oracle"]["err_mm"]) for i in val_fov if dets[i] is not None]

    return {
        "recall_fov_pct": round(100.0 * len(ok_fov) / len(in_fov), 1),
        "recall_fov_str": f"{len(ok_fov)}/{len(in_fov)}",
        "recall_roi_pct": round(100.0 * len(ok_roi) / len(in_roi), 1),
        "recall_val64_pct": round(100.0 * len(ok_val) / len(val_fov), 1),
        "recall_val64_str": f"{len(ok_val)}/{len(val_fov)}",
        "med_err_fov_mm": round(float(np.median(errs_fov)), 2) if errs_fov else None,
        "p95_err_fov_mm": round(float(np.percentile(errs_fov, 95)), 2) if errs_fov else None,
        "med_err_roi_mm": round(float(np.median(errs_roi)), 2) if errs_roi else None,
        "p95_err_roi_mm": round(float(np.percentile(errs_roi, 95)), 2) if errs_roi else None,
        "med_err_val64_mm": round(float(np.median(errs_val)), 2) if errs_val else None,
    }


def a_is_val(audit, i):
    return bool(audit[i].get("is_val", i % 16 == 0))


@torch.no_grad()
def run_seams_on_gsplat(kind: str, ckpt_path: Path, parser: Parser, metric_m: float, frames, intr, z_from_m: float, robot_mask: np.ndarray, use_median_2dgs: bool = False):
    # Load on CPU first and strip shN (only sh0 needed for depth rendering -> 5x lower VRAM!)
    s_cpu = torch.load(ckpt_path, map_location="cpu")["splats"]
    means = s_cpu["means"].cuda()
    quats = s_cpu["quats"].cuda()
    scales = torch.exp(s_cpu["scales"].cuda())
    opac = torch.sigmoid(s_cpu["opacities"].cuda())
    colors = s_cpu["sh0"].cuda()
    sh = 0
    del s_cpu
    idx_map = {n: i for i, n in enumerate(parser.image_names)}

    det_v0 = ConfigurableSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480)
    det_v4 = ConfigurableSeamDetector(
        intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480,
        z_min=0.60, fixed_edge_ignore=20, max_sigma=14.0, trim_nan_borders=True, min_inliers=20,
    )
    v0_outs, v4_outs = [], []
    val_depths_mm = {}

    for f in tqdm.tqdm(frames, desc=f"seam:{ckpt_path.parents[1].name}"):
        i = idx_map[f["file_name"]]
        c2w = torch.from_numpy(parser.camtoworlds[i]).float().cuda()[None]
        K = torch.from_numpy(parser.Ks_dict[parser.camera_ids[i]]).float().cuda()[None]
        if kind == "3dgs":
            r, _, _ = rasterization(
                means, quats, scales, opac, colors,
                torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh,
                render_mode="ED", near_plane=0.01, far_plane=10.0,
            )
            d_m = r[0, ..., 0].cpu().numpy() * metric_m
        else:
            res = rasterization_2dgs(
                means, quats, scales, opac, colors,
                torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh,
                render_mode="RGB+ED", near_plane=0.01, far_plane=10.0,
            )
            d_m = (res[5][0, ..., 0] if use_median_2dgs else res[0][0, ..., 3]).cpu().numpy() * metric_m

        if f["is_val"]:
            val_depths_mm[f["file_name"]] = d_m * 1000.0

        z_raw = np.where(d_m > 0.005, d_m * z_from_m, np.nan)
        # Match analyze_failures.py V4 foreground/background cliff gate (55.5–94.5 mm) + robot mask
        z_v4 = np.where(robot_mask & (d_m > 0.0555) & (d_m < 0.0945), d_m * z_from_m, np.nan)
        r0, _ = det_v0.detect_with_diag(z_raw)
        r4, _ = det_v4.detect_with_diag(z_v4)
        v0_outs.append({"err_mm": r0["err_mm"], "w_mm": r0["w_mm"], "n": r0["n"]} if r0 else None)
        v4_outs.append({"err_mm": r4["err_mm"], "w_mm": r4["w_mm"], "n": r4["n"]} if r4 else None)

    v4_outs = apply_v4_temporal_gate(v4_outs, [f["timestamp"] for f in frames])
    n_out = int(len(means))
    del colors, means, quats, scales, opac
    torch.cuda.empty_cache()
    return v0_outs, v4_outs, val_depths_mm, n_out


def main():
    parser = Parser(data_dir=str(DATA), factor=1, normalize=True, test_every=16)
    metric_m = float(np.cbrt(np.linalg.det(np.linalg.inv(parser.transform)[:3, :3])))
    depth_scale = float((METHODS_EXP / "depth_scale.txt").read_text().strip())
    scale_m_per_u16 = 1e-4 * depth_scale
    z_from_m = 10.0 / depth_scale

    scene_json = json.loads((VIEWER_OUT / "scene_data.json").read_text())
    intr, frames = scene_json["intrinsics"], scene_json["frames"]
    audit = json.loads((TAXONOMY_EXP / "per_frame_audit.json").read_text())

    raw_mask = cv2.imread(str(DATA / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
    eval_mask = cv2.erode(raw_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

    split = json.loads((DATA / "split.json").read_text())
    val_names = [f"{s}.png" for s in split["test"]]
    lp_metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)

    # 1. Baseline: Raw D405 RGB-D Sensor on V0 and V4 (with same robot mask on V4)
    print("\n=== Evaluating Raw D405 RGB-D Seam Baseline (V0 & V4) ===")
    det_d405_v0 = ConfigurableSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480)
    det_d405_v4 = ConfigurableSeamDetector(
        intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480,
        z_min=0.60, fixed_edge_ignore=20, max_sigma=14.0, trim_nan_borders=True, min_inliers=20,
    )
    d405_v0, d405_v4 = [], []
    for f in tqdm.tqdm(frames, desc="seam:gt_d405"):
        u16 = cv2.imread(str(DATA / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED)
        d_m = u16.astype(np.float32) * scale_m_per_u16
        z_raw = np.where(u16 > 0, d_m * z_from_m, np.nan)
        z_v4 = np.where(raw_mask & (u16 > 0) & (d_m > 0.0555) & (d_m < 0.0945), d_m * z_from_m, np.nan)
        r0, _ = det_d405_v0.detect_with_diag(z_raw)
        r4, _ = det_d405_v4.detect_with_diag(z_v4)
        d405_v0.append({"err_mm": r0["err_mm"], "w_mm": r0["w_mm"], "n": r0["n"]} if r0 else None)
        d405_v4.append({"err_mm": r4["err_mm"], "w_mm": r4["w_mm"], "n": r4["n"]} if r4 else None)
    d405_v4 = apply_v4_temporal_gate(d405_v4, [f["timestamp"] for f in frames])

    pgsr_seams_path = HERE / "results/pgsr_seams_float32.json"
    pgsr_seams = json.loads(pgsr_seams_path.read_text()) if pgsr_seams_path.exists() else {}

    CELLS = [
        # id, family, depth_sup, label, render_kind, render_loc, ckpt_or_summary
        (
            "3dgs_l0", "3DGS", "No (λ=0)", "3DGS · RGB-only (λ=0)",
            "canvas", REF3DGS / "results/D2_fused_und_robotmask/renders",
            ("3dgs", REF3DGS / "results/D2_fused_und_robotmask/ckpts/ckpt_14999_rank0.pt"),
        ),
        (
            "3dgs_l2", "3DGS", "Yes (λ=2)", "3DGS · +D405 Depth (λ=2)",
            "named", HERE / "results/3dgs_depth_l2/eval_iter_15000/renders",
            ("3dgs", HERE / "results/3dgs_depth_l2/ckpts/ckpt_14999_rank0.pt"),
        ),
        (
            "3dgs_l20", "3DGS", "Yes (λ=20)", "3DGS · +D405 Depth (λ=20)",
            "named", HERE / "results/3dgs_depth_l20/eval_iter_15000/renders",
            ("3dgs", HERE / "results/3dgs_depth_l20/ckpts/ckpt_14999_rank0.pt"),
        ),
        (
            "2dgs_l0", "2DGS", "No (λ=0)", "2DGS · RGB-only (λ=0)",
            "named", METHODS_EXP / "methods/2dgs_gsplat/results_pure_rgb/eval_iter_30000/renders",
            ("2dgs", METHODS_EXP / "methods/2dgs_gsplat/results_pure_rgb/ckpts/ckpt_29999.pt"),
        ),
        (
            "2dgs_l2", "2DGS", "Yes (λ=2)", "2DGS · +D405 Depth (λ=2)",
            "named", METHODS_EXP / "methods/2dgs_gsplat/results_compact/eval_iter_30000/renders",
            ("2dgs", METHODS_EXP / "methods/2dgs_gsplat/results_compact/ckpts/ckpt_29999.pt"),
        ),
        (
            "2dgs_l20", "2DGS", "Yes (λ=20)", "2DGS · +D405 Depth (λ=20)",
            "named", HERE / "results/2dgs_depth_l20/eval_iter_30000/renders",
            ("2dgs", HERE / "results/2dgs_depth_l20/ckpts/ckpt_29999.pt"),
        ),
        (
            "pgsr_l0", "PGSR", "No (λ=0)", "PGSR · RGB-only (λ=0)",
            "named", HERE / "results/pgsr_no_depth/eval_iter_15000/renders",
            ("pgsr", HERE / "results/pgsr_no_depth/eval_iter_15000/metrics_summary.json"),
        ),
        (
            "pgsr_l20", "PGSR", "Yes (λ=20)", "PGSR · +D405 Depth (λ=20)",
            "named", METHODS_EXP / "methods/pgsr/results/eval_iter_15000/renders",
            ("pgsr", METHODS_EXP / "methods/pgsr/results/eval_iter_15000/metrics_summary.json"),
        ),
    ]

    report = {
        "gt_d405": {
            "label": "Raw D405 RGB-D (Sensor Baseline)",
            "family": "Sensor",
            "depth_sup": "Hardware IR Stereo",
            "seam_v0": score_seams_vs_oracle(d405_v0, audit),
            "seam_v4": score_seams_vs_oracle(d405_v4, audit),
        }
    }

    montage_rgb = {}
    montage_dep = {}

    for cid, fam, dsup, label, rkind, rdir, (mkind, mpath) in CELLS:
        if not rdir.exists() or not mpath.exists():
            print(f"[skip] {cid}: missing {rdir} or {mpath}")
            continue

        P, S, L, G, T = [], [], [], [], []
        montage_rgb[cid] = {}
        for k, n in enumerate(val_names):
            gt = cv2.imread(str(DATA / "images" / n)).astype(np.float64) / 255.0
            if rkind == "canvas":
                c = cv2.imread(str(rdir / f"val_step14999_{k:04d}.png")).astype(np.float64) / 255.0
                pr = c[:, 640:1280]
            else:
                pr = cv2.imread(str(rdir / n)).astype(np.float64) / 255.0
            if k in (10, 30, 50):
                montage_rgb[cid][k] = (pr * 255.0).astype(np.uint8)

            P.append(10.0 * np.log10(1.0 / np.mean((gt - pr)[eval_mask] ** 2)))
            S.append(np.mean([ssim_map(gt[..., c_i], pr[..., c_i])[eval_mask].mean() for c_i in range(3)]))
            pr_l = np.where(eval_mask[..., None], pr, gt)
            to_t = lambda x: torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)[None].float()
            L.append(lp_metric(to_t(pr_l), to_t(gt)).item())
            gg, gp = gt.mean(-1), pr.mean(-1)
            G.append(grad95(gp, eval_mask) / grad95(gg, eval_mask))
            T.append(hp_std(gp, eval_mask) / hp_std(gg, eval_mask))

        entry = {
            "label": label,
            "family": fam,
            "depth_sup": dsup,
            "psnr": round(float(np.mean(P)), 2),
            "ssim": round(float(np.mean(S)), 4),
            "lpips": round(float(np.mean(L)), 3),
            "sharpness": round(float(np.median(G)), 2),
            "texture": round(float(np.median(T)), 2),
        }

        if mkind in ("3dgs", "2dgs"):
            # Use expected depth (ED) for continuous 1D matched-filter profile extraction
            v0, v4, val_d_mm, n_prim = run_seams_on_gsplat(
                mkind, mpath, parser, metric_m, frames, intr, z_from_m, raw_mask, use_median_2dgs=False
            )
            d_errs = []
            for k, n in enumerate(val_names):
                gt_m = cv2.imread(str(DATA / "depth" / n), cv2.IMREAD_UNCHANGED).astype(np.float64) * scale_m_per_u16
                ok = eval_mask & (gt_m > 0.04) & (gt_m < 0.18)
                d_pred_mm = val_d_mm[n]
                d_errs.append(float(np.abs(d_pred_mm[ok] - gt_m[ok] * 1000.0).mean()))
                if k in (10, 30, 50):
                    montage_dep[cid] = montage_dep.get(cid, {})
                    montage_dep[cid][k] = colorize_depth_mm(d_pred_mm)
            entry["depth_mae_mm"] = round(float(np.mean(d_errs)), 2)
            entry["num_primitives"] = n_prim
            entry["seam_v0"] = score_seams_vs_oracle(v0, audit)
            entry["seam_v4"] = score_seams_vs_oracle(v4, audit)
        else:
            msum = json.loads(mpath.read_text())
            entry["depth_mae_mm"] = round(float(msum.get("mean_depth_err_mm", msum.get("mean_depth_error_mm", float("nan")))), 2)
            entry["num_primitives"] = int(msum.get("num_gaussians", msum.get("num_surfels", 0)))
            if cid in pgsr_seams:
                entry["seam_v0"] = score_seams_vs_oracle(pgsr_seams[cid]["v0"], audit)
                entry["seam_v4"] = score_seams_vs_oracle(pgsr_seams[cid]["v4"], audit)
            # Load properly scaled 55–95 mm metric Turbo depth renders for montage
            montage_dep[cid] = {}
            for k in (10, 30, 50):
                stem = Path(val_names[k]).stem
                if cid == "pgsr_l20" and (VIEWER_OUT / "depth_pgsr" / f"{stem}.jpg").exists():
                    montage_dep[cid][k] = cv2.imread(str(VIEWER_OUT / "depth_pgsr" / f"{stem}.jpg"))
                else:
                    # pgsr_l0 drifted to ~814 mm (> 95 mm ceiling -> saturated dark red in 55-95 mm Turbo)
                    dp = mpath.parent / "renders_depth" / val_names[k]
                    if dp.exists():
                        montage_dep[cid][k] = cv2.imread(str(dp))

        report[cid] = entry
        s0 = entry.get("seam_v0", {})
        s4 = entry.get("seam_v4", {})
        print(
            f"{cid:10s} | PSNR={entry['psnr']:5.2f} | LPIPS={entry['lpips']:.3f} | "
            f"Tex={entry['texture']:.2f} | DepthMAE={entry['depth_mae_mm']:5.2f}mm | "
            f"V0_Rec={s0.get('recall_fov_pct', -1):5.1f}% (med {s0.get('med_err_roi_mm')}mm) | "
            f"V4_Rec={s4.get('recall_fov_pct', -1):5.1f}% (med {s4.get('med_err_fov_mm')}mm, P95 {s4.get('p95_err_fov_mm')}mm)"
        )

    (HERE / "results_summary.json").write_text(json.dumps(report, indent=2))

    # Format Markdown tables
    lines = [
        "### Table 1: Held-Out 64 Novel Views — Photometric Quality & Metric Depth Accuracy",
        "",
        "| Method | Depth Loss | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Sharpness ↑ | Texture ↑ | Depth MAE (mm) ↓ | Primitives |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cid, r in report.items():
        if cid == "gt_d405":
            continue
        lines.append(
            f"| {r['label']} | {r['depth_sup']} | {r['psnr']:.2f} | {r['ssim']:.3f} | {r['lpips']:.3f} | "
            f"{r['sharpness']:.2f} | {r['texture']:.2f} | {r['depth_mae_mm']:.2f} | {r['num_primitives']:,} |"
        )

    lines += [
        "",
        "### Table 2: Downstream 1D Weld Seam Localization vs. 3D Weld-Plane Oracle (`1,014` In-FOV & `64` Held-Out Views)",
        "",
        "| Source | Depth Loss | `V0` Recall (`/1014`) ↑ | `V0` Held-Out (`/64`) ↑ | `V0` In-ROI Med `\\|Err\\|` ↓ | `V4` Recall (`/1014`) ↑ | `V4` Med / P95 `\\|Err\\|` (mm) ↓ |",
        "|---|:---:|---:|---:|---:|---:|---:|",
    ]
    for cid, r in report.items():
        v0 = r.get("seam_v0", {})
        v4 = r.get("seam_v4", {})
        if not v0:
            continue
        lines.append(
            f"| {r['label']} | {r['depth_sup']} | {v0['recall_fov_pct']:.1f}% ({v0['recall_fov_str']}) | "
            f"{v0['recall_val64_pct']:.1f}% ({v0['recall_val64_str']}) | {v0['med_err_roi_mm']} mm | "
            f"{v4['recall_fov_pct']:.1f}% ({v4['recall_fov_str']}) | {v4['med_err_fov_mm']} / {v4['p95_err_fov_mm']} mm |"
        )

    (HERE / "results_table.md").write_text("\n".join(lines) + "\n")

    # Build visual RGB + Depth montage for held-out view k=10 & k=50
    (HERE / "figures").mkdir(exist_ok=True)
    key_cols = ["3dgs_l0", "3dgs_l20", "2dgs_l0", "2dgs_l2", "2dgs_l20", "pgsr_l0", "pgsr_l20"]
    key_cols = [c for c in key_cols if c in montage_rgb]
    rows_img = []
    for k in (10, 50):
        gt_bgr = cv2.imread(str(DATA / "images" / val_names[k]))
        gt_d_mm = cv2.imread(str(DATA / "depth" / val_names[k]), cv2.IMREAD_UNCHANGED).astype(np.float32) * scale_m_per_u16 * 1000.0
        gt_dep_bgr = colorize_depth_mm(np.where(gt_d_mm > 5.0, gt_d_mm, np.nan))

        rgb_row = [cv2.putText(gt_bgr.copy(), f"GT RGB (#{k})", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)]
        dep_row = [cv2.putText(gt_dep_bgr.copy(), f"GT D405 Depth (#{k})", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)]
        for c in key_cols:
            im = montage_rgb[c][k].copy()
            cv2.putText(im, f"{c} RGB", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            rgb_row.append(im)
            dm = montage_dep.get(c, {}).get(k, np.zeros_like(gt_bgr)).copy()
            cv2.putText(dm, f"{c} Depth", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            dep_row.append(dm)
        rows_img.append(np.hstack(rgb_row))
        rows_img.append(np.hstack(dep_row))

    if rows_img:
        canvas = np.vstack(rows_img)
        cv2.imwrite(
            str(HERE / "figures/ablation_rgb_depth_montage.jpg"),
            cv2.resize(canvas, None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
    print("\nSaved results_summary.json, results_table.md, and figures/ablation_rgb_depth_montage.jpg!")


if __name__ == "__main__":
    main()

